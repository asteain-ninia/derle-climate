"""製品レベルの重点地域ゲート採点（2026-07-21）.

`ADOPTION_RULES.md` 2節の要求: 撤退条件6は**OOF超過だけでは採用しない**。
「GCM基礎場＋補正層」で作ったEarth閉ループ図に、素のGCMと**同一のゲート一式**
（`unfair_at_T21` 除外も同じ規則）を適用し、全通過することを併せて要求する。

素のGCMが落とした西欧を、補正層が他foldの西岸気候（北米太平洋岸など）から学んで
救えるかどうか — それを測るのがこの採点の要点。

入力は `evaluate_v11_continuous_oof.py --base-npz ...` が出す OOF npz
（Tm/Pm/K を含む、既に1°格子）。素のGCM採点と違い再格子化は不要。

実行:
  python 03_gcm_track/score_product_gates.py \
      --oof-npz outputs/v11_continuous_oof_custom_base_..._deployed_absolute/earth_model_v11_continuous_oof.npz \
      --label gcm_base_tp
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "03_gcm_track"))

from score_gcm_earth import (  # noqa: E402 — パス設定後に読む必要がある
    CONTRAST_GATE, PHASE_GATES, REGION_GATES, box_mask,
    coarsen_to_gaussian_and_back, harmonic_peak_month, peak_month,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Product-level regional gates for the OOF closed loop")
    parser.add_argument("--oof-npz", required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()

    from netCDF4 import Dataset
    from PIL import Image

    from shukkai_climate.emulator_v11 import classify_koppen
    from shukkai_climate.evaluation import (
        BROAD_CODES, MODEL_CODES, area_weights, classification_metrics,
        map_broad, map_observed, weighted_confusion,
    )

    with np.load(args.oof_npz) as z:
        pred_tm = np.asarray(z["Tm"], dtype=float)
        pred_pm = np.asarray(z["Pm"], dtype=float)
        pred_k = np.asarray(z["K"]).astype(np.int16)
        land = np.asarray(z["land"]).astype(bool)
        elevation = np.asarray(z["elev"], dtype=float)
        lat1d = np.asarray(z["lat"], dtype=float)
        lon1d = np.asarray(z["lon"], dtype=float)

    with Dataset(ROOT / "data/processed/koppen_climate_1991_2020_1deg.nc") as c:
        obs_t = np.asarray(c.variables["air_temperature"][:].filled(np.nan), dtype=float)
        obs_p = np.asarray(c.variables["precipitation"][:].filled(np.nan), dtype=float)
    observed = map_observed(np.asarray(
        Image.open(ROOT / "data/processed/koppen_geiger_1991_2020_1deg.tif"), dtype=np.uint8))

    weights = area_weights(lat1d, lon1d.size)
    lat2d = np.broadcast_to(lat1d[:, None], land.shape)
    lon2d = np.broadcast_to(lon1d[None, :], land.shape)
    valid = (land & (observed >= 0)
             & np.all(np.isfinite(obs_t), axis=0) & np.all(np.isfinite(obs_p), axis=0))

    cfg = json.loads((ROOT / "config/v11_earth.json").read_text(encoding="utf-8"))["classifier"]
    cls_kwargs = {"c_boundary_c": float(cfg["c_boundary_c"]),
                  "highland_min_m": float(cfg["highland_min_m"]), "tropical_monthly": True,
                  "dry_threshold_scale": float(cfg["dry_threshold_scale"]),
                  "desert_fraction": float(cfg["desert_fraction"])}

    # 天井場は素のGCM採点と同一手続きで作る（T21相当に粗視化して戻す）
    ceil_t = coarsen_to_gaussian_and_back(obs_t, 32, valid)
    ceil_p = coarsen_to_gaussian_and_back(obs_p, 32, valid)
    ceiling_k = classify_koppen(ceil_t, np.maximum(ceil_p, 0.0), elevation, land, lat1d, **cls_kwargs)
    obs_k = classify_koppen(np.nan_to_num(obs_t), np.maximum(np.nan_to_num(obs_p), 0.0),
                            elevation, land, lat1d, **cls_kwargs)

    def evaluate(broad_field, precip_monthly, precip_annual):
        regions, phases = [], []
        for gate in REGION_GATES:
            mask = valid & box_mask(gate["box"], lat2d, lon2d)
            if not mask.any():
                regions.append({"name": gate["name"], "status": "no_cells"})
                continue
            expected = BROAD_CODES.index(gate["expect"])
            share = float(weights[mask & (broad_field == expected)].sum() / weights[mask].sum() * 100.0)
            regions.append({"name": gate["name"], "expect": gate["expect"],
                            "share_pct": share, "pass": bool(share >= 50.0)})
        for gate in PHASE_GATES:
            mask = valid & box_mask(gate["box"], lat2d, lon2d)
            if not mask.any():
                phases.append({"name": gate["name"], "status": "no_cells"})
                continue
            argmax_peak, _ = peak_month(precip_monthly, mask, weights)
            peak_cont, peak, amp_ratio, _ = harmonic_peak_month(precip_monthly, mask, weights)
            low, high = gate["peak_month_range"]
            ok = (low <= peak <= high) if low <= high else (peak >= low or peak <= high)
            # 判定は第1年周調和位相（2026-07-23切替。argmax月は窓に敏感すぎた）
            phases.append({"name": gate["name"], "peak_month_0based": peak,
                           "harmonic_peak_continuous": round(peak_cont, 2),
                           "argmax_month_0based": argmax_peak,
                           "annual_harmonic_amplitude_ratio": round(amp_ratio, 3),
                           "phase_estimator": "first_annual_harmonic",
                           "expected_range": gate["peak_month_range"], "pass": bool(ok)})
        wet = valid & box_mask(CONTRAST_GATE["wet_box"], lat2d, lon2d)
        dry = valid & box_mask(CONTRAST_GATE["dry_box"], lat2d, lon2d)
        contrast = None
        if wet.any() and dry.any():
            wet_p = float(np.average(precip_annual[wet], weights=weights[wet]))
            dry_p = float(np.average(precip_annual[dry], weights=weights[dry]))
            ratio = wet_p / max(dry_p, 1e-6)
            contrast = {"name": CONTRAST_GATE["name"], "wet_mm": wet_p, "dry_mm": dry_p,
                        "ratio": ratio, "pass": bool(ratio >= CONTRAST_GATE["min_ratio"])}
        return regions, phases, contrast

    prod_r, prod_p, prod_c = evaluate(map_broad(pred_k), pred_pm, pred_pm.sum(axis=0))
    ceil_r, ceil_p_gates, ceil_c = evaluate(map_broad(ceiling_k), ceil_p, ceil_p.sum(axis=0))
    obs_r, obs_p_gates, obs_c = evaluate(map_broad(obs_k), np.nan_to_num(obs_p),
                                         np.nan_to_num(obs_p).sum(axis=0))

    def attribute(prod, ceil, obs):
        out = []
        for g, c, o in zip(prod, ceil, obs):
            entry = dict(g)
            entry["ceiling_pass"] = c.get("pass")
            entry["observed_pass"] = o.get("pass")
            entry["verdict"] = ("pass" if g.get("pass")
                                else "unfair_at_T21" if c.get("pass") is False
                                else "gcm_failure")
            out.append(entry)
        return out

    region_gates = attribute(prod_r, ceil_r, obs_r)
    phase_gates = attribute(prod_p, ceil_p_gates, obs_p_gates)
    if prod_c and ceil_c:
        prod_c["ceiling_ratio"] = ceil_c["ratio"]
        prod_c["observed_ratio"] = obs_c["ratio"] if obs_c else None
        prod_c["verdict"] = ("pass" if prod_c["pass"]
                             else "unfair_at_T21" if not ceil_c["pass"] else "gcm_failure")

    ok = valid & (pred_k >= 0)
    detailed = classification_metrics(
        weighted_confusion(observed, pred_k, ok, weights, len(MODEL_CODES)))["accuracy"]
    broad = classification_metrics(
        weighted_confusion(map_broad(observed), map_broad(pred_k), ok, weights,
                           len(BROAD_CODES)))["accuracy"]

    failures = [g["name"] for g in region_gates + phase_gates if g.get("verdict") == "gcm_failure"]
    if prod_c and prod_c.get("verdict") == "gcm_failure":
        failures.append(prod_c["name"])

    summary = {
        "label": args.label,
        "oof_npz": args.oof_npz,
        "accuracy": {"detailed": float(detailed), "broad": float(broad)},
        "oof_threshold": {"detailed": 0.49665, "broad": 0.66203},
        "region_gates": region_gates,
        "phase_gates": phase_gates,
        "contrast_gate": prod_c,
        "genuine_failures": failures,
        "all_gates_pass": not failures,
        "adoption_note": (
            "ADOPTION_RULES 2節: OOF超過とゲート全通過の**両方**が要る。"
            "片方だけでの採用は AGENTS.md『全球集計指標だけで採用しない』に違反する。"
        ),
    }
    out = ROOT / "outputs" / "gcm_scores" / f"product_gates_{args.label}.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"in-sample 一致率: 詳細 {detailed*100:.2f} / 大分類 {broad*100:.2f}")
    print("\n地域ゲート:")
    for g in region_gates:
        mark = {"pass": "PASS", "gcm_failure": "FAIL", "unfair_at_T21": "skip"}.get(g.get("verdict"), "?")
        print(f"  [{mark:4s}] {g['name']:16s} 期待={g.get('expect')} 実際 {g.get('share_pct', 0):5.1f}%")
    print("位相ゲート:")
    for g in phase_gates:
        mark = {"pass": "PASS", "gcm_failure": "FAIL", "unfair_at_T21": "skip"}.get(g.get("verdict"), "?")
        print(f"  [{mark:4s}] {g['name']:24s} 最大雨月={g.get('peak_month_0based')}")
    if prod_c:
        print(f"  [{prod_c.get('verdict')}] {prod_c['name']}: 比 {prod_c['ratio']:.2f}")
    print(f"\n真の失点: {failures if failures else '(なし)'}")
    print(f"全ゲート通過: {summary['all_gates_pass']}")


if __name__ == "__main__":
    main()
