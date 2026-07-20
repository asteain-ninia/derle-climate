"""全球類似地マッピング 第1段: 手法自体の Earth 空間ブロック検証（2026-07-20）.

凍結宣言（reports/FREEZE_2026-07-17.md）の「再開時の選択肢1」に着手する前段として、
10記述子kNN類似地転写を**出界に使う前に地球で正直に採点**する。プロトコルは公式
厳格OOFと同一の空間分割（経度60°×6fold・境界±15°緩衝・面積重み）なので、結果は
公式記録（ML配備系 56.54%/73.66%、物理基礎場OOF 49.67%/66.20%）と直接比較できる。

各foldで: 参照集合 = fold外（緩衝除外）の観測付き陸セル、クエリ = fold内の同セル。
z標準化は参照集合の統計のみで行う（リーク防止）。k近傍（既定40）から3方式で転写:

  A class_majority      : 近傍の観測15分類の多数決（分類だけの上限性能の目安）
  B tp_direct_idw       : 近傍の観測月別T/Pを距離逆数重みで転写 → classify_koppen
  C t_anom_p_direct_idw : Tは決定論基礎場の残差転写（クエリ基礎場 + 近傍の観測−基礎場）、
                          Pは直接転写 → classify_koppen

B/C とも近傍が反対半球なら月配列を6ヶ月ロールして季節位相を合わせる。分類は配備と
同一パラメータの classify_koppen（config/v11_earth.json の classifier 節）。

有効性ゲート: 近傍距離中央値 ≤ 参照集合の自己k近傍距離中央値q95
（DELADUA_ANALOGS rev.2 と同じ統計量）。ゲート内/外の条件付き精度も報告し、
「ゲートが精度を語るか」（信頼度クロス集計と同じ意味論検証）を類似地版でも行う。

出力: outputs/analog_blockcv_earth/{summary.json, blockcv_fields.npz}
診断専用 — 公式記録・凍結成果物には一切触れない。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from netCDF4 import Dataset
from PIL import Image

SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shukkai_climate.analogs import (
    DESCRIPTOR_NAMES,
    compute_descriptors,
    gather_aligned_monthly,
    knn_search,
    load_v10_physics,
    longitude_fold_masks,
    majority_class,
    self_knn_median_q95,
)
from shukkai_climate.emulator_v11 import classify_koppen
from shukkai_climate.evaluation import (
    BROAD_CODES,
    MODEL_CODES,
    area_weights,
    classification_metrics,
    map_broad,
    map_observed,
    precipitation_seasonality_metrics,
    weighted_confusion,
    weighted_error,
)

OBSERVED_TIF = ROOT / "data" / "processed" / "koppen_geiger_1991_2020_1deg.tif"
OBSERVED_CLIMATE = ROOT / "data" / "processed" / "koppen_climate_1991_2020_1deg.nc"
BASE_DETERMINISTIC = ROOT / "outputs" / "v11_physics_base_earth" / "base_earth_physics_deterministic.npz"
OUTPUT_DIR = ROOT / "outputs" / "analog_blockcv_earth"

VARIANTS = ("class_majority", "tp_direct_idw", "t_anom_p_direct_idw")


def accuracy_pair(observed, predicted, valid, weights):
    """(詳細15分類, 大分類) の面積重み精度。無効セルが混ざらないよう predicted>=0 も課す."""
    ok = valid & (predicted >= 0)
    detailed = classification_metrics(
        weighted_confusion(observed, predicted, ok, weights, len(MODEL_CODES))
    )["accuracy"]
    broad = classification_metrics(
        weighted_confusion(map_broad(observed), map_broad(predicted), ok, weights, len(BROAD_CODES))
    )["accuracy"]
    return float(detailed), float(broad)


def main() -> None:
    parser = argparse.ArgumentParser(description="Earth block-CV of the 10-descriptor analog transcription")
    parser.add_argument("--k", type=int, default=40)
    parser.add_argument("--fold-count", type=int, default=6)
    parser.add_argument("--buffer-deg", type=float, default=15.0,
                        help="公式記録の再現条件に合わせた既定15.0（公式OOFスクリプトの既定24.0とは異なる）")
    parser.add_argument("--self-nn-sample", type=int, default=3000)
    parser.add_argument("--idw-shift", type=float, default=0.1,
                        help="距離逆数重み 1/(d+shift) の shift（z空間距離）")
    args = parser.parse_args()
    started = time.perf_counter()
    rng = np.random.default_rng(20260720)

    physics = load_v10_physics(ROOT)
    classifier_cfg = json.loads((ROOT / "config" / "v11_earth.json").read_text(encoding="utf-8"))["classifier"]

    # --- Earth 観測・物理場 ---
    land, ocean, elevation, _ = physics["earth_geography_v10"]()
    _, _, sst = physics["currents"](land, ocean)
    with np.load(BASE_DETERMINISTIC) as z:
        base_tm = np.asarray(z["Tm"], dtype=float)  # (12, H, W) 決定論基礎場の月別気温
    observed = map_observed(np.asarray(Image.open(OBSERVED_TIF), dtype=np.uint8))
    with Dataset(OBSERVED_CLIMATE) as climate:
        obs_p = np.asarray(climate.variables["precipitation"][:].filled(np.nan), dtype=float)
        obs_t = np.asarray(climate.variables["air_temperature"][:].filled(np.nan), dtype=float)

    lat2d = physics["LAT"]
    lon2d = physics["LON"]
    lat1d = lat2d[:, 0]
    height, width = land.shape
    weights = area_weights(lat1d, width)

    valid = (
        land
        & (observed >= 0)
        & np.all(np.isfinite(obs_t), axis=0)
        & np.all(np.isfinite(obs_p), axis=0)
    )

    descriptors = compute_descriptors(
        physics, land, ocean, elevation, sst,
        base_tm.mean(axis=0), base_tm.max(axis=0) - base_tm.min(axis=0),
    )

    rows, cols = np.where(valid)
    cell_lon = lon2d[valid]
    cell_lat = lat2d[valid]
    desc_cells = descriptors[valid]
    class_cells = observed[valid]
    obs_t_cells = obs_t[:, rows, cols].T  # (n, 12)
    obs_p_cells = obs_p[:, rows, cols].T
    base_t_cells = base_tm[:, rows, cols].T
    anom_t_cells = obs_t_cells - base_t_cells
    south_cells = cell_lat < 0.0
    n_cells = desc_cells.shape[0]

    # --- 全球アキュムレータ ---
    pred_full = {name: np.full((height, width), -1, dtype=np.int16) for name in VARIANTS}
    trans_t = {name: np.full((12, height, width), np.nan, dtype=np.float32)
               for name in ("tp_direct_idw", "t_anom_p_direct_idw")}
    trans_p = {name: np.full((12, height, width), np.nan, dtype=np.float32)
               for name in ("tp_direct_idw", "t_anom_p_direct_idw")}
    gate_pass = np.zeros((height, width), dtype=bool)
    gate_ratio = np.full((height, width), np.nan, dtype=np.float32)
    fold_id = np.full((height, width), -1, dtype=np.int8)

    fold_reports: list[dict[str, object]] = []
    for fold_index in range(args.fold_count):
        test_c, train_c, _ = longitude_fold_masks(
            cell_lon, fold_index, fold_count=args.fold_count, buffer_deg=args.buffer_deg
        )
        q_idx = np.where(test_c)[0]
        r_idx = np.where(train_c)[0]
        if q_idx.size == 0:
            continue

        ref_desc = desc_cells[r_idx]
        mean = ref_desc.mean(axis=0)
        std = ref_desc.std(axis=0)
        std_safe = np.where(std > 1e-9, std, 1.0)
        ref_z = (ref_desc - mean) / std_safe
        query_z = (desc_cells[q_idx] - mean) / std_safe

        idx, dist = knn_search(query_z, ref_z, args.k)
        q95 = self_knn_median_q95(ref_z, args.k, args.self_nn_sample, rng)
        median_nn = np.median(dist, axis=1)
        passed = median_nn <= q95

        neighbor_global = r_idx[idx]                    # (nq, k) 全セル索引
        neighbor_classes = class_cells[neighbor_global]
        pred_a = majority_class(neighbor_classes, len(MODEL_CODES))

        idw = 1.0 / (dist + args.idw_shift)
        idw /= idw.sum(axis=1, keepdims=True)
        roll_mask = south_cells[neighbor_global] != south_cells[q_idx][:, None]

        t_direct = np.einsum(
            "qk,qkm->qm", idw, gather_aligned_monthly(obs_t_cells, neighbor_global, roll_mask)
        )
        p_direct = np.einsum(
            "qk,qkm->qm", idw, gather_aligned_monthly(obs_p_cells, neighbor_global, roll_mask)
        )
        t_anom = base_t_cells[q_idx] + np.einsum(
            "qk,qkm->qm", idw, gather_aligned_monthly(anom_t_cells, neighbor_global, roll_mask)
        )

        rr, cc = rows[q_idx], cols[q_idx]
        pred_full["class_majority"][rr, cc] = pred_a
        trans_t["tp_direct_idw"][:, rr, cc] = t_direct.T
        trans_p["tp_direct_idw"][:, rr, cc] = p_direct.T
        trans_t["t_anom_p_direct_idw"][:, rr, cc] = t_anom.T
        trans_p["t_anom_p_direct_idw"][:, rr, cc] = p_direct.T
        gate_pass[rr, cc] = passed
        gate_ratio[rr, cc] = (median_nn / q95).astype(np.float32)
        fold_id[rr, cc] = fold_index

        fold_reports.append(
            {
                "fold": fold_index,
                "query_cells": int(q_idx.size),
                "reference_cells": int(r_idx.size),
                "self_knn_median_q95": q95,
                "gate_pass_pct": float(passed.mean() * 100.0),
            }
        )
        print(json.dumps(fold_reports[-1]), flush=True)

    # --- 転写T/Pの分類（B/C。全foldのクエリ結果が出そろってから一括で） ---
    cls_kwargs = {
        "c_boundary_c": float(classifier_cfg["c_boundary_c"]),
        "highland_min_m": float(classifier_cfg["highland_min_m"]),
        "tropical_monthly": True,
        "dry_threshold_scale": float(classifier_cfg["dry_threshold_scale"]),
        "desert_fraction": float(classifier_cfg["desert_fraction"]),
    }
    for name in ("tp_direct_idw", "t_anom_p_direct_idw"):
        t_filled = np.nan_to_num(np.asarray(trans_t[name], dtype=float), nan=0.0)
        p_filled = np.nan_to_num(np.asarray(trans_p[name], dtype=float), nan=0.0)
        covered = valid & np.all(np.isfinite(np.asarray(trans_t[name])), axis=0)
        pred_full[name] = classify_koppen(
            t_filled, np.maximum(p_filled, 0.0), elevation, covered, lat1d, **cls_kwargs
        )

    # --- 採点 ---
    variant_reports: dict[str, object] = {}
    for name in VARIANTS:
        predicted = pred_full[name]
        detailed, broad = accuracy_pair(observed, predicted, valid, weights)
        in_detailed, in_broad = accuracy_pair(observed, predicted, valid & gate_pass, weights)
        out_detailed, out_broad = accuracy_pair(observed, predicted, valid & ~gate_pass, weights)
        per_fold = []
        for fold_index in range(args.fold_count):
            fold_mask = valid & (fold_id == fold_index)
            fold_detailed, fold_broad = accuracy_pair(observed, predicted, fold_mask, weights)
            per_fold.append({"fold": fold_index, "detailed": fold_detailed, "broad": fold_broad})
        report: dict[str, object] = {
            "detailed_accuracy": detailed,
            "broad_accuracy": broad,
            "gate_conditional": {
                "in_gate": {"detailed": in_detailed, "broad": in_broad},
                "out_gate": {"detailed": out_detailed, "broad": out_broad},
                "in_minus_out_detailed_pt": (in_detailed - out_detailed) * 100.0,
                "in_minus_out_broad_pt": (in_broad - out_broad) * 100.0,
            },
            "per_fold": per_fold,
        }
        if name in trans_t:
            t_arr = np.asarray(trans_t[name], dtype=float)
            p_arr = np.asarray(trans_p[name], dtype=float)
            weights3d = np.broadcast_to(weights, t_arr.shape)
            valid3d = np.broadcast_to(valid, t_arr.shape)
            report["temperature_annual"] = weighted_error(
                obs_t.mean(axis=0), t_arr.mean(axis=0), valid, weights
            )
            report["temperature_monthly"] = weighted_error(obs_t, t_arr, valid3d, weights3d)
            report["precipitation_monthly"] = weighted_error(obs_p, p_arr, valid3d, weights3d)
            report["precipitation_seasonality"] = precipitation_seasonality_metrics(
                obs_p, p_arr, valid, weights
            )
        variant_reports[name] = report
        print(json.dumps({"variant": name, "detailed": round(detailed * 100, 2), "broad": round(broad * 100, 2)}), flush=True)

    gate_weight = float(weights[valid & gate_pass].sum() / weights[valid].sum())
    summary = {
        "status": "diagnostic_only",
        "protocol": (
            "Spatial block CV of 10-descriptor kNN analog transcription on Earth. Identical fold "
            "geometry to the official strict OOF (60-deg longitude folds, +-15 deg buffer, "
            "area weights); per-fold z-scaling from the reference split only; season phase aligned "
            "by 6-month roll for cross-hemisphere neighbours; classification via classify_koppen "
            "with the deployed v11 classifier parameters."
        ),
        "contract": {
            "k": args.k,
            "fold_count": args.fold_count,
            "buffer_deg": args.buffer_deg,
            "idw_shift": args.idw_shift,
            "self_nn_sample": args.self_nn_sample,
            "seed": 20260720,
            "descriptors": list(DESCRIPTOR_NAMES),
            "classifier": cls_kwargs,
            "valid_cells": int(n_cells),
            "gate_pass_area_weighted_pct": gate_weight * 100.0,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "context_reference": {
            "ml_deployed_strict_oof": {"detailed": 0.565443, "broad": 0.736608},
            "physics_base_retrain_oof": {"detailed": 0.4967, "broad": 0.6620},
            "deployed_closed_loop_in_sample": {"detailed": 0.4615, "broad": 0.6712},
            "note": "reports/FREEZE_2026-07-17.md の一次ソース表より。同一fold幾何・同一面積重み",
        },
        "folds": fold_reports,
        "variants": variant_reports,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    (OUTPUT_DIR / "summary.json").write_text(payload, encoding="utf-8")
    # k ごとの版も必ず残す（既定名だけだと --k 再実行で公式値が黙って消える。
    # TAKEOVER_AUDIT 地雷2と同型の事故を防ぐ。報告書が引く正は summary_k40.json）
    (OUTPUT_DIR / f"summary_k{args.k}.json").write_text(payload, encoding="utf-8")
    np.savez_compressed(
        OUTPUT_DIR / "blockcv_fields.npz",
        pred_class_majority=pred_full["class_majority"],
        pred_tp_direct_idw=pred_full["tp_direct_idw"],
        pred_t_anom_p_direct_idw=pred_full["t_anom_p_direct_idw"],
        trans_t_direct=trans_t["tp_direct_idw"],
        trans_p_direct=trans_p["tp_direct_idw"],
        trans_t_anom=trans_t["t_anom_p_direct_idw"],
        gate_pass=gate_pass,
        gate_ratio=gate_ratio,
        fold_id=fold_id,
        valid=valid,
        observed=observed,
    )
    print(json.dumps({
        "written": str(OUTPUT_DIR / "summary.json"),
        "elapsed_seconds": round(summary["contract"]["elapsed_seconds"], 1),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
