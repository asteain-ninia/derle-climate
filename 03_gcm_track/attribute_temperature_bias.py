"""誤差の帰属診断 — 気温バイアスとパターン誤差のどちらが効いているか（2026-07-21）.

ユーザーの見立て「平均気温の差が悪さをしていそう」を検証する。

**これは診断であって修正ではない**。出力への事後オフセットは AGENTS.md により禁止
（Köppen閾値は絶対値なので、一様シフトはラベルだけ動かして嘘の図を作る）。
ここでやるのは「もし気温バイアスがゼロだったら一致率はどこまで上がるか」を測り、
**残りの誤差が何に由来するか**を切り分けることだけ。

4条件で分類・採点する:
  A 生のGCM                     … 現状
  B 全球一様オフセット除去       … 全球平均を観測に合わせる（1自由度）
  C 緯度帯別オフセット除去       … 各緯度の帯平均を観測に合わせる（帯構造を消す）
  D 全セルのバイアス除去（上限） … 気温を観測で置換＝降水のみGCM（気温誤差ゼロ）

Aとの差が、それぞれ「全球平均のずれ」「帯構造のずれ」「気温誤差すべて」の寄与。

実行:
  /opt/gcm/venv/bin/python 03_gcm_track/attribute_temperature_bias.py --run-dir /opt/gcm/runs/earth_minimal
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/mnt/e/WORKSPACE/derle-climate")
if not REPO.exists():
    REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "03_gcm_track"))

# 暦は**ランごとに違う**（出界正典480日 / 地球型360日）。この定数は
# 「namelistが読めなかった場合の従来既定」に降格した。実値は run_calendar から取る
# （2026-07-23: ExoPlaSimがrotationperiodに応じてN_DAYS_PER_YEARを黙って書き換える罠）。
DEFAULT_DAYS_PER_YEAR = 360.0
SECONDS_PER_YEAR = 86400.0 * DEFAULT_DAYS_PER_YEAR
MM_PER_M = 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Attribute GCM Koppen error to temperature bias vs pattern")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--last-years", type=int, default=30)
    parser.add_argument("--label", default="earth_minimal")
    args = parser.parse_args()

    from netCDF4 import Dataset
    from PIL import Image
    from score_gcm_earth import regrid_to_1deg, run_outputs
    from shukkai_climate.emulator_v11 import classify_koppen
    from shukkai_climate.evaluation import (
        BROAD_CODES, MODEL_CODES, area_weights, classification_metrics,
        map_broad, map_observed, weighted_confusion,
    )

    run_dir = Path(args.run_dir)
    files = run_outputs(run_dir)[-args.last_years:]
    monthly_t, monthly_p = [], []
    for path in files:
        with Dataset(path) as ds:
            lat = np.asarray(ds.variables["lat"][:], dtype=float)
            lon = np.asarray(ds.variables["lon"][:], dtype=float)
            t = np.asarray(ds.variables["tas"][:], dtype=float) - 273.15
            p = np.asarray(ds.variables["pr"][:], dtype=float) * SECONDS_PER_YEAR * MM_PER_M / 12.0
            if t.shape[0] == 12:
                monthly_t.append(t)
                monthly_p.append(p)
    gcm_t, _, _ = regrid_to_1deg(np.mean(monthly_t, axis=0), lat, lon)
    gcm_p, lat1d, lon1d = regrid_to_1deg(np.mean(monthly_p, axis=0), lat, lon)

    with Dataset(REPO / "data/processed/koppen_climate_1991_2020_1deg.nc") as c:
        obs_t = np.asarray(c.variables["air_temperature"][:].filled(np.nan), dtype=float)
        obs_p = np.asarray(c.variables["precipitation"][:].filled(np.nan), dtype=float)
    observed = map_observed(np.asarray(
        Image.open(REPO / "data/processed/koppen_geiger_1991_2020_1deg.tif"), dtype=np.uint8))
    with np.load(REPO / "data/processed/earth_geography_1deg.npz") as z:
        land = np.asarray(z["land"]).astype(bool)
        elevation = np.asarray(z["elev"], dtype=float)

    valid = (land & (observed >= 0)
             & np.all(np.isfinite(obs_t), axis=0) & np.all(np.isfinite(obs_p), axis=0))
    weights = area_weights(lat1d, lon1d.size)
    cfg = json.loads((REPO / "config/v11_earth.json").read_text(encoding="utf-8"))["classifier"]
    cls_kwargs = {"c_boundary_c": float(cfg["c_boundary_c"]),
                  "highland_min_m": float(cfg["highland_min_m"]), "tropical_monthly": True,
                  "dry_threshold_scale": float(cfg["dry_threshold_scale"]),
                  "desert_fraction": float(cfg["desert_fraction"])}

    def score(t_field, p_field):
        predicted = classify_koppen(np.nan_to_num(t_field), np.maximum(np.nan_to_num(p_field), 0.0),
                                    elevation, land, lat1d, **cls_kwargs)
        ok = valid & (predicted >= 0)
        detailed = classification_metrics(
            weighted_confusion(observed, predicted, ok, weights, len(MODEL_CODES)))["accuracy"]
        broad = classification_metrics(
            weighted_confusion(map_broad(observed), map_broad(predicted), ok, weights,
                               len(BROAD_CODES)))["accuracy"]
        return float(detailed), float(broad)

    # A: 生
    a_det, a_broad = score(gcm_t, gcm_p)

    # B: 全球一様オフセット（1自由度）
    gcm_annual, obs_annual = gcm_t.mean(axis=0), obs_t.mean(axis=0)
    offset = float(np.average(obs_annual[valid], weights=weights[valid])
                   - np.average(gcm_annual[valid], weights=weights[valid]))
    b_det, b_broad = score(gcm_t + offset, gcm_p)

    # C: 緯度帯別オフセット（帯構造の誤差を消す。経度構造だけ残る）
    zonal_gcm = np.full(lat1d.size, np.nan)
    zonal_obs = np.full(lat1d.size, np.nan)
    for row in range(lat1d.size):
        sel = valid[row]
        if sel.any():
            zonal_gcm[row] = np.average(gcm_annual[row][sel], weights=weights[row][sel])
            zonal_obs[row] = np.average(obs_annual[row][sel], weights=weights[row][sel])
    band = np.nan_to_num(zonal_obs - zonal_gcm)[:, None]
    c_det, c_broad = score(gcm_t + band, gcm_p)

    # D: 気温を観測で置換（気温誤差ゼロ＝降水のみGCM）
    d_det, d_broad = score(obs_t, gcm_p)

    # 逆向き: 降水を観測で置換（降水誤差ゼロ＝気温のみGCM）
    e_det, e_broad = score(gcm_t, obs_p)

    summary = {
        "label": args.label,
        "global_mean_bias_c": -offset,
        "conditions": {
            "A_raw": {"detailed": a_det, "broad": a_broad,
                      "meaning": "現状のGCM出力"},
            "B_uniform_offset_removed": {"detailed": b_det, "broad": b_broad,
                                         "meaning": f"全球一様に{offset:+.2f}°C（1自由度）"},
            "C_zonal_offset_removed": {"detailed": c_det, "broad": c_broad,
                                       "meaning": "緯度帯ごとに帯平均を観測へ（帯構造の誤差を消す）"},
            "D_temperature_replaced": {"detailed": d_det, "broad": d_broad,
                                       "meaning": "気温を観測で置換＝降水のみGCM（気温誤差0の上限）"},
            "E_precipitation_replaced": {"detailed": e_det, "broad": e_broad,
                                         "meaning": "降水を観測で置換＝気温のみGCM"},
        },
        "attribution_broad_pt": {
            "uniform_mean_bias": (b_broad - a_broad) * 100.0,
            "zonal_structure_bias": (c_broad - a_broad) * 100.0,
            "all_temperature_error": (d_broad - a_broad) * 100.0,
            "all_precipitation_error": (e_broad - a_broad) * 100.0,
        },
        "note": (
            "診断専用。出力への事後オフセットは AGENTS.md により禁止（Köppen閾値は絶対値なので"
            "一様シフトはラベルだけ動かす）。ここでは誤差の帰属を測るためだけに使っている。"
        ),
    }
    out_dir = REPO / "outputs" / "gcm_scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"attribution_{args.label}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
