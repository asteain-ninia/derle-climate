"""残存ゲート失点の原因診断（2026-07-21）.

海洋熱拡散を入れても直らない2件を掘る:
  1. **西欧低地**が温帯0% — 何と判定されているのか。寒すぎるのか乾きすぎなのか
  2. **インドモンスーン位相** — 拡散を入れると悪化した（4月→9月）

いずれも「GCMを採用してよいか」の判定を左右するので、原因が
(a) スラブ海洋の原理的限界 / (b) 解像度 / (c) 設定ミス のどれかを見極める。

実行:
  /opt/gcm/venv/bin/python 03_gcm_track/diagnose_gate_failures.py \
      --run-dir /opt/gcm/runs/earth_hdiffk_1e04 --label hdiffk_1e04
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
BOXES = {
    "西欧低地": [0.0, 12.0, 45.0, 53.0],
    "北大西洋（西欧の風上）": [-40.0, -5.0, 45.0, 60.0],
    "北米東岸（湾流の源）": [-80.0, -65.0, 30.0, 42.0],
    "インドモンスーン": [72.0, 86.0, 12.0, 26.0],
    "アラビア海": [60.0, 72.0, 8.0, 22.0],
    "シベリア内陸": [80.0, 120.0, 55.0, 65.0],
}


def box_mask(box, lat2d, lon2d):
    lon_min, lon_max, lat_min, lat_max = box
    return (lon2d >= lon_min) & (lon2d <= lon_max) & (lat2d >= lat_min) & (lat2d <= lat_max)


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose the residual gate failures")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--last-years", type=int, default=20)
    parser.add_argument("--label", default="hdiffk_1e04")
    args = parser.parse_args()

    from netCDF4 import Dataset
    from PIL import Image
    from score_gcm_earth import regrid_to_1deg, run_outputs
    from shukkai_climate.emulator_v11 import classify_koppen
    from shukkai_climate.evaluation import (
        BROAD_CODES, MODEL_CODES, area_weights, map_broad, map_observed)

    run_dir = Path(args.run_dir)
    files = run_outputs(run_dir)[-args.last_years:]
    monthly_t, monthly_p, sst_list, ice_list = [], [], [], []
    for path in files:
        with Dataset(path) as ds:
            lat = np.asarray(ds.variables["lat"][:], dtype=float)
            lon = np.asarray(ds.variables["lon"][:], dtype=float)
            t = np.asarray(ds.variables["tas"][:], dtype=float) - 273.15
            p = np.asarray(ds.variables["pr"][:], dtype=float) * SECONDS_PER_YEAR * MM_PER_M / 12.0
            if t.shape[0] != 12:
                continue
            monthly_t.append(t)
            monthly_p.append(p)
            if "ts" in ds.variables:
                sst_list.append(np.asarray(ds.variables["ts"][:], dtype=float) - 273.15)
            if "sic" in ds.variables:
                ice_list.append(np.asarray(ds.variables["sic"][:], dtype=float))

    gcm_t, _, _ = regrid_to_1deg(np.mean(monthly_t, axis=0), lat, lon)
    gcm_p, lat1d, lon1d = regrid_to_1deg(np.mean(monthly_p, axis=0), lat, lon)
    gcm_sst = regrid_to_1deg(np.mean(sst_list, axis=0), lat, lon)[0] if sst_list else None
    gcm_ice = regrid_to_1deg(np.mean(ice_list, axis=0), lat, lon)[0] if ice_list else None

    with Dataset(REPO / "data/processed/koppen_climate_1991_2020_1deg.nc") as c:
        obs_t = np.asarray(c.variables["air_temperature"][:].filled(np.nan), dtype=float)
        obs_p = np.asarray(c.variables["precipitation"][:].filled(np.nan), dtype=float)
    observed = map_observed(np.asarray(
        Image.open(REPO / "data/processed/koppen_geiger_1991_2020_1deg.tif"), dtype=np.uint8))
    with np.load(REPO / "data/processed/earth_geography_1deg.npz") as z:
        land = np.asarray(z["land"]).astype(bool)
        ocean = ~land
        elevation = np.asarray(z["elev"], dtype=float)

    cfg = json.loads((REPO / "config/v11_earth.json").read_text(encoding="utf-8"))["classifier"]
    cls_kwargs = {"c_boundary_c": float(cfg["c_boundary_c"]),
                  "highland_min_m": float(cfg["highland_min_m"]), "tropical_monthly": True,
                  "dry_threshold_scale": float(cfg["dry_threshold_scale"]),
                  "desert_fraction": float(cfg["desert_fraction"])}
    gcm_class = classify_koppen(gcm_t, np.maximum(gcm_p, 0.0), elevation, land, lat1d, **cls_kwargs)

    weights = area_weights(lat1d, lon1d.size)
    lat2d = np.broadcast_to(lat1d[:, None], land.shape)
    lon2d = np.broadcast_to(lon1d[None, :], land.shape)
    valid = land & (observed >= 0) & np.all(np.isfinite(obs_t), axis=0)

    report: dict[str, object] = {"label": args.label, "regions": {}}
    for name, box in BOXES.items():
        mask = box_mask(box, lat2d, lon2d)
        land_mask = mask & valid
        sea_mask = mask & ocean
        entry: dict[str, object] = {"box": box}
        if land_mask.any():
            w = weights[land_mask]
            entry["land"] = {
                "gcm_annual_t_c": float(np.average(gcm_t.mean(axis=0)[land_mask], weights=w)),
                "obs_annual_t_c": float(np.average(obs_t.mean(axis=0)[land_mask], weights=w)),
                "gcm_coldest_month_c": float(np.average(gcm_t.min(axis=0)[land_mask], weights=w)),
                "obs_coldest_month_c": float(np.average(obs_t.min(axis=0)[land_mask], weights=w)),
                "gcm_annual_p_mm": float(np.average(gcm_p.sum(axis=0)[land_mask], weights=w)),
                "obs_annual_p_mm": float(np.average(obs_p.sum(axis=0)[land_mask], weights=w)),
            }
            classes, counts = np.unique(gcm_class[land_mask], return_counts=True)
            entry["gcm_class_pct"] = {
                MODEL_CODES[int(c)]: round(float(cnt / counts.sum() * 100), 1)
                for c, cnt in sorted(zip(classes, counts), key=lambda x: -x[1])[:4] if c >= 0
            }
            obs_classes, obs_counts = np.unique(observed[land_mask], return_counts=True)
            entry["obs_class_pct"] = {
                MODEL_CODES[int(c)]: round(float(cnt / obs_counts.sum() * 100), 1)
                for c, cnt in sorted(zip(obs_classes, obs_counts), key=lambda x: -x[1])[:4] if c >= 0
            }
            entry["monthly_precip_gcm"] = [round(float(np.average(gcm_p[m][land_mask], weights=w)), 1)
                                           for m in range(12)]
            entry["monthly_precip_obs"] = [round(float(np.average(obs_p[m][land_mask], weights=w)), 1)
                                           for m in range(12)]
        if sea_mask.any() and gcm_sst is not None:
            w = weights[sea_mask]
            entry["sea"] = {
                "gcm_sst_c": float(np.average(gcm_sst.mean(axis=0)[sea_mask], weights=w)),
                "gcm_sst_coldest_month_c": float(np.average(gcm_sst.min(axis=0)[sea_mask], weights=w)),
            }
            if gcm_ice is not None:
                entry["sea"]["gcm_sea_ice_fraction"] = float(
                    np.average(gcm_ice.mean(axis=0)[sea_mask], weights=w))
        report["regions"][name] = entry

    out = REPO / "outputs" / "gcm_scores" / f"gate_diagnosis_{args.label}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for name, entry in report["regions"].items():
        print(f"\n=== {name} ===")
        if "land" in entry:
            L = entry["land"]
            print(f"  年平均T: GCM {L['gcm_annual_t_c']:6.2f} / 観測 {L['obs_annual_t_c']:6.2f}  "
                  f"(差 {L['gcm_annual_t_c'] - L['obs_annual_t_c']:+.2f})")
            print(f"  最寒月T: GCM {L['gcm_coldest_month_c']:6.2f} / 観測 {L['obs_coldest_month_c']:6.2f}  "
                  f"(差 {L['gcm_coldest_month_c'] - L['obs_coldest_month_c']:+.2f})")
            print(f"  年降水 : GCM {L['gcm_annual_p_mm']:6.0f} / 観測 {L['obs_annual_p_mm']:6.0f}")
            print(f"  GCM分類: {entry['gcm_class_pct']}")
            print(f"  観測分類: {entry['obs_class_pct']}")
            print(f"  月降水GCM: {entry['monthly_precip_gcm']}")
            print(f"  月降水観測: {entry['monthly_precip_obs']}")
        if "sea" in entry:
            print(f"  海面: SST {entry['sea']['gcm_sst_c']:.2f}°C  "
                  f"最寒月 {entry['sea']['gcm_sst_coldest_month_c']:.2f}°C  "
                  f"海氷率 {entry['sea'].get('gcm_sea_ice_fraction', float('nan')):.3f}")
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
