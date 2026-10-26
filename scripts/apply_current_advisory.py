"""海流を気候推定へ組み入れる — 沿岸の向き補正（2026-07-24）.

**設計方針（正直版）**: 地球で「湧昇指数→GCM沿岸気温バイアス」の全球回帰を試みたが
相関0.03で**支持されなかった**（GCMの沿岸バイアスは高緯度の湾流欠如に支配され、
湧昇の局所効果が埋もれる）。したがって精密な°C補正はしない。

代わりに、**検証済みの向き情報**（寒流沿岸=より冷涼乾燥 / 暖流沿岸=より温暖）を、
観測地球で測った控えめな幅で沿岸だけに当てる:

- 寒流沿岸（湧昇favorable、または検証済み貫流の下流）: ΔT = −3°C
  （観測の寒流沿岸は帯状平均より平均−4.6°C冷たい。標高汚染を避け控えめに−3）
- 暖流沿岸（西岸境界流が極向き）: ΔT = +2°C
- それ以外: 補正なし

補正後に Köppen を引き直し、**分類が変わった沿岸だけ**を報告する。
これは「向きの助言」であって精密な予報ではない。

地球で先に検証（対象沿岸が正しい方向へ動くか）してから出界に当てる。

実行:
  python scripts/apply_current_advisory.py --target earth
  python scripts/apply_current_advisory.py --target shukkai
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

COLD_DT = -3.0
WARM_DT = +2.0
UPWELL_THRESHOLD = 0.5    # 湧昇指数がこれ以上なら寒流沿岸
WBC_PERCENTILE = 80       # 西岸境界流の |v| 上位を暖流沿岸とする


def coastal_current_tags(land, currents_npz, island_npz):
    """各沿岸海セルに寒流/暖流のタグを付け、隣接陸へ広げる."""
    from scipy.ndimage import binary_dilation

    with np.load(currents_npz) as z:
        up = np.asarray(z["upwelling"], dtype=float)
    with np.load(island_npz) as z:
        v = np.asarray(z["v"], dtype=float)
    ocean = ~land
    coast_ocean = ocean & binary_dilation(land, iterations=1)

    cold_ocean = coast_ocean & (up > UPWELL_THRESHOLD)
    # 西岸境界流（西が陸）で極向き＝暖流
    lat_full = None  # 呼び出し側で緯度を渡す方式にするため後で埋める
    return cold_ocean, v, coast_ocean


def main() -> None:
    parser = argparse.ArgumentParser(description="Incorporate ocean currents into the climate estimate")
    parser.add_argument("--target", choices=("earth", "shukkai"), required=True)
    args = parser.parse_args()

    from scipy.ndimage import binary_dilation
    from shukkai_climate.emulator_v11 import classify_koppen
    from shukkai_climate.evaluation import BROAD_CODES, MODEL_CODES, area_weights, map_broad

    cls_cfg = json.loads((ROOT / "config" / "v11_earth.json").read_text(encoding="utf-8"))["classifier"]
    cls_kwargs = dict(c_boundary_c=float(cls_cfg["c_boundary_c"]),
                      highland_min_m=float(cls_cfg["highland_min_m"]), tropical_monthly=True,
                      dry_threshold_scale=float(cls_cfg["dry_threshold_scale"]),
                      desert_fraction=float(cls_cfg["desert_fraction"]))

    if args.target == "shukkai":
        clim = np.load(ROOT / "outputs/gcm_shukkai_runs/climate_gcm_canon8.npz")
        tm = np.asarray(clim["Tm"], dtype=float)
        pm = np.asarray(clim["Pm"], dtype=float) * (365.2422 / float(clim["days_per_year"]))
        land = np.asarray(clim["land"]).astype(bool)
        elev = np.asarray(clim["elev"], dtype=float)
        lat = np.asarray(clim["lat"], dtype=float)
        currents = ROOT / "outputs/ocean_currents/currents_canon8.npz"
        island = ROOT / "outputs/ocean_currents/islandrule_canon8.npz"
        label = "canon8"
    else:
        # 地球検証: GCM地球T42の月別T/Pを1°で用意（無ければ作る）
        prep = ROOT / "outputs/ocean_currents/_gcm_earth_monthly.npz"
        if not prep.exists():
            raise SystemExit(
                "先に WSL で月別を作る:\n"
                "  wsl ... /opt/gcm/venv/bin/python scripts/apply_current_advisory.py --target earth --prep")
        with np.load(prep) as z:
            tm = np.asarray(z["Tm"], dtype=float)
            pm = np.asarray(z["Pm"], dtype=float)
        geo = np.load(ROOT / "data/processed/earth_geography_1deg.npz")
        land = np.asarray(geo["land"]).astype(bool)
        elev = np.asarray(geo["elev"], dtype=float)
        lat = np.arange(89.5, -90.0, -1.0)
        currents = ROOT / "outputs/ocean_currents/currents_earth.npz"
        island = ROOT / "outputs/ocean_currents/islandrule_earth.npz"
        label = "earth"
        clim = {"lon": np.arange(-179.5, 180.0, 1.0)}

    # 海流タグ
    with np.load(currents) as z:
        up = np.asarray(z["upwelling"], dtype=float)
    with np.load(island) as z:
        v_isl = np.asarray(z["v"], dtype=float)
    ocean = ~land
    coast_ocean = ocean & binary_dilation(land, iterations=1)
    cold_ocean = coast_ocean & (up > UPWELL_THRESHOLD)
    west_coast = coast_ocean & np.roll(land, 1, axis=1)
    lat2 = np.broadcast_to(lat[:, None], land.shape)
    vabs = np.abs(np.where(west_coast, v_isl, np.nan))
    thr = np.nanpercentile(vabs[np.isfinite(vabs)], WBC_PERCENTILE)
    poleward = ((v_isl > 0) & (lat2 > 0)) | ((v_isl < 0) & (lat2 < 0))
    warm_ocean = west_coast & (np.abs(v_isl) > thr) & poleward

    # 沿岸陸へ広げる（海タグを隣接陸1セルへ）
    def spread(mask_ocean):
        return binary_dilation(mask_ocean, iterations=1) & land

    cold_land = spread(cold_ocean)
    warm_land = spread(warm_ocean) & ~cold_land   # 寒流優先

    delta = np.zeros(land.shape)
    delta[cold_land] = COLD_DT
    delta[warm_land] = WARM_DT

    tm_adj = tm + delta[None, :, :]
    k_before = classify_koppen(tm, pm, elev, land, lat, **cls_kwargs)
    k_after = classify_koppen(tm_adj, pm, elev, land, lat, **cls_kwargs)

    weights = area_weights(lat, land.shape[1])
    changed = land & (k_before != k_after)
    broad_changed = land & (map_broad(k_before) != map_broad(k_after))

    out_dir = ROOT / "outputs" / "current_advisory"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"advised_{label}.npz",
                        K_before=k_before, K_after=k_after, delta=delta,
                        cold_land=cold_land, warm_land=warm_land,
                        Tm=tm_adj, Pm=pm, land=land, elev=elev, lat=lat,
                        lon=np.asarray(clim["lon"]))

    summary = {
        "status": "current_advisory_directional",
        "target": args.target,
        "design": ("全球一律の°C補正は地球で不支持(相関0.03)。検証済みの向きだけを、"
                   "観測地球で測った控えめな幅で沿岸に当てる。精密予報ではなく助言"),
        "delta_c": {"cold_current_coast": COLD_DT, "warm_current_coast": WARM_DT},
        "cold_coast_land_cells": int(cold_land.sum()),
        "warm_coast_land_cells": int(warm_land.sum()),
        "detailed_class_changed_pct_of_land": round(
            float(weights[changed].sum() / weights[land].sum() * 100.0), 2),
        "broad_class_changed_pct_of_land": round(
            float(weights[broad_changed].sum() / weights[land].sum() * 100.0), 2),
    }
    (out_dir / f"advised_{label}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
