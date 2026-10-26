"""描かれた河川と気候場の突き合わせ（2026-07-23）.

`reports/HYDROGRAPHIC_PRECIP_DERIVATION_PLAN_2026-07-23.md` §7-c の実装。

水系は**監査仮説**であって入力ではない（作者の設定上「デーレ人への聞き取りで描かせた
図」＝作中の伝聞資料。確度は「あのへんにあるんじゃん？」程度）。
また接続関係は作図の産物と判明している（ギャップ0での連結成分1033個）。

したがって使えるのは「**この付近に恒常河川がある**」という位置の主張だけ。
GCMの正味流出 R = P − E に対して、

- 河川が描かれたセルで R > 0 か（恒常河川が支えられるか）
- 河川が描かれていないセルとの R の差はあるか（＝作者の直感が物理と合っているか）

を測る。**不一致は「伏流」「作図誤差」「気候モデルの誤り」のいずれとも解釈できる**ので、
どれか一つに帰属させない。

実行:
  python scripts/audit_rivers_against_climate.py \
      --gcm-npz outputs/gcm_shukkai_runs/climate_gcm_earth_defaults_T21.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HYDRO = ROOT / "outputs" / "hydrography" / "hydrography.npz"
OUT_DIR = ROOT / "outputs" / "hydrography"

# 恒常河川を支えるのに必要な正味流出の目安[mm/年]。
# 地球の恒常河川がある流域はおおむね 50mm/年 以上（半乾燥のサヘルで 10-30、
# 湿潤温帯で 300-600）。閾値依存を見るため複数で報告する
RUNOFF_THRESHOLDS_MM = (0.0, 25.0, 50.0, 100.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit drawn rivers against a GCM runoff field")
    parser.add_argument("--gcm-npz", required=True)
    parser.add_argument("--label", default=None)
    parser.add_argument("--dilate", type=int, default=1,
                        help="河川マスクの膨張セル数。描線位置の誤差を吸収する")
    parser.add_argument("--min-land-fraction", type=float, default=0.9,
                        help="このGCM陸率未満のセルを除く。**T21は格子幅5.6°なので、"
                             "1°へ内挿すると沿岸の陸セルに海洋の蒸発が約600km滲む**。"
                             "0.5だと亜熱帯で P−E が負（陸では定常状態でありえない）になる。"
                             "0.9で内陸に限定する（沿岸は原理的に採点できないと明記する）")
    args = parser.parse_args()
    label = args.label or Path(args.gcm_npz).stem.replace("climate_gcm_", "")

    from scipy.ndimage import binary_dilation

    with np.load(HYDRO) as z:
        river_fine = np.asarray(z["river_mask"]).astype(bool)
        lake_fine = np.asarray(z["lake_id"]).astype(np.int16) > 0
        hydro_lat = np.asarray(z["lat"], dtype=float)
        hydro_lon = np.asarray(z["lon"], dtype=float)

    with np.load(args.gcm_npz) as z:
        lat = np.asarray(z["lat"], dtype=float)
        lon = np.asarray(z["lon"], dtype=float)
        land = np.asarray(z["land"]).astype(bool)
        precip = np.asarray(z["Pm"], dtype=float).sum(axis=0)
        evap = np.asarray(z["Em"], dtype=float)
        gcm_land_fraction = np.asarray(z["gcm_land_fraction"], dtype=float) \
            if "gcm_land_fraction" in z else np.zeros((0,))
    if evap.size == 0:
        raise SystemExit("この npz に蒸発 Em が無い。score_gcm_shukkai.py を再実行して作り直す")
    runoff = precip - np.abs(evap).sum(axis=0)

    # **陸海マスクの不一致を排除する**。ML図の1°マスクと GCM 自身の T21 由来マスクは
    # 沿岸で食い違う。海洋セルが混ざると P−E が大きく負になり（亜熱帯の海で −350mm 級）、
    # 統計が壊れる。実際 2026-07-23 の初回実行はこれで汚染されていた。
    if gcm_land_fraction.size:
        land_all = land.copy()
        land = land & (gcm_land_fraction >= args.min_land_fraction)
        coastal_excluded_pct = round(float(
            (land_all.sum() - land.sum()) / max(land_all.sum(), 1) * 100.0), 1)
    else:
        raise SystemExit(
            "gcm_land_fraction が無い npz。score_gcm_shukkai.py を再実行して作り直す "
            "（陸海マスクを揃えないと海洋セルが混入して統計が壊れる）")

    # 細格子の河川・湖を GCM の1°格子へ（セル内に1つでもあれば「河川あり」）
    row_edges = np.searchsorted(-hydro_lat, -lat)
    col_edges = np.searchsorted(hydro_lon, lon)
    scale_row = max(1, hydro_lat.size // lat.size)
    scale_col = max(1, hydro_lon.size // lon.size)
    fresh_fine = river_fine | lake_fine
    has_fresh = np.zeros(land.shape, dtype=bool)
    for row in range(lat.size):
        r0 = min(row_edges[row], hydro_lat.size - 1)
        block_rows = slice(max(0, r0 - scale_row // 2), min(hydro_lat.size, r0 + scale_row // 2 + 1))
        for col in range(lon.size):
            c0 = min(col_edges[col], hydro_lon.size - 1)
            block_cols = slice(max(0, c0 - scale_col // 2),
                               min(hydro_lon.size, c0 + scale_col // 2 + 1))
            if fresh_fine[block_rows, block_cols].any():
                has_fresh[row, col] = True
    if args.dilate:
        has_fresh = binary_dilation(has_fresh, iterations=args.dilate)
    has_fresh &= land

    weights = np.cos(np.radians(lat))[:, None] * np.ones(land.shape)
    without = land & ~has_fresh

    def stats(mask):
        if not mask.any():
            return None
        return {
            "area_pct_of_land": round(float(weights[mask].sum() / weights[land].sum() * 100.0), 1),
            "mean_runoff_mm": round(float(np.average(runoff[mask], weights=weights[mask])), 1),
            "median_runoff_mm": round(float(np.median(runoff[mask])), 1),
            "mean_precip_mm": round(float(np.average(precip[mask], weights=weights[mask])), 1),
            "share_with_positive_runoff_pct": {
                f"R>{t:g}mm": round(float(weights[mask & (runoff > t)].sum()
                                          / weights[mask].sum() * 100.0), 1)
                for t in RUNOFF_THRESHOLDS_MM
            },
        }

    with_stats = stats(has_fresh)
    without_stats = stats(without)

    # 緯度帯別の不一致（どこで食い違うか）
    by_band = []
    lat2d = np.broadcast_to(lat[:, None], land.shape)
    for low in range(-90, 90, 15):
        band = land & (lat2d >= low) & (lat2d < low + 15)
        drawn = band & has_fresh
        if not drawn.any():
            continue
        by_band.append({
            "lat_band": [low, low + 15],
            "drawn_river_area_pct_of_band": round(
                float(weights[drawn].sum() / weights[band].sum() * 100.0), 1),
            "drawn_mean_runoff_mm": round(float(np.average(runoff[drawn], weights=weights[drawn])), 1),
            "drawn_share_runoff_over_50mm_pct": round(
                float(weights[drawn & (runoff > 50.0)].sum() / weights[drawn].sum() * 100.0), 1),
        })

    result = {
        "status": "audit_not_calibration",
        "label": label,
        "rule": (
            "水系は監査仮説であって入力ではない。GCMの降水場を水系で較正しない。"
            "不一致は伏流・作図誤差・モデル誤差のいずれとも解釈でき、帰属させない"
        ),
        "topology_unusable": (
            "接続関係は作図の産物（ギャップ0で連結成分1033個）。位置の主張のみ使う。"
            "outputs/hydrography/topology_audit.json"
        ),
        "coastal_cells_excluded_pct_of_land": coastal_excluded_pct,
        "min_land_fraction": args.min_land_fraction,
        "resolution_caveat": (
            "T21（格子幅5.6°）を1°へ内挿しているので、沿岸の陸セルには海洋の蒸発が"
            "約600km滲む。陸率0.9未満を除いて内陸に限定した。**沿岸の水系は"
            "この解像度では原理的に採点できない**"
        ),
        "cells_with_drawn_freshwater": with_stats,
        "cells_without": without_stats,
        "contrast_mean_runoff_mm": (
            round(with_stats["mean_runoff_mm"] - without_stats["mean_runoff_mm"], 1)
            if with_stats and without_stats else None),
        "by_latitude_band": by_band,
        "reading": (
            "描かれた河川のあるセルの方が正味流出が大きければ、作者の水系の直感は"
            "物理と整合している。差が無ければ、水系は気候情報を持たない（位置は"
            "地形や作図都合で決まった）ことになる"
        ),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"river_audit_{label}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
