"""類似地の言語化 — 「この場所は地球のどこ相当か」を地名で出す（2026-07-20）.

generate_global_analog_map.py が保存した類似地トップ8の緯度経度を、
config/earth_analog_regions.json の地名ボックス（順序付き・特殊→一般）で言語化する。
係争地ドシエの「地球で言うと〜相当」欄の一次データ。

集計対象の地域マスクは consensus_map の成果物から再構成する（物理再実行なし）:
config の監査ポリゴン群 + イノン暫定方形 + デラドゥア狭海沿岸（consensus npz 保存済み）
+ 帯状2係争帯（北緯50-70帯 / 南方周極大陸 -78〜-50）。

出力:
  outputs/global_analog_map/analog_place_names_<scenario>.npz  トップ8の地名index（(H,W,8) int16）
  outputs/global_analog_map/analog_places_summary.json         地域別トップ地名表（得票率・主分類つき）
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath

SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shukkai_climate.analogs import load_analog_regions, resolve_region_indices
from shukkai_climate.evaluation import MODEL_CODES, area_weights

ANALOG_DIR = ROOT / "outputs" / "global_analog_map"
CONSENSUS_DIR = ROOT / "outputs" / "consensus_map"
REGIONS_JSON = ROOT / "config" / "earth_analog_regions.json"
SCENARIOS = ("shallow_shelf", "rift_trench", "deep_strait")
TOP_NAMES = 6


def polygon_mask(vertices, lon2d, lat2d):
    path = MplPath(np.asarray(vertices, dtype=float))
    points = np.column_stack([lon2d.ravel(), lat2d.ravel()])
    return path.contains_points(points).reshape(lon2d.shape)


def ellipse_mask(spec, lon2d, lat2d):
    cx, cy, semi_lon, semi_lat = spec
    return ((lon2d - cx) / semi_lon) ** 2 + ((lat2d - cy) / semi_lat) ** 2 <= 1.0


def main() -> None:
    started = time.perf_counter()
    regions_earth = load_analog_regions(REGIONS_JSON)
    shukkai_cfg = json.loads((ROOT / "config" / "v11_shukkai.json").read_text(encoding="utf-8"))
    regions_cfg = shukkai_cfg["regions"]

    report: dict[str, object] = {}
    for scenario in SCENARIOS:
        with np.load(ANALOG_DIR / f"analog_map_{scenario}.npz") as z:
            top_lat = np.asarray(z["analog_top_lat"])   # (H, W, 8)
            top_lon = np.asarray(z["analog_top_lon"])
            top_cls = np.asarray(z["analog_top_class"])  # (H, W, 8)
            land = np.asarray(z["land"]).astype(bool)
            lat1d = np.asarray(z["lat"], dtype=float)
            lon1d = np.asarray(z["lon"], dtype=float)
        with np.load(CONSENSUS_DIR / f"consensus_{scenario}.npz") as z:
            deladua_coast = np.asarray(z["deladua_coast"]).astype(bool)

        height, width = land.shape
        weights = area_weights(lat1d, width)
        lat2d = np.broadcast_to(lat1d[:, None], (height, width))
        lon2d = np.broadcast_to(lon1d[None, :], (height, width))

        name_index = resolve_region_indices(top_lat, top_lon, regions_earth)  # (H, W, 8)
        np.savez_compressed(
            ANALOG_DIR / f"analog_place_names_{scenario}.npz",
            name_index_top=name_index,
            land=land, lat=lat1d, lon=lon1d,
        )

        shukkai_regions: dict[str, np.ndarray] = {
            "全球陸域": land,
            "ウィル地域": land & polygon_mask(regions_cfg["will_vertices"], lon2d, lat2d),
            "デーレ中核": land & ellipse_mask(regions_cfg["derle"], lon2d, lat2d),
            "ルティア暫定域": land & ellipse_mask(regions_cfg["rutia"], lon2d, lat2d),
            "シャンテリャ本体": land & ellipse_mask(regions_cfg["shanteriya"], lon2d, lat2d),
            "イノン一帯(ラベル暫定)": land & (lon2d >= -50) & (lon2d <= -35) & (lat2d >= 17) & (lat2d <= 33),
            "デラドゥア狭海沿岸": deladua_coast,
            "デラドゥア沿岸・南腕(<40N)": deladua_coast & (lat2d < 40),
            "デラドゥア沿岸・中部(40-55N)": deladua_coast & (lat2d >= 40) & (lat2d < 55),
            "デラドゥア沿岸・北部(>=55N)": deladua_coast & (lat2d >= 55),
            "北緯50-70帯(帯状係争)": land & (lat2d >= 50) & (lat2d < 70),
            "南方周極大陸(-78..-50)": land & (lat2d >= -78) & (lat2d <= -50),
        }

        scenario_tables: dict[str, object] = {}
        for region_name, mask in shukkai_regions.items():
            if not np.any(mask):
                continue
            cell_w = weights[mask]                      # (n,)
            names = name_index[mask]                    # (n, 8)
            classes = top_cls[mask]                     # (n, 8)
            flat_w = np.repeat(cell_w, names.shape[1])
            flat_names = names.ravel()
            flat_cls = classes.ravel()
            ok = flat_names >= 0
            total = float(flat_w[ok].sum())
            entries = []
            for index in np.unique(flat_names[ok]):
                sel = ok & (flat_names == index)
                share = float(flat_w[sel].sum() / total * 100.0)
                cls_vals, cls_counts = np.unique(flat_cls[sel & (flat_cls >= 0)], return_counts=True)
                top_class = MODEL_CODES[int(cls_vals[cls_counts.argmax()])] if cls_vals.size else "?"
                entries.append({
                    "place": regions_earth[int(index)]["name"],
                    "share_pct": share,
                    "dominant_class": top_class,
                })
            entries.sort(key=lambda item: -item["share_pct"])
            scenario_tables[region_name] = entries[:TOP_NAMES]

        report[scenario] = scenario_tables
        top_global = scenario_tables["全球陸域"][:3]
        print(json.dumps({"scenario": scenario,
                          "global_top3": [(e["place"], round(e["share_pct"], 1)) for e in top_global]},
                         ensure_ascii=False), flush=True)

    (ANALOG_DIR / "analog_places_summary.json").write_text(
        json.dumps({
            "note": "地域別・類似地トップ地名（トップ8近傍×セル面積重み。rank重みなし）",
            "source_regions": str(REGIONS_JSON.relative_to(ROOT)),
            "elapsed_seconds": time.perf_counter() - started,
            "scenarios": report,
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"written": "outputs/global_analog_map/analog_places_summary.json"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
