"""係争地ドシエの一次データ生成（2026-07-20）.

合意度マップ（generate_consensus_map.py）の係争セルを空間クラスタ化し、
クラスタごとに「創作判断に必要な材料一式」を組み立てる:

- 各推論系（ML / 類似地 / 純物理）の大分類主張と構成比
- 被覆（ML在圏・類似地ゲート）— その場所で各系が信用に足るか
- 地球の類似地トップ地名（annotate_analog_places.py の言語化結果）
- 海底3案での判定変動（この係争は海底案次第か否か）
- .ai ラベル由来の最寄り地名（config/map_labels_extracted.json、lore名で係争地を呼ぶ）
- 係争の型（下記 dispute_kind）と「何が決着させるか」の機械判定

dispute_kind:
  split            3系バラバラ
  family_vs_analog ML+物理（基礎場同族）が一致し類似地だけ異議 — 帯状Tバイアス系の疑い
  ml_vs_physics    MLと純物理が割れる（補正層の効き方の差）
  other            上記以外の2系一致

出力: outputs/consensus_map/contested_dossier.json
（報告書 reports/CONSENSUS_DOSSIER_2026-07-20.md の一次ソース）
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import label

SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shukkai_climate.analogs import load_analog_regions, resolve_region_indices
from shukkai_climate.evaluation import BROAD_CODES, MODEL_CODES, area_weights

CONSENSUS_DIR = ROOT / "outputs" / "consensus_map"
ANALOG_DIR = ROOT / "outputs" / "global_analog_map"
LABELS_JSON = ROOT / "config" / "map_labels_extracted.json"
REGIONS_JSON = ROOT / "config" / "earth_analog_regions.json"
SCENARIOS = ("shallow_shelf", "rift_trench", "deep_strait")
BROAD_LABELS = {"A": "熱帯", "B": "乾燥", "C": "温帯", "D": "冷帯", "E": "寒帯", "H": "高山"}


def broad_pct(broad: np.ndarray, mask: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    total = float(weights[mask].sum())
    if total <= 0:
        return {}
    result = {}
    for index, code in enumerate(BROAD_CODES):
        share = float(weights[mask & (broad == index)].sum() / total * 100.0)
        if share >= 0.5:
            result[code] = share
    return dict(sorted(result.items(), key=lambda item: -item[1]))


def dominant(distribution: dict[str, float]) -> tuple[str, float]:
    if not distribution:
        return "?", 0.0
    code = next(iter(distribution))
    return code, distribution[code]


def nearest_labels(lat: float, lon: float, labels: list[dict], count: int = 3) -> list[dict]:
    """.ai ラベルのうち近いもの（大きい文字ほど広域名なので font_size で軽く優先）."""
    scored = []
    for entry in labels:
        d = float(np.hypot(entry["lat"] - lat, (entry["lon"] - lon) * np.cos(np.radians(lat))))
        weight = d / max(1.0, (float(entry.get("font_size", 100.0)) / 100.0) ** 0.5)
        scored.append((weight, d, entry))
    scored.sort(key=lambda item: item[0])
    return [
        {"text": entry["text"], "distance_deg": round(d, 1),
         "lon": entry["lon"], "lat": entry["lat"]}
        for _, d, entry in scored[:count]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build contested-region dossier data")
    parser.add_argument("--scenario", default="shallow_shelf", help="クラスタ抽出の基準シナリオ")
    parser.add_argument("--min-area-pct", type=float, default=0.30,
                        help="採用する係争クラスタの最小面積（陸域%）")
    parser.add_argument("--max-clusters", type=int, default=12)
    parser.add_argument("--max-regions", type=int, default=28,
                        help="ラベル主体ドシエの地域数（.aiラベルのfont_size上位から選ぶ）")
    parser.add_argument("--region-radius-deg", type=float, default=6.0)
    parser.add_argument("--region-min-separation-deg", type=float, default=7.0)
    args = parser.parse_args()
    started = time.perf_counter()

    labels = json.loads(LABELS_JSON.read_text(encoding="utf-8"))["labels"]
    regions_earth = load_analog_regions(REGIONS_JSON)
    places = json.loads((ANALOG_DIR / "analog_places_summary.json").read_text(encoding="utf-8"))

    data = {}
    for scenario in SCENARIOS:
        with np.load(CONSENSUS_DIR / f"consensus_{scenario}.npz") as z:
            data[scenario] = {key: np.asarray(z[key]) for key in z.files}
    base = data[args.scenario]
    land = base["land"].astype(bool)
    lat1d = base["lat"].astype(float)
    lon1d = base["lon"].astype(float)
    height, width = land.shape
    weights = area_weights(lat1d, width)
    lat2d = np.broadcast_to(lat1d[:, None], (height, width))
    lon2d = np.broadcast_to(lon1d[None, :], (height, width))
    total_land = float(weights[land].sum())

    with np.load(ANALOG_DIR / f"analog_map_{args.scenario}.npz") as z:
        top_lat = np.asarray(z["analog_top_lat"])
        top_lon = np.asarray(z["analog_top_lon"])
        top_cls = np.asarray(z["analog_top_class"])
        gate_ratio = np.asarray(z["gate_ratio"])
    name_index = resolve_region_indices(top_lat, top_lon, regions_earth)
    analog_in_grid = base["analog_in"].astype(bool)

    def place_table(mask: np.ndarray, limit: int = 5) -> list[dict]:
        """在圏マスク内の類似地地名シェア表（面積重み）。空なら空表."""
        if not np.any(mask):
            return []
        names = name_index[mask]
        classes = top_cls[mask]
        flat_w = np.repeat(weights[mask], names.shape[1])
        flat_names = names.ravel()
        flat_cls = classes.ravel()
        ok = flat_names >= 0
        if not ok.any():
            return []
        total = float(flat_w[ok].sum())
        entries = []
        for value in np.unique(flat_names[ok]):
            sel = ok & (flat_names == value)
            cls_vals, cls_counts = np.unique(flat_cls[sel & (flat_cls >= 0)], return_counts=True)
            entries.append({
                "place": regions_earth[int(value)]["name"],
                "share_pct": float(flat_w[sel].sum() / total * 100.0),
                "dominant_class": MODEL_CODES[int(cls_vals[cls_counts.argmax()])] if cls_vals.size else "?",
            })
        entries.sort(key=lambda item: -item["share_pct"])
        return entries[:limit]

    agreement_type = base["agreement_type"]
    # 係争 = 全不一致(0) または 同族2票のみ(3)。族またぎ2系一致(1,2)と3系一致(4)は係争としない
    contested = land & ((agreement_type == 0) | (agreement_type == 3))
    labeled, count = label(contested, structure=np.ones((3, 3), dtype=int))

    clusters = []
    for index in range(1, count + 1):
        mask = labeled == index
        area_pct = float(weights[mask].sum() / total_land * 100.0)
        if area_pct < args.min_area_pct:
            continue
        centroid_lat = float(np.average(lat2d[mask], weights=weights[mask]))
        centroid_lon = float(np.average(lon2d[mask], weights=weights[mask]))

        systems = {}
        for name in ("ml", "analog", "physics"):
            distribution = broad_pct(base[f"{name}_broad"], mask, weights)
            code, share = dominant(distribution)
            systems[name] = {
                "dominant": code,
                "dominant_label": BROAD_LABELS.get(code, "?"),
                "dominant_pct": share,
                "distribution_pct": distribution,
            }

        ml_in = base["ml_in"].astype(bool)
        analog_in = base["analog_in"].astype(bool)
        coverage = {
            "ml_in_pct": float(weights[mask & ml_in].sum() / weights[mask].sum() * 100.0),
            "analog_in_pct": float(weights[mask & analog_in].sum() / weights[mask].sum() * 100.0),
            "both_in_pct": float(weights[mask & ml_in & analog_in].sum() / weights[mask].sum() * 100.0),
            "analog_gate_ratio_median": float(np.nanmedian(gate_ratio[mask])),
        }

        # 係争の型
        type_counts = {
            value: float(weights[mask & (agreement_type == value)].sum() / weights[mask].sum() * 100.0)
            for value in (0, 3)
        }
        if type_counts[0] >= type_counts[3]:
            kind = "split"
        else:
            kind = "family_vs_analog"
        ml_code = systems["ml"]["dominant"]
        ph_code = systems["physics"]["dominant"]
        an_code = systems["analog"]["dominant"]
        if ml_code != ph_code and kind == "split":
            kind = "ml_vs_physics"

        # 海底案感度
        flips = {}
        for name in ("ml", "analog", "physics"):
            grids = [data[s][f"{name}_broad"] for s in SCENARIOS]
            differ = (grids[0] != grids[1]) | (grids[1] != grids[2])
            flips[name] = float(weights[mask & differ].sum() / weights[mask].sum() * 100.0)
        bathymetry_sensitive = max(flips.values()) >= 15.0

        # 類似地地名（クラスタ内・面積重み）
        cell_w = weights[mask]
        names = name_index[mask]
        classes = top_cls[mask]
        flat_w = np.repeat(cell_w, names.shape[1])
        flat_names = names.ravel()
        flat_cls = classes.ravel()
        ok = flat_names >= 0
        place_entries = []
        if ok.any():
            total = float(flat_w[ok].sum())
            for value in np.unique(flat_names[ok]):
                sel = ok & (flat_names == value)
                share = float(flat_w[sel].sum() / total * 100.0)
                cls_vals, cls_counts = np.unique(flat_cls[sel & (flat_cls >= 0)], return_counts=True)
                place_entries.append({
                    "place": regions_earth[int(value)]["name"],
                    "share_pct": share,
                    "dominant_class": MODEL_CODES[int(cls_vals[cls_counts.argmax()])] if cls_vals.size else "?",
                })
            place_entries.sort(key=lambda item: -item["share_pct"])

        if kind == "family_vs_analog":
            settles = (
                "基礎場の帯状温度プロファイル（ITCZ位置・極域温度）の正否。"
                "決着手段は簡易GCM（選択肢3）が本命。類似地側の在圏率が高ければ類似地を優先してよい"
            )
        elif kind == "ml_vs_physics":
            settles = "補正層（XGBoost）が基礎場をどれだけ動かすかの妥当性。Earth閉ループの地域別誤差が判断材料"
        else:
            settles = "3系とも別々の主張。現状では創作側の自由度が最も高い領域"
        if bathymetry_sensitive:
            settles = "海底地形案の選択（この係争はデラドゥア海底案に感応）。" + settles

        clusters.append({
            "rank_area_pct": area_pct,
            "cells": int(mask.sum()),
            "centroid": {"lat": centroid_lat, "lon": centroid_lon},
            "bbox": {
                "lat": [float(lat2d[mask].min()), float(lat2d[mask].max())],
                "lon": [float(lon2d[mask].min()), float(lon2d[mask].max())],
            },
            "nearest_map_labels": nearest_labels(centroid_lat, centroid_lon, labels),
            "dispute_kind": kind,
            "agreement_type_pct": {"split": type_counts[0], "ml_physics_only": type_counts[3]},
            "systems": systems,
            "claims_summary": (
                f"ML={BROAD_LABELS.get(ml_code, '?')} / "
                f"類似地={BROAD_LABELS.get(an_code, '?')} / "
                f"純物理={BROAD_LABELS.get(ph_code, '?')}"
            ),
            "coverage": coverage,
            "bathymetry_flip_pct": flips,
            "bathymetry_sensitive": bathymetry_sensitive,
            "earth_analog_places_top5": place_entries[:5],
            "what_would_settle_it": settles,
        })

    clusters.sort(key=lambda item: -item["rank_area_pct"])
    clusters = clusters[: args.max_clusters]

    # --- 地域（.aiラベル）主体のドシエ本体 ---
    # 連結成分は「係争の塊」を示すが、大陸規模に融合するため創作judgmentには粗い。
    # 主要ラベル（font_size上位=広域名）を中心に半径を切って地域単位のドシエを作る。
    label_entries = sorted(labels, key=lambda item: -float(item.get("font_size", 0.0)))
    seen_centers: list[tuple[float, float]] = []
    region_dossiers = []
    for entry in label_entries:
        if len(region_dossiers) >= args.max_regions:
            break
        lat_c, lon_c = float(entry["lat"]), float(entry["lon"])
        if any(np.hypot(lat_c - a, (lon_c - b) * np.cos(np.radians(lat_c))) < args.region_min_separation_deg
               for a, b in seen_centers):
            continue
        radius = args.region_radius_deg
        mask = land & (
            np.hypot(lat2d - lat_c, (lon2d - lon_c) * np.cos(np.radians(lat2d))) <= radius
        )
        if float(weights[mask].sum()) <= 0 or int(mask.sum()) < 12:
            continue
        seen_centers.append((lat_c, lon_c))

        systems = {}
        for name in ("ml", "analog", "physics"):
            distribution = broad_pct(base[f"{name}_broad"], mask, weights)
            code, share = dominant(distribution)
            systems[name] = {
                "dominant": code, "dominant_label": BROAD_LABELS.get(code, "?"),
                "dominant_pct": share, "distribution_pct": distribution,
            }
        ml_in = base["ml_in"].astype(bool)
        analog_in = base["analog_in"].astype(bool)
        mask_w = float(weights[mask].sum())
        unanimous = float(weights[mask & (agreement_type == 4)].sum() / mask_w * 100.0)
        cross = float(weights[mask & ((agreement_type == 1) | (agreement_type == 2))].sum() / mask_w * 100.0)
        same_family = float(weights[mask & (agreement_type == 3)].sum() / mask_w * 100.0)
        split = float(weights[mask & (agreement_type == 0)].sum() / mask_w * 100.0)

        flips = {}
        for name in ("ml", "analog", "physics"):
            grids = [data[s][f"{name}_broad"] for s in SCENARIOS]
            differ = (grids[0] != grids[1]) | (grids[1] != grids[2])
            flips[name] = float(weights[mask & differ].sum() / mask_w * 100.0)

        # 地名は在圏セルのみで集計する（独立レビュー指摘M3、2026-07-21）
        place_entries = place_table(mask & analog_in_grid)

        ml_code = systems["ml"]["dominant"]
        an_code = systems["analog"]["dominant"]
        ph_code = systems["physics"]["dominant"]
        if unanimous >= 60.0:
            confidence = "安定（3系一致が多数）"
        elif unanimous + cross >= 60.0:
            confidence = "準安定（類似地を含む2系が支持）"
        elif same_family >= 50.0:
            confidence = "係争（基礎場族 vs 類似地）"
        else:
            confidence = "係争（系統がばらける）"

        region_dossiers.append({
            "name": entry["text"],
            "center": {"lat": lat_c, "lon": lon_c},
            "radius_deg": radius,
            "cells": int(mask.sum()),
            "area_pct_of_land": float(mask_w / total_land * 100.0),
            "nearby_labels": [
                item["text"] for item in nearest_labels(lat_c, lon_c, labels, count=5)
                if item["text"] != entry["text"]
            ][:4],
            "confidence": confidence,
            "agreement_pct": {
                "unanimous": unanimous, "cross_family": cross,
                "ml_physics_only": same_family, "split": split,
            },
            "claims_summary": (
                f"ML={BROAD_LABELS.get(ml_code, '?')} / 類似地={BROAD_LABELS.get(an_code, '?')} / "
                f"純物理={BROAD_LABELS.get(ph_code, '?')}"
            ),
            "systems": systems,
            "coverage": {
                "ml_in_pct": float(weights[mask & ml_in].sum() / mask_w * 100.0),
                "analog_in_pct": float(weights[mask & analog_in].sum() / mask_w * 100.0),
                "both_in_pct": float(weights[mask & ml_in & analog_in].sum() / mask_w * 100.0),
            },
            "bathymetry_flip_pct": flips,
            "bathymetry_sensitive": max(flips.values()) >= 15.0,
            "earth_analog_places_top5": place_entries[:5],
        })

    region_dossiers.sort(key=lambda item: (item["agreement_pct"]["unanimous"]))

    contested_pct = float(weights[contested].sum() / total_land * 100.0)
    summary = {
        "status": "decision_support_reference",
        "base_scenario": args.scenario,
        "contract": {
            "min_area_pct": args.min_area_pct,
            "max_clusters": args.max_clusters,
            "contested_definition": "agreement_type in {0=全不一致, 3=ML+物理のみ(同族2票)}",
            "cluster_connectivity": "8-neighbour",
            "elapsed_seconds": time.perf_counter() - started,
        },
        "global": {
            "contested_pct_of_land": contested_pct,
            "contested_cluster_count": int(count),
            "reported_clusters": len(clusters),
            "reported_area_pct": float(sum(c["rank_area_pct"] for c in clusters)),
        },
        "region_places": places["scenarios"][args.scenario],
        "region_dossiers": region_dossiers,
        "clusters": clusters,
    }
    (CONSENSUS_DIR / "contested_dossier.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "contested_pct_of_land": round(contested_pct, 1),
        "clusters_total": int(count),
        "clusters_reported": len(clusters),
        "region_dossiers": [
            {"name": r["name"], "confidence": r["confidence"], "claims": r["claims_summary"],
             "unanimous": round(r["agreement_pct"]["unanimous"], 0)}
            for r in region_dossiers
        ],
        "top": [
            {
                "area_pct": round(c["rank_area_pct"], 2),
                "label": c["nearest_map_labels"][0]["text"] if c["nearest_map_labels"] else "?",
                "kind": c["dispute_kind"],
                "claims": c["claims_summary"],
            }
            for c in clusters[:8]
        ],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
