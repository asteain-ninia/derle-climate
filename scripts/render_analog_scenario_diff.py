"""全球類似地図の海底3案 合意/係争マップ（2026-07-20）.

generate_global_analog_map.py の3案の多数決分類を突き合わせ、
「3案一致 / 2案一致 / 全案不一致」を地図化する。海底地形を1案に絞る判断材料
（ユーザー方針 2026-07-20）と、選択肢3「合意度マップ」の類似地系側の前段。

出力: outputs/global_analog_map/scenario_agreement.png / scenario_agreement.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.ndimage import label

SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shukkai_climate.evaluation import area_weights, map_broad
from shukkai_climate.runtime import japanese_font_properties

OUTPUT_DIR = ROOT / "outputs" / "global_analog_map"
SCENARIOS = ("shallow_shelf", "rift_trench", "deep_strait")


def main() -> None:
    maps = {}
    gates = {}
    for scenario in SCENARIOS:
        with np.load(OUTPUT_DIR / f"analog_map_{scenario}.npz") as z:
            maps[scenario] = np.asarray(z["class_majority"])
            gates[scenario] = np.asarray(z["gate_pass"])
            land = np.asarray(z["land"])
            lat = np.asarray(z["lat"])
            lon = np.asarray(z["lon"])
    height, width = land.shape
    weights = area_weights(lat, width)
    lat2d = np.broadcast_to(lat[:, None], (height, width))
    lon2d = np.broadcast_to(lon[None, :], (height, width))

    stack = np.stack([maps[s] for s in SCENARIOS])
    agree_all = (stack[0] == stack[1]) & (stack[1] == stack[2])
    agree_none = (stack[0] != stack[1]) & (stack[1] != stack[2]) & (stack[0] != stack[2])
    agree_two = ~agree_all & ~agree_none

    broad_stack = np.stack([map_broad(maps[s]) for s in SCENARIOS])
    broad_all = (broad_stack[0] == broad_stack[1]) & (broad_stack[1] == broad_stack[2])

    gate_any = gates[SCENARIOS[0]] | gates[SCENARIOS[1]] | gates[SCENARIOS[2]]
    total_w = float(weights[land].sum())
    stats = {
        "detailed_unanimous_pct": float(weights[land & agree_all].sum() / total_w * 100.0),
        "detailed_two_of_three_pct": float(weights[land & agree_two].sum() / total_w * 100.0),
        "detailed_all_differ_pct": float(weights[land & agree_none].sum() / total_w * 100.0),
        "broad_unanimous_pct": float(weights[land & broad_all].sum() / total_w * 100.0),
        "contested_and_in_gate_pct": float(
            weights[land & ~agree_all & gate_any].sum() / total_w * 100.0
        ),
    }

    # 係争セルの空間クラスタ（大きい順に上位5、面積重みつき重心と範囲）
    contested = land & ~agree_all
    labeled, count = label(contested, structure=np.ones((3, 3), dtype=int))
    clusters = []
    for index in range(1, count + 1):
        mask = labeled == index
        w = float(weights[mask].sum())
        clusters.append(
            {
                "area_weight_pct_of_land": w / total_w * 100.0,
                "cells": int(mask.sum()),
                "centroid_lat": float(np.average(lat2d[mask], weights=weights[mask])),
                "centroid_lon": float(np.average(lon2d[mask], weights=weights[mask])),
                "lat_range": [float(lat2d[mask].min()), float(lat2d[mask].max())],
                "lon_range": [float(lon2d[mask].min()), float(lon2d[mask].max())],
            }
        )
    clusters.sort(key=lambda item: -item["area_weight_pct_of_land"])
    stats["contested_clusters_top5"] = clusters[:5]
    stats["contested_cluster_count"] = count

    # 地図: 濃緑=3案一致, 黄=2案一致, 赤=全案不一致, 灰=海/氷外周
    rgb = np.broadcast_to(np.array([0.11, 0.16, 0.22]), (height, width, 3)).copy()
    rgb[land & agree_all] = np.array([0.22, 0.49, 0.28])
    rgb[land & agree_two] = np.array([0.95, 0.77, 0.28])
    rgb[land & agree_none] = np.array([0.82, 0.19, 0.15])

    font, _ = japanese_font_properties()
    fig, ax = plt.subplots(figsize=(12.6, 6.2), dpi=140)
    ax.imshow(rgb, extent=(-180, 180, -90, 90), origin="upper", interpolation="nearest")
    ax.set_title(
        "類似地図の海底3案 合意/係争マップ — 詳細一致 "
        f"{stats['detailed_unanimous_pct']:.1f}% / 2案 {stats['detailed_two_of_three_pct']:.1f}% / "
        f"全不一致 {stats['detailed_all_differ_pct']:.1f}%（大分類一致 {stats['broad_unanimous_pct']:.1f}%）",
        fontproperties=font, fontsize=11,
    )
    handles = [
        Patch(facecolor="#387f48", label="3案一致（安定）"),
        Patch(facecolor="#f2c447", label="2案一致（弱い係争）"),
        Patch(facecolor="#d13026", label="全案不一致（係争）"),
    ]
    legend = ax.legend(handles=handles, loc="lower left", fontsize=9, framealpha=0.9)
    for text in legend.get_texts():
        text.set_fontproperties(font)
        text.set_fontsize(9)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "scenario_agreement.png", bbox_inches="tight")
    plt.close(fig)

    (OUTPUT_DIR / "scenario_agreement.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v)
                      for k, v in stats.items() if not isinstance(v, list)}, ensure_ascii=False))
    for cluster in stats["contested_clusters_top5"]:
        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in cluster.items()}))


if __name__ == "__main__":
    main()
