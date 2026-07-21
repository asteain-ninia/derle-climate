"""地域拡大図 — 各推論系が同じ場所を何と言っているかを並べる（2026-07-21）.

創作設定と各推論系の**差分**を見るための図（ユーザー要望）。設定に合わせて
モデルを歪めないという規約（AGENTS.md）の下では、差分こそが成果物である。

4枚を並置:
  ML公式図 / 類似地（近傍多数決）/ 純物理 / 合意の型（誰と誰が一致したか）
`.ai` ラベルの地名を重ね、緯度経度グリッドを入れる。

実行例:
  python scripts/render_region_comparison.py --region derle
  python scripts/render_region_comparison.py --lon -90 -50 --lat 5 30 --title "デーレ周辺"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shukkai_climate.evaluation import BROAD_CODES, MODEL_CODES, area_weights, map_broad
from shukkai_climate.runtime import japanese_font_properties

CONSENSUS_DIR = ROOT / "outputs" / "consensus_map"
LABELS_JSON = ROOT / "config" / "map_labels_extracted.json"

CLASS_LABELS = {
    "RF": "熱帯雨林", "MO": "熱帯モンスーン", "SV": "サバナ",
    "HD": "高温砂漠", "CD": "冷涼砂漠", "HS": "高温ステップ", "CS": "冷涼ステップ",
    "MS": "夏季乾燥温帯", "MW": "温暖湿潤・海洋性", "SW": "冷涼湿潤",
    "TC": "冷涼大陸性", "BC": "亜寒帯林", "TU": "ツンドラ", "IC": "氷雪", "AL": "高山帯",
}
CLASS_COLORS = {
    "RF": "#005a32", "MO": "#238b45", "SV": "#78c679",
    "HD": "#d7301f", "CD": "#ef6548", "HS": "#fdae61", "CS": "#fee08b",
    "MS": "#f6e84c", "MW": "#3db7b3", "SW": "#4f93c3",
    "TC": "#8c6bb1", "BC": "#54278f", "TU": "#bdbdbd", "IC": "#f7f7f7", "AL": "#7f4f24",
}
AGREEMENT_COLORS = {4: "#2c6e3f", 2: "#7fb069", 1: "#7fb069", 3: "#d99a2b", 0: "#c22f23"}
OCEAN_RGB = np.array([0.11, 0.16, 0.22])

REGIONS = {
    # config/v11_shukkai.json の監査楕円に余白を足した表示範囲
    "derle": {"lon": (-90.0, -50.0), "lat": (4.0, 32.0), "title": "デーレ周辺"},
    "will": {"lon": (-145.0, -95.0), "lat": (5.0, 40.0), "title": "ウィル地域"},
    "shanteriya": {"lon": (-48.0, -14.0), "lat": (16.0, 42.0), "title": "シャンテリャ周辺"},
    "inon": {"lon": (-58.0, -28.0), "lat": (12.0, 36.0), "title": "イノン一帯"},
    "deladua": {"lon": (-125.0, -60.0), "lat": (25.0, 72.0), "title": "デラドゥア狭海"},
}


def hex_to_rgb(code: str) -> np.ndarray:
    code = code.lstrip("#")
    return np.array([int(code[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


def main() -> None:
    parser = argparse.ArgumentParser(description="Regional comparison of the three inference systems")
    parser.add_argument("--region", choices=tuple(REGIONS), default="derle")
    parser.add_argument("--scenario", default="shallow_shelf")
    parser.add_argument("--lon", type=float, nargs=2, default=None)
    parser.add_argument("--lat", type=float, nargs=2, default=None)
    parser.add_argument("--title", default=None)
    parser.add_argument("--label-min-font", type=float, default=90.0,
                        help=".aiラベルのうちこの文字サイズ以上を描く")
    args = parser.parse_args()

    spec = REGIONS[args.region]
    lon_min, lon_max = args.lon if args.lon else spec["lon"]
    lat_min, lat_max = args.lat if args.lat else spec["lat"]
    title = args.title or spec["title"]

    with np.load(CONSENSUS_DIR / f"consensus_{args.scenario}.npz") as z:
        data = {key: np.asarray(z[key]) for key in z.files}
    land = data["land"].astype(bool)
    lat1d, lon1d = data["lat"].astype(float), data["lon"].astype(float)
    height, width = land.shape
    weights = area_weights(lat1d, width)

    rows = np.where((lat1d >= lat_min) & (lat1d <= lat_max))[0]
    cols = np.where((lon1d >= lon_min) & (lon1d <= lon_max))[0]
    sub = np.ix_(rows, cols)
    extent = (lon1d[cols].min(), lon1d[cols].max(), lat1d[rows].min(), lat1d[rows].max())
    sub_land = land[sub]

    palette = np.stack([hex_to_rgb(CLASS_COLORS[code]) for code in MODEL_CODES])

    def paint_detailed(field):
        rgb = np.broadcast_to(OCEAN_RGB, sub_land.shape + (3,)).copy()
        ok = sub_land & (field[sub] >= 0)
        rgb[ok] = palette[field[sub][ok]]
        return rgb

    def paint_agreement(field):
        rgb = np.broadcast_to(OCEAN_RGB, sub_land.shape + (3,)).copy()
        for value, code in AGREEMENT_COLORS.items():
            rgb[sub_land & (field[sub] == value)] = hex_to_rgb(code)
        return rgb

    labels = json.loads(LABELS_JSON.read_text(encoding="utf-8"))["labels"]
    shown = [
        entry for entry in labels
        if lon_min <= entry["lon"] <= lon_max and lat_min <= entry["lat"] <= lat_max
        and float(entry.get("font_size", 0)) >= args.label_min_font
    ]

    font, bold = japanese_font_properties()
    panels = [
        ("ML公式図（凍結）", paint_detailed(data["ml_detailed"])),
        ("類似地（近傍多数決）", paint_detailed(data["analog_detailed"])),
        ("純物理（v05手調整）", paint_detailed(data["physics_detailed"])),
        ("合意の型", paint_agreement(data["agreement_type"])),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), dpi=140)
    for ax, (panel_title, rgb) in zip(axes.ravel(), panels):
        ax.imshow(rgb, extent=extent, origin="upper", interpolation="nearest")
        ax.set_title(panel_title, fontproperties=bold, fontsize=12)
        ax.grid(color="white", alpha=0.18, linewidth=0.5)
        for entry in shown:
            ax.plot(entry["lon"], entry["lat"], marker="o", markersize=2.5, color="white")
            ax.annotate(entry["text"], (entry["lon"], entry["lat"]),
                        textcoords="offset points", xytext=(4, 3),
                        fontproperties=font, fontsize=7.5, color="white",
                        path_effects=[])

    handles = [Patch(facecolor=CLASS_COLORS[c], label=f"{c} {CLASS_LABELS[c]}") for c in MODEL_CODES]
    legend = axes[0, 1].legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5),
                               fontsize=8, framealpha=0.9)
    for text in legend.get_texts():
        text.set_fontproperties(font)
        text.set_fontsize(8)
    handles2 = [
        Patch(facecolor="#2c6e3f", label="3系一致（安定）"),
        Patch(facecolor="#7fb069", label="族またぎ2系一致"),
        Patch(facecolor="#d99a2b", label="ML+物理のみ（類似地と係争）"),
        Patch(facecolor="#c22f23", label="全不一致"),
    ]
    legend2 = axes[1, 1].legend(handles=handles2, loc="center left", bbox_to_anchor=(1.02, 0.5),
                                fontsize=8, framealpha=0.9)
    for text in legend2.get_texts():
        text.set_fontproperties(font)
        text.set_fontsize(8)

    # 帯別の判定内訳（緯度3分割）を数値で添える
    stats_lines = []
    for name, (low, high) in (
        ("北部", (lat_min + (lat_max - lat_min) * 2 / 3, lat_max)),
        ("中部", (lat_min + (lat_max - lat_min) / 3, lat_min + (lat_max - lat_min) * 2 / 3)),
        ("南部", (lat_min, lat_min + (lat_max - lat_min) / 3)),
    ):
        mask = land & (np.broadcast_to(lat1d[:, None], land.shape) >= low) \
            & (np.broadcast_to(lat1d[:, None], land.shape) < high) \
            & (np.broadcast_to(lon1d[None, :], land.shape) >= lon_min) \
            & (np.broadcast_to(lon1d[None, :], land.shape) <= lon_max)
        if not mask.any():
            continue
        parts = []
        for system, key in (("ML", "ml_broad"), ("類似地", "analog_broad"), ("物理", "physics_broad")):
            broad = data[key]
            arid = float(weights[mask & (broad == BROAD_CODES.index("B"))].sum()
                         / weights[mask].sum() * 100.0)
            parts.append(f"{system} 乾燥{arid:.0f}%")
        stats_lines.append(f"{name}（{low:.0f}〜{high:.0f}°N）: " + " / ".join(parts))

    fig.suptitle(
        f"{title}（{args.scenario}） — 各推論系の主張の差分\n" + "　　".join(stats_lines),
        fontproperties=bold, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_dir = ROOT / "outputs" / "region_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.region}_{args.scenario}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({"written": str(out.relative_to(ROOT)), "stats": stats_lines},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
