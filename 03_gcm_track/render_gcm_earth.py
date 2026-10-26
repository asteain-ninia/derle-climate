"""GCM地球ランの図示 — 観測との並置（2026-07-21）.

`score_gcm_earth.py` と**同じ経路**（同じ再格子化・同じ分類器）で分類し、
観測Köppen図と並べて描く。数字（大分類61.91%）が地図として何を意味するかを見るため。

出力: outputs/gcm_scores/map_<label>.png
  上段: GCM の大分類 / 観測の大分類
  下段: 一致・不一致マップ / 年平均気温の差（GCM − 観測）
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
BROAD_LABELS = {"A": "熱帯", "B": "乾燥", "C": "温帯", "D": "冷帯", "E": "寒帯", "H": "高山"}
BROAD_COLORS = {"A": "#238b45", "B": "#e2582e", "C": "#3db7b3",
                "D": "#8c6bb1", "E": "#f4f4f4", "H": "#7f4f24"}
OCEAN_RGB = np.array([0.11, 0.16, 0.22])


def hex_to_rgb(code):
    code = code.lstrip("#")
    return np.array([int(code[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a GCM Earth run against observations")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--last-years", type=int, default=30)
    parser.add_argument("--label", default="earth_minimal")
    parser.add_argument("--resolution", default="T21", help="図タイトル表示用")
    parser.add_argument("--ceiling", type=float, default=87.0, help="解像度天井（大分類）タイトル用")
    args = parser.parse_args()

    from netCDF4 import Dataset
    from PIL import Image
    from score_gcm_earth import regrid_to_1deg, run_outputs
    from shukkai_climate.emulator_v11 import classify_koppen
    from shukkai_climate.evaluation import BROAD_CODES, area_weights, map_broad, map_observed
    from shukkai_climate.runtime import japanese_font_properties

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

    cfg = json.loads((REPO / "config/v11_earth.json").read_text(encoding="utf-8"))["classifier"]
    cls_kwargs = {"c_boundary_c": float(cfg["c_boundary_c"]),
                  "highland_min_m": float(cfg["highland_min_m"]), "tropical_monthly": True,
                  "dry_threshold_scale": float(cfg["dry_threshold_scale"]),
                  "desert_fraction": float(cfg["desert_fraction"])}
    gcm_class = classify_koppen(gcm_t, np.maximum(gcm_p, 0.0), elevation, land, lat1d, **cls_kwargs)
    valid = land & (observed >= 0) & np.all(np.isfinite(obs_t), axis=0)
    gcm_broad, obs_broad = map_broad(gcm_class), map_broad(observed)

    height, width = land.shape
    palette = np.stack([hex_to_rgb(BROAD_COLORS[c]) for c in BROAD_CODES])

    def paint(broad):
        rgb = np.broadcast_to(OCEAN_RGB, (height, width, 3)).copy()
        ok = valid & (broad >= 0)
        rgb[ok] = palette[broad[ok]]
        return rgb

    agree = np.broadcast_to(OCEAN_RGB, (height, width, 3)).copy()
    same = valid & (gcm_broad == obs_broad)
    agree[valid & ~same] = np.array([0.80, 0.25, 0.20])
    agree[same] = np.array([0.25, 0.55, 0.32])

    font, _ = japanese_font_properties()
    weights = area_weights(lat1d, width)
    accuracy = float(weights[same].sum() / weights[valid].sum() * 100.0)
    delta = np.where(valid, gcm_t.mean(axis=0) - obs_t.mean(axis=0), np.nan)

    fig, axes = plt.subplots(2, 2, figsize=(17, 9.2), dpi=130)
    for ax, rgb, title in (
        (axes[0, 0], paint(gcm_broad), f"ExoPlaSim {args.resolution}（地形のみ・平衡・ゼロショット）"),
        (axes[0, 1], paint(obs_broad), "観測 Köppen–Geiger 1991–2020"),
        (axes[1, 0], agree, f"一致（緑）/ 不一致（赤） — 面積重み一致率 {accuracy:.1f}%"),
    ):
        ax.imshow(rgb, extent=(-180, 180, -90, 90), origin="upper", interpolation="nearest")
        ax.set_title(title, fontproperties=font, fontsize=11)
        ax.set_xticks([-180, -90, 0, 90, 180])

    im = axes[1, 1].imshow(delta, extent=(-180, 180, -90, 90), origin="upper",
                           cmap="RdBu_r", vmin=-20, vmax=20, interpolation="nearest")
    axes[1, 1].set_title("年平均気温の差（GCM − 観測, °C）", fontproperties=font, fontsize=11)
    axes[1, 1].set_xticks([-180, -90, 0, 90, 180])
    fig.colorbar(im, ax=axes[1, 1], fraction=0.03, pad=0.02)

    handles = [Patch(facecolor=BROAD_COLORS[c], label=f"{c} {BROAD_LABELS[c]}") for c in BROAD_CODES]
    legend = axes[0, 1].legend(handles=handles, loc="lower left", fontsize=8, ncol=3, framealpha=0.85)
    for text in legend.get_texts():
        text.set_fontproperties(font)
        text.set_fontsize(8)

    fig.suptitle(
        f"GCM地球検証: ExoPlaSim {args.resolution}（フィット0）vs 観測 — "
        f"一致率{accuracy:.1f}%は{args.resolution}天井{args.ceiling:.0f}%の{accuracy/args.ceiling*100:.0f}%",
        fontproperties=font, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = REPO / "outputs" / "gcm_scores" / f"map_{args.label}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({"written": str(out), "accuracy_pct": round(accuracy, 2)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
