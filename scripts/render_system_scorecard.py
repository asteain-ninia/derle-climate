"""①②の3推論系スコアカード — 「地球でどうなる→出界でどうなる」を1枚に（2026-07-22）.

ユーザー要望「地球比どうなるモデルで、出界に適用するとどうなるのか」を可視化する。
数値はすべて一次ソース（reports/GLOBAL_ANALOGS・CONSENSUS_DOSSIER の確定値）。

配色: dataviz検証済みパレットの categorical スロット1-3（青/橙/aqua、全ペア検証通過）。
静的PNGなのでhover層は無し（対話は matplotlib PNG に適用外）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shukkai_climate.runtime import japanese_font_properties

# dataviz検証済みパレット（スロット1-3、全ペア検証通過）
COL = {"ml": "#2a78d6", "analog": "#eb6834", "physics": "#1baf7a"}
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
SURF = "#fcfcfb"

# 一次ソース由来の確定値
# 地球での正解率（同一の厳格空間分割 / 純物理のみ in-sample）
EARTH = {
    "ml": {"detailed": 56.54, "broad": 73.66, "test": "厳格OOF"},
    "analog": {"detailed": 38.74, "broad": 63.08, "test": "同一分割OOF"},
    "physics": {"detailed": 27.9, "broad": 50.3, "test": "in-sample（最も甘い）"},
}
CEIL_BROAD = 87.0  # T21解像度の天井（大分類）
CLASSIFIER_BROAD = 95.2  # 観測をそのまま分類した天井
# 出界での被覆＝各系が「自信をもって判定できる」面積率
SHUKKAI_COVERAGE = {
    "ml": {"in_region": 19.5, "label": "信頼度レイヤ在圏"},
    "analog": {"in_region": 65.3, "label": "類似地ゲート在圏"},
    "physics": {"in_region": None, "label": "被覆指標なし"},
}
NAMES = {"ml": "ML（公式図）", "analog": "類似地", "physics": "純物理"}


def main() -> None:
    font, bold = japanese_font_properties()
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=150,
                                   gridspec_kw={"width_ratios": [1.35, 1.0]})
    for ax in (axL, axR):
        ax.set_facecolor(SURF)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#c3c2b7")

    # === 左: 地球での正解率（大分類、系ごと） ===
    systems = ["ml", "analog", "physics"]
    y = np.arange(len(systems))[::-1]
    broad = [EARTH[s]["broad"] for s in systems]
    detailed = [EARTH[s]["detailed"] for s in systems]

    # 天井の帯（背景の参照）
    axL.axvspan(0, CEIL_BROAD, color=GRID, alpha=0.35, zorder=0)
    axL.axvline(CEIL_BROAD, color=MUTED, lw=1.0, ls="--", zorder=1)
    axL.text(CEIL_BROAD, len(systems) - 0.35, "T21解像度の天井 87%",
             fontproperties=font, fontsize=8.5, color=INK2, ha="right", va="bottom")

    bar_h = 0.32
    for i, s in enumerate(systems):
        yy = y[i]
        # 大分類（太バー）
        axL.barh(yy + bar_h / 2, broad[i], height=bar_h, color=COL[s], zorder=3,
                 edgecolor=SURF, linewidth=1.2)
        axL.text(broad[i] + 1.2, yy + bar_h / 2, f"{broad[i]:.1f}%",
                 fontproperties=bold, fontsize=10, color=INK, va="center")
        # 詳細（細い淡バー）
        axL.barh(yy - bar_h / 2, detailed[i], height=bar_h, color=COL[s], alpha=0.42,
                 zorder=3, edgecolor=SURF, linewidth=1.2)
        axL.text(detailed[i] + 1.2, yy - bar_h / 2, f"{detailed[i]:.1f}%",
                 fontproperties=font, fontsize=8.5, color=INK2, va="center")
        # 系名 + テスト種別
        axL.text(-1.5, yy, NAMES[s], fontproperties=bold, fontsize=11, color=INK,
                 ha="right", va="center")
        axL.text(-1.5, yy - 0.28, EARTH[s]["test"], fontproperties=font, fontsize=7.5,
                 color=MUTED, ha="right", va="center")

    axL.set_xlim(0, 100)
    axL.set_ylim(-0.7, len(systems) - 0.25)
    axL.set_yticks([])
    axL.set_xticks([0, 20, 40, 60, 80, 100])
    axL.set_xticklabels(["0", "20", "40", "60", "80", "100%"], fontproperties=font,
                        fontsize=8.5, color=MUTED)
    axL.tick_params(length=0)
    axL.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    axL.set_axisbelow(True)
    axL.set_title("地球での正解率（濃=大分類 / 淡=詳細15分類）",
                  fontproperties=bold, fontsize=12, color=INK, pad=12, loc="left")

    # === 右: 出界での被覆（自信をもって判定できる面積率） ===
    cov_systems = ["ml", "analog"]
    yv = np.arange(len(cov_systems))[::-1]
    for i, s in enumerate(cov_systems):
        v = SHUKKAI_COVERAGE[s]["in_region"]
        axR.barh(yv[i], v, height=0.42, color=COL[s], zorder=3,
                 edgecolor=SURF, linewidth=1.2)
        axR.text(v + 1.5, yv[i], f"{v:.0f}%", fontproperties=bold, fontsize=11,
                 color=INK, va="center")
        axR.text(-1.5, yv[i], NAMES[s], fontproperties=bold, fontsize=11, color=INK,
                 ha="right", va="center")
        axR.text(-1.5, yv[i] - 0.26, SHUKKAI_COVERAGE[s]["label"], fontproperties=font,
                 fontsize=7.5, color=MUTED, ha="right", va="center")
    axR.text(2, -0.75, "純物理は適用域の概念を持たない（被覆指標なし）",
             fontproperties=font, fontsize=8, color=MUTED, va="center")

    axR.set_xlim(0, 100)
    axR.set_ylim(-1.0, len(cov_systems) - 0.3)
    axR.set_yticks([])
    axR.set_xticks([0, 20, 40, 60, 80, 100])
    axR.set_xticklabels(["0", "20", "40", "60", "80", "100%"], fontproperties=font,
                        fontsize=8.5, color=MUTED)
    axR.tick_params(length=0)
    axR.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    axR.set_axisbelow(True)
    axR.set_title("出界で自信をもって判定できる面積率",
                  fontproperties=bold, fontsize=12, color=INK, pad=12, loc="left")

    fig.suptitle(
        "3推論系の性格 — 地球でどれだけ当たり（左）、出界でどれだけ被覆できるか（右）",
        fontproperties=bold, fontsize=13.5, color=INK, y=0.99)
    fig.text(0.5, 0.015,
             "MLは最も正確だが出界では狭い在圏（分布外が多い）／類似地は精度で劣るが約3倍の被覆／"
             "純物理は最も甘いテストでも最下位。②合意度マップはこの3系の一致で「安定域」を出す",
             fontproperties=font, fontsize=8.5, color=INK2, ha="center")
    fig.tight_layout(rect=(0, 0.03, 1, 0.955))
    out = ROOT / "outputs" / "region_comparison" / "system_scorecard.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
