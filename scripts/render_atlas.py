"""出界気候アトラス — ゼロ知識でも読める図群を一式生成（2026-07-22）.

ユーザー要望の図:
  1. 各技法の単体完全図（ML / 類似地 / 純物理、詳細15分類）
  2. 比較一致度図（合意度・合意の型）
  3. 各技法を一致度段階ごとに灰色化した主題図（技法×段階）
  4. 注目地方のクローズアップ

**解像度の方針（限界を見定めた結論）**:
- 気候分類の情報は Earth 参照（観測ケッペン・ML学習）が1°なので**1°が上限**
- 出界地形は .ai 原典が0.5°相当（アートボード4243×2122px）まで実在
- よって「**1°の分類を0.5°の実海岸線でクリップし高DPI描画**」する。
  分類情報を捏造せず、見た目と海岸線・狭海だけ0.5°の鮮明さにする。
  0.5°より細かくすると手描き地図の描画ノイズを拾うだけ（座標は目測）

出力: outputs/atlas/figures/*.png（HTMLアトラスから参照）
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shukkai_climate.evaluation import BROAD_CODES, MODEL_CODES, map_broad
from shukkai_climate.runtime import japanese_font_properties

CONSENSUS = ROOT / "outputs" / "consensus_map" / "consensus_shallow_shelf.npz"
GEO_05 = ROOT / "data" / "processed" / "shukkai_geography_05deg_ai.npz"
OUT = ROOT / "outputs" / "atlas" / "figures"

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
BROAD_LABELS = {"A": "熱帯", "B": "乾燥", "C": "温帯", "D": "冷帯", "E": "寒帯", "H": "高山"}
BROAD_COLORS = {"A": "#238b45", "B": "#e2582e", "C": "#3db7b3",
                "D": "#8c6bb1", "E": "#f4f4f4", "H": "#7f4f24"}
OCEAN = np.array([0.11, 0.16, 0.22])
# 非該当マスクの灰色。ツンドラ(TU=#bdbdbd≒0.74)と紛れないよう**明確に濃い**中間灰にする
MASK = np.array([0.40, 0.40, 0.38])
GREY = np.array([0.62, 0.62, 0.60])
DEEPGREY = np.array([0.28, 0.28, 0.27])

TECH_NAMES = {"ml": "ML（機械学習・公式図）", "analog": "類似地（地球の似た場所）",
              "physics": "純物理（決定論シミュレーション）"}
TECH_ONELINE = {
    "ml": "地球で最も正確（大分類73.7%）。ただし出界の8割が学習範囲外で自信を持てない",
    "analog": "精度は中位（63.1%）だが被覆が広い（出界の65%）。「地球のどこ相当」を出せる",
    "physics": "最も甘いテストでも最下位（50.3%）。他の系の背骨だが単独では弱い",
}


def upsample_05(field_1deg: np.ndarray) -> np.ndarray:
    """1°(180,360) → 0.5°(360,720) を最近傍で（分類情報は増やさない・見た目のみ）."""
    return np.repeat(np.repeat(field_1deg, 2, axis=0), 2, axis=1)


def hex_rgb(code: str) -> np.ndarray:
    code = code.lstrip("#")
    return np.array([int(code[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


def paint(class_field_05, land_05, palette, codes, base=OCEAN, grey_mask=None):
    """0.5°分類 → RGB。land外は海色、grey_mask のセルは灰色."""
    h, w = land_05.shape
    rgb = np.broadcast_to(base, (h, w, 3)).copy()
    ok = land_05 & (class_field_05 >= 0)
    rgb[ok] = palette[class_field_05[ok]]
    if grey_mask is not None:
        rgb[land_05 & grey_mask] = MASK
    return rgb


def make_ax(figsize=(13.5, 6.6)):
    font, bold = japanese_font_properties()
    fig, ax = plt.subplots(figsize=figsize, dpi=200)
    return fig, ax, font, bold


def finish(fig, ax, out_name, title, font, bold, handles=None, subtitle=None):
    ax.set_xticks([-180, -120, -60, 0, 60, 120, 180])
    ax.set_yticks([-60, -30, 0, 30, 60])
    ax.tick_params(labelsize=8, colors="#555")
    ax.set_title(title, fontproperties=bold, fontsize=13, pad=10)
    if subtitle:
        # 副題は図の下部に置く（タイトルと重ねない）
        fig.text(0.5, -0.02, subtitle, fontproperties=font, fontsize=9.5, color="#444",
                 ha="center", va="top")
    if handles:
        leg = ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.005, 0.5),
                        fontsize=8, framealpha=0.95, borderpad=0.8)
        for t in leg.get_texts():
            t.set_fontproperties(font)
            t.set_fontsize(8)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / out_name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    with np.load(CONSENSUS) as z:
        data = {k: np.asarray(z[k]) for k in z.files}
    with np.load(GEO_05) as z:
        land_05 = np.asarray(z["land"]).astype(bool)
        lat_05 = np.asarray(z["lat"])
        lon_05 = np.asarray(z["lon"])
    extent = (float(lon_05.min()), float(lon_05.max()), float(lat_05.min()), float(lat_05.max()))

    font, bold = japanese_font_properties()
    detailed_palette = np.stack([hex_rgb(CLASS_COLORS[c]) for c in MODEL_CODES])
    broad_palette = np.stack([hex_rgb(BROAD_COLORS[c]) for c in BROAD_CODES])
    detailed_handles = [Patch(facecolor=CLASS_COLORS[c], label=f"{c} {CLASS_LABELS[c]}") for c in MODEL_CODES]
    broad_handles = [Patch(facecolor=BROAD_COLORS[c], label=f"{c} {BROAD_LABELS[c]}") for c in BROAD_CODES]

    land = land_05
    agreement_type_05 = upsample_05(data["agreement_type"])
    deladua_05 = upsample_05(data["deladua_coast"].astype(np.int8)).astype(bool)
    area_w = np.cos(np.radians(np.broadcast_to(lat_05[:, None], land.shape)))

    def area_pct(mask: np.ndarray) -> float:
        return float(area_w[land & mask].sum() / area_w[land].sum() * 100.0)

    # === 1. 各技法の単体完全図（詳細15分類）===
    for tech in ("ml", "analog", "physics"):
        cls05 = upsample_05(data[f"{tech}_detailed"]).astype(np.int16)
        fig, ax = plt.subplots(figsize=(14.5, 6.8), dpi=200)
        ax.imshow(paint(cls05, land, detailed_palette, MODEL_CODES), extent=extent,
                  origin="upper", interpolation="nearest")
        finish(fig, ax, f"standalone_{tech}.png",
               f"{TECH_NAMES[tech]} — 単体の気候図（詳細15分類・shallow_shelf）",
               font, bold, handles=detailed_handles, subtitle=TECH_ONELINE[tech])

    # === 2. 合意度図（大分類・合意の型で減光）===
    consensus_05 = upsample_05(data["consensus_broad"]).astype(np.int16)
    fig, ax = plt.subplots(figsize=(14.5, 6.8), dpi=200)
    h, w = land.shape
    rgb = np.broadcast_to(OCEAN, (h, w, 3)).copy()
    agreed = land & (consensus_05 >= 0)
    rgb[agreed] = broad_palette[consensus_05[agreed]]
    # 合意の型で明度を落とす: 4=3系一致(原色) 2/1=族またぎ(淡) 3=同族のみ(強) 0=不一致(暗)
    cross = agreed & ((agreement_type_05 == 1) | (agreement_type_05 == 2))
    rgb[cross] = rgb[cross] * 0.72 + GREY * 0.28
    samefam = agreed & (agreement_type_05 == 3)
    rgb[samefam] = rgb[samefam] * 0.42 + DEEPGREY * 0.58
    rgb[land & (agreement_type_05 == 0)] = DEEPGREY
    ax.imshow(rgb, extent=extent, origin="upper", interpolation="nearest")
    ch = broad_handles + [
        Patch(facecolor="#9a9a9a", label="淡=類似地含む2系一致"),
        Patch(facecolor="#5c5c5c", label="濃=ML+物理のみ（実質係争）"),
        Patch(facecolor="#4c4c4a", label="暗=3系バラバラ"),
    ]
    finish(fig, ax, "consensus.png",
           "比較一致度図 — 3系の合意（大分類・明るいほど確実）",
           font, bold, handles=ch,
           subtitle="3系一致29.7% / 類似地含む2系12.7% / ML+物理のみ52.3%（係争）/ 全不一致5.3%")

    # === 3. 一致部分の抜き出し（大分類で判定・非冗長な構造）===
    # 一致は**大分類**で定義されるので、図も大分類で描く（詳細15分類だと同じ大分類でも
    # 技法ごとに細分が違い、3系一致なのに3枚が別画像になってしまう——という混乱を避ける）。
    #   全一致(type4): 1図（全員同じ大分類なので1枚で足りる）
    #   2一致: 3図（ML×物理=type3 / ML×類似地=type2 / 類似地×物理=type1）ペアの合意大分類
    #   1一致(=そのまま): 各手法の単体図（§1で出済み）
    ml_b = upsample_05(data["ml_broad"]).astype(np.int16)
    analog_b = upsample_05(data["analog_broad"]).astype(np.int16)
    consensus_b = upsample_05(data["consensus_broad"]).astype(np.int16)
    mask_handle = [Patch(facecolor="#666660", label="濃灰=非該当（薄灰E寒帯とは別）")]

    def paint_broad_keep(field_b, keep):
        """大分類fieldを、keepセルだけ色・他は灰色で塗る."""
        rgb = np.broadcast_to(OCEAN, (land.shape) + (3,)).copy()
        show = land & keep & (field_b >= 0)
        rgb[show] = broad_palette[field_b[show]]
        rgb[land & ~keep] = MASK
        return rgb

    # 全一致（3系）— 1図。全員同じなので合意大分類で塗る
    keep4 = agreement_type_05 == 4
    fig, ax = plt.subplots(figsize=(14.5, 6.8), dpi=200)
    ax.imshow(paint_broad_keep(consensus_b, keep4), extent=extent, origin="upper", interpolation="nearest")
    finish(fig, ax, "agree_unanimous.png",
           f"全一致（3手法とも同じ大分類）— 陸の{area_pct(keep4):.0f}%",
           font, bold, handles=broad_handles + mask_handle,
           subtitle="3手法が同じ大分類を出した場所。最も確実。1枚で足りる（3手法とも同じ絵になるから）")

    # 2一致 — 3ペア。それぞれの合意した大分類で塗る
    pairs = [
        ("pair_ml_physics", "ML × 純物理（同族）", agreement_type_05 == 3, ml_b,
         "基礎場を共有する2手法の一致。独立確認ではない点に注意"),
        ("pair_ml_analog", "ML × 類似地（族またぎ）", agreement_type_05 == 2, ml_b,
         "性格の違う2手法の一致。族またぎなので比較的意味がある"),
        ("pair_analog_physics", "類似地 × 純物理（族またぎ）", agreement_type_05 == 1, analog_b,
         "性格の違う2手法の一致"),
    ]
    for key, label, keep, field_b, note in pairs:
        fig, ax = plt.subplots(figsize=(14.5, 6.8), dpi=200)
        ax.imshow(paint_broad_keep(field_b, keep), extent=extent, origin="upper", interpolation="nearest")
        finish(fig, ax, f"{key}.png",
               f"2一致：{label}が一致する場所 — 陸の{area_pct(keep):.0f}%",
               font, bold, handles=broad_handles + mask_handle, subtitle=note)

    # === 3.5 一致度で塗りつぶした主題図（気候色を使わず合意の型だけで塗る）===
    at_colors = {4: "#2c6e3f", 2: "#7fb069", 1: "#7fb069", 3: "#d99a2b", 0: "#c22f23"}
    at_rgb = np.broadcast_to(OCEAN, (h, w, 3)).copy()
    for v, c in at_colors.items():
        at_rgb[land & (agreement_type_05 == v)] = hex_rgb(c)
    fig, ax = plt.subplots(figsize=(14.5, 6.8), dpi=200)
    ax.imshow(at_rgb, extent=extent, origin="upper", interpolation="nearest")
    ah = [
        Patch(facecolor="#2c6e3f", label=f"3系一致（確実）{area_pct(agreement_type_05 == 4):.0f}%"),
        Patch(facecolor="#7fb069", label=f"類似地含む2系一致 {area_pct(np.isin(agreement_type_05, [1, 2])):.0f}%"),
        Patch(facecolor="#d99a2b", label=f"ML+物理のみ（係争）{area_pct(agreement_type_05 == 3):.0f}%"),
        Patch(facecolor="#c22f23", label=f"3系バラバラ {area_pct(agreement_type_05 == 0):.0f}%"),
    ]
    finish(fig, ax, "agreement_only.png",
           "一致度だけで塗った図 — 気候の色ではなく「どれだけ確実か」",
           font, bold, handles=ah,
           subtitle="緑＝信じてよい / 橙＝係争（基礎場族 vs 類似地）/ 赤＝全バラバラ")

    # === 4. 注目地方のクローズアップ ===
    # デラドゥア狭海は deladua_coast マスク実範囲（東のセクエンロ沿岸込み）で切る。
    # トルエ大陸は北大陸本体（旧デラドゥアズーム範囲）で別掲。
    regions = {
        "will": ("ウィル（乾燥設定・類似地と純物理が支持）", (-145, -100, 8, 45)),
        "inon": ("イノン一帯（温帯設定・稲の原産地。MLは設定と一致・類似地は反対）", (-58, -28, 10, 36)),
        "shanteriya": ("シャンテリャ（3系一致79%で温帯・設定論争ほぼ決着）", (-48, -14, 14, 40)),
        "deladua": ("デラドゥア狭海（セクエンロ沿岸含む・寒流が争点・部分類似推論が正）", (-132, -46, 20, 78)),
        "torue": ("トルエ大陸（北大陸本体）", (-125, -60, 25, 72)),
    }
    for key, (title, (lon0, lon1, la0, la1)) in regions.items():
        cols = np.where((lon_05 >= lon0) & (lon_05 <= lon1))[0]
        rows = np.where((lat_05 >= la0) & (lat_05 <= la1))[0]
        sub = np.ix_(rows, cols)
        sub_extent = (float(lon_05[cols].min()), float(lon_05[cols].max()),
                      float(lat_05[rows].min()), float(lat_05[rows].max()))
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=190)
        panels = [
            ("ML", upsample_05(data["ml_detailed"]).astype(np.int16), detailed_palette, MODEL_CODES),
            ("類似地", upsample_05(data["analog_detailed"]).astype(np.int16), detailed_palette, MODEL_CODES),
            ("純物理", upsample_05(data["physics_detailed"]).astype(np.int16), detailed_palette, MODEL_CODES),
        ]
        for ax, (name, arr, pal, codes) in zip(axes.ravel()[:3], panels):
            rgb = paint(arr, land, pal, codes)
            ax.imshow(rgb[sub], extent=sub_extent, origin="upper", interpolation="nearest")
            ax.set_title(name, fontproperties=bold, fontsize=12)
            ax.tick_params(labelsize=7)
        # 4枚目: 合意の型
        at_rgb = np.broadcast_to(OCEAN, (h, w, 3)).copy()
        at_colors = {4: "#2c6e3f", 2: "#7fb069", 1: "#7fb069", 3: "#d99a2b", 0: "#c22f23"}
        for v, c in at_colors.items():
            at_rgb[land & (agreement_type_05 == v)] = hex_rgb(c)
        axes[1, 1].imshow(at_rgb[sub], extent=sub_extent, origin="upper", interpolation="nearest")
        axes[1, 1].set_title("合意の型（緑=一致 橙=同族のみ 赤=不一致）", fontproperties=bold, fontsize=11)
        axes[1, 1].tick_params(labelsize=7)
        fig.suptitle(title, fontproperties=bold, fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        OUT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT / f"closeup_{key}.png", bbox_inches="tight", facecolor="white")
        plt.close(fig)

    print(f"rendered atlas figures to {OUT}")
    print("files:", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
