"""地球: 観測ケッペン vs 演算（配備構成）の見比べとバイアス指紋（2026-07-22）.

目的: 出界と同じ計算方法（物理基礎場×エミュレータ）を地球に適用した予測を、地球の
観測ケッペンと突き合わせ、モデルの系統的なクセ（どの気候を何と取り違えるか）を可視化する。
そのクセを知れば、出界の演算結果も「同じバイアスで割り引いて」読める。

比較対象:
  観測 = koppen_geiger_1991_2020_1deg.tif（Beck et al. 1991-2020）→ 15分類コードへ写像
  演算 = 物理基礎場・厳格OOF・deployed_absolute（詳細49.67%/大分類66.2%）。
         出界の計算方法（物理基礎場×凍結エミュレータ）と同型の"正直な転用"構成。
         ※出界は凍結モデルそのもの(≈46%)なので本図は約+3ptだけ楽観、クセの向きは同じ。

出力:
  outputs/atlas/figures/earth_obs_vs_calc.png   観測|演算|不一致の3面図（大分類）
  outputs/atlas/figures/earth_bias_bars.png     クラス別 観測% vs 演算% と主要取り違え
  outputs/atlas/earth_bias.json                 数値サマリ（出界に適用する指紋）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shukkai_climate.evaluation import (
    BROAD_CODES, MODEL_CODES, area_weights, map_broad, map_observed, weighted_confusion,
)
from shukkai_climate.runtime import japanese_font_properties

OBSERVED_TIF = ROOT / "data" / "processed" / "koppen_geiger_1991_2020_1deg.tif"
DEPLOYED = (ROOT / "outputs"
            / "v11_continuous_oof_custom_base_base_earth_physics_deterministic_deployed_absolute"
            / "earth_model_v11_continuous_oof.npz")
FIG_DIR = ROOT / "outputs" / "atlas" / "figures"
OUT_JSON = ROOT / "outputs" / "atlas" / "earth_bias.json"

BROAD_LABELS = {"A": "熱帯", "B": "乾燥", "C": "温帯", "D": "冷帯", "E": "寒帯", "H": "高山"}
BROAD_COLORS = {"A": "#238b45", "B": "#e2582e", "C": "#3db7b3", "D": "#8c6bb1", "E": "#e6e6e2", "H": "#7f4f24"}
DET_LABELS = {
    "RF": "熱帯雨林", "MO": "熱帯モンスーン", "SV": "サバナ", "HD": "高温砂漠", "CD": "冷涼砂漠",
    "HS": "高温ステップ", "CS": "冷涼ステップ", "MS": "夏乾温帯", "MW": "温暖湿潤", "SW": "冷涼湿潤",
    "TC": "冷涼大陸性", "BC": "亜寒帯林", "TU": "ツンドラ", "IC": "氷雪", "AL": "高山",
}


def broad_rgb(bcls, land):
    h, w = bcls.shape
    rgb = np.full((h, w, 3), 245, np.uint8)
    rgb[~land] = [207, 224, 234]
    for i, code in enumerate(BROAD_CODES):
        c = BROAD_COLORS[code]
        rgb[bcls == i] = [int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)]
    return rgb


def main() -> None:
    font, bold = japanese_font_properties()
    with np.load(DEPLOYED) as z:
        pred = np.asarray(z["K"]).astype(np.int16)
        land = np.asarray(z["land"]).astype(bool)
        lat = np.asarray(z["lat"])
    obs_raw = np.asarray(Image.open(OBSERVED_TIF), dtype=np.uint8)
    obs = map_observed(obs_raw)
    # 向き合わせ: 精度が公式値(0.4967)に一致するか確認、しなければ上下反転
    w = area_weights(lat, land.shape[1])
    valid = land & (obs >= 0) & (pred >= 0)
    acc = float((w[valid & (obs == pred)].sum()) / w[valid].sum())
    if abs(acc - 0.4967) > 0.05:
        obs = obs[::-1]; obs_raw = obs_raw[::-1]
        valid = land & (obs >= 0) & (pred >= 0)
        acc = float((w[valid & (obs == pred)].sum()) / w[valid].sum())
    obs_b, pred_b = map_broad(obs), map_broad(pred)
    valid_b = land & (obs_b >= 0) & (pred_b >= 0)
    acc_b = float((w[valid_b & (obs_b == pred_b)].sum()) / w[valid_b].sum())

    # --- クラス別 面積率（観測 vs 演算）とバイアス（大分類）---
    tot = w[valid_b].sum()
    bias_rows = []
    for i, code in enumerate(BROAD_CODES):
        o = float(w[valid_b & (obs_b == i)].sum() / tot * 100)
        p = float(w[valid_b & (pred_b == i)].sum() / tot * 100)
        rec = float(w[valid_b & (obs_b == i) & (pred_b == i)].sum() / max(w[valid_b & (obs_b == i)].sum(), 1e-9) * 100)
        bias_rows.append({"code": code, "label": BROAD_LABELS[code],
                          "obs_pct": o, "calc_pct": p, "bias_pct": p - o, "recall_pct": rec})

    # --- 主要な取り違え（観測X→演算Y, 大分類, 自己一致を除く上位）---
    conf = weighted_confusion(obs_b, pred_b, valid_b, w, len(BROAD_CODES))
    conf_pct = conf / conf.sum() * 100
    confusions = []
    for i in range(len(BROAD_CODES)):
        for j in range(len(BROAD_CODES)):
            if i != j and conf_pct[i, j] > 0.5:
                confusions.append({"from": BROAD_LABELS[BROAD_CODES[i]], "to": BROAD_LABELS[BROAD_CODES[j]],
                                   "pct": float(conf_pct[i, j])})
    confusions.sort(key=lambda x: -x["pct"])

    # --- 詳細15分類でのサバナ/雨林など熱帯内の取り違え（出界ルティア問題に効く）---
    valid15 = land & (obs >= 0) & (pred >= 0)
    tot15 = w[valid15].sum()
    det_rows = []
    for i, code in enumerate(MODEL_CODES):
        o = float(w[valid15 & (obs == i)].sum() / tot15 * 100)
        p = float(w[valid15 & (pred == i)].sum() / tot15 * 100)
        det_rows.append({"code": code, "label": DET_LABELS[code], "obs_pct": o, "calc_pct": p, "bias_pct": p - o})

    # ---- 図1: 観測 | 演算 | 不一致（大分類）----
    fig, ax = plt.subplots(3, 1, figsize=(13, 15.5), dpi=150)
    ax[0].imshow(broad_rgb(obs_b, land), extent=[-180, 180, -90, 90])
    ax[0].set_title("地球 観測ケッペン（大分類・Beck 1991–2020）", fontproperties=bold, fontsize=14)
    ax[1].imshow(broad_rgb(pred_b, land), extent=[-180, 180, -90, 90])
    ax[1].set_title(f"地球 演算（出界と同型の配備構成／大分類精度 {acc_b*100:.1f}%）", fontproperties=bold, fontsize=14)
    dis = np.zeros(land.shape + (3,), np.uint8); dis[:] = [245, 245, 245]
    dis[~land] = [207, 224, 234]
    dis[valid_b & (obs_b == pred_b)] = [200, 224, 210]
    dis[valid_b & (obs_b != pred_b)] = [211, 47, 47]
    ax[2].imshow(dis, extent=[-180, 180, -90, 90])
    ax[2].set_title(f"不一致（赤＝演算が外した地点／詳細一致 {acc*100:.1f}%・大分類 {acc_b*100:.1f}%）", fontproperties=bold, fontsize=14)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    handles = [plt.matplotlib.patches.Patch(facecolor=BROAD_COLORS[c], label=BROAD_LABELS[c]) for c in BROAD_CODES]
    ax[0].legend(handles=handles, loc="lower left", ncol=6, prop=font, fontsize=9, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "earth_obs_vs_calc.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---- 図2: クラス別 観測% vs 演算% バイアス棒 ----
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5), dpi=150)
    x = np.arange(len(BROAD_CODES))
    o = [r["obs_pct"] for r in bias_rows]; p = [r["calc_pct"] for r in bias_rows]
    ax[0].bar(x - 0.2, o, 0.4, label="観測", color="#5b6b7a")
    ax[0].bar(x + 0.2, p, 0.4, label="演算", color="#2a6f4b")
    ax[0].set_xticks(x); ax[0].set_xticklabels([BROAD_LABELS[c] for c in BROAD_CODES], fontproperties=font)
    ax[0].set_ylabel("陸域面積率 [%]", fontproperties=font)
    ax[0].set_title("大分類の面積率: 観測 vs 演算", fontproperties=bold, fontsize=13)
    ax[0].legend(prop=font); ax[0].grid(alpha=0.25, axis="y")
    bcol = ["#c0483a" if r["bias_pct"] > 0 else "#3a6ea5" for r in bias_rows]
    ax[1].bar(x, [r["bias_pct"] for r in bias_rows], color=bcol)
    ax[1].axhline(0, color="#333", lw=0.8)
    ax[1].set_xticks(x); ax[1].set_xticklabels([BROAD_LABELS[c] for c in BROAD_CODES], fontproperties=font)
    ax[1].set_ylabel("演算 − 観測 [ポイント]", fontproperties=font)
    ax[1].set_title("バイアス（＋赤=演算が過大 / −青=過小）", fontproperties=bold, fontsize=13)
    ax[1].grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "earth_bias_bars.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    OUT_JSON.write_text(json.dumps({
        "detailed_accuracy_pct": acc * 100, "broad_accuracy_pct": acc_b * 100,
        "config": "物理基礎場・厳格OOF・deployed_absolute（出界と同型／凍結モデルは約-3pt）",
        "broad_bias": bias_rows, "top_confusions_broad": confusions[:8], "detailed_area": det_rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"detailed acc={acc*100:.2f}% broad acc={acc_b*100:.2f}%")
    print("\n大分類バイアス（演算−観測, ポイント）:")
    for r in sorted(bias_rows, key=lambda x: x["bias_pct"]):
        print(f"  {r['label']:<4} 観測{r['obs_pct']:5.1f}% 演算{r['calc_pct']:5.1f}%  bias{r['bias_pct']:+5.1f}  再現率{r['recall_pct']:4.0f}%")
    print("\n主要な取り違え（観測→演算, 陸域%）:")
    for c in confusions[:6]:
        print(f"  {c['from']}→{c['to']}: {c['pct']:.1f}%")
    print("\n熱帯内 詳細（サバナ/雨林, 演算−観測）:")
    for code in ("RF", "MO", "SV"):
        r = next(x for x in det_rows if x["code"] == code)
        print(f"  {r['label']:<8} 観測{r['obs_pct']:5.2f}% 演算{r['calc_pct']:5.2f}%  bias{r['bias_pct']:+5.2f}")


if __name__ == "__main__":
    main()
