"""地球: 観測 / 校正89% / 配備66% の3段対照（2026-07-22）.

「校正精度と転用精度を混同するな」を視覚化する。
- 校正(in-sample): 地球の正解を見て学習 → 地球ではほぼ満点(94%)。だが出界には転用不可。
- 配備(転用): 物理基礎場×エミュレータ = 出界と同じ計算方法(66%)。これが現実に起きる精度。
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shukkai_climate.evaluation import BROAD_CODES, area_weights, map_broad, map_observed
from shukkai_climate.runtime import japanese_font_properties

OBSERVED_TIF = ROOT / "data" / "processed" / "koppen_geiger_1991_2020_1deg.tif"
CALIB = ROOT / "outputs" / "v11_earth" / "earth_model_v11.npz"
DEPLOY = (ROOT / "outputs"
          / "v11_continuous_oof_custom_base_base_earth_physics_deterministic_deployed_absolute"
          / "earth_model_v11_continuous_oof.npz")
OUT = ROOT / "outputs" / "atlas" / "figures" / "earth_calib_vs_deploy.png"

BL = {"A": "熱帯", "B": "乾燥", "C": "温帯", "D": "冷帯", "E": "寒帯", "H": "高山"}
BC = {"A": "#238b45", "B": "#e2582e", "C": "#3db7b3", "D": "#8c6bb1", "E": "#e6e6e2", "H": "#7f4f24"}


def rgb(bcls, land):
    h, w = bcls.shape
    out = np.full((h, w, 3), 245, np.uint8)
    out[~land] = [207, 224, 234]
    for i, code in enumerate(BROAD_CODES):
        c = BC[code]
        out[bcls == i] = [int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)]
    return out


def load_pred(p, obs, land, lat):
    z = np.load(p)
    K = np.asarray(z["K"]).astype(np.int16)
    w = area_weights(lat, land.shape[1])
    o = obs.copy()
    v = land & (o >= 0) & (K >= 0)
    if w[v & (o == K)].sum() / w[v].sum() < 0.4:
        o = o[::-1]
    ob, pb = map_broad(o), map_broad(K)
    vb = land & (ob >= 0) & (pb >= 0)
    accb = float(w[vb & (ob == pb)].sum() / w[vb].sum())
    accd = float(w[(land & (o >= 0) & (K >= 0)) & (o == K)].sum() / w[land & (o >= 0) & (K >= 0)].sum())
    return pb, accb, accd


def main() -> None:
    font, bold = japanese_font_properties()
    with np.load(DEPLOY) as z:
        land = np.asarray(z["land"]).astype(bool); lat = np.asarray(z["lat"])
    obs = map_observed(np.asarray(Image.open(OBSERVED_TIF), dtype=np.uint8))
    # 観測の向きをlandに合わせる（配備で判定）
    zt = np.load(DEPLOY); Kt = np.asarray(zt["K"]).astype(np.int16)
    w = area_weights(lat, land.shape[1]); v = land & (obs >= 0) & (Kt >= 0)
    if w[v & (obs == Kt)].sum() / w[v].sum() < 0.4:
        obs = obs[::-1]
    obs_b = map_broad(obs)

    calib_b, cb, cd = load_pred(CALIB, obs, land, lat)
    dep_b, db, dd = load_pred(DEPLOY, obs, land, lat)

    fig, ax = plt.subplots(3, 1, figsize=(13, 15.5), dpi=150)
    ax[0].imshow(rgb(obs_b, land), extent=[-180, 180, -90, 90])
    ax[0].set_title("① 地球 観測（正解・Beck 1991–2020）", fontproperties=bold, fontsize=14)
    ax[1].imshow(rgb(calib_b, land), extent=[-180, 180, -90, 90])
    ax[1].set_title(f"② 演算：校正 in-sample（地球の正解を見て学習／大分類{cb*100:.0f}%）— 出界には転用不可の“できすぎ”版",
                    fontproperties=bold, fontsize=13)
    ax[2].imshow(rgb(dep_b, land), extent=[-180, 180, -90, 90])
    ax[2].set_title(f"③ 演算：配備＝出界と同じ計算方法（物理基礎場×エミュレータ／大分類{db*100:.0f}%）— これが現実",
                    fontproperties=bold, fontsize=13)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    handles = [plt.matplotlib.patches.Patch(facecolor=BC[c], label=BL[c]) for c in BROAD_CODES]
    ax[0].legend(handles=handles, loc="lower left", ncol=6, prop=font, fontsize=9, framealpha=0.9)
    fig.suptitle("同じモデルでも「地球で答え合わせしながら学習(②)」と「出界と同じ転用(③)」は別物",
                 fontproperties=bold, fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(f"校正 in-sample: 詳細{cd*100:.1f}% 大分類{cb*100:.1f}%")
    print(f"配備 転用     : 詳細{dd*100:.1f}% 大分類{db*100:.1f}%")
    print("written", OUT)


if __name__ == "__main__":
    main()
