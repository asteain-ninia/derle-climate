"""地球検証ページ用の図（2026-07-24）— 手法が地球で当たることを見せる.

出力: outputs/atlas/figures/ev_*.png
実行: python scripts/render_earth_validation_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm, TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shukkai_climate.runtime import japanese_font_properties  # noqa: E402

FIG = ROOT / "outputs" / "atlas" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
FONT, FONT_BOLD = japanese_font_properties()


def jp(ax, title=None, xlabel=None, ylabel=None):
    if title:
        ax.set_title(title, fontproperties=FONT, fontsize=12)
    if xlabel:
        ax.set_xlabel(xlabel, fontproperties=FONT, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, fontproperties=FONT, fontsize=10)


def flow_from_psi(psi):
    """流線関数から流れ u=−∂ψ/∂y, v=∂ψ/∂x を出す（矢印用）."""
    u = -np.gradient(psi, axis=0)
    v = np.gradient(psi, axis=1)
    return u, v


def figure_earth_gyres():
    """地球の風成環流（流線関数）＋流れの矢印。湾流・黒潮・環流が見える."""
    from scipy.ndimage import gaussian_filter
    with np.load(ROOT / "outputs/ocean_currents/gyres_earth.npz") as z:
        psi = np.asarray(z["psi"], dtype=float)
        land = z["land"].astype(bool)
        lat, lon = z["lat"], z["lon"]
    # ψ は格子スケールで粗いので海上だけ平滑化（陸をまたがない）
    ocean = ~land
    filled = np.where(ocean, np.nan_to_num(psi), 0.0)
    weight = ocean.astype(float)
    num = gaussian_filter(filled * weight, sigma=(2.5, 3.5), mode=("nearest", "wrap"))
    den = gaussian_filter(weight, sigma=(2.5, 3.5), mode=("nearest", "wrap"))
    psi_s = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-3)
    u, v = flow_from_psi(psi_s)
    speed = np.hypot(u, v)
    thr = np.nanpercentile(speed[ocean], 40)
    # 単位長の向き矢印（長さで惑わせない）
    un = np.where(speed > 1e-9, u / speed, 0)
    vn = np.where(speed > 1e-9, v / speed, 0)

    fig, ax = plt.subplots(figsize=(12, 6))
    # 南極周極流(色が飽和)より亜熱帯環流を見せるため中緯度以下の分位で締める
    sub = ocean & (np.abs(np.broadcast_to(lat[:, None], land.shape)) < 45)
    clip = np.nanpercentile(np.abs(psi_s[sub]), 90)
    pnorm = TwoSlopeNorm(vcenter=0, vmin=-clip, vmax=clip)
    ax.imshow(np.where(ocean, psi_s, np.nan), cmap="RdBu_r", norm=pnorm,
              extent=[lon.min(), lon.max(), lat.min(), lat.max()],
              aspect="auto", interpolation="bilinear", zorder=0)
    ax.imshow(np.where(land, 0.5, np.nan), cmap=ListedColormap(["#cfccc3"]),
              extent=[lon.min(), lon.max(), lat.min(), lat.max()],
              aspect="auto", interpolation="nearest", zorder=1)
    step = 6
    yy, xx = np.mgrid[3:land.shape[0]:step, 3:land.shape[1]:step]
    m = ocean[yy, xx] & (speed[yy, xx] > thr)
    ax.quiver(lon[xx][m], lat[yy][m], un[yy, xx][m], vn[yy, xx][m],
              color="#1a1a1a", scale=34, width=0.0022, headwidth=4.5,
              alpha=0.8, pivot="mid", zorder=3)
    for name, la, lo in (("メキシコ湾流", 44, -52), ("黒潮", 40, 152),
                         ("ブラジル海流", -32, -38), ("アガラス海流", -42, 22),
                         ("東豪海流", -34, 160)):
        ax.annotate(name, (lo, la), fontproperties=FONT, fontsize=9, color="#7a1d16",
                    bbox={"fc": "white", "ec": "#c22f23", "lw": .6, "alpha": .92,
                          "boxstyle": "round,pad=0.2"}, zorder=5)
    jp(ax, "地球の風成環流 — 風だけから復元（Sverdrup・平底）。矢印＝流れの向き、色＝環流の回転")
    ax.set_xticks([-180, -90, 0, 90, 180]); ax.set_yticks([-60, -30, 0, 30, 60])
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "ev_earth_gyres.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def figure_earth_upwelling():
    """地球の沿岸湧昇指数（寒流沿岸砂漠が青で光る）."""
    with np.load(ROOT / "outputs/ocean_currents/currents_earth.npz") as z:
        up = np.asarray(z["upwelling"], dtype=float)
        ex, ey = z["ekman_x"], z["ekman_y"]
        land = z["land"].astype(bool)
        lat, lon = z["lat"], z["lon"]
    from scipy.ndimage import binary_dilation
    coastal = (~land) & binary_dilation(land, iterations=2)
    shown = np.where(coastal, up, np.nan)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(np.where(land, 0.5, np.nan), cmap=ListedColormap(["#d8d5cc"]),
              extent=[lon.min(), lon.max(), lat.min(), lat.max()],
              aspect="auto", interpolation="nearest", zorder=0)
    im = ax.imshow(shown, cmap="RdBu", vmin=-2.5, vmax=2.5,
                   extent=[lon.min(), lon.max(), lat.min(), lat.max()],
                   aspect="auto", interpolation="nearest", zorder=1)
    for name, la, lo in (("ナミブ", -22, 13), ("アタカマ", -22, -70),
                         ("カリフォルニア", 33, -122), ("カナリア", 26, -16),
                         ("ベンゲラ", -30, 16), ("豪州西岸", -28, 113)):
        ax.plot(lo, la, "o", ms=6, mfc="none", mec="#0a3d7a", mew=1.6, zorder=4)
        ax.annotate(name, (lo, la), textcoords="offset points", xytext=(6, 4),
                    fontproperties=FONT, fontsize=8.5, color="#0a3d7a", zorder=5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.01)
    cbar.set_label("沖向きエクマン輸送 m²/s（青=湧昇=寒流）", fontproperties=FONT, fontsize=9)
    jp(ax, "地球の沿岸湧昇指数 — 既知の寒流沿岸砂漠が青で光る（○が実在の寒流海岸）")
    ax.set_xticks([-180, -90, 0, 90, 180]); ax.set_yticks([-60, -30, 0, 30, 60])
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "ev_earth_upwelling.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def figure_earth_stommel():
    """Stommel解の閉じた環流（西岸境界流を含む）."""
    path = ROOT / "outputs/ocean_currents/stommel_earth.npz"
    if not path.exists():
        return
    with np.load(path) as z:
        psi = np.asarray(z["psi"], dtype=float)
        u, v = np.asarray(z["u"], dtype=float), np.asarray(z["v"], dtype=float)
        land = z["land"].astype(bool)
        lat, lon = z["lat"], z["lon"]
    ocean = ~land
    speed = np.hypot(np.nan_to_num(u), np.nan_to_num(v))
    un = np.where(speed > 1e-12, u / np.where(speed > 0, speed, 1), 0)
    vn = np.where(speed > 1e-12, v / np.where(speed > 0, speed, 1), 0)

    fig, ax = plt.subplots(figsize=(12, 6))
    sub = ocean & (np.abs(np.broadcast_to(lat[:, None], land.shape)) < 60)
    clip = np.nanpercentile(np.abs(psi[sub]), 97)
    ax.imshow(np.where(ocean, psi, np.nan), cmap="RdBu_r",
              norm=TwoSlopeNorm(vcenter=0, vmin=-clip, vmax=clip),
              extent=[lon.min(), lon.max(), lat.min(), lat.max()],
              aspect="auto", interpolation="bilinear", zorder=0)
    ax.imshow(np.where(land, 0.5, np.nan), cmap=ListedColormap(["#cfccc3"]),
              extent=[lon.min(), lon.max(), lat.min(), lat.max()],
              aspect="auto", interpolation="nearest", zorder=1)
    # 矢印は**緯度帯ごとの相対強度**で間引く。全球一律だと亜熱帯の強流に埋もれて
    # 赤道海流（西岸境界流より1桁弱い）が見えなくなる
    step = 5
    yy, xx = np.mgrid[2:land.shape[0]:step, 2:land.shape[1]:step]
    band_thr = np.zeros_like(speed)
    for i in range(land.shape[0]):
        row = speed[i][ocean[i]]
        band_thr[i] = np.nanpercentile(row, 40) if row.size else np.inf
    m = ocean[yy, xx] & (speed[yy, xx] > band_thr[yy, xx])
    ax.quiver(lon[xx][m], lat[yy][m], un[yy, xx][m], vn[yy, xx][m],
              color="#141414", scale=42, width=0.0021, headwidth=4.5,
              pivot="mid", alpha=0.85, zorder=3)
    ax.axhline(0, color="#2a6f4b", lw=0.8, ls=":", zorder=2)
    for name, la, lo in (("メキシコ湾流", 42, -55), ("黒潮", 38, 150),
                         ("ブラジル海流", -32, -40), ("東豪海流", -34, 160),
                         ("北赤道海流(西向き)", 12, -150), ("赤道反流(東向き)", 2, -110)):
        ax.annotate(name, (lo, la), fontproperties=FONT, fontsize=9, color="#7a1d16",
                    bbox={"fc": "white", "ec": "#c22f23", "lw": .6, "alpha": .92,
                          "boxstyle": "round,pad=0.2"}, zorder=5)
    jp(ax, "Stommel解 — 摩擦を入れて閉じた風成環流。西岸に境界流ができて循環が回る")
    ax.set_xticks([-180, -90, 0, 90, 180]); ax.set_yticks([-60, -30, 0, 30, 60])
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "ev_earth_stommel.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def figure_earth_anecumene():
    """観測地球にアネクメーネ3限界を当てた図（既知の砂漠・氷が正しく光る）."""
    from netCDF4 import Dataset
    with Dataset(ROOT / "data/processed/koppen_climate_1991_2020_1deg.nc") as c:
        t = np.asarray(c.variables["air_temperature"][:].filled(np.nan), dtype=float)
        p = np.asarray(c.variables["precipitation"][:].filled(np.nan), dtype=float)
    geo = np.load(ROOT / "data/processed/earth_geography_1deg.npz")
    land = np.asarray(geo["land"]).astype(bool)
    elev = np.asarray(geo["elev"], dtype=float)
    lat = np.arange(89.5, -90.0, -1.0)
    lon = np.arange(-179.5, 180.0, 1.0)
    with np.errstate(invalid="ignore"):
        warm = np.nanmax(t, axis=0)
    ann = np.nansum(p, axis=0)
    cold = warm < 10.0
    dry = ann <= 250.0
    high = elev >= 5000.0
    kind = np.full(land.shape, np.nan)
    kind[land] = 0
    kind[land & dry] = 1
    kind[land & cold] = 2
    kind[land & cold & dry] = 3
    kind[land & high] = 4
    cmap = ListedColormap(["#dfe6dd", "#e0a33c", "#7fb3d5", "#6a4fa3", "#7f4f24"])
    fig, ax = plt.subplots(figsize=(12, 5.6))
    ax.imshow(kind, cmap=cmap, norm=BoundaryNorm(np.arange(-0.5, 5), cmap.N),
              extent=[lon.min(), lon.max(), lat.min(), lat.max()],
              aspect="auto", interpolation="nearest")
    for name, la, lo in (("サハラ", 23, 13), ("ゴビ", 43, 103), ("南極", -80, 40),
                         ("グリーンランド", 72, -40), ("チベット", 33, 88),
                         ("アラビア", 23, 45)):
        ax.annotate(name, (lo, la), fontproperties=FONT, fontsize=8.5, color="#333",
                    ha="center", zorder=5)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in
               ["#dfe6dd", "#e0a33c", "#7fb3d5", "#6a4fa3", "#7f4f24"]]
    ax.legend(handles, ["居住可能", "乾燥限界", "寒冷限界", "寒冷＋乾燥", "高距限界"],
              loc="lower left", ncol=5, prop=FONT, fontsize=8, framealpha=.9)
    jp(ax, "観測地球にアネクメーネ3限界を当てた図 — 既知の砂漠・氷・高原が正しく非居住に")
    ax.set_xticks([-180, -90, 0, 90, 180]); ax.set_yticks([-60, -30, 0, 30, 60])
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "ev_earth_anecumene.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    figure_earth_gyres()
    figure_earth_upwelling()
    figure_earth_anecumene()
    print(json.dumps({"written": sorted(p.name for p in FIG.glob("ev_*.png"))},
                     ensure_ascii=True))


if __name__ == "__main__":
    main()
