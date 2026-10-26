"""2026-07-23 レポート用の図を描く（惑星パラメータ・居住可能性・水系・トルエ大湖）.

出力: outputs/atlas/figures/p23_*.png

実行: python scripts/render_planet_report_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shukkai_climate.evaluation import BROAD_CODES, MODEL_CODES, map_broad  # noqa: E402
from shukkai_climate.runtime import japanese_font_properties  # noqa: E402

FIG = ROOT / "outputs" / "atlas" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
FONT, FONT_BOLD = japanese_font_properties()

BROAD_COLORS = {"A": "#238b45", "B": "#d7301f", "C": "#3db7b3",
                "D": "#54278f", "E": "#c8c8c8", "H": "#7f4f24"}
BROAD_LABELS = {"A": "熱帯", "B": "乾燥", "C": "温帯", "D": "冷帯", "E": "寒帯", "H": "高山"}


def jp(ax, title=None, xlabel=None, ylabel=None):
    if title:
        ax.set_title(title, fontproperties=FONT, fontsize=12)
    if xlabel:
        ax.set_xlabel(xlabel, fontproperties=FONT, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, fontproperties=FONT, fontsize=10)


def draw_broad(ax, broad, land, lat, lon, title):
    codes = list(BROAD_CODES)
    cmap = ListedColormap([BROAD_COLORS[c] for c in codes])
    field = np.where(land, broad, np.nan).astype(float)
    ax.imshow(np.full(land.shape, 0.0), cmap=ListedColormap(["#eef1f4"]),
              extent=[lon.min(), lon.max(), lat.min(), lat.max()], aspect="auto")
    ax.imshow(field, cmap=cmap, norm=BoundaryNorm(np.arange(-0.5, len(codes)), cmap.N),
              extent=[lon.min(), lon.max(), lat.min(), lat.max()], aspect="auto",
              interpolation="nearest")
    jp(ax, title)
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_yticks([-60, -30, 0, 30, 60])
    ax.tick_params(labelsize=8)


def figure_climate_pair():
    """公式ML図 と GCM対照 の大分類を並べる."""
    official = np.load(ROOT / "outputs/v11_shukkai/climate_model_v11.npz")
    land = np.asarray(official["land"]).astype(bool)
    lat, lon = np.asarray(official["lat"]), np.asarray(official["lon"])
    ml = map_broad(np.asarray(official["K_rift_trench"]).astype(np.int16))

    ctrl_path = ROOT / "outputs/gcm_shukkai_runs/climate_gcm_earth_defaults_T21.npz"
    fig, axes = plt.subplots(2, 1, figsize=(11, 9))
    draw_broad(axes[0], ml, land, lat, lon, "公式ML図（全球8.0°C・陸平均降水690mmを押し込んだ図）")
    if ctrl_path.exists():
        with np.load(ctrl_path) as z:
            gcm = map_broad(np.asarray(z["K"]).astype(np.int16))
        draw_broad(axes[1], gcm, land, lat, lon,
                   "GCM対照（地球既定 flux 1367 → 全球15.5°C・陸平均降水837mm）")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=BROAD_COLORS[c]) for c in BROAD_CODES]
    fig.legend(handles, [BROAD_LABELS[c] for c in BROAD_CODES], loc="lower center",
               ncol=6, prop=FONT, frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(FIG / "p23_climate_pair.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def figure_precip_pair():
    """降水の比較 — 690mm拘束が北を乾かしていることを見せる."""
    official = np.load(ROOT / "outputs/v11_shukkai/climate_model_v11.npz")
    land = np.asarray(official["land"]).astype(bool)
    lat, lon = np.asarray(official["lat"]), np.asarray(official["lon"])
    ml_p = np.asarray(official["Pm_rift_trench"], dtype=float).sum(axis=0)
    ctrl = ROOT / "outputs/gcm_shukkai_runs/climate_gcm_earth_defaults_T21.npz"
    if not ctrl.exists():
        return
    with np.load(ctrl) as z:
        gcm_p = np.asarray(z["Pm"], dtype=float).sum(axis=0)

    fig, axes = plt.subplots(2, 1, figsize=(11, 9))
    levels = [0, 100, 250, 400, 600, 900, 1300, 1800, 2500, 4000]
    cmap = plt.get_cmap("YlGnBu")
    for ax, field, title in (
            (axes[0], ml_p, "公式ML図の年降水（690mm拘束）"),
            (axes[1], gcm_p, "GCM対照の年降水（拘束なし・陸平均837mm）")):
        shown = np.where(land, field, np.nan)
        im = ax.imshow(shown, cmap=cmap, norm=BoundaryNorm(levels, cmap.N),
                       extent=[lon.min(), lon.max(), lat.min(), lat.max()],
                       aspect="auto", interpolation="nearest")
        ax.axhspan(44, 58, color="#c22f23", alpha=0.10)
        ax.axhline(44, color="#c22f23", lw=0.8, ls="--")
        ax.axhline(58, color="#c22f23", lw=0.8, ls="--")
        jp(ax, title)
        ax.set_xticks([-180, -90, 0, 90, 180]); ax.set_yticks([-60, -30, 0, 30, 60])
        ax.tick_params(labelsize=8)
        cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
        cbar.ax.tick_params(labelsize=8)
        cbar.set_label("mm/年", fontproperties=FONT, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "p23_precip_pair.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def figure_anecumene():
    """アネクメーネ（非居住域）と全土アネクメーネの政体."""
    official = np.load(ROOT / "outputs/v11_shukkai/climate_model_v11.npz")
    land = np.asarray(official["land"]).astype(bool)
    lat, lon = np.asarray(official["lat"]), np.asarray(official["lon"])
    monthly_t = np.asarray(official["Tm_rift_trench"], dtype=float)
    monthly_p = np.asarray(official["Pm_rift_trench"], dtype=float)
    elev = np.asarray(official["elev"], dtype=float)
    cold = monthly_t.max(axis=0) < 10.0
    dry = monthly_p.sum(axis=0) <= 250.0
    high = elev >= 5000.0

    kind = np.full(land.shape, np.nan)
    kind[land] = 0
    kind[land & dry] = 1
    kind[land & cold] = 2
    kind[land & cold & dry] = 3
    kind[land & high] = 4
    cmap = ListedColormap(["#dfe6dd", "#e0a33c", "#7fb3d5", "#6a4fa3", "#7f4f24"])
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.imshow(kind, cmap=cmap, norm=BoundaryNorm(np.arange(-0.5, 5), cmap.N),
              extent=[lon.min(), lon.max(), lat.min(), lat.max()],
              aspect="auto", interpolation="nearest")
    path = ROOT / "outputs/habitability/polities_ml_official_rift_trench.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        # ラベルが重なるので、経度順に上下へ振り分けて引き出し線を付ける
        full = sorted([r for r in data["polities"] if r["anecumene_pct"] >= 99.5],
                      key=lambda r: r["lon"])
        for index, record in enumerate(full):
            offset = (0, 26 + 14 * (index % 3)) if index % 2 == 0 else (0, -30 - 14 * (index % 3))
            ax.plot(record["lon"], record["lat"], "o", ms=7, mfc="#c22f23",
                    mec="white", mew=1.2, zorder=6)
            ax.annotate(record["name"], (record["lon"], record["lat"]),
                        textcoords="offset points", xytext=offset, ha="center",
                        fontproperties=FONT, fontsize=9, color="#7a1d16", zorder=7,
                        bbox={"fc": "white", "ec": "#c22f23", "lw": .7, "alpha": .92,
                              "boxstyle": "round,pad=0.22"},
                        arrowprops={"arrowstyle": "-", "color": "#c22f23", "lw": .8})
        for record in data["polities"]:
            if record["anecumene_pct"] >= 99.5:
                continue
            if record["anecumene_pct"] >= 50.0:
                ax.plot(record["lon"], record["lat"], "o", ms=4.5, mfc="#e0a33c",
                        mec="white", mew=0.8, zorder=4)
    jp(ax, "公式ML図のアネクメーネ（非居住域）と、全土非居住になる政体")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in
               ["#dfe6dd", "#e0a33c", "#7fb3d5", "#6a4fa3", "#7f4f24"]]
    ax.legend(handles, ["居住可能", "乾燥限界", "寒冷限界", "寒冷＋乾燥", "高距限界"],
              loc="lower left", ncol=5, prop=FONT, fontsize=8, framealpha=.9)
    ax.set_xticks([-180, -90, 0, 90, 180]); ax.set_yticks([-60, -30, 0, 30, 60])
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "p23_anecumene.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def figure_canon8_anecumene():
    """8°C確定構成（実物理）でのアネクメーネと政体."""
    npz = ROOT / "outputs/gcm_shukkai_runs/climate_gcm_canon8.npz"
    pol = ROOT / "outputs/habitability/polities_canon8.json"
    if not npz.exists():
        return
    with np.load(npz) as z:
        land = np.asarray(z["land"]).astype(bool)
        lat, lon = np.asarray(z["lat"]), np.asarray(z["lon"])
        tm = np.asarray(z["Tm"], dtype=float)
        pm = np.asarray(z["Pm"], dtype=float)
        elev = np.asarray(z["elev"], dtype=float)
    cold = tm.max(axis=0) < 10.0
    dry = pm.sum(axis=0) <= 250.0
    high = elev >= 5000.0
    kind = np.full(land.shape, np.nan)
    kind[land] = 0
    kind[land & dry] = 1
    kind[land & cold] = 2
    kind[land & cold & dry] = 3
    kind[land & high] = 4
    cmap = ListedColormap(["#dfe6dd", "#e0a33c", "#7fb3d5", "#6a4fa3", "#7f4f24"])
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.imshow(kind, cmap=cmap, norm=BoundaryNorm(np.arange(-0.5, 5), cmap.N),
              extent=[lon.min(), lon.max(), lat.min(), lat.max()],
              aspect="auto", interpolation="nearest")
    if pol.exists():
        data = json.loads(pol.read_text(encoding="utf-8"))
        for name in ("デーレ共和国", "ルティア暫定域", "ウィル", "シャンテリャ", "コルニア国", "トルエ"):
            pass
        for record in data["polities"]:
            if record["anecumene_pct"] >= 99.5:
                ax.plot(record["lon"], record["lat"], "o", ms=3.4, mfc="#c22f23",
                        mec="none", zorder=4)
    # デーレを注記（亜熱帯化）
    ax.plot(-70, 17, "*", ms=16, mfc="#2c6e3f", mec="white", mew=1, zorder=6)
    ax.annotate("デーレ 25.7°C（ML図では17.7°C）", (-70, 17),
                textcoords="offset points", xytext=(8, -14),
                fontproperties=FONT, fontsize=9, color="#14401f",
                bbox={"fc": "white", "ec": "#2c6e3f", "lw": .7, "alpha": .9,
                      "boxstyle": "round,pad=0.2"}, zorder=7)
    jp(ax, "8°C確定構成（実物理）のアネクメーネ — 赤点＝全土非居住の政体")
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in
               ["#dfe6dd", "#e0a33c", "#7fb3d5", "#6a4fa3", "#7f4f24"]]
    ax.legend(handles, ["居住可能", "乾燥限界", "寒冷限界", "寒冷＋乾燥", "高距限界"],
              loc="lower left", ncol=5, prop=FONT, fontsize=8, framealpha=.9)
    ax.set_xticks([-180, -90, 0, 90, 180]); ax.set_yticks([-60, -30, 0, 30, 60])
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "p23_canon8_anecumene.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def figure_canon8_stommel():
    """出界の海流図（島の規則あり＝貫流を含む）。全球＋デーレ周辺のクローズアップ."""
    path = ROOT / "outputs/ocean_currents/islandrule_canon8.npz"
    if not path.exists():
        path = ROOT / "outputs/ocean_currents/stommel_canon8.npz"
        if not path.exists():
            return
    from matplotlib.colors import TwoSlopeNorm
    with np.load(path) as z:
        psi = np.asarray(z["psi"], dtype=float)
        u, v = np.asarray(z["u"], dtype=float), np.asarray(z["v"], dtype=float)
        land = z["land"].astype(bool)
        lat, lon = z["lat"], z["lon"]
    official = np.load(ROOT / "outputs/v11_shukkai/climate_model_v11.npz")
    dela = np.asarray(official["deladua_sea_rift_trench"]).astype(bool)
    ocean = ~land
    speed = np.hypot(np.nan_to_num(u), np.nan_to_num(v))
    un = np.where(speed > 1e-12, u / np.where(speed > 0, speed, 1), 0)
    vn = np.where(speed > 1e-12, v / np.where(speed > 0, speed, 1), 0)
    grid_lon, grid_lat = np.meshgrid(lon, lat)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2),
                             gridspec_kw={"width_ratios": [1.6, 1]})

    def draw(ax, box, step, band_pct):
        sub = ocean & (np.abs(np.broadcast_to(lat[:, None], land.shape)) < 60)
        clip = np.nanpercentile(np.abs(psi[sub]), 97)
        ax.imshow(np.where(ocean, psi, np.nan), cmap="RdBu_r",
                  norm=TwoSlopeNorm(vcenter=0, vmin=-clip, vmax=clip),
                  extent=[lon.min(), lon.max(), lat.min(), lat.max()],
                  aspect="auto", interpolation="bilinear", zorder=0)
        ax.imshow(np.where(land, 0.5, np.nan), cmap=ListedColormap(["#cfccc3"]),
                  extent=[lon.min(), lon.max(), lat.min(), lat.max()],
                  aspect="auto", interpolation="nearest", zorder=1)
        yy, xx = np.mgrid[2:land.shape[0]:step, 2:land.shape[1]:step]
        band_thr = np.zeros_like(speed)
        for i in range(land.shape[0]):
            r = speed[i][ocean[i]]
            band_thr[i] = np.nanpercentile(r, band_pct) if r.size else np.inf
        m = ocean[yy, xx] & (speed[yy, xx] > band_thr[yy, xx])
        ax.quiver(lon[xx][m], lat[yy][m], un[yy, xx][m], vn[yy, xx][m],
                  color="#141414", scale=38, width=0.0022, headwidth=4.5,
                  pivot="mid", alpha=0.85, zorder=3)
        if box:
            ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3])

    # 左: 全球
    draw(axes[0], None, 5, 40)
    axes[0].axhline(0, color="#2a6f4b", lw=0.8, ls=":", zorder=2)
    jp(axes[0], "出界の海流図（貫流を含む・島の規則あり）")
    axes[0].set_xticks([-180, -90, 0, 90, 180]); axes[0].set_yticks([-60, -30, 0, 30, 60])
    axes[0].tick_params(labelsize=8)

    # 右: デーレ〜デラドゥアのクローズアップ（貫流が見える）
    draw(axes[1], (-135, -42, 18, 78), 3, 20)
    axes[1].contour(grid_lon, grid_lat, dela.astype(float), levels=[0.5],
                    colors=["#14304a"], linewidths=1.1, zorder=4)
    for name, la, lo, col in (("セクエンロ\n（北の入口）", 71, -95, "#0a3d7a"),
                              ("デラドゥア狭海\n（寒流が南下）", 50, -95, "#0a3d7a"),
                              ("アフィン・アシャン", 27, -70, "#7a1d16")):
        axes[1].annotate(name, (lo, la), fontproperties=FONT, fontsize=9, ha="center",
                         color=col, zorder=6,
                         bbox={"fc": "white", "ec": col, "lw": .6, "alpha": .92,
                               "boxstyle": "round,pad=0.2"})
    jp(axes[1], "デラドゥア狭海の貫流")
    axes[1].tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "p23_canon8_stommel.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def figure_deladua_throughflow():
    """セクエンロ→デラドゥアの貫流（島の規則あり/なしの比較）."""
    a = ROOT / "outputs/ocean_currents/islandrule_canon8.npz"
    b = ROOT / "outputs/ocean_currents/stommel_canon8.npz"
    if not (a.exists() and b.exists()):
        return
    with np.load(a) as z:
        v_isl = np.asarray(z["v"], dtype=float)
        u_isl = np.asarray(z["u"], dtype=float)
        land = z["land"].astype(bool)
        lat, lon = z["lat"], z["lon"]
    with np.load(b) as z:
        v_no = np.asarray(z["v"], dtype=float)
    official = np.load(ROOT / "outputs/v11_shukkai/climate_model_v11.npz")
    dela = np.asarray(official["deladua_sea_rift_trench"]).astype(bool)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    box = (-135, -40, 18, 78)
    for ax, field, title in ((axes[0], v_no, "島の規則なし — 貫流が禁止され流れが立たない"),
                             (axes[1], v_isl, "島の規則あり — 北から南へ寒流が貫く")):
        shown = np.where(~land, field, np.nan)
        lim = np.nanpercentile(np.abs(shown[dela & ~land]), 95) if (dela & ~land).any() else 1e-4
        ax.imshow(np.where(land, 0.5, np.nan), cmap=ListedColormap(["#cfccc3"]),
                  extent=[lon.min(), lon.max(), lat.min(), lat.max()],
                  aspect="auto", interpolation="nearest", zorder=0)
        im = ax.imshow(shown, cmap="coolwarm_r", vmin=-lim, vmax=lim,
                       extent=[lon.min(), lon.max(), lat.min(), lat.max()],
                       aspect="auto", interpolation="nearest", zorder=1)
        # デラドゥア水域の輪郭
        grid_lon, grid_lat = np.meshgrid(lon, lat)
        ax.contour(grid_lon, grid_lat, dela.astype(float), levels=[0.5],
                   colors=["#14304a"], linewidths=1.2, zorder=3)
        ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3])
        jp(ax, title)
        ax.tick_params(labelsize=8)
    axes[1].annotate("セクエンロ\n（北の入口）", (-95, 70), fontproperties=FONT, fontsize=9,
                     color="#0a3d7a", ha="center", zorder=6,
                     bbox={"fc": "white", "ec": "#0a3d7a", "lw": .7, "alpha": .92,
                           "boxstyle": "round,pad=0.22"})
    axes[1].annotate("アフィン・アシャン\n（寒流の到達先）", (-72, 27), fontproperties=FONT,
                     fontsize=9, color="#7a1d16", ha="center", zorder=6,
                     bbox={"fc": "white", "ec": "#c22f23", "lw": .7, "alpha": .92,
                           "boxstyle": "round,pad=0.22"})
    cbar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cbar.set_label("南北流（青＝南向き＝北の冷水が南下）", fontproperties=FONT, fontsize=9)
    fig.savefig(FIG / "p23_deladua_throughflow.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def figure_canon8_precip():
    """採用した降水（8°C GCM・絶対量）の図."""
    npz = ROOT / "outputs/gcm_shukkai_runs/climate_gcm_canon8.npz"
    if not npz.exists():
        return
    with np.load(npz) as z:
        land = z["land"].astype(bool)
        lat, lon = z["lat"], z["lon"]
        pm = np.asarray(z["Pm"], dtype=float)
        days = float(z["days_per_year"])
    ann = pm.sum(axis=0) * (365.2422 / days)  # 地球年換算
    fig, ax = plt.subplots(figsize=(11, 5.4))
    levels = [0, 100, 250, 400, 600, 900, 1300, 1800, 2500, 4000]
    cmap = plt.get_cmap("YlGnBu")
    shown = np.where(land, ann, np.nan)
    im = ax.imshow(shown, cmap=cmap, norm=BoundaryNorm(levels, cmap.N),
                   extent=[lon.min(), lon.max(), lat.min(), lat.max()],
                   aspect="auto", interpolation="nearest")
    for name, la, lo in (("ルティア", 2.5, -73), ("デーレ", 17, -70),
                         ("ウィル", 22, -120), ("シャンテリャ", 27, -32)):
        ax.annotate(name, (lo, la), fontproperties=FONT, fontsize=9, color="#14304a",
                    ha="center", bbox={"fc": "white", "ec": "#2a6f4b", "lw": .5,
                                       "alpha": .85, "boxstyle": "round,pad=0.18"})
    cbar = fig.colorbar(im, ax=ax, fraction=0.024, pad=0.01)
    cbar.set_label("mm/年（地球年換算）", fontproperties=FONT, fontsize=9)
    jp(ax, "採用した降水 — 8°C確定構成のGCM創発値（690mm拘束を廃止）")
    ax.set_xticks([-180, -90, 0, 90, 180]); ax.set_yticks([-60, -30, 0, 30, 60])
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "p23_canon8_precip.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def figure_ocean_currents():
    """風から推定した沿岸湧昇（寒流傾向）とデーレ周辺のクローズアップ."""
    npz = ROOT / "outputs/ocean_currents/currents_canon8.npz"
    if not npz.exists():
        return
    with np.load(npz) as z:
        up = z["upwelling"]
        ex, ey = z["ekman_x"], z["ekman_y"]
        land = z["land"].astype(bool)
        lat, lon = z["lat"], z["lon"]
    from scipy.ndimage import binary_dilation
    coastal = (~land) & binary_dilation(land, iterations=2)
    shown = np.where(coastal, up, np.nan)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8),
                             gridspec_kw={"width_ratios": [1.7, 1]})
    vmax = 2.5
    for ax, box, title in ((axes[0], None, "沿岸湧昇指数（青=寒流傾向 / 赤=暖流傾向）"),
                           (axes[1], (-90, -48, 4, 34), "デーレ周辺のクローズアップ")):
        im = ax.imshow(shown, cmap="RdBu", vmin=-vmax, vmax=vmax,
                       extent=[lon.min(), lon.max(), lat.min(), lat.max()],
                       aspect="auto", interpolation="nearest")
        base = np.where(land, 0.6, np.nan)
        ax.imshow(base, cmap=ListedColormap(["#d8d5cc"]),
                  extent=[lon.min(), lon.max(), lat.min(), lat.max()],
                  aspect="auto", interpolation="nearest", zorder=0)
        if box:
            ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3])
            # デーレ周辺の注記
            for name, la, lo, col in (("デーレ北岸\n（湧昇favorable）", 26, -74, "#0a3d7a"),
                                      ("デーレ東岸\n（沈降favorable）", 14, -62, "#8a1c14"),
                                      ("ルティア方面", 8, -74, "#14401f")):
                ax.annotate(name, (lo, la), fontproperties=FONT, fontsize=9,
                            color=col, ha="center",
                            bbox={"fc": "white", "ec": col, "lw": .6, "alpha": .9,
                                  "boxstyle": "round,pad=0.2"})
            # エクマン流のベクトル（間引き）
            step = 3
            yy, xx = np.mgrid[0:land.shape[0]:step, 0:land.shape[1]:step]
            sel = (~land)[yy, xx]
            ax.quiver(lon[xx][sel], lat[yy][sel], ex[yy, xx][sel], ey[yy, xx][sel],
                      color="#333", scale=60, width=0.004, alpha=0.6)
        jp(ax, title)
        ax.tick_params(labelsize=8)
    cbar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cbar.set_label("沖向きエクマン輸送 m²/s", fontproperties=FONT, fontsize=9)
    fig.savefig(FIG / "p23_ocean_currents.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def figure_hydrography():
    """抽出した河川・湖と、トルエ盆地."""
    with np.load(ROOT / "outputs/hydrography/hydrography.npz") as z:
        river = np.asarray(z["river_mask"]).astype(bool)
        lake = np.asarray(z["lake_id"]).astype(np.int16)
        land = np.asarray(z["land"]).astype(bool)
        lat, lon = np.asarray(z["lat"]), np.asarray(z["lon"])
    fig, ax = plt.subplots(figsize=(11, 5.2))
    canvas = np.zeros(land.shape)
    canvas[land] = 1.0
    ax.imshow(canvas, cmap=ListedColormap(["#dce6ef", "#e8e6dd"]),
              extent=[lon.min(), lon.max(), lat.min(), lat.max()],
              aspect="auto", interpolation="nearest")
    overlay = np.full(land.shape, np.nan)
    overlay[river] = 0
    overlay[lake > 0] = 1
    ax.imshow(overlay, cmap=ListedColormap(["#2a78d6", "#0f3d6b"]),
              norm=BoundaryNorm([-0.5, 0.5, 1.5], 2),
              extent=[lon.min(), lon.max(), lat.min(), lat.max()],
              aspect="auto", interpolation="nearest")
    ax.add_patch(plt.Rectangle((-96, 49), 6.5, 6, fill=False, ec="#c22f23", lw=1.6))
    ax.annotate("トルエ大湖", (-89, 55.5), fontproperties=FONT, fontsize=10, color="#c22f23")
    jp(ax, "原典の淡水図から抽出した水系（河川130本・総延長73,084km / 湖7つ）")
    ax.set_xticks([-180, -90, 0, 90, 180]); ax.set_yticks([-60, -30, 0, 30, 60])
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "p23_hydrography.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def figure_torue_basin():
    """トルエ盆地の集水域・窪地・描かれた湖."""
    path = ROOT / "outputs/torue_lake/basin_earth_defaults_T21.npz"
    if not path.exists():
        return
    with np.load(path) as z:
        catchment = np.asarray(z["catchment"]).astype(bool)
        depression = np.asarray(z["depression"]).astype(bool)
        drawn = np.asarray(z["drawn_lake"]).astype(bool)
        elev = np.asarray(z["elev"], dtype=float)
        lat, lon = np.asarray(z["lat"]), np.asarray(z["lon"])
    rows = (lat >= 38) & (lat <= 66)
    cols = (lon >= -132) & (lon <= -60)
    sub = np.ix_(rows, cols)
    extent = [lon[cols].min(), lon[cols].max(), lat[rows].min(), lat[rows].max()]
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ax.imshow(elev[sub], cmap="terrain", vmin=0, vmax=2500,
              extent=extent, aspect="auto", interpolation="nearest")
    # 塗りを重ねると地形色と混ざって凡例と食い違うので、境界を輪郭線で描く
    grid_lon, grid_lat = np.meshgrid(lon[cols], lat[rows])
    for mask, colour, width, label in (
            (catchment[sub], "#c22f23", 2.2, "集水域 1,181,570 km²"),
            (depression[sub], "#ffffff", 1.8, "窪地（器）267,674 km²"),
            (drawn[sub], "#0b2d4d", 1.6, "描かれた湖 106,153 km²")):
        ax.contour(grid_lon, grid_lat, mask.astype(float), levels=[0.5],
                   colors=[colour], linewidths=width)
        ax.plot([], [], "-", color=colour, lw=width, label=label)
    overlay = np.full(drawn[sub].shape, np.nan)
    overlay[drawn[sub]] = 0
    ax.imshow(overlay, cmap=ListedColormap(["#0b2d4d"]), alpha=0.75,
              extent=extent, aspect="auto", interpolation="nearest")
    ax.legend(prop=FONT, fontsize=9, loc="lower left", framealpha=.9)
    jp(ax, "トルエ盆地 — 集水域と窪地（あふれ出し標高 300.4 m・開口部は北向き）",
       "経度", "緯度")
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "p23_torue_basin.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def figure_zonal_and_scan():
    """帯状気温の比較と CO2 スキャンの軌跡."""
    # 8°C確定構成があればそれを主役にする（同じ全球平均でのML vs 実物理）
    canon = ROOT / "outputs/gcm_shukkai_runs/score_canon8.json"
    score = canon if canon.exists() else ROOT / "outputs/gcm_shukkai_runs/score_earth_defaults_T21.json"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    if score.exists():
        data = json.loads(score.read_text(encoding="utf-8"))
        bands = data["zonal_land"]
        centres = [(b["lat_band"][0] + b["lat_band"][1]) / 2 for b in bands]
        gcm_label = ("GCM 実物理（全球8°C・flux1252）" if score == canon
                     else "GCM対照（15.5°C）")
        axes[0].plot([b["ml_t_ann_c"] for b in bands], centres, "-o", ms=4,
                     color="#2a78d6", label="公式ML図（一様に8°C）")
        axes[0].plot([b["gcm_t_ann_c"] for b in bands], centres, "-s", ms=4,
                     color="#d7301f", label=gcm_label)
        axes[0].axvline(0, color="#999", lw=0.8)
        axes[0].axhspan(7, 27, color="#2c6e3f", alpha=0.07)
        axes[0].annotate("デーレ帯", (28, 15), fontproperties=FONT, fontsize=8, color="#2c6e3f")
        axes[0].legend(prop=FONT, fontsize=9, loc="upper left")
        jp(axes[0], "同じ全球平均8°Cでも緯度分布は全く違う", "気温 [°C]", "緯度")
        axes[0].grid(alpha=.25)

    scan = {}
    for tag, path in (("0.01 bar (1%)", "worldsmith_full_T21_co2_0.01bar"),
                      ("0.03 bar (3%)", "worldsmith_full_T21_co2_0.03bar"),
                      ("0.10 bar (10%)", "worldsmith_full_T21_co2_0.1bar")):
        candidate = ROOT / "outputs/gcm_shukkai_runs" / f"{path}.json"
        if candidate.exists():
            payload = json.loads(candidate.read_text(encoding="utf-8"))
            series = [e.get("tas_c") for e in payload.get("annual_series", []) if "tas_c" in e]
            if series:
                scan[tag] = series
    canon = ROOT / "outputs/gcm_shukkai_runs/worldsmith_full_T21.json"
    if canon.exists():
        payload = json.loads(canon.read_text(encoding="utf-8"))
        series = [e.get("tas_c") for e in payload.get("annual_series", []) if "tas_c" in e]
        if series:
            scan["400 ppm（正典）"] = series
    for tag, series in scan.items():
        axes[1].plot(range(1, len(series) + 1), series, "-", lw=1.8, label=tag)
    axes[1].axhline(8.0, color="#2c6e3f", ls="--", lw=1.2)
    axes[1].annotate("目標 8.0°C", (1, 8.6), fontproperties=FONT, fontsize=9, color="#2c6e3f")
    axes[1].legend(prop=FONT, fontsize=9)
    jp(axes[1], "CO2 を変えたときの全球平均気温の推移", "積分年", "全球平均気温 [°C]")
    axes[1].grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(FIG / "p23_zonal_and_scan.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    figure_climate_pair()
    figure_precip_pair()
    figure_anecumene()
    figure_canon8_anecumene()
    figure_ocean_currents()
    figure_hydrography()
    figure_torue_basin()
    figure_zonal_and_scan()
    print(json.dumps({"written": sorted(p.name for p in FIG.glob("p23_*.png"))},
                     ensure_ascii=True, indent=1))


if __name__ == "__main__":
    main()
