"""Stommel の渦度方程式を解いて**閉じた**風成環流を出す（2026-07-24）.

ユーザー指摘（2026-07-24）:
> 海流、うまいこと回ってなくないですか？

**正しい。** `estimate_wind_driven_gyres.py` の Sverdrup 平衡は環流の**内部**しか解かない。
実際の環流は「ゆっくりした内部の流れ」と「西岸を高速で戻る狭い境界流（湾流）」で閉じるが、
**西岸境界流は摩擦境界層なので Sverdrup 理論には含まれない**。だから矢印が帯状になり、
回って戻る部分が欠けていた。

ここでは摩擦項を入れた**Stommel モデル**を数値的に解く:

    r·∇²ψ + β·∂ψ/∂x = curl_z(τ)/(ρH)      （海域内）
    ψ = 0                                   （陸の境界）

β項が1階微分なので**西側にだけ薄い境界層**ができ（西岸強化）、環流が閉じる。
境界層の幅は δ = r/β。1°格子で数セルに見えるよう r を選ぶ。

**海底地形は使わない**（H は一定）。必要なのは風応力と海岸線だけ。

実行:
  wsl ... python scripts/solve_stommel_gyres.py --run-dir /opt/gcm/runs/earth_minimal_T42 --label earth --omega-earth
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not ROOT.exists():
    ROOT = Path("/mnt/e/WORKSPACE/derle-climate")
sys.path.insert(0, str(ROOT / "03_gcm_track"))

EARTH_RADIUS = 6.371e6
OMEGA_EARTH = 7.2921159e-5
SHUKKAI_ROT_DAYS = 1.186241
RHO = 1025.0
DEPTH = 4000.0            # 一定の等価深さ[m]（海底地形は使わない）
BOUNDARY_LAYER_KM = 400.0  # 西岸境界層の目標幅（1°格子で数セルに見える値）


def main() -> None:
    parser = argparse.ArgumentParser(description="Stommel gyre solve (closed circulation)")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--last-years", type=int, default=20)
    parser.add_argument("--omega-earth", action="store_true")
    args = parser.parse_args()

    from netCDF4 import Dataset
    from scipy.sparse import lil_matrix, csr_matrix
    from scipy.sparse.linalg import spsolve
    from score_gcm_earth import regrid_to_1deg, run_outputs

    omega = OMEGA_EARTH if args.omega_earth else OMEGA_EARTH / SHUKKAI_ROT_DAYS
    radius = EARTH_RADIUS if args.omega_earth else EARTH_RADIUS * 1.048879429

    files = run_outputs(Path(args.run_dir))[-args.last_years:]
    taux, tauy = [], []
    for path in files:
        with Dataset(path) as ds:
            lat = np.asarray(ds.variables["lat"][:], dtype=float)
            lon = np.asarray(ds.variables["lon"][:], dtype=float)
            taux.append(np.asarray(ds.variables["tauu"][:], dtype=float))
            tauy.append(np.asarray(ds.variables["tauv"][:], dtype=float))
    tx1, glat, glon = regrid_to_1deg(np.mean(taux, axis=0).mean(axis=0), lat, lon)
    ty1, _, _ = regrid_to_1deg(np.mean(tauy, axis=0).mean(axis=0), lat, lon)

    if args.label.startswith("earth"):
        land = np.asarray(np.load(ROOT / "data/processed/earth_geography_1deg.npz")["land"]).astype(bool)
    else:
        land = np.asarray(np.load(ROOT / "outputs/v11_shukkai/climate_model_v11.npz")["land"]).astype(bool)
    ocean = ~land
    rows, cols = land.shape

    # 緯度経度の格子間隔[m]
    dlon = np.radians(abs(glon[1] - glon[0]))
    dlat = np.radians(abs(glat[1] - glat[0]))
    coslat = np.cos(np.radians(glat))
    coslat = np.where(np.abs(coslat) < 0.05, 0.05, coslat)  # 極での特異点回避
    dx = radius * coslat * dlon          # 各緯度の東西幅
    dy = radius * dlat                    # 南北幅（一定）

    # 風応力の回転 curl_z(τ)
    # **経度方向は周期境界にする**。np.gradient は端で片側差分になり、経度±180°に
    # 偽の強制力を作る（2026-07-24に作者が図の東西端の異常から指摘。実際にバグだった）。
    # np.roll による中心差分なら地球一周が正しくつながる。
    dtauy_dx = (np.roll(ty1, -1, axis=1) - np.roll(ty1, 1, axis=1)) / (2.0 * dx[:, None])
    # 緯度方向は端が極なので周期ではない。np.gradient の片側差分でよい
    dtaux_dy = np.gradient(tx1, axis=0) / (-dy)   # 行は北→南なので符号反転
    curl_tau = dtauy_dx - dtaux_dy
    forcing = curl_tau / (RHO * DEPTH)

    beta = 2.0 * omega * coslat / radius
    # 摩擦係数 r は境界層幅 δ=r/β から決める（中緯度のβで代表）
    beta_ref = float(np.interp(35.0, glat[::-1], beta[::-1]))
    r_fric = beta_ref * BOUNDARY_LAYER_KM * 1000.0

    # 海洋セルに通し番号
    index = -np.ones(land.shape, dtype=np.int64)
    ocean_cells = np.argwhere(ocean)
    for n, (i, j) in enumerate(ocean_cells):
        index[i, j] = n
    n_unknown = len(ocean_cells)

    A = lil_matrix((n_unknown, n_unknown))
    b = np.zeros(n_unknown)

    for n, (i, j) in enumerate(ocean_cells):
        hx = dx[i]
        # r∇²ψ + β ∂ψ/∂x = forcing
        # ∇²ψ ≈ (ψ_E - 2ψ + ψ_W)/hx² + (ψ_N - 2ψ + ψ_S)/dy²
        diag = -2.0 * r_fric / hx**2 - 2.0 * r_fric / dy**2
        A[n, n] = diag
        for dj, sign in ((1, +1), (-1, -1)):   # 東(+1)/西(-1)
            jj = (j + dj) % cols
            coef_lap = r_fric / hx**2
            coef_beta = beta[i] * sign / (2.0 * hx)   # 中心差分 ∂ψ/∂x
            if ocean[i, jj]:
                A[n, index[i, jj]] += coef_lap + coef_beta
            # 陸なら ψ=0 なので寄与なし
        for di in (-1, 1):                      # 北(-1: 行が減る)/南(+1)
            ii = i + di
            if 0 <= ii < rows and ocean[ii, j]:
                A[n, index[ii, j]] += r_fric / dy**2
        b[n] = forcing[i, j]

    psi_flat = spsolve(csr_matrix(A), b)
    psi = np.full(land.shape, np.nan)
    for n, (i, j) in enumerate(ocean_cells):
        psi[i, j] = psi_flat[n]

    # 流れ U=-∂ψ/∂y, V=∂ψ/∂x（体積輸送 m^2/s 相当）
    u = np.full(land.shape, np.nan)
    v = np.full(land.shape, np.nan)
    filled = np.where(ocean, np.nan_to_num(psi), 0.0)
    for i in range(rows):
        for j in range(cols):
            if not ocean[i, j]:
                continue
            jm, jp = (j - 1) % cols, (j + 1) % cols
            v[i, j] = (filled[i, jp] - filled[i, jm]) / (2.0 * dx[i])
            im, ip = max(i - 1, 0), min(i + 1, rows - 1)
            # 行は北→南なので y の増加は行の減少
            u[i, j] = -(filled[im, j] - filled[ip, j]) / (2.0 * dy)

    out_dir = ROOT / "outputs" / "ocean_currents"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"stommel_{args.label}.npz",
                        psi=psi, u=u, v=v, land=land, lat=glat, lon=glon,
                        r_fric=r_fric, boundary_layer_km=BOUNDARY_LAYER_KM)

    # 西岸境界流の検出: 西側が陸のセルで |v| が大きいところ
    west_coast = ocean & np.roll(land, 1, axis=1)
    strong = west_coast & (np.abs(v) > np.nanpercentile(np.abs(v[west_coast]), 85))
    lat2 = np.broadcast_to(glat[:, None], land.shape)
    lon2 = np.broadcast_to(glon[None, :], land.shape)
    from scipy.ndimage import label as cc_label
    comp, ncomp = cc_label(strong)
    wbc = []
    for k in range(1, ncomp + 1):
        m = comp == k
        if m.sum() < 2:
            continue
        la = float(np.mean(lat2[m]))
        vm = float(np.nanmean(v[m]))
        poleward = (vm > 0 and la > 0) or (vm < 0 and la < 0)
        wbc.append({"lat": round(la, 1), "lon": round(float(np.mean(lon2[m])), 1),
                    "cells": int(m.sum()), "v": round(vm, 3),
                    "type": "暖流（極向き）" if poleward else "寒流（赤道向き）"})
    wbc.sort(key=lambda z: -abs(z["v"]))

    summary = {
        "status": "stommel_closed_gyres",
        "label": args.label,
        "method": (
            "Stommel の渦度方程式 r∇²ψ + β∂ψ/∂x = curl(τ)/(ρH) を海域で数値求解（ψ=0 on land）。"
            "β項が1階なので西岸にだけ薄い境界層ができ、**環流が閉じる**。海底地形は使わない"
        ),
        "friction_r_per_s": r_fric,
        "boundary_layer_km": BOUNDARY_LAYER_KM,
        "western_boundary_currents": wbc[:15],
        "caveats": [
            "バロトロピック・一定深さ・線形摩擦の古典モデル。流速の絶対値は目安",
            "1°格子なので境界流の幅は最低でも数セルに広がる（実際はもっと狭い）",
            "熱塩循環・深層流は含まない（海底地形が要る領域）",
        ],
    }
    (out_dir / f"stommel_{args.label}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"label": args.label, "r": r_fric,
                      "wbc": wbc[:10]}, ensure_ascii=True, indent=2)[:2200])


if __name__ == "__main__":
    main()
