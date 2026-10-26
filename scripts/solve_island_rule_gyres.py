"""島の規則つき Stommel 解 — 海盆間の貫流を許す（2026-07-24）.

ユーザーの問い（2026-07-24）:
> セクエンロ狭海からデラドゥア狭海に向けた寒流は発生しない……？
> でもこの場合って適用域みたいなのの定義が必要ですか？場合によっては結論ありきになりそう。

**適用域の定義は要らない。位相幾何が自動で決める。**

流線関数の定式化では ψ は陸の各境界で一定でなければならない。ゲージの自由度は1つしか
ないので、**ψ=0 と置けるのは基準の1陸塊だけ**で、**残りの分離した陸塊はすべて未知定数**
になる。人が「ここは貫流だ」と選ぶ箇所は存在しない。

各島に1本ずつ加える式（Godfrey の島の規則の摩擦版）は、島の周りの周回積分:

    r ∮ (∂ψ/∂n) dl = (1/ρH) ∮ τ·t̂ dl = (1/ρH) ∫∫_island curl_z(τ) dA

左辺＝島に働く摩擦のトルク、右辺＝風のトルク（Stokes の定理で島の面積積分に変換）。
圧力項は単価であれば周回積分で消え、コリオリ項は境界で流れが接線方向なので消える。

**検証**: 地球に流せば、誰も指示しなくてもオーストラリア＋東南アジア島嶼が別陸塊なので
インドネシア通過流が、南極大陸が別陸塊なので南極周極流が自動的に出るはず。

実行:
  wsl ... python scripts/solve_island_rule_gyres.py --run-dir /opt/gcm/runs/earth_minimal_T42 --label earth --omega-earth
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
DEPTH = 4000.0
BOUNDARY_LAYER_KM = 400.0


def label_landmasses(land: np.ndarray) -> tuple[np.ndarray, int]:
    """経度周期を考慮して陸塊に番号を振る."""
    from scipy.ndimage import label as cc_label

    comp, _ = cc_label(land)
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        while parent.get(x, x) != x:
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # 経度の端をつなぐ
    for i in range(land.shape[0]):
        a, b = comp[i, 0], comp[i, -1]
        if a > 0 and b > 0:
            union(int(a), int(b))
    remap: dict[int, int] = {}
    out = np.zeros_like(comp)
    nxt = 1
    for i in range(land.shape[0]):
        for j in range(land.shape[1]):
            if comp[i, j] > 0:
                root = find(int(comp[i, j]))
                if root not in remap:
                    remap[root] = nxt
                    nxt += 1
                out[i, j] = remap[root]
    return out, nxt - 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Stommel gyres with Godfrey island rule")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--last-years", type=int, default=20)
    parser.add_argument("--omega-earth", action="store_true")
    parser.add_argument("--block-box", nargs=4, type=float, default=None,
                        metavar=("LON_MIN", "LON_MAX", "LAT_MIN", "LAT_MAX"),
                        help="この矩形の海を陸で塞ぐ（**偽陽性テスト用**）。"
                             "通路を塞げば貫流は消えるはず。消えなければ手法の人工物")
    parser.add_argument("--min-island-cells", type=int, default=8,
                        help="この大きさ未満の陸塊は基準陸塊に併合する（未知数を無駄に増やさない）。"
                             "**貫流を左右する大きな島は必ず含まれる**ので結論に影響しない")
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
    blocked_cells = 0
    if args.block_box:
        lo_min, lo_max, la_min, la_max = args.block_box
        lat2 = np.broadcast_to(glat[:, None], land.shape)
        lon2 = np.broadcast_to(glon[None, :], land.shape)
        box = (lon2 >= lo_min) & (lon2 <= lo_max) & (lat2 >= la_min) & (lat2 <= la_max)
        blocked_cells = int((box & ~land).sum())
        land = land | box
    ocean = ~land
    rows, cols = land.shape

    dlon = np.radians(abs(glon[1] - glon[0]))
    dlat = np.radians(abs(glat[1] - glat[0]))
    coslat = np.cos(np.radians(glat))
    coslat = np.where(np.abs(coslat) < 0.05, 0.05, coslat)
    dx = radius * coslat * dlon
    dy = radius * dlat
    cell_area = dx[:, None] * dy * np.ones_like(land, dtype=float)

    # 周期中心差分で curl（経度端の偽強制力を避ける）
    dtauy_dx = (np.roll(ty1, -1, axis=1) - np.roll(ty1, 1, axis=1)) / (2.0 * dx[:, None])
    dtaux_dy = np.gradient(tx1, axis=0) / (-dy)
    curl_tau = dtauy_dx - dtaux_dy
    forcing = curl_tau / (RHO * DEPTH)

    beta = 2.0 * omega * coslat / radius
    beta_ref = float(np.interp(35.0, glat[::-1], beta[::-1]))
    r_fric = beta_ref * BOUNDARY_LAYER_KM * 1000.0

    # --- 陸塊の番号づけ（位相だけで決まる。人が選ぶ余地なし） ---
    masses, n_masses = label_landmasses(land)
    sizes = {k: int((masses == k).sum()) for k in range(1, n_masses + 1)}
    reference = max(sizes, key=sizes.get)          # 最大陸塊を ψ=0 の基準にする
    islands = [k for k, s in sizes.items()
               if k != reference and s >= args.min_island_cells]
    island_index = {k: i for i, k in enumerate(islands)}
    n_islands = len(islands)

    # 小さすぎる陸塊は基準に併合（未知数削減。貫流を決める大島は残る）
    psi_land_is_ref = np.zeros(land.shape, dtype=bool)
    for k, s in sizes.items():
        if k == reference or s < args.min_island_cells:
            psi_land_is_ref |= (masses == k)

    ocean_cells = np.argwhere(ocean)
    index = -np.ones(land.shape, dtype=np.int64)
    for n, (i, j) in enumerate(ocean_cells):
        index[i, j] = n
    n_ocean = len(ocean_cells)
    n_unknown = n_ocean + n_islands

    A = lil_matrix((n_unknown, n_unknown))
    b = np.zeros(n_unknown)

    def land_column(i: int, j: int):
        """陸セルの ψ が未知数なら (列番号) を、基準(0)なら None を返す."""
        if psi_land_is_ref[i, j]:
            return None
        k = int(masses[i, j])
        return n_ocean + island_index[k] if k in island_index else None

    # --- 海洋セルの PDE ---
    for n, (i, j) in enumerate(ocean_cells):
        hx = dx[i]
        A[n, n] += -2.0 * r_fric / hx**2 - 2.0 * r_fric / dy**2
        for dj, sign in ((1, +1), (-1, -1)):
            jj = (j + dj) % cols
            coef = r_fric / hx**2 + beta[i] * sign / (2.0 * hx)
            if ocean[i, jj]:
                A[n, index[i, jj]] += coef
            else:
                col = land_column(i, jj)
                if col is not None:
                    A[n, col] += coef
        for di in (-1, 1):
            ii = i + di
            if not (0 <= ii < rows):
                continue
            coef = r_fric / dy**2
            if ocean[ii, j]:
                A[n, index[ii, j]] += coef
            else:
                col = land_column(ii, j)
                if col is not None:
                    A[n, col] += coef
        b[n] = forcing[i, j]

    # --- 島ごとの周回積分（島の規則） ---
    # r * Σ_faces (ψ_ocean − C_k)/h * L = (1/ρH) * ΣΣ_island curl(τ) dA
    for k in islands:
        row = n_ocean + island_index[k]
        island_mask = masses == k
        rhs = float((curl_tau[island_mask] * cell_area[island_mask]).sum()) / (RHO * DEPTH)
        for i, j in np.argwhere(island_mask):
            for dj in (-1, 1):
                jj = (j + dj) % cols
                if ocean[i, jj]:
                    h, length = dx[i], dy
                    A[row, index[i, jj]] += r_fric * length / h
                    A[row, n_ocean + island_index[k]] -= r_fric * length / h
            for di in (-1, 1):
                ii = i + di
                if 0 <= ii < rows and ocean[ii, j]:
                    h, length = dy, dx[i]
                    A[row, index[ii, j]] += r_fric * length / h
                    A[row, n_ocean + island_index[k]] -= r_fric * length / h
        b[row] = rhs

    solution = spsolve(csr_matrix(A), b)
    psi = np.full(land.shape, np.nan)
    for n, (i, j) in enumerate(ocean_cells):
        psi[i, j] = solution[n]
    island_psi = {int(k): float(solution[n_ocean + island_index[k]]) for k in islands}

    # 流れ
    filled = np.where(ocean, np.nan_to_num(psi), 0.0)
    for k in islands:   # 島の ψ を陸セルにも入れて差分が正しく出るように
        filled[masses == k] = island_psi[k]
    u = np.full(land.shape, np.nan)
    v = np.full(land.shape, np.nan)
    for i in range(rows):
        for j in range(cols):
            if not ocean[i, j]:
                continue
            jm, jp = (j - 1) % cols, (j + 1) % cols
            v[i, j] = (filled[i, jp] - filled[i, jm]) / (2.0 * dx[i])
            im, ip = max(i - 1, 0), min(i + 1, rows - 1)
            u[i, j] = -(filled[im, j] - filled[ip, j]) / (2.0 * dy)

    out_dir = ROOT / "outputs" / "ocean_currents"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"islandrule_{args.label}.npz",
                        psi=psi, u=u, v=v, land=land, masses=masses,
                        lat=glat, lon=glon, r_fric=r_fric)

    # 島ごとの貫流量（ψ の差が海盆間の正味輸送 Sv 相当）
    throughflow = sorted(
        ({"landmass_id": k, "cells": sizes[k], "psi": round(island_psi[k], 4),
          "transport_Sv_like": round(island_psi[k] / 1e6, 3)}
         for k in islands), key=lambda z: -abs(z["psi"]))

    summary = {
        "status": "stommel_with_godfrey_island_rule",
        "label": args.label,
        "method": (
            "ψ は各陸塊で定数。基準の1陸塊だけ ψ=0 と置け、残りは未知数。"
            "各島に周回積分 r∮(∂ψ/∂n)dl = (1/ρH)∫∫curl(τ)dA を1本ずつ課して連立で解く。"
            "**適用箇所を人が選ぶ余地はなく、位相幾何が自動で決める**"
        ),
        "blocked_box": args.block_box,
        "blocked_ocean_cells": blocked_cells,
        "landmasses_total": n_masses,
        "islands_with_unknown_psi": n_islands,
        "reference_landmass_cells": sizes[reference],
        "min_island_cells": args.min_island_cells,
        "throughflow_by_island": throughflow[:20],
        "caveats": [
            "バロトロピック・一定深さ・線形摩擦。貫流量の絶対値は目安",
            "深層の熱塩循環は含まない（海底地形が要る領域）",
            "小さすぎる陸塊は基準に併合している（貫流を左右する大島は含まれる）",
        ],
    }
    (out_dir / f"islandrule_{args.label}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in
                      ("label", "landmasses_total", "islands_with_unknown_psi",
                       "throughflow_by_island")}, ensure_ascii=True, indent=2)[:2000])


if __name__ == "__main__":
    main()
