"""トルエ大湖の可否判定 — 閉盆地の定常湖モデル（2026-07-23）.

ユーザー提示（2026-07-23）:
> でっかい湖はトルエ大湖でしょうね。あの大陸は全体が盆地になっているのでデカイ湖が
> 形成されるだろうという予断です。盆地は1方向に開口部がありますが、よりにもよって
> 北向いてるんですよね。大陸全体もかなり北の方にあるのに。
> **つまり降水量次第でトルエ大湖は棄却されうるかと。**

**作者自身が事前に反証可能性を宣言した唯一の対象**なので、水系の中でこれだけは
定量判定に値する（他は作図の産物と判明した。
`reports/HYDROGRAPHIC_PRECIP_DERIVATION_PLAN_2026-07-23.md` の棄却注記）。

## 判定の向き（重要）

**降水量を湖から決めるのではない。** 降水量はGCMが決め、その結果として湖の可否を言う。
順序を逆にすると、棄却されうるという性質そのものを壊す。

## モデル

閉盆地の定常湖は「流域からの流入」と「湖面からの正味蒸発」が釣り合う水位で止まる:

    A_land(h) · R = A_lake(h) · (E_lake − P_lake)          … (1)

- h: 湖面標高。A_lake(h) は盆地の低所のうち h 以下の面積（hypsometry）
- A_land(h) = A_basin − A_lake(h)
- R: 流域陸面の正味流出（GCMの `mrro`、無ければ P − E）
- E_lake: 開水面蒸発。GCMの同緯度帯の海面蒸発を代理に使う（同じモデル内の量）

(1) を h について解く。得られた h* が**鞍部標高（北向き開口部）を超えるなら外洋へ
流出する開放湖**、超えなければ**終端湖**で、その面積が予測面積になる。
R ≤ 0 なら湖は成立しない（＝トルエ大湖は棄却）。

実行:
  python scripts/evaluate_torue_lake.py --gcm-npz outputs/gcm_shukkai_runs/climate_gcm_worldsmith_full_T21.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GEO = ROOT / "data" / "processed" / "shukkai_geography_05deg_ai.npz"
HYDRO = ROOT / "outputs" / "hydrography" / "hydrography.npz"
OUT_DIR = ROOT / "outputs" / "torue_lake"

# 抽出された最大湖（id 7）。`outputs/hydrography/summary.json` より
DRAWN_LAKE_ID = 7
DRAWN_AREA_KM2 = 106153.4


def cell_area_km2(lat_deg: np.ndarray, grid_deg: float) -> np.ndarray:
    return (grid_deg * 110.574) * (grid_deg * 111.320 * np.cos(np.radians(lat_deg)))


NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def priority_flood(elevation: np.ndarray, ocean: np.ndarray) -> np.ndarray:
    """窪地を埋めて、全陸セルが海へ下る経路を持つようにする（Priority-Flood法）.

    D8 の流向は窪地があると行き止まりになるので、先に埋める。埋めた高さは
    「あふれ出す水位」なので、閉盆地の判定にも使える（元標高との差が水深）。
    """
    import heapq

    rows, cols = elevation.shape
    filled = np.where(ocean, -np.inf, np.inf)
    visited = np.zeros(elevation.shape, dtype=bool)
    heap: list[tuple[float, int, int]] = []
    # 海に隣接する陸セルから開始
    for row in range(rows):
        for col in range(cols):
            if ocean[row, col]:
                continue
            for d_row, d_col in NEIGHBOURS:
                r, c = row + d_row, (col + d_col) % cols
                if 0 <= r < rows and ocean[r, c]:
                    heapq.heappush(heap, (float(elevation[row, col]), row, col))
                    visited[row, col] = True
                    filled[row, col] = float(elevation[row, col])
                    break
    while heap:
        level, row, col = heapq.heappop(heap)
        for d_row, d_col in NEIGHBOURS:
            r, c = row + d_row, (col + d_col) % cols
            if not (0 <= r < rows) or visited[r, c] or ocean[r, c]:
                continue
            visited[r, c] = True
            filled[r, c] = max(float(elevation[r, c]), level)
            heapq.heappush(heap, (filled[r, c], r, c))
    filled[ocean] = -np.inf
    return filled


def d8_catchment(filled: np.ndarray, ocean: np.ndarray, target: np.ndarray) -> np.ndarray:
    """埋めたDEM上の最急降下で、target に流れ着く陸セル（集水域）を返す."""
    rows, cols = filled.shape
    next_row = np.full(filled.shape, -1, dtype=np.int32)
    next_col = np.full(filled.shape, -1, dtype=np.int32)
    for row in range(rows):
        for col in range(cols):
            if ocean[row, col]:
                continue
            best, best_rc = 0.0, None
            for d_row, d_col in NEIGHBOURS:
                r, c = row + d_row, (col + d_col) % cols
                if not (0 <= r < rows):
                    continue
                drop = filled[row, col] - (filled[r, c] if not ocean[r, c] else -1e9)
                distance = np.hypot(d_row, d_col)
                if drop / distance > best:
                    best, best_rc = drop / distance, (r, c)
            if best_rc is not None:
                next_row[row, col], next_col[row, col] = best_rc

    in_catchment = target.copy()
    # 各セルから下流をたどり、target に達するかを記憶化して判定
    state = np.zeros(filled.shape, dtype=np.int8)  # 0=未判定 1=到達 2=非到達
    state[target] = 1
    state[ocean] = 2
    for row in range(rows):
        for col in range(cols):
            if state[row, col] or ocean[row, col]:
                continue
            path = []
            r, c = row, col
            while state[r, c] == 0:
                path.append((r, c))
                state[r, c] = 3  # 訪問中（循環検出）
                nr, nc = next_row[r, c], next_col[r, c]
                if nr < 0:
                    state[r, c] = 2
                    break
                if state[nr, nc] == 3:  # 循環＝行き止まり
                    state[r, c] = 2
                    break
                r, c = nr, nc
            result = state[r, c] if state[r, c] in (1, 2) else 2
            for pr, pc in path:
                state[pr, pc] = result
    in_catchment |= state == 1
    return in_catchment & ~ocean


def steady_lake_area_km2(total_basin_km2: float, runoff_mm: float, net_lake_loss_mm: float) -> float:
    """閉盆地の定常湖面積。A_lake·(E−P) = (A_total − A_lake)·R を解いたもの."""
    return total_basin_km2 * runoff_mm / (runoff_mm + net_lake_loss_mm)


def self_test() -> dict[str, object]:
    """**地球のカスピ海で式を検算する**（AGENTS.md「先に地球で検証」）.

    観測値: 流域（湖を含む）3,626,000 km² / 湖面積 371,000 km² /
    流域の正味流出 約92 mm/年（河川流入 約300 km³/年 ÷ 陸域 3,255,000 km²）/
    湖面の正味蒸発 約800 mm/年（蒸発 約1000 − 湖上降水 約200）。
    """
    predicted = steady_lake_area_km2(3_626_000.0, 92.0, 800.0)
    observed = 371_000.0
    return {
        "case": "Caspian Sea",
        "predicted_km2": predicted,
        "observed_km2": observed,
        "relative_error": predicted / observed - 1.0,
        "passes": abs(predicted / observed - 1.0) < 0.10,
        "note": "式そのものの検算。出界での不確かさは入力量（R・E）の誤差が支配する",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Steady-state closed-basin test for the Torue Great Lake")
    parser.add_argument("--gcm-npz", required=True,
                        help="score_gcm_shukkai.py が書いた climate_gcm_*.npz")
    parser.add_argument("--label", default=None)
    args = parser.parse_args()
    label = args.label or Path(args.gcm_npz).stem.replace("climate_gcm_", "")

    from scipy.ndimage import label as cc_label

    with np.load(GEO) as z:
        elevation = np.asarray(z["elev"], dtype=float)
        land = np.asarray(z["land"]).astype(bool)
        geo_lat = np.asarray(z["lat"], dtype=float)
        geo_lon = np.asarray(z["lon"], dtype=float)
    grid_deg = float(abs(geo_lat[1] - geo_lat[0]))

    with np.load(HYDRO) as z:
        lake_id_fine = np.asarray(z["lake_id"]).astype(np.int16)
        hydro_lat = np.asarray(z["lat"], dtype=float)
        hydro_lon = np.asarray(z["lon"], dtype=float)

    # 湖マスクを地形格子（0.5°）へ最近傍で移す
    row_index = np.clip(np.searchsorted(-hydro_lat, -geo_lat), 0, hydro_lat.size - 1)
    col_index = np.clip(np.searchsorted(hydro_lon, geo_lon), 0, hydro_lon.size - 1)
    drawn_lake = (lake_id_fine[np.ix_(row_index, col_index)] == DRAWN_LAKE_ID)
    if not drawn_lake.any():
        raise SystemExit("描かれたトルエ大湖が地形格子に落ちなかった（格子対応を確認）")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- 盆地と集水域の抽出 ---
    # Priority-Flood で窪地を埋め、埋めた高さ−元標高 > 0 の連結領域を「窪地」とする。
    # 窪地のあふれ出し標高（filled の最大値）が北向き開口部の鞍部にあたる。
    # 集水域は埋めたDEM上の D8 最急降下で窪地に流れ着く陸セル。
    lat2d = np.broadcast_to(geo_lat[:, None], land.shape)
    areas = cell_area_km2(lat2d, grid_deg)
    ocean = ~land

    seed = drawn_lake & land
    if not seed.any():
        seed = drawn_lake

    filled = priority_flood(elevation, ocean)
    depth = np.where(land, filled - elevation, 0.0)
    components, _ = cc_label(depth > 1.0)
    depression_ids = set(np.unique(components[seed])) - {0}
    if not depression_ids:
        raise SystemExit("描かれた湖の位置に閉窪地が無い（＝地形が湖を支えない）")
    depression = np.isin(components, list(depression_ids))
    sill_elev = float(filled[depression].max())
    floor_elev = float(elevation[depression].min())

    catchment = d8_catchment(filled, ocean, depression)
    basin_mask = catchment
    basin_area_km2 = float(areas[basin_mask].sum())
    depression_area_km2 = float(areas[depression].sum())

    # hypsometry: 窪地内で標高 h 以下の面積（＝水位 h のときの湖面積）
    hypsometry = []
    for level in np.linspace(floor_elev, sill_elev, 120):
        flooded_area = float(areas[depression & (elevation <= level)].sum())
        hypsometry.append({"level_m": float(level), "lake_area_km2": flooded_area})

    # --- GCM の水収支 ---
    with np.load(args.gcm_npz) as z:
        gcm_lat = np.asarray(z["lat"], dtype=float)
        gcm_lon = np.asarray(z["lon"], dtype=float)
        precip = np.asarray(z["Pm"], dtype=float).sum(axis=0)
        gcm_land = np.asarray(z["land"]).astype(bool)
        evap = np.asarray(z["Em"], dtype=float)
        runoff = np.asarray(z["Rm"], dtype=float)
    evap_annual = evap.sum(axis=0) if evap.size else None
    runoff_annual = runoff.sum(axis=0) if runoff.size else None

    # 盆地マスクを GCM の1°格子へ落とす（面積率で多数決）
    gr = np.clip(np.searchsorted(-geo_lat, -gcm_lat), 0, geo_lat.size - 1)
    gc = np.clip(np.searchsorted(geo_lon, gcm_lon), 0, geo_lon.size - 1)
    basin_1deg = basin_mask[np.ix_(gr, gc)] & gcm_land
    if not basin_1deg.any():
        raise SystemExit("盆地がGCM格子に落ちなかった")

    weights_1deg = np.cos(np.radians(gcm_lat))[:, None] * np.ones(gcm_land.shape)

    def basin_mean(field):
        return float(np.average(field[basin_1deg], weights=weights_1deg[basin_1deg]))

    basin_p = basin_mean(precip)
    basin_e = abs(basin_mean(evap_annual)) if evap_annual is not None else None
    # **主指標は P − E**（定常なら流域の正味流出に等しい）。
    # `mrro` は表面流出のみで地下水経路を含まないため、交差確認としてのみ併記する
    basin_r = (basin_p - basin_e) if basin_e is not None else None
    basin_mrro = abs(basin_mean(runoff_annual)) if runoff_annual is not None else None

    # 湖面蒸発の代理: 同緯度帯（±5°）の海面蒸発
    lake_lat = float(np.average(lat2d[drawn_lake]))
    band = (~gcm_land) & (np.abs(np.broadcast_to(gcm_lat[:, None], gcm_land.shape) - lake_lat) <= 5.0)
    lake_evap = (abs(float(np.average(evap_annual[band], weights=weights_1deg[band])))
                 if evap_annual is not None and band.any() else None)
    lake_precip = (float(np.average(precip[band], weights=weights_1deg[band]))
                   if band.any() else None)

    # --- (1) を解く ---
    verdict: dict[str, object] = {}
    if basin_r is None or lake_evap is None:
        verdict["status"] = "insufficient_fields"
    elif basin_r <= 0.0:
        verdict["status"] = "lake_rejected_no_runoff"
        verdict["reason"] = f"流域の正味流出が {basin_r:.1f} mm/年 で非正。湖は成立しない"
    else:
        net_lake_loss = lake_evap - (lake_precip or 0.0)
        if net_lake_loss <= 0.0:
            verdict["status"] = "lake_overflows"
            verdict["reason"] = "湖面の正味蒸発が非正。湖は際限なく拡大し鞍部から溢れる"
        else:
            # A_lake*(E-P) = (A_basin - A_lake)*R  →  A_lake = A_basin*R/(R + E-P)
            steady_area = steady_lake_area_km2(basin_area_km2, basin_r, net_lake_loss)
            verdict["steady_lake_area_km2"] = steady_area
            verdict["drawn_lake_area_km2"] = DRAWN_AREA_KM2
            verdict["depression_capacity_km2"] = depression_area_km2
            verdict["area_ratio_steady_over_drawn"] = steady_area / DRAWN_AREA_KM2
            level_star = None
            for entry in hypsometry:
                if entry["lake_area_km2"] >= steady_area:
                    level_star = entry["level_m"]
                    break
            verdict["steady_level_m"] = level_star
            verdict["sill_level_m"] = sill_elev
            if steady_area >= depression_area_km2 or level_star is None:
                # 窪地を満杯にしてもまだ流入が勝つ＝鞍部から溢れて外洋へ抜ける
                verdict["status"] = "lake_overflows_to_sea"
                verdict["reason"] = (
                    f"定常湖面積 {steady_area:,.0f} km² が窪地容量 "
                    f"{depression_area_km2:,.0f} km² を超える。北向き開口部（{sill_elev:.0f} m）から流出する"
                )
            else:
                verdict["status"] = "endorheic_lake_sustained"
                verdict["reason"] = (
                    f"定常湖面積 {steady_area:,.0f} km²（水位 {level_star:.0f} m）で釣り合う。"
                    f"鞍部 {sill_elev:.0f} m には届かず終端湖"
                )

    result = {
        "status": "diagnostic_not_official",
        "label": label,
        "question": "GCMの降水場のもとでトルエ大湖は成立するか（作者が反証可能性を宣言した対象）",
        "direction_rule": "降水量を湖から決めない。降水はGCMが決め、結果として湖の可否を言う",
        "basin": {
            "catchment_area_km2": basin_area_km2,
            "depression_area_km2": depression_area_km2,
            "sill_level_m": sill_elev,
            "floor_level_m": floor_elev,
            "lake_centroid_lat": lake_lat,
            "cells_1deg": int(basin_1deg.sum()),
            "method": "Priority-Flood で窪地を埋め、D8最急降下で集水域を画定（0.5°）",
        },
        "water_balance_mm_per_year": {
            "basin_precip": basin_p,
            "basin_evap": basin_e,
            "basin_runoff_P_minus_E": basin_r,
            "basin_surface_runoff_mrro_crosscheck": basin_mrro,
            "lake_surface_evap_proxy": lake_evap,
            "lake_surface_precip_proxy": lake_precip,
            "proxy_note": "湖面蒸発は同緯度±5°の海面蒸発で代用（同一モデル内の量）",
        },
        "verdict": verdict,
        "formula_self_test_on_earth": self_test(),
        "caveats": [
            "0.5°地形での盆地抽出。鞍部標高は格子解像度に敏感",
            "描かれた湖面積106,153km²は作者の作図であり観測ではない",
            "定常仮定。湖が拡大/縮小中なら等式は成立しない",
            "湖面蒸発の代理に海面蒸発を使っている（塩分・深さの差は無視）",
        ],
    }
    np.savez_compressed(OUT_DIR / f"basin_{label}.npz",
                        catchment=basin_mask, depression=depression, drawn_lake=drawn_lake,
                        filled=filled, elev=elevation, lat=geo_lat, lon=geo_lon)
    (OUT_DIR / f"summary_{label}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
