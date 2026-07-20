"""出界地形 → ExoPlaSim 入力（.sra）への変換と、解像度の適合診断（2026-07-21）.

**独立トラック**: 読むのは `data/processed/shukkai_geography_*.npz`（前処理済みの
地形データ）と `outputs/v11_shukkai/climate_model_v11.npz`（海底案ごとの狭海マスク）
だけで、v05→v10→v11 の exec 連鎖には一切触れない。書き込みは `outputs/gcm_shukkai/`
のみ。

本スクリプトの主目的は2つ:

1. **解像度の適合診断（先に答えるべき問い）**: 独立レビューの指摘どおり、ExoPlaSim
   T21（64×32、約5.6°）でデラドゥア狭海が何セル残るかを実測する。**残らないなら
   「海底3案を1案に固定してからGCMへ」という順序自体が無意味**（GCMが解像できない
   差のために固定することになる）。T21/T42/T63 を並べて判定する
2. **入力生成**: PlaSim の surface .sra 形式（地形高度 0129 / 陸海マスク 0172）を
   目標解像度で書き出す

実行（Windows側 Python 3.12 で完結。WSL不要）:
  python 03_gcm_track/export_shukkai_surface.py            # 診断のみ
  python 03_gcm_track/export_shukkai_surface.py --write    # .sra も書き出す
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import label, zoom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PLANETS = {
    "shukkai": {
        "geography": ROOT / "data" / "processed" / "shukkai_geography_1deg_inferred.npz",
        "output": ROOT / "outputs" / "gcm_shukkai",
    },
    # 地球も**同じ経路**で .sra 化する。ExoPlaSim内蔵の地球（観測由来の境界条件15本つき）
    # ではなく、本プロジェクトの地形から作った2本だけを与えることで、出界ランと
    # 境界条件の予算を揃える（独立レビュー2026-07-21の「Earth-minimal」設計）。
    "earth": {
        "geography": ROOT / "data" / "processed" / "earth_geography_1deg.npz",
        "output": ROOT / "outputs" / "gcm_earth_input",
    },
}
OFFICIAL_NPZ = ROOT / "outputs" / "v11_shukkai" / "climate_model_v11.npz"
GRAVITY = 9.80665  # surf_0129 は地位ポテンシャル m²/s² なので標高[m]にこれを掛ける

# PlaSim のスペクトル解像度 → ガウス格子（経度×緯度）
RESOLUTIONS = {
    "T21": (64, 32),
    "T42": (128, 64),
    "T63": (192, 96),
}
SCENARIOS = ("shallow_shelf", "rift_trench", "deep_strait")


def gaussian_latitudes(count: int) -> np.ndarray:
    """ガウス緯度（北→南）。PlaSim の格子に合わせる."""
    nodes, _ = np.polynomial.legendre.leggauss(count)
    return np.degrees(np.arcsin(nodes))[::-1]


def regrid_to_gaussian(field: np.ndarray, src_lat: np.ndarray, src_lon: np.ndarray,
                       width: int, height: int, order: int) -> np.ndarray:
    """1°等間隔格子 → ガウス格子。経度は等間隔なので zoom、緯度は補間で合わせる."""
    target_lat = gaussian_latitudes(height)
    target_lon = np.linspace(0.0, 360.0, width, endpoint=False)
    # 経度: -180..180 → 0..360 に並べ替えてから等間隔リサンプル
    roll = np.argmin(np.abs(src_lon - 0.0))
    rolled = np.roll(field, -roll, axis=1)
    rolled_lon = np.roll(src_lon, -roll) % 360.0
    lon_resampled = np.empty((field.shape[0], width), dtype=float)
    for row in range(field.shape[0]):
        lon_resampled[row] = np.interp(target_lon, rolled_lon, rolled[row], period=360.0)
    # 緯度: src_lat は降順（北→南）想定。np.interp は昇順を要求するので反転して扱う
    result = np.empty((height, width), dtype=float)
    ascending = src_lat[::-1]
    for col in range(width):
        column = lon_resampled[::-1, col]
        result[:, col] = np.interp(target_lat[::-1], ascending, column)[::-1]
    return result


def strait_diagnostics(sea_mask: np.ndarray, land_mask: np.ndarray) -> dict:
    """狭海が「水域として繋がっているか」「何セル幅か」を測る."""
    water = sea_mask & ~land_mask
    labeled, count = label(water, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    sizes = [int((labeled == index).sum()) for index in range(1, count + 1)]
    widths = []
    for row in range(water.shape[0]):
        runs = np.diff(np.concatenate(([0], water[row].astype(int), [0])))
        starts = np.where(runs == 1)[0]
        ends = np.where(runs == -1)[0]
        widths.extend((ends - starts).tolist())
    return {
        "water_cells": int(water.sum()),
        "connected_components": count,
        "largest_component_cells": max(sizes) if sizes else 0,
        "median_row_width_cells": float(np.median(widths)) if widths else 0.0,
        "min_row_width_cells": int(min(widths)) if widths else 0,
        "rows_with_water": int((water.any(axis=1)).sum()),
        "survives": bool(water.sum() > 0 and count > 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Terrain -> ExoPlaSim input + resolution diagnostics")
    parser.add_argument("--planet", choices=tuple(PLANETS), default="shukkai")
    parser.add_argument("--write", action="store_true", help=".sra を書き出す（既定は診断のみ）")
    parser.add_argument("--resolutions", nargs="+", default=list(RESOLUTIONS))
    args = parser.parse_args()

    planet = PLANETS[args.planet]
    output_dir = planet["output"]

    with np.load(planet["geography"]) as z:
        land = np.asarray(z["land"]).astype(bool)
        elevation = np.asarray(z["elev"], dtype=float)
        lat1d = np.asarray(z["lat"], dtype=float)
        lon1d = np.asarray(z["lon"], dtype=float)

    deladua: dict[str, np.ndarray] = {}
    if args.planet == "shukkai":
        with np.load(OFFICIAL_NPZ) as z:
            deladua = {
                scenario: np.asarray(z[f"deladua_sea_{scenario}"]).astype(bool)
                for scenario in SCENARIOS
            }

    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {
        "planet": args.planet,
        "purpose": (
            "Resolution suitability diagnostic and ExoPlaSim surface input generation. "
            "For Earth this produces the 'Earth-minimal' terrain (2 .sra files only) so the "
            "Earth run gets the same boundary-condition budget as the Shukkai run."
        ),
        "source_grid": {"shape": list(land.shape), "source": str(planet["geography"].relative_to(ROOT))},
        "reference_1deg": {
            "land_fraction_pct": float(land.mean() * 100.0),
            "deladua": {
                scenario: strait_diagnostics(mask, land) for scenario, mask in deladua.items()
            },
        },
        "resolutions": {},
    }

    for name in args.resolutions:
        width, height = RESOLUTIONS[name]
        land_frac = regrid_to_gaussian(land.astype(float), lat1d, lon1d, width, height, order=1)
        land_grid = land_frac >= 0.5
        elev_grid = regrid_to_gaussian(elevation, lat1d, lon1d, width, height, order=1)
        elev_grid = np.where(land_grid, np.maximum(elev_grid, 0.0), 0.0)

        entry: dict[str, object] = {
            "grid": [width, height],
            "cell_degrees": round(360.0 / width, 2),
            "land_fraction_pct": float(land_grid.mean() * 100.0),
            "deladua": {},
        }
        for scenario, mask in deladua.items():
            sea_frac = regrid_to_gaussian(mask.astype(float), lat1d, lon1d, width, height, order=1)
            # 「海として残る」= 陸判定されず、かつ狭海被覆が有意
            sea_grid = (sea_frac >= 0.25) & ~land_grid
            entry["deladua"][scenario] = strait_diagnostics(sea_grid, land_grid)
        report["resolutions"][name] = entry

        if args.write:
            # 0172 = 陸海マスク（0/1）、0129 = **地位ポテンシャル**（標高[m] × g）
            write_sra(output_dir / f"{args.planet}_{name}_surf_0172.sra",
                      land_grid.astype(float), width, height, 172)
            write_sra(output_dir / f"{args.planet}_{name}_surf_0129.sra",
                      elev_grid * GRAVITY, width, height, 129)
            entry["sra_written"] = True
            entry["elevation_max_m"] = float(elev_grid.max())
            entry["geopotential_max_m2_s2"] = float(elev_grid.max() * GRAVITY)

    (output_dir / "resolution_diagnostics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for name, entry in report["resolutions"].items():
        line = {"planet": args.planet, "resolution": name, "cell_deg": entry["cell_degrees"],
                "land_pct": round(entry["land_fraction_pct"], 1)}
        for scenario, diag in entry["deladua"].items():
            # 連結成分も出す: T21では狭海が分断されるため「セル数だけ」では読み違える
            line[scenario] = (
                f"{diag['water_cells']}cells/w{diag['median_row_width_cells']:.0f}"
                f"/parts{diag['connected_components']}"
                f"{'' if diag['survives'] else ' LOST'}"
            )
        print(json.dumps(line, ensure_ascii=False), flush=True)


def write_sra(path: Path, field: np.ndarray, width: int, height: int, code: int,
              date: int = 0) -> None:
    """PlaSim の surface .sra を書く。

    書式は ExoPlaSim 同梱の参照ファイルに実測で合わせてある（2026-07-21）:
      ヘッダ = 8整数 × `%12d`（1行96文字）
      本体   = 8値/行 × `%10.3f`（1行80文字）

    **単位（重要・2026-07-21に一度間違えた）**: 0129 は**地位ポテンシャル m²/s²**であり
    メートルではない。呼び出し側で標高[m]×g を渡すこと。

    判定の根拠は**モデル自身の出力**（同梱の Example_surf_0129.sra は最大9576.8で、
    メートルとも読めてしまい誤判定の原因になった）:
      内蔵地球ラン    の `sg` 最大 43517.7 m²/s² → /g = 4438 m（T21のチベットとして妥当）
      自作地形ラン(誤) の `sg` 最大  4010.0 m²/s² → /g =  409 m（山が消えていた）
    """
    header = "".join(f"{value:12d}" for value in (code, 0, date, 0, width, height, 0, 0))
    lines = [header]
    flat = np.asarray(field, dtype=float).ravel()
    for start in range(0, flat.size, 8):
        lines.append("".join(f"{value:10.3f}" for value in flat[start : start + 8]))
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
