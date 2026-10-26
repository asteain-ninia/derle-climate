"""原典の淡水図から河川・湖沼を格子化し、水系の連結性を判定する（2026-07-23）.

**動機**: 陸平均降水690mm は原典に存在しない出所不明の数字だと判明した
（`reports/PROVENANCE_690MM_2026-07-23.md`）。ユーザーの要望は
「地図などの固定情報から論理的に導出できればそれに越したことはない」。

**着眼**: 作者が描いた河川と湖は固定情報であり、水文学的な拘束を与える。

- 河川がある ⇒ その上流域で **P > E**（正味流出がある）
- **終端湖（流出河川を持たない湖）は等式を与える**:
  湖面蒸発 = 流域からの流出、すなわち
      A_lake · E_lake = A_basin · (P − E)_basin
  → **面積比 A_lake/A_basin から流出率が決まる**。地図の幾何だけから出る量で、
  地球のカスピ海・アラル海・チャド湖で実際に使われる古典的な水収支である

本スクリプトは第1段（幾何の抽出と連結性の判定）だけを行う。
水収支の反転（降水量の推定）は蒸発量の見積もりが要るので別段。

出力: `outputs/hydrography/hydrography.npz` と `summary.json`

実行: python scripts/extract_hydrography.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "01_source" / "出界図_freshwater_only.pdf"
OUT_DIR = ROOT / "outputs" / "hydrography"

# 淡水レイヤの線色（Illustrator 由来）。塗り＝湖、線＝河川で同色
FRESHWATER_RGB = (0.478, 0.792, 0.859)
COLOR_TOL = 0.06


def is_freshwater(color) -> bool:
    if not color:
        return False
    return all(abs(float(c) - t) <= COLOR_TOL for c, t in zip(color, FRESHWATER_RGB))


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract rivers and lakes from the source map")
    parser.add_argument("--grid-deg", type=float, default=0.1,
                        help="ラスタ化の格子間隔（度）。既定0.1°=約11km。"
                             "河川の描線幅は象徴的なので、細かくしても『線の太さ』は物理ではない")
    args = parser.parse_args()

    import fitz
    from matplotlib.path import Path as MplPath
    from scipy.ndimage import binary_dilation, label

    document = fitz.open(SOURCE)
    page = document[0]
    width, height = page.rect.width, page.rect.height

    def to_lonlat(x, y):
        """ページ座標 → 経緯度。ページ全体が360°×180°に対応する既存規約
        （`scripts/build_shukkai_highres_geography.py` と同じ）."""
        return x / width * 360.0 - 180.0, 90.0 - y / height * 180.0

    rivers: list[list[tuple[float, float]]] = []
    lakes: list[list[tuple[float, float]]] = []
    for group in page.get_drawings():
        if not is_freshwater(group.get("color") or group.get("fill")):
            continue
        points: list[tuple[float, float]] = []
        for item in group["items"]:
            for candidate in item[1:]:
                if hasattr(candidate, "x"):
                    points.append(to_lonlat(candidate.x, candidate.y))
        if len(points) < 2:
            continue
        (lakes if group.get("fill") is not None else rivers).append(points)

    rows = int(round(180.0 / args.grid_deg))
    cols = int(round(360.0 / args.grid_deg))
    lat_edges = np.linspace(90.0, -90.0, rows + 1)
    lon_edges = np.linspace(-180.0, 180.0, cols + 1)
    lat_centers = (lat_edges[:-1] + lat_edges[1:]) / 2.0
    lon_centers = (lon_edges[:-1] + lon_edges[1:]) / 2.0

    river_mask = np.zeros((rows, cols), dtype=bool)
    for polyline in rivers:
        for (lon_a, lat_a), (lon_b, lat_b) in zip(polyline, polyline[1:]):
            steps = max(2, int(np.hypot(lon_b - lon_a, lat_b - lat_a) / (args.grid_deg * 0.4)))
            for lon, lat in zip(np.linspace(lon_a, lon_b, steps), np.linspace(lat_a, lat_b, steps)):
                col = int((lon + 180.0) / 360.0 * cols)
                row = int((90.0 - lat) / 180.0 * rows)
                if 0 <= row < rows and 0 <= col < cols:
                    river_mask[row, col] = True

    lon_grid, lat_grid = np.meshgrid(lon_centers, lat_centers)
    query = np.column_stack([lon_grid.ravel(), lat_grid.ravel()])
    lake_id = np.zeros((rows, cols), dtype=np.int16)
    lake_records = []
    for index, polygon in enumerate(lakes, start=1):
        inside = MplPath(np.asarray(polygon)).contains_points(query).reshape(rows, cols)
        lake_id[inside] = index
        if not inside.any():
            continue
        cell_km2 = (args.grid_deg * 110.57) * (args.grid_deg * 111.32
                                               * np.cos(np.radians(lat_grid[inside])))
        lake_records.append({
            "id": index,
            "area_km2": float(cell_km2.sum()),
            "centroid_lon": float(lon_grid[inside].mean()),
            "centroid_lat": float(lat_grid[inside].mean()),
        })

    # --- 連結性: 河川＋湖の水系が海に届くか ---
    official = np.load(ROOT / "outputs" / "v11_shukkai" / "climate_model_v11.npz")
    land_1deg = np.asarray(official["land"]).astype(bool)
    zoom_rows, zoom_cols = rows // 180, cols // 360
    land = np.repeat(np.repeat(land_1deg, zoom_rows, axis=0), zoom_cols, axis=1)
    ocean = ~land

    freshwater = river_mask | (lake_id > 0)
    # 描線は象徴的な太さなので、1セルぶん膨張させてから連結を見る
    connected = binary_dilation(freshwater, iterations=1)
    components, count = label(connected)
    ocean_touch = binary_dilation(ocean, iterations=1)
    touching = set(np.unique(components[ocean_touch])) - {0}
    reaches_sea = {int(c) for c in touching}

    for record in lake_records:
        cells = lake_id == record["id"]
        comps = set(np.unique(components[cells])) - {0}
        record["connected_components"] = sorted(int(c) for c in comps)
        record["drains_to_sea"] = bool(comps & reaches_sea)
        record["endorheic"] = not record["drains_to_sea"]

    total_length_km = 0.0
    for polyline in rivers:
        for (lon_a, lat_a), (lon_b, lat_b) in zip(polyline, polyline[1:]):
            mean_lat = np.radians((lat_a + lat_b) / 2.0)
            dx = (lon_b - lon_a) * 111.32 * np.cos(mean_lat)
            dy = (lat_b - lat_a) * 110.57
            total_length_km += float(np.hypot(dx, dy))

    land_area_km2 = float((
        np.cos(np.radians(lat_grid[land])) * (args.grid_deg * 111.32) * (args.grid_deg * 110.57)
    ).sum())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_DIR / "hydrography.npz",
        river_mask=river_mask, lake_id=lake_id, land=land,
        lat=lat_centers, lon=lon_centers, grid_deg=args.grid_deg,
    )
    summary = {
        "status": "geometry_only",
        "source": str(SOURCE.relative_to(ROOT)),
        "grid_deg": args.grid_deg,
        "river_polylines": len(rivers),
        "drawn_river_length_km": total_length_km,
        "land_area_km2": land_area_km2,
        "drainage_density_km_per_1000km2": total_length_km / land_area_km2 * 1000.0,
        "lakes": lake_records,
        "endorheic_lake_count": sum(1 for r in lake_records if r["endorheic"]),
        "caveats": [
            "描線の太さは象徴的で物理量ではない。使えるのは網の位置と接続関係だけ",
            "作者が描いたのは主要河川のみ。総延長を地球と比べるときは描画詳細度の差に注意",
            "連結性は0.1°格子＋1セル膨張での判定。海に届くかは陸海マスク（1°）に依存する",
        ],
        "next_step": (
            "終端湖があれば A_lake*E_lake = A_basin*(P-E) で流出率が幾何から決まる。"
            "流域は標高から delineate し、E はGCMの気温場から見積もる"
        ),
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
