"""Earth部分類似推論（10記述子kNN）の共有部品（2026-07-20、全球類似地マッピング用）.

`scripts/evaluate_deladua_earth_analogs.py`（2026-07-17、凍結済み診断）の記述子定義を
全球類似地マッピング（凍結宣言の再開選択肢1）へ共有化したもの。**記述子の定義・
順序・ゲートの統計量定義は同スクリプトと同一**（変えると過去報告との比較が壊れる）。

追加部品:
- 公式厳格OOFと同一の経度foldマスク（`evaluate_v11_continuous_oof.py` から移植）
- チャンク化した総当たりkNN（全球規模のクエリでもメモリ一定）
- 半球位相合わせつきの月別値転写（南北半球間の類似では月配列を6ヶ月ロール）
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt


DESCRIPTOR_NAMES = (
    "abs_lat",
    "elevation_km",
    "coast_distance_cells",
    "continentality",
    "nearest_sst_anomaly_c",
    "sea_direction_east",  # 最寄り海への東西方位（+1=海が東、-1=海が西）
    "west_ocean_fetch",
    "east_ocean_fetch",
    # 惑星平均気温の差（Earth 14.2°C vs 出界 8.0°C）を織り込む決定論基礎場の絶対気温2種
    "base_annual_temperature_c",
    "base_seasonal_range_c",
)


def load_v10_physics(root: Path) -> dict[str, object]:
    """v10スクリプトの物理プリミティブ部（earth_cfg より前）を exec で取り込む.

    区切り文字列は3段exec連鎖と同一のものを使う（編集禁止対象）。
    """
    source_path = root / "02_current_models" / "v10_earth" / "simulate_earth_v10.py"
    source = source_path.read_text(encoding="utf-8")
    prefix = source.split("# ---------------------------------------------------------------------------\nearth_cfg=")[0]
    namespace: dict[str, object] = {"__file__": str(source_path), "__name__": "analog_shared_physics"}
    exec(compile(prefix, str(source_path), "exec"), namespace)
    return namespace


def compute_descriptors(physics, land, ocean, elevation, sst, base_tann, base_trange) -> np.ndarray:
    """(H, W, 10) の記述子。Earth/出界とも同一関数・同一定義で計算する.

    evaluate_deladua_earth_analogs.py の descriptors() と同一実装。
    """
    geometry = physics["geometry_fields"](land, ocean, elevation)
    distance_land, continentality, _, _, _, _, _ = geometry
    _, nearest = distance_transform_edt(~ocean, return_indices=True)
    nearest_sst = sst[nearest[0], nearest[1]]
    rows = np.arange(land.shape[0])[:, None] * np.ones_like(elevation, dtype=int)
    cols = np.arange(land.shape[1])[None, :] * np.ones_like(elevation, dtype=int)
    dx = nearest[1] - cols
    dy = nearest[0] - rows
    norm = np.hypot(dx, dy) + 1e-9
    sea_direction_east = dx / norm
    west_fetch = physics["upwind_fetch"](ocean, "west", 90.0)
    east_fetch = physics["upwind_fetch"](ocean, "east", 90.0)
    lat2d = physics["LAT"]
    return np.stack(
        [
            np.abs(lat2d),
            elevation / 1000.0 * land,
            distance_land,
            continentality,
            nearest_sst,
            sea_direction_east,
            west_fetch,
            east_fetch,
            np.asarray(base_tann, dtype=float),
            np.asarray(base_trange, dtype=float),
        ],
        axis=-1,
    )


def circular_distance_degrees(longitude: np.ndarray, boundary: float) -> np.ndarray:
    """evaluate_v11_continuous_oof.py と同一の円周距離."""
    return np.abs((longitude - boundary + 180.0) % 360.0 - 180.0)


def longitude_fold_masks(
    longitude: np.ndarray,
    fold_index: int,
    *,
    fold_count: int = 6,
    buffer_deg: float = 15.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """公式厳格OOFと同一のfold分割（test / training / excluded-buffer）.

    既定 buffer_deg=15.0 は公式記録（56.54%/73.66%）の再現条件に合わせてある
    （evaluate_v11_continuous_oof.py のスクリプト既定 24.0 とは異なるので注意）。
    """
    if not 0 <= fold_index < fold_count:
        raise ValueError("fold_index outside configured fold_count")
    width = 360.0 / fold_count
    start = -180.0 + fold_index * width
    end = start + width
    test = (longitude >= start) & (longitude < end)
    near_boundary = (
        (circular_distance_degrees(longitude, start) < buffer_deg)
        | (circular_distance_degrees(longitude, end) < buffer_deg)
    )
    excluded_buffer = ~test & near_boundary
    training = ~test & ~excluded_buffer
    return test, training, excluded_buffer


def knn_search(
    query_z: np.ndarray,
    reference_z: np.ndarray,
    k: int,
    *,
    chunk: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """z空間の総当たりk近傍（チャンク化）。距離昇順の (idx, dist) を返す."""
    n_query = query_z.shape[0]
    n_ref = reference_z.shape[0]
    if k > n_ref:
        raise ValueError("k exceeds reference size")
    ref_sq = np.einsum("ij,ij->i", reference_z, reference_z)
    idx_out = np.empty((n_query, k), dtype=np.int64)
    dist_out = np.empty((n_query, k), dtype=np.float64)
    for start in range(0, n_query, chunk):
        q = query_z[start : start + chunk]
        d2 = (
            np.einsum("ij,ij->i", q, q)[:, None]
            + ref_sq[None, :]
            - 2.0 * q @ reference_z.T
        )
        np.maximum(d2, 0.0, out=d2)
        if k < n_ref:
            part = np.argpartition(d2, k - 1, axis=1)[:, :k]
        else:
            part = np.broadcast_to(np.arange(n_ref), (q.shape[0], n_ref)).copy()
        part_d2 = np.take_along_axis(d2, part, axis=1)
        order = np.argsort(part_d2, axis=1)
        idx_out[start : start + chunk] = np.take_along_axis(part, order, axis=1)
        dist_out[start : start + chunk] = np.sqrt(np.take_along_axis(part_d2, order, axis=1))
    return idx_out, dist_out


def self_knn_median_q95(
    reference_z: np.ndarray,
    k: int,
    sample_size: int,
    rng: np.random.Generator,
    *,
    chunk: int = 1024,
) -> float:
    """参照集合の自己k近傍距離中央値のq95（有効性ゲートの分母）.

    evaluate_deladua_earth_analogs.py の self_knn_median_q95 と同じ統計量
    （自分自身は除外、k近傍距離の中央値を取り、標本のq95）。
    """
    n = reference_z.shape[0]
    sample = rng.choice(n, size=min(sample_size, n), replace=False)
    ref_sq = np.einsum("ij,ij->i", reference_z, reference_z)
    medians = np.empty(sample.shape[0], dtype=np.float64)
    for start in range(0, sample.shape[0], chunk):
        rows = sample[start : start + chunk]
        q = reference_z[rows]
        d2 = (
            np.einsum("ij,ij->i", q, q)[:, None]
            + ref_sq[None, :]
            - 2.0 * q @ reference_z.T
        )
        np.maximum(d2, 0.0, out=d2)
        d2[np.arange(rows.shape[0]), rows] = np.inf
        part = np.partition(d2, k - 1, axis=1)[:, :k]
        medians[start : start + chunk] = np.median(np.sqrt(part), axis=1)
    return float(np.quantile(medians, 0.95))


def gather_aligned_monthly(
    monthly_ref: np.ndarray,
    idx: np.ndarray,
    roll_mask: np.ndarray,
) -> np.ndarray:
    """近傍の月別値 (n_ref, 12) を (n_query, k, 12) に集め、反対半球は6ヶ月ロール.

    monthly_ref は「参照セル×12ヶ月」。roll_mask[i, j] が True の近傍は
    クエリと反対半球なので、季節位相を合わせるため月配列を半年ずらす。
    """
    gathered = monthly_ref[idx]  # (n_query, k, 12)
    rolled = np.roll(gathered, 6, axis=2)
    return np.where(roll_mask[:, :, None], rolled, gathered)


def majority_class(neighbor_classes: np.ndarray, class_count: int) -> np.ndarray:
    """(n_query, k) の近傍クラスから多数決 (n_query,)。同数は小さいindex優先で決定的."""
    n_query = neighbor_classes.shape[0]
    counts = np.zeros((n_query, class_count), dtype=np.int32)
    np.add.at(counts, (np.arange(n_query)[:, None], neighbor_classes), 1)
    return counts.argmax(axis=1).astype(np.int16)


def load_analog_regions(path: Path) -> list[dict]:
    """config/earth_analog_regions.json の順序付き地名ボックスを読む."""
    return json.loads(path.read_text(encoding="utf-8"))["regions"]


def resolve_region_indices(lat: np.ndarray, lon: np.ndarray, regions: list[dict]) -> np.ndarray:
    """lat/lon（同形の配列）→ 最初に合致した地名ボックスのindex。非有限や圏外は -1.

    リスト順が優先順位（特殊→一般）。box = [lon_min, lon_max, lat_min, lat_max]。
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    result = np.full(lat.shape, -1, dtype=np.int16)
    unassigned = np.isfinite(lat) & np.isfinite(lon)
    for index, region in enumerate(regions):
        lon_min, lon_max, lat_min, lat_max = region["box"]
        hit = (
            unassigned
            & (lon >= lon_min) & (lon <= lon_max)
            & (lat >= lat_min) & (lat <= lat_max)
        )
        result[hit] = index
        unassigned &= ~hit
    return result
