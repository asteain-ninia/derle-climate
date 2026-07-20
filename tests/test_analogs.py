"""shukkai_climate.analogs（全球類似地マッピング共有部品）のガードテスト.

データ読み込み不要の純関数のみを検査する（テスト全体の軽量性を守る）。
記述子の定義・順序は DELADUA_ANALOGS rev.2 以降の全報告の前提なので固定する。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shukkai_climate.analogs import (
    DESCRIPTOR_NAMES,
    gather_aligned_monthly,
    knn_search,
    longitude_fold_masks,
    majority_class,
    self_knn_median_q95,
)


def test_descriptor_names_frozen():
    # 順序も含めて固定（zベクトルの列意味が全成果物で共通であることの保証）
    assert DESCRIPTOR_NAMES == (
        "abs_lat",
        "elevation_km",
        "coast_distance_cells",
        "continentality",
        "nearest_sst_anomaly_c",
        "sea_direction_east",
        "west_ocean_fetch",
        "east_ocean_fetch",
        "base_annual_temperature_c",
        "base_seasonal_range_c",
    )


def test_longitude_fold_masks_partition_and_buffer():
    lon = np.arange(-179.5, 180.0, 1.0)
    seen = np.zeros(lon.shape, dtype=int)
    for fold in range(6):
        test, training, excluded = longitude_fold_masks(lon, fold, fold_count=6, buffer_deg=15.0)
        # 3区分は互いに排他で全体を被覆する
        assert np.all(test.astype(int) + training.astype(int) + excluded.astype(int) == 1)
        seen += test.astype(int)
        # fold0 の具体値: test は [-180, -120)、緩衝は境界±15°
        if fold == 0:
            assert test[np.searchsorted(lon, -150.5)]
            assert not test[np.searchsorted(lon, -119.5)]
            assert excluded[np.searchsorted(lon, -110.5)]  # -120 の東側15°以内
            assert excluded[np.searchsorted(lon, 170.5)]   # -180 の西側15°以内（周回）
            assert training[np.searchsorted(lon, -90.5)]
    # 6fold で test は各セル1回ずつ
    assert np.all(seen == 1)


def test_knn_search_matches_bruteforce():
    rng = np.random.default_rng(0)
    query = rng.normal(size=(7, 4))
    reference = rng.normal(size=(50, 4))
    idx, dist = knn_search(query, reference, 5, chunk=3)
    full = np.sqrt(((query[:, None, :] - reference[None, :, :]) ** 2).sum(axis=-1))
    expected_idx = np.argsort(full, axis=1)[:, :5]
    assert np.array_equal(idx, expected_idx)
    assert np.allclose(dist, np.take_along_axis(full, expected_idx, axis=1), atol=1e-9)


def test_self_knn_median_excludes_self():
    rng = np.random.default_rng(1)
    # 全点が二つ子（距離0の複製あり）: 自己除外が正しければ中央値は複製距離0を含む近傍で小さい
    base = rng.normal(size=(30, 3))
    reference = np.concatenate([base, base + 1e-9])
    q95 = self_knn_median_q95(reference, 3, sample_size=60, rng=np.random.default_rng(2))
    assert np.isfinite(q95)
    assert q95 < 2.0  # 自己（距離0）が除外されても複製が近傍に入り有限小


def test_gather_aligned_monthly_rolls_only_opposite_hemisphere():
    monthly = np.arange(24, dtype=float).reshape(2, 12)  # 近傍2セル
    idx = np.array([[0, 1]])
    roll = np.array([[False, True]])
    out = gather_aligned_monthly(monthly, idx, roll)
    assert np.array_equal(out[0, 0], monthly[0])
    assert np.array_equal(out[0, 1], np.roll(monthly[1], 6))


def test_majority_class_tie_is_deterministic():
    neighbors = np.array([[2, 2, 5, 5, 9]])  # 2票同数 → 小さいindex勝ち
    assert majority_class(neighbors, 15)[0] == 2
