"""デラドゥア狭海沿岸の Earth 部分類似推論（2026-07-17）.

信頼度レイヤ（CONFIDENCE_LAYER_2026-07-17.md）で、デラドゥア狭海沿岸は128特徴
空間で Earth 学習分布のほぼ完全な外側（在圏1.4〜7.2%）と判明した。狭海という
「全体構成」の類似例は地球に無いが、沿岸セルを物理的に意味のある少数の記述子
（緯度・海岸距離・近傍SST異常・海の方位・風上フェッチ・大陸度・標高）へ分解
すれば、**セル単位の類似地は地球に存在する**。本スクリプトはその類似地の
「観測された実際の気候」を読み取り、ML外挿に依らない論理的判定を作る。

方法:
- Earth 側: 1°陸セルごとに記述子8種を物理チェーンの同一関数で計算し、
  Beck 観測分類（15区分）を紐付ける
- 出界側: bathy_scenario 3案それぞれの SST で同じ記述子を計算（沿岸帯のみ）
- z 標準化した記述子空間で k 最近傍（既定 k=40）を検索し、近傍の観測気候の
  乾燥帯率（HD/CD/HS/CS）等を「類似地判定」として集計
- 妥当性: 記述子空間での Earth 自己最近傍距離 q95 と比較した近傍距離も報告
  （この空間では内挿になっていることの確認）

出力: outputs/v11_deladua_analogs/summary.json（緯度帯別の乾燥帯率・代表セルの
類似地リスト付き）。診断専用・公式記録には触れない。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt


SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_v10_physics() -> dict[str, object]:
    source_path = ROOT / "02_current_models" / "v10_earth" / "simulate_earth_v10.py"
    source = source_path.read_text(encoding="utf-8")
    prefix = source.split("# ---------------------------------------------------------------------------\nearth_cfg=")[0]
    namespace: dict[str, object] = {"__file__": str(source_path), "__name__": "deladua_analog_physics"}
    exec(compile(prefix, str(source_path), "exec"), namespace)
    return namespace


def load_evaluator():
    import importlib.util

    path = ROOT / "scripts" / "evaluate_earth_models.py"
    spec = importlib.util.spec_from_file_location("deladua_analog_evaluator", path)
    evaluator = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(evaluator)
    return evaluator


DESCRIPTOR_NAMES = (
    "abs_lat",
    "elevation_km",
    "coast_distance_cells",
    "continentality",
    "nearest_sst_anomaly_c",
    "sea_direction_east",  # 最寄り海への東西方位（+1=海が東、-1=海が西）
    "west_ocean_fetch",
    "east_ocean_fetch",
    # 2026-07-17 改訂: 惑星平均気温の差（Earth 14.2°C vs 出界 8.0°C）を織り込むため、
    # 決定論物理基礎場の絶対気温2種を追加（緯度だけでは同緯度=同温を仮定してしまう）
    "base_annual_temperature_c",
    "base_seasonal_range_c",
)


def descriptors(physics, land, ocean, elevation, sst, base_tann, base_trange) -> np.ndarray:
    """(H, W, 10) の記述子。Earth/出界とも同一関数・同一定義で計算する."""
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


def knn(query_z: np.ndarray, reference_z: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    d2 = (
        np.einsum("ij,ij->i", query_z, query_z)[:, None]
        + np.einsum("ij,ij->i", reference_z, reference_z)[None, :]
        - 2.0 * query_z @ reference_z.T
    )
    np.maximum(d2, 0.0, out=d2)
    idx = np.argsort(d2, axis=1)[:, :k]
    return idx, np.sqrt(np.take_along_axis(d2, idx, axis=1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Earth partial-analog inference for the Deladua narrow-sea coast")
    parser.add_argument("--k", type=int, default=40)
    parser.add_argument("--self-nn-sample", type=int, default=4000)
    args = parser.parse_args()
    started = time.perf_counter()
    rng = np.random.default_rng(20260717)

    physics = load_v10_physics()
    evaluator = load_evaluator()
    shukkai_cfg = load_json(ROOT / "config" / "v11_shukkai.json")
    planet = shukkai_cfg["shukkai"]
    arid_codes = {"HD", "CD", "HS", "CS"}
    arid_indices = [i for i, c in enumerate(evaluator.MODEL_CODES) if c in arid_codes]

    # --- Earth 参照 ---
    earth_land, earth_ocean, earth_elev, _ = physics["earth_geography_v10"]()
    _, _, earth_sst = physics["currents"](earth_land, earth_ocean)
    with np.load(ROOT / "outputs" / "v11_physics_base_earth" / "base_earth_physics_deterministic.npz") as z:
        earth_base_tm = np.asarray(z["Tm"])
    earth_desc = descriptors(
        physics, earth_land, earth_ocean, earth_elev, earth_sst,
        earth_base_tm.mean(axis=0), earth_base_tm.max(axis=0) - earth_base_tm.min(axis=0),
    )
    observed = evaluator.map_observed(np.asarray(Image.open(evaluator.OBSERVED_TIF), dtype=np.uint8))
    earth_valid = earth_land & (observed >= 0)
    earth_matrix = earth_desc[earth_valid]
    earth_classes = observed[earth_valid]
    earth_lat = physics["LAT"][earth_valid]
    earth_lon = physics["LON"][earth_valid]

    mean = earth_matrix.mean(axis=0)
    std = earth_matrix.std(axis=0)
    std_safe = np.where(std > 1e-9, std, 1.0)
    earth_z = (earth_matrix - mean) / std_safe

    sample = rng.choice(earth_z.shape[0], size=min(args.self_nn_sample, earth_z.shape[0]), replace=False)
    d2 = (
        np.einsum("ij,ij->i", earth_z[sample], earth_z[sample])[:, None]
        + np.einsum("ij,ij->i", earth_z, earth_z)[None, :]
        - 2.0 * earth_z[sample] @ earth_z.T
    )
    np.maximum(d2, 0.0, out=d2)
    d2[np.arange(sample.shape[0]), sample] = np.inf
    self_nn_q95 = float(np.quantile(np.sqrt(d2.min(axis=1)), 0.95))
    # 距離比の分母は同じ次数統計量で揃える: Earth自身の「k近傍距離の中央値」のq95
    self_knn_sorted = np.sqrt(np.partition(d2, args.k, axis=1)[:, : args.k])
    self_knn_median_q95 = float(np.quantile(np.median(self_knn_sorted, axis=1), 0.95))

    # --- 出界側 ---
    land, ocean, elevation, base_map = physics["shukkai_geography"]()
    lat2d = physics["LAT"]
    scenarios_report: dict[str, object] = {}
    output_dir = ROOT / "outputs" / "v11_deladua_analogs"
    output_dir.mkdir(parents=True, exist_ok=True)

    for scenario in planet["bathymetry_scenarios"]:
        sst, sea, _, _, _ = physics["bathy_scenario"](base_map, ocean, scenario)
        coast = land & binary_dilation(sea, iterations=3)
        base = physics["simulate_core_v10"](
            land, ocean, elevation, sst,
            float(planet["global_mean_c"]),
            float(planet["axial_tilt_deg"]),
            float(planet["target_land_precip_mm"]),
            months=int(planet["months"]),
            niter=int(planet["iterations"]),
        )
        base_tm = np.asarray(base["Tm"])
        desc = descriptors(
            physics, land, ocean, elevation, sst,
            base_tm.mean(axis=0), base_tm.max(axis=0) - base_tm.min(axis=0),
        )
        query = desc[coast]
        query_z = (query - mean) / std_safe
        idx, dist = knn(query_z, earth_z, args.k)

        neighbor_classes = earth_classes[idx]  # (n_cells, k)
        arid_fraction = np.isin(neighbor_classes, arid_indices).mean(axis=1)
        median_nn = np.median(dist, axis=1)
        # 有効性ゲートは多数決に使う近傍そのもの（k近傍距離の中央値）を、Earth自身の
        # 同じ統計量の q95 と比較する。1-NN の q95 は「地理的な隣接セル=ほぼ複製」の
        # 存在を前提にした基準で、惑星間比較では構造的に満たせないため参考値に落とす
        interpolation_ok = median_nn <= self_knn_median_q95
        strict_nn_ok = dist[:, 0] <= self_nn_q95

        cell_lat = lat2d[coast]
        cell_lon = physics["LON"][coast]
        bins = (
            ("south_arm_lat_lt_40", cell_lat < 40.0),
            ("mid_channel_lat_40_55", (cell_lat >= 40.0) & (cell_lat < 55.0)),
            ("north_channel_lat_ge_55", cell_lat >= 55.0),
        )
        bin_stats = {}
        for name, selector in bins:
            if not np.any(selector):
                continue
            bin_stats[name] = {
                "cells": int(selector.sum()),
                "analog_arid_fraction_mean": float(arid_fraction[selector].mean()),
                "analog_arid_fraction_p25_p75": [
                    float(np.quantile(arid_fraction[selector], 0.25)),
                    float(np.quantile(arid_fraction[selector], 0.75)),
                ],
                "knn_median_within_earth_q95_pct": float(interpolation_ok[selector].mean() * 100),
                "strict_nearest_within_q95_pct": float(strict_nn_ok[selector].mean() * 100),
                "median_knn_distance_vs_earth_median_q95": float(
                    np.median(median_nn[selector]) / self_knn_median_q95
                ),
            }

        # 代表セル: 各緯度帯の乾燥率が中央値に近いセルの上位類似地
        representatives = []
        for name, selector in bins:
            if not np.any(selector):
                continue
            sub = np.where(selector)[0]
            target = sub[np.argsort(np.abs(arid_fraction[sub] - np.median(arid_fraction[sub])))[0]]
            top = idx[target][:8]
            representatives.append(
                {
                    "segment": name,
                    "cell_lat": float(cell_lat[target]),
                    "cell_lon": float(cell_lon[target]),
                    "analog_arid_fraction": float(arid_fraction[target]),
                    "earth_analogs_lat_lon_class": [
                        [float(earth_lat[j]), float(earth_lon[j]), evaluator.MODEL_CODES[int(earth_classes[j])]]
                        for j in top
                    ],
                }
            )

        scenarios_report[scenario] = {"segments": bin_stats, "representatives": representatives}
        print(json.dumps({"scenario": scenario, "segments": {k: round(v["analog_arid_fraction_mean"], 3) for k, v in bin_stats.items()}}), flush=True)

    summary = {
        "status": "diagnostic_only",
        "method": (
            "Segment-level Earth analog inference for the Deladua coast: 10 mechanism descriptors "
            "(latitude, elevation, coast distance, continentality, nearshore SST anomaly, sea direction, "
            "west/east ocean fetch, base annual temperature and seasonal range from the deterministic "
            "physics — the last two correct the planetary mean-temperature offset) computed identically "
            "on both planets; k-NN in z-scored descriptor space against Earth observed Koppen classes; "
            "arid = HD/CD/HS/CS fraction among neighbours"
        ),
        "contract": {
            "k": args.k,
            "descriptors": DESCRIPTOR_NAMES,
            "earth_self_nn_q95": self_nn_q95,
            "earth_self_knn_median_q95": self_knn_median_q95,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "scenarios": scenarios_report,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary["scenarios"], ensure_ascii=False, indent=2)[:4000])


if __name__ == "__main__":
    main()
