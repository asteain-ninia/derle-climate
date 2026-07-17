"""次段階3: Earth特徴空間からの距離による出界の適用域・信頼度レイヤ（1°、2026-07-17）.

出界転用の128特徴が、補正器の学習分布（Earth・決定論物理基礎場構成）から
どれだけ外れているかをセル×月単位で定量化する。風土設定との照合表に
「この地域の判定はどれくらい信じられるか」を添付するための基盤。

【参照分布の意味に注意】Earth 参照は決定論物理基礎場（simulate_core_v10,
14.2°C/23.44°/730mm/45反復 + currents() SST）から構築する。これは
**「物理基礎場で再学習する再設計路線（次段階2）」の学習分布**に対する被覆であり、
配備中の .ubj（HGB-OOF基礎場で学習）に対する信頼度ではない。配備中モデルにとっては
決定論基礎場入力そのものが全球的に分布外であることが閉ループ試験で確認済み
（`CLOSED_LOOP_EARTH_2026-07-17.md`）。

方法:
- 出界側: shukkai_geography + bathy_scenario(3案) + simulate_core_v10
  (8.0°C/19.505°/690mm/45反復) から同じ 128 特徴を構築（配備と同一）
- 指標1 レンジ外本数: 特徴ごとに Earth 陸セルの [q0.1, q99.9] を求め、
  出界セルの特徴値が外れる本数（月別に評価し、セルでは年最悪月を採用）
- 指標2 最近傍距離: Earth の特徴平均・標準偏差で z 標準化し、同じ月の
  Earth 陸セル群への最近傍ユークリッド距離。判定はセルの**最悪月**で行うため、
  閾値も Earth 自身の**セル別最悪月** leave-one-out 距離分布の q95 で校正する
  （= Earth 自身なら定義上約95%が分布内になる、直接解釈可能な基準）
- 集計: 監査地域（ウィル・デラドゥア狭海沿岸・デーレ・ルティア・シャンテリャ・
  全球陸域）ごとの分布内セル率（面積重み）、レンジ外に最も出やすい特徴の上位

出力: outputs/v11_confidence_layer/summary.json と confidence_<scenario>.npz
（セル別の in_distribution / nn_distance_ratio / oor_count マップ）。診断専用。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation


SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shukkai_climate.emulator_v11 import build_feature_cube


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_v10_physics() -> dict[str, object]:
    source_path = ROOT / "02_current_models" / "v10_earth" / "simulate_earth_v10.py"
    source = source_path.read_text(encoding="utf-8")
    prefix = source.split("# ---------------------------------------------------------------------------\nearth_cfg=")[0]
    namespace: dict[str, object] = {"__file__": str(source_path), "__name__": "confidence_layer_physics"}
    exec(compile(prefix, str(source_path), "exec"), namespace)
    return namespace


def monthly_land_features(base, land, elevation, sst, physics, *, tilt_deg, monsoon_strength):
    """(12, n_land, 128) の特徴配列と feature_names を返す."""
    feature_base = {**base, "lat": physics["lat"], "lon": physics["lon"]}
    cube, names = build_feature_cube(
        feature_base, land, elevation, sst, physics,
        tilt_deg=tilt_deg, monsoon_strength=monsoon_strength,
    )
    months = 12
    rows, cols = land.shape
    per_month = cube.reshape(months, rows * cols, cube.shape[-1])
    return per_month[:, land.reshape(-1), :], names


def nearest_distances(query: np.ndarray, reference: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """標準化済み特徴空間での最近傍ユークリッド距離（brute force, chunked BLAS）."""
    reference_sq = np.einsum("ij,ij->i", reference, reference)
    output = np.empty(query.shape[0], dtype=np.float64)
    for start in range(0, query.shape[0], chunk):
        block = query[start : start + chunk]
        block_sq = np.einsum("ij,ij->i", block, block)
        d2 = block_sq[:, None] + reference_sq[None, :] - 2.0 * block @ reference.T
        np.maximum(d2, 0.0, out=d2)
        output[start : start + chunk] = np.sqrt(d2.min(axis=1))
    return output


def self_worst_month_nn(
    earth_z: list[np.ndarray], sample_cells: int, rng: np.random.Generator, chunk: int = 2048
) -> np.ndarray:
    """Earth 自身のセル別・最悪月 leave-one-out 最近傍距離.

    判定側（出界セルの最悪月距離）と同じ粒度で閾値を校正するため、サンプルした
    Earth 陸セルについて12ヶ月それぞれの LOO 最近傍距離を求め、月方向の max を返す。
    """
    n_cells = earth_z[0].shape[0]
    indices = rng.choice(n_cells, size=min(sample_cells, n_cells), replace=False)
    worst = np.zeros(indices.shape[0], dtype=np.float64)
    for month_z in earth_z:
        reference_sq = np.einsum("ij,ij->i", month_z, month_z)
        for start in range(0, indices.shape[0], chunk):
            idx = indices[start : start + chunk]
            block = month_z[idx]
            block_sq = reference_sq[idx]
            d2 = block_sq[:, None] + reference_sq[None, :] - 2.0 * block @ month_z.T
            np.maximum(d2, 0.0, out=d2)
            d2[np.arange(idx.shape[0]), idx] = np.inf  # 自分自身を除外
            month_distance = np.sqrt(d2.min(axis=1))
            worst[start : start + chunk] = np.maximum(worst[start : start + chunk], month_distance)
    return worst


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    cutoff = quantile * cumulative[-1]
    return float(values[order][np.searchsorted(cumulative, cutoff)])


def main() -> None:
    parser = argparse.ArgumentParser(description="Feature-space coverage / confidence layer for Shukkai transfer")
    parser.add_argument("--self-nn-sample", type=int, default=6000)
    parser.add_argument("--quantile-low", type=float, default=0.001)
    parser.add_argument("--quantile-high", type=float, default=0.999)
    parser.add_argument(
        "--earth-base-npz",
        type=Path,
        default=ROOT / "outputs" / "v11_physics_base_earth" / "base_earth_physics_deterministic.npz",
        help=(
            "Earth参照特徴の基礎場。既定=決定論（再設計路線の学習分布）。"
            "配備中の凍結.ubjに対する信頼度を測るには 02_current_models/v11_earth/models/"
            "base_earth_physics.npz（HGB場=実際の学習分布）を指定する"
        ),
    )
    parser.add_argument("--output-name", default="v11_confidence_layer", help="outputs/ 直下の出力ディレクトリ名")
    args = parser.parse_args()
    started = time.perf_counter()
    rng = np.random.default_rng(20260717)

    physics = load_v10_physics()
    earth_cfg = load_json(ROOT / "config" / "v10_earth.json")["earth"]
    v11_earth = load_json(ROOT / "config" / "v11_earth.json")
    shukkai_cfg = load_json(ROOT / "config" / "v11_shukkai.json")
    planet = shukkai_cfg["shukkai"]

    # --- Earth 参照特徴（--earth-base-npz で学習分布を選択） ---
    with np.load(args.earth_base_npz) as z:
        earth_base = {key: np.asarray(z[key]) for key in z.files}
    earth_land = earth_base["land"].astype(bool)
    earth_elev = np.asarray(earth_base["elev"], dtype=float)
    _, _, earth_sst = physics["currents"](earth_land, ~earth_land)
    earth_features, feature_names = monthly_land_features(
        earth_base, earth_land, earth_elev, earth_sst, physics,
        tilt_deg=float(v11_earth["earth"]["axial_tilt_deg"]),
        monsoon_strength=float(v11_earth["earth"]["monsoon_strength"]),
    )
    n_features = earth_features.shape[-1]

    # 標準化パラメータと分位レンジ（Earth 陸×全月を母集団に）
    flat = earth_features.reshape(-1, n_features)
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std_safe = np.where(std > 1e-9, std, 1.0)
    q_low = np.quantile(flat, args.quantile_low, axis=0)
    q_high = np.quantile(flat, args.quantile_high, axis=0)

    earth_z = [(earth_features[m] - mean) / std_safe for m in range(12)]
    self_worst = self_worst_month_nn(earth_z, args.self_nn_sample, rng)
    threshold = float(np.quantile(self_worst, 0.95))

    # --- 出界側 ---
    land, ocean, elevation, base_map = physics["shukkai_geography"]()
    will_mask = physics["polygon_mask"](land, [tuple(p) for p in shukkai_cfg["regions"]["will_vertices"]])
    derle = shukkai_cfg["regions"]["derle"]
    rutia = shukkai_cfg["regions"]["rutia"]
    shanteriya = shukkai_cfg["regions"]["shanteriya"]

    output_dir = ROOT / "outputs" / args.output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios_report: dict[str, object] = {}

    for scenario in planet["bathymetry_scenarios"]:
        sst, sea, _, _, _ = physics["bathy_scenario"](base_map, ocean, scenario)
        base = physics["simulate_core_v10"](
            land, ocean, elevation, sst,
            float(planet["global_mean_c"]),
            float(planet["axial_tilt_deg"]),
            float(planet["target_land_precip_mm"]),
            months=int(planet["months"]),
            niter=int(planet["iterations"]),
        )
        shukkai_features, names = monthly_land_features(
            base, land, elevation, sst, physics,
            tilt_deg=float(planet["axial_tilt_deg"]),
            monsoon_strength=float(planet["monsoon_strength"]),
        )
        if tuple(names) != tuple(feature_names):
            raise AssertionError("Earth and Shukkai feature ordering differs")

        n_cells = shukkai_features.shape[1]
        oor_by_month = np.zeros((12, n_cells), dtype=np.int16)
        nn_by_month = np.zeros((12, n_cells), dtype=np.float64)
        for m in range(12):
            block = shukkai_features[m]
            oor_by_month[m] = (
                (block < q_low[None, :]) | (block > q_high[None, :])
            ).sum(axis=1)
            nn_by_month[m] = nearest_distances((block - mean) / std_safe, earth_z[m])

        oor_worst = oor_by_month.max(axis=0)
        nn_worst = nn_by_month.max(axis=0)
        nn_ratio = nn_worst / threshold
        in_distribution = nn_worst <= threshold

        # マップへ展開して保存
        def to_map(values, fill=np.nan, dtype=float):
            grid = np.full(land.shape, fill, dtype=dtype)
            grid[land] = values
            return grid

        np.savez_compressed(
            output_dir / f"confidence_{scenario}.npz",
            in_distribution=to_map(in_distribution.astype(np.int8), fill=-1, dtype=np.int8),
            nn_distance_ratio=to_map(nn_ratio),
            out_of_range_feature_count=to_map(oor_worst, fill=-1, dtype=np.int16),
            lat=physics["lat"],
            lon=physics["lon"],
        )

        # 地域別集計
        regions = {
            "全球陸域": land,
            "ウィル地域ポリゴン": will_mask,
            "デラドゥア狭海沿岸": land & binary_dilation(sea, iterations=3),
            "デーレ中核": physics["ellipse_mask"](land, *[float(x) for x in derle]),
            "ルティア": physics["ellipse_mask"](land, *[float(x) for x in rutia]),
            "シャンテリャ本体": physics["ellipse_mask"](land, *[float(x) for x in shanteriya]),
        }
        area = np.cos(np.radians(physics["lat"]))[:, None] * np.ones_like(elevation)
        area_land = area[land]
        region_stats = {}
        for name, mask in regions.items():
            sel = mask[land]
            weight = area_land[sel]
            if weight.sum() <= 0:
                continue
            region_stats[name] = {
                "in_distribution_pct": float((weight * in_distribution[sel]).sum() / weight.sum() * 100),
                "median_nn_ratio": weighted_quantile(nn_ratio[sel], weight, 0.50),
                "p90_nn_ratio": weighted_quantile(nn_ratio[sel], weight, 0.90),
                "mean_out_of_range_features_worst_month": float(np.average(oor_worst[sel], weights=weight)),
            }

        # レンジ外に出やすい特徴の上位（全陸・最悪月ベース）
        oor_any = np.zeros(n_features, dtype=np.int64)
        for m in range(12):
            block = shukkai_features[m]
            oor_any += ((block < q_low[None, :]) | (block > q_high[None, :])).sum(axis=0)
        top = np.argsort(oor_any)[::-1][:12]
        top_features = [
            {"feature": feature_names[i], "cell_month_violations": int(oor_any[i])}
            for i in top
            if oor_any[i] > 0
        ]

        scenarios_report[scenario] = {
            "regions": region_stats,
            "top_out_of_range_features": top_features,
        }
        print(json.dumps({"scenario": scenario, "global_in_dist_pct": region_stats["全球陸域"]["in_distribution_pct"]}), flush=True)

    summary = {
        "status": "diagnostic_only",
        "method": (
            "128-feature coverage of Shukkai deployment inputs against the Earth physics-base feature "
            "distribution (the retrained/redesign corrector path, NOT the deployed HGB-trained .ubj): "
            "per-feature quantile range violations and month-matched nearest-neighbour distance in "
            "z-scored feature space; cells are judged on their worst month, and the in-distribution "
            "threshold is calibrated as q95 of Earth's own per-cell worst-month leave-one-out NN "
            "distances, so Earth itself is ~95% in-distribution by construction"
        ),
        "contract": {
            "earth_base_npz": str(args.earth_base_npz),
            "reference": (
                "Earth features built from --earth-base-npz + currents SST. 決定論npz=再設計路線の学習分布 / "
                "HGB npz (base_earth_physics.npz)=配備中の凍結.ubjの学習分布。用途に応じて選ぶこと"
            ),
            "quantile_range": [args.quantile_low, args.quantile_high],
            "self_nn_sample_cells": args.self_nn_sample,
            "threshold_calibration": "q95 of per-cell worst-month LOO NN distance (matches the judgement granularity)",
            "nn_threshold_q95": threshold,
            "region_quantiles": "area-weighted",
            "elapsed_seconds": time.perf_counter() - started,
        },
        "scenarios": scenarios_report,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary["scenarios"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
