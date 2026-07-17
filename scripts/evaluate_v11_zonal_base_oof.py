"""次段階2 第2ラウンド: 帯状較正付き物理基礎場の厳格空間OOF（2026-07-17）.

弱点診断（reports/PHYSICS_BASE_CORRECTOR_2026-07-17.md）で、決定論物理基礎場には
大きな帯状バイアス（亜熱帯 +481mm 湿りすぎ、北方帯 -458mm 乾きすぎ、熱帯 +3.5°C、
極域温度）があると判明した。本スクリプトは基礎場に**緯度のみに依存する帯状較正**
（気温=月別加算オフセット、降水=月別乗算比、緯度方向に平滑化）を適用してから
128特徴を作り、v0.11 と同一の XGBoost 補正器を fold 再学習する厳格OOFで効果を測る。

- 較正は**各foldの学習経度帯のみ**から推定する（テスト帯の観測は使わない）。
  緯度のみの関数なので出界へそのまま転用できる（出界の緯度に同じ較正を適用）
- 配備用の全球較正プロファイル（全経度から推定）も別途保存する
- 診断専用。公式記録には触れない
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from netCDF4 import Dataset
from PIL import Image
from scipy.ndimage import gaussian_filter1d


SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shukkai_climate.emulator_v11 import build_feature_cube, classify_koppen


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def zonal_correction(
    observed_monthly: np.ndarray,
    base_monthly: np.ndarray,
    valid: np.ndarray,
    *,
    mode: str,
    smooth_sigma_deg: float,
    min_cells: int = 5,
    ratio_clip: tuple[float, float] = (1.0 / 3.0, 3.0),
) -> np.ndarray:
    """月×緯度の帯状較正を推定する（valid セルのみ・経度方向に集約）.

    mode="offset": 観測−基礎場の行平均（気温用）
    mode="ratio":  観測合計/基礎場合計の行比（降水用、clip あり）
    行内の面積重みは共通（cos lat）なので単純平均/合計で等価。
    有効セル不足の行は緯度方向の線形補間で埋め、gaussian_filter1d で平滑化する。
    """
    months, rows, _ = observed_monthly.shape
    profile = np.zeros((months, rows), dtype=float)
    for month in range(months):
        month_valid = valid & np.isfinite(observed_monthly[month]) & np.isfinite(base_monthly[month])
        counts = month_valid.sum(axis=1)
        usable = counts >= min_cells
        values = np.full(rows, np.nan)
        for row in np.where(usable)[0]:
            mask = month_valid[row]
            if mode == "offset":
                values[row] = float(np.mean(observed_monthly[month, row, mask] - base_monthly[month, row, mask]))
            else:
                denominator = float(np.sum(base_monthly[month, row, mask]))
                if denominator > 1e-6:
                    # clip は平滑化の前に行う: 乾燥帯の極端な生比（〜1e4）が
                    # ガウス平滑で隣接行へ漏れて天井に固定されるのを防ぐ
                    values[row] = float(
                        np.clip(
                            float(np.sum(observed_monthly[month, row, mask])) / denominator,
                            ratio_clip[0],
                            ratio_clip[1],
                        )
                    )
        known = np.isfinite(values)
        if not np.any(known):
            values[:] = 0.0 if mode == "offset" else 1.0
        else:
            indices = np.arange(rows)
            values = np.interp(indices, indices[known], values[known])
        values = gaussian_filter1d(values, sigma=smooth_sigma_deg, mode="nearest")
        if mode == "ratio":
            values = np.clip(values, ratio_clip[0], ratio_clip[1])
        profile[month] = values
    return profile


def apply_correction(base: dict[str, np.ndarray], t_offset: np.ndarray, p_ratio: np.ndarray) -> dict[str, np.ndarray]:
    corrected = dict(base)
    corrected["Tm"] = np.asarray(base["Tm"], dtype=float) + t_offset[:, :, None]
    corrected["Pm"] = np.clip(np.asarray(base["Pm"], dtype=float) * p_ratio[:, :, None], 0.0, None)
    corrected["Tann"] = corrected["Tm"].mean(axis=0)
    corrected["P"] = corrected["Pm"].sum(axis=0)
    return corrected


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict spatial OOF with zonally calibrated physics base fields")
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    parser.add_argument("--fold-count", type=int, default=6)
    parser.add_argument("--buffer-deg", type=float, default=15.0)
    parser.add_argument(
        "--base-npz",
        type=Path,
        default=ROOT / "outputs" / "v11_physics_base_earth" / "base_earth_physics_deterministic.npz",
    )
    parser.add_argument("--smooth-sigma-deg", type=float, default=3.0)
    parser.add_argument("--correct", choices=("both", "temperature", "precipitation"), default="both")
    args = parser.parse_args()
    started = time.perf_counter()

    oof_module = load_module(ROOT / "scripts" / "evaluate_v11_continuous_oof.py", "v11_oof_helpers")
    training_module = load_module(
        ROOT / "02_current_models" / "v11_earth" / "train_earth_v11.py", "v11_zonal_training"
    )
    evaluator = load_module(ROOT / "scripts" / "evaluate_earth_models.py", "v11_zonal_evaluator")
    config = load_json(ROOT / "config" / "v11_earth.json")
    training = config["training"]
    device = args.device or training["default_device"]
    seed = int(training["random_seed"])

    with np.load(args.base_npz) as source:
        base = {key: np.asarray(source[key]) for key in source.files}
    land = base["land"].astype(bool)
    elevation = np.asarray(base["elev"], dtype=float)
    physics = training_module.load_v10_physics()
    _, _, sst = physics["currents"](land, ~land)

    with Dataset(ROOT / config["paths"]["observed_climate"]) as climate:
        observed_precipitation = np.asarray(climate.variables["precipitation"][:].filled(np.nan))
        observed_temperature = np.asarray(climate.variables["air_temperature"][:].filled(np.nan))
    area_cell = np.broadcast_to(np.cos(np.radians(base["lat"]))[:, None], land.shape)
    area_monthly = np.broadcast_to(area_cell, observed_precipitation.shape).reshape(-1)
    precipitation_target = observed_precipitation.reshape(-1)
    temperature_target = observed_temperature.reshape(-1)

    precipitation_oof = np.zeros_like(observed_precipitation, dtype=np.float32)
    temperature_oof = np.zeros_like(observed_temperature, dtype=np.float32)
    feature_names_seen: tuple[str, ...] | None = None
    fold_contracts: list[dict[str, object]] = []

    def corrections_from(mask_columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        column_valid = land & mask_columns[None, :]
        t_offset = (
            zonal_correction(
                observed_temperature, base["Tm"], column_valid,
                mode="offset", smooth_sigma_deg=args.smooth_sigma_deg,
            )
            if args.correct in ("both", "temperature")
            else np.zeros((observed_temperature.shape[0], land.shape[0]))
        )
        p_ratio = (
            zonal_correction(
                observed_precipitation, base["Pm"], column_valid,
                mode="ratio", smooth_sigma_deg=args.smooth_sigma_deg,
            )
            if args.correct in ("both", "precipitation")
            else np.ones((observed_precipitation.shape[0], land.shape[0]))
        )
        return t_offset, p_ratio

    for fold_index in range(args.fold_count):
        test_columns, training_columns, excluded_columns = oof_module.longitude_fold_masks(
            base["lon"], fold_index, fold_count=args.fold_count, buffer_deg=args.buffer_deg
        )
        t_offset, p_ratio = corrections_from(training_columns)
        corrected = apply_correction(base, t_offset, p_ratio)
        feature_cube, feature_names = build_feature_cube(
            corrected,
            land,
            elevation,
            sst,
            physics,
            tilt_deg=float(config["earth"]["axial_tilt_deg"]),
            monsoon_strength=float(config["earth"]["monsoon_strength"]),
        )
        if feature_names_seen is None:
            feature_names_seen = tuple(feature_names)
        matrix = feature_cube.reshape(-1, feature_cube.shape[-1])

        training_land = land & training_columns[None, :]
        test_land = land & test_columns[None, :]
        training_monthly = np.broadcast_to(training_land, observed_precipitation.shape).reshape(-1)
        test_monthly = np.broadcast_to(test_land, observed_precipitation.shape).reshape(-1)

        precipitation_valid = training_monthly & np.isfinite(precipitation_target)
        precipitation_model = training_module.regressor(dict(training["precipitation"]), device, seed + fold_index)
        precipitation_model.fit(
            matrix[precipitation_valid],
            precipitation_target[precipitation_valid],
            sample_weight=area_monthly[precipitation_valid],
        )
        precipitation_oof.reshape(-1)[test_monthly] = np.clip(
            precipitation_model.predict(matrix[test_monthly]), 0.0, 2500.0
        )
        del precipitation_model

        temperature_valid = training_monthly & np.isfinite(temperature_target)
        temperature_model = training_module.regressor(dict(training["temperature"]), device, seed + 100 + fold_index)
        temperature_model.fit(
            matrix[temperature_valid],
            temperature_target[temperature_valid],
            sample_weight=area_monthly[temperature_valid],
        )
        temperature_oof.reshape(-1)[test_monthly] = temperature_model.predict(matrix[test_monthly])
        del temperature_model

        fold_contracts.append(
            {
                "fold": fold_index,
                "test_column_count": int(np.count_nonzero(test_columns)),
                "training_column_count": int(np.count_nonzero(training_columns)),
                "excluded_buffer_column_count": int(np.count_nonzero(excluded_columns)),
                "t_offset_range_c": [float(t_offset.min()), float(t_offset.max())],
                "p_ratio_range": [float(p_ratio.min()), float(p_ratio.max())],
            }
        )
        print(json.dumps({"completed_fold": fold_index + 1, "fold_count": args.fold_count}), flush=True)

    if np.any(~np.isfinite(precipitation_oof[:, land])) or np.any(~np.isfinite(temperature_oof[:, land])):
        raise RuntimeError("OOF prediction coverage is incomplete on land")

    classifier = config["classifier"]
    classes = classify_koppen(
        temperature_oof,
        precipitation_oof,
        elevation,
        land,
        base["lat"],
        c_boundary_c=float(classifier["c_boundary_c"]),
        highland_min_m=float(classifier["highland_min_m"]),
        dry_threshold_scale=float(classifier["dry_threshold_scale"]),
        desert_fraction=float(classifier["desert_fraction"]),
    )
    output_dir = ROOT / "outputs" / f"v11_zonal_base_oof_{args.correct}"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "earth_model_v11_zonal_base_oof.npz"
    np.savez_compressed(
        model_path,
        land=land,
        elev=elevation,
        P=precipitation_oof.sum(axis=0),
        Pm=precipitation_oof,
        Tann=temperature_oof.mean(axis=0),
        Tm=temperature_oof,
        K=classes,
        lat=base["lat"],
        lon=base["lon"],
    )

    # 配備用: 全経度から推定した較正プロファイル（緯度のみの関数なので出界へ転用可能）
    t_offset_full, p_ratio_full = corrections_from(np.ones(land.shape[1], dtype=bool))
    np.savez_compressed(
        output_dir / "zonal_correction_profile_earth.npz",
        t_offset_monthly_by_lat=t_offset_full,
        p_ratio_monthly_by_lat=p_ratio_full,
        lat=base["lat"],
        smooth_sigma_deg=args.smooth_sigma_deg,
    )

    observed_raw = np.asarray(Image.open(evaluator.OBSERVED_TIF), dtype=np.uint8)
    temperature_count = np.isfinite(observed_temperature).sum(axis=0)
    observed_annual_temperature = np.divide(
        np.nansum(observed_temperature, axis=0),
        temperature_count,
        out=np.full(temperature_count.shape, np.nan, dtype=float),
        where=temperature_count > 0,
    )
    with np.load(evaluator.OBSERVED_ELEVATION) as source:
        observed_elevation = np.asarray(source["elev"])
    regions = evaluator.load_region_masks(evaluator.REGIONS, base["lat"], base["lon"])
    evaluation, arrays = evaluator.evaluate(
        f"v11-zonal-base-oof-{args.correct}",
        model_path,
        observed_raw,
        observed_annual_temperature,
        observed_precipitation,
        observed_elevation,
        regions,
    )
    observed_classes = evaluator.map_observed(observed_raw)
    fold_metrics = []
    for fold_index in range(args.fold_count):
        test_columns, _, _ = oof_module.longitude_fold_masks(
            base["lon"], fold_index, fold_count=args.fold_count, buffer_deg=args.buffer_deg
        )
        fold_valid = arrays["valid"] & test_columns[None, :]
        confusion = evaluator.weighted_confusion(
            observed_classes, classes, fold_valid, area_cell, len(evaluator.MODEL_CODES)
        )
        fold_metrics.append(
            {"fold": fold_index, "detailed": evaluator.classification_metrics(confusion)["accuracy"]}
        )
    evaluation["fold_metrics"] = fold_metrics
    evaluation["status"] = "diagnostic_only_not_an_adoption_candidate"
    evaluation["contract"] = {
        "fold_count": args.fold_count,
        "buffer_deg": args.buffer_deg,
        "device": device,
        "base_npz": str(args.base_npz),
        "correct": args.correct,
        "smooth_sigma_deg": args.smooth_sigma_deg,
        "correction_is_latitude_only": True,
        "correction_fit_scope": "per-fold training columns only (deployment profile fit on all columns, saved separately)",
        "feature_count": len(feature_names_seen) if feature_names_seen else None,
        "folds": fold_contracts,
        "elapsed_seconds": time.perf_counter() - started,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "correct": args.correct,
                "detailed_accuracy": evaluation["detailed"]["accuracy"],
                "broad_accuracy": evaluation["broad"]["accuracy"],
                "temperature_rmse_c": evaluation["annual_temperature_c"]["rmse"],
                "precipitation_rmse_mm": evaluation["annual_precipitation_mm"]["rmse"],
                "fold_detailed": [round(f["detailed"], 4) for f in fold_metrics],
                "output": model_path.relative_to(ROOT).as_posix(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
