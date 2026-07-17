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


def feature_names_match(feature_names, deployed_names) -> bool:
    """Compare feature-name sequences by content; tuple vs list must not matter."""
    return tuple(feature_names) == tuple(deployed_names)


def circular_distance_degrees(longitude: np.ndarray, boundary: float) -> np.ndarray:
    return np.abs((longitude - boundary + 180.0) % 360.0 - 180.0)


def longitude_fold_masks(
    longitude: np.ndarray,
    fold_index: int,
    *,
    fold_count: int = 6,
    buffer_deg: float = 24.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return test, training, and excluded-buffer longitude columns."""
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


def scaled_parameters(parameters: dict[str, object], scale: float) -> dict[str, object]:
    result = dict(parameters)
    result["n_estimators"] = max(1, int(round(int(result["n_estimators"]) * scale)))
    return result


def regularized_parameters(parameters: dict[str, object], profile: str) -> dict[str, object]:
    result = dict(parameters)
    if profile == "deployed":
        return result
    if profile == "conservative":
        result.update(
            max_depth=5,
            min_child_weight=24.0,
            subsample=0.85,
            colsample_bytree=0.75,
            reg_lambda=32.0,
            reg_alpha=0.1,
        )
        return result
    if profile == "shallow":
        result.update(
            max_depth=4,
            min_child_weight=40.0,
            subsample=0.80,
            colsample_bytree=0.70,
            reg_lambda=48.0,
            reg_alpha=0.2,
        )
        return result
    raise ValueError(f"Unknown regularization profile: {profile}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Buffered longitude-sector OOF for the deployed v0.11 monthly T/P regression pipeline"
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    parser.add_argument("--fold-count", type=int, default=6)
    parser.add_argument("--buffer-deg", type=float, default=24.0)
    parser.add_argument("--estimator-scale", type=float, default=1.0)
    parser.add_argument("--profile", choices=("deployed", "conservative", "shallow"), default="deployed")
    parser.add_argument("--target-mode", choices=("absolute", "base_residual"), default="absolute")
    parser.add_argument("--adopt-report", action="store_true")
    parser.add_argument(
        "--base-npz",
        type=Path,
        default=None,
        help="基礎場npzの差し替え（既定: config の base_physics）。診断用。--adopt-report とは併用不可",
    )
    args = parser.parse_args()
    if args.adopt_report and args.base_npz is not None:
        raise ValueError("--base-npz による基礎場差し替え結果を公式記録へ採用してはならない")
    if args.fold_count < 3:
        raise ValueError("At least three longitude folds are required")
    if not 0.0 <= args.buffer_deg < 180.0 / args.fold_count:
        raise ValueError("buffer-deg must be non-negative and smaller than one fold width")
    if not 0.0 < args.estimator_scale <= 1.0:
        raise ValueError("estimator-scale must be within (0, 1]")

    training_module = load_module(
        ROOT / "02_current_models" / "v11_earth" / "train_earth_v11.py",
        "v11_continuous_oof_training",
    )
    evaluator = load_module(ROOT / "scripts" / "evaluate_earth_models.py", "v11_continuous_oof_evaluator")
    config = load_json(ROOT / "config" / "v11_earth.json")
    paths = config["paths"]
    training = config["training"]
    device = args.device or training["default_device"]
    seed = int(training["random_seed"])

    base_path = args.base_npz if args.base_npz is not None else ROOT / paths["base_physics"]
    with np.load(base_path) as source:
        base = {key: np.asarray(source[key]) for key in source.files}
    land = base["land"].astype(bool)
    elevation = np.asarray(base["elev"], dtype=float)
    physics = training_module.load_v10_physics()
    _, _, sst = physics["currents"](land, ~land)
    feature_cube, feature_names = build_feature_cube(
        base,
        land,
        elevation,
        sst,
        physics,
        tilt_deg=float(config["earth"]["axial_tilt_deg"]),
        monsoon_strength=float(config["earth"]["monsoon_strength"]),
    )
    matrix = feature_cube.reshape(-1, feature_cube.shape[-1])

    with Dataset(ROOT / paths["observed_climate"]) as climate:
        observed_precipitation = np.asarray(climate.variables["precipitation"][:].filled(np.nan))
        observed_temperature = np.asarray(climate.variables["air_temperature"][:].filled(np.nan))
    area_cell = np.broadcast_to(np.cos(np.radians(base["lat"]))[:, None], land.shape)
    area_monthly = np.broadcast_to(area_cell, observed_precipitation.shape).reshape(-1)
    precipitation_target = observed_precipitation.reshape(-1)
    temperature_target = observed_temperature.reshape(-1)
    base_temperature = matrix[:, feature_names.index("base_temperature")] * 30.0
    base_log_precipitation = matrix[:, feature_names.index("log_base_monthly_precipitation")]
    if args.target_mode == "base_residual":
        precipitation_target = np.log1p(precipitation_target) - base_log_precipitation
        temperature_target = temperature_target - base_temperature
    precipitation_oof = np.zeros_like(observed_precipitation, dtype=np.float32)
    temperature_oof = np.zeros_like(observed_temperature, dtype=np.float32)
    fold_contracts: list[dict[str, object]] = []
    started = time.perf_counter()

    for fold_index in range(args.fold_count):
        test_columns, training_columns, excluded_columns = longitude_fold_masks(
            base["lon"],
            fold_index,
            fold_count=args.fold_count,
            buffer_deg=args.buffer_deg,
        )
        training_land = land & training_columns[None, :]
        test_land = land & test_columns[None, :]
        training_monthly = np.broadcast_to(training_land, observed_precipitation.shape).reshape(-1)
        test_monthly = np.broadcast_to(test_land, observed_precipitation.shape).reshape(-1)

        precipitation_valid = training_monthly & np.isfinite(precipitation_target)
        precipitation_parameters = regularized_parameters(training["precipitation"], args.profile)
        if args.target_mode == "base_residual":
            precipitation_parameters.update(objective="reg:squarederror", eval_metric="rmse")
            precipitation_parameters.pop("tweedie_variance_power", None)
        precipitation_model = training_module.regressor(
            scaled_parameters(precipitation_parameters, args.estimator_scale),
            device,
            seed + fold_index,
        )
        precipitation_model.fit(
            matrix[precipitation_valid],
            precipitation_target[precipitation_valid],
            sample_weight=area_monthly[precipitation_valid],
        )
        precipitation_prediction = precipitation_model.predict(matrix[test_monthly])
        if args.target_mode == "base_residual":
            precipitation_prediction = np.expm1(base_log_precipitation[test_monthly] + precipitation_prediction)
        precipitation_oof.reshape(-1)[test_monthly] = np.clip(precipitation_prediction, 0.0, 2500.0)
        del precipitation_model

        temperature_valid = training_monthly & np.isfinite(temperature_target)
        temperature_model = training_module.regressor(
            scaled_parameters(regularized_parameters(training["temperature"], args.profile), args.estimator_scale),
            device,
            seed + 100 + fold_index,
        )
        temperature_model.fit(
            matrix[temperature_valid],
            temperature_target[temperature_valid],
            sample_weight=area_monthly[temperature_valid],
        )
        temperature_prediction = temperature_model.predict(matrix[test_monthly])
        if args.target_mode == "base_residual":
            temperature_prediction = base_temperature[test_monthly] + temperature_prediction
        temperature_oof.reshape(-1)[test_monthly] = temperature_prediction
        del temperature_model

        fold_contracts.append(
            {
                "fold": fold_index,
                "test_longitude_start_deg": -180.0 + fold_index * 360.0 / args.fold_count,
                "test_longitude_end_deg": -180.0 + (fold_index + 1) * 360.0 / args.fold_count,
                "test_column_count": int(np.count_nonzero(test_columns)),
                "training_column_count": int(np.count_nonzero(training_columns)),
                "excluded_buffer_column_count": int(np.count_nonzero(excluded_columns)),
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
    if args.base_npz is not None:
        output_name = f"v11_continuous_oof_custom_base_{base_path.stem}_{args.profile}_{args.target_mode}"
    elif args.profile == "deployed" and args.target_mode == "absolute":
        output_name = "v11_continuous_oof"
    else:
        output_name = f"v11_continuous_oof_candidate_{args.profile}_{args.target_mode}"
    output_dir = ROOT / "outputs" / output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "earth_model_v11_continuous_oof.npz"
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
        "v11-continuous-buffered-longitude-oof",
        model_path,
        observed_raw,
        observed_annual_temperature,
        observed_precipitation,
        observed_elevation,
        regions,
    )
    observed_classes = evaluator.map_observed(observed_raw)
    observed_broad = evaluator.map_broad(observed_classes)
    predicted_broad = evaluator.map_broad(classes)
    observed_annual_precipitation = np.nansum(observed_precipitation, axis=0)
    fold_metrics: list[dict[str, object]] = []
    for fold_index in range(args.fold_count):
        test_columns, _, _ = longitude_fold_masks(
            base["lon"],
            fold_index,
            fold_count=args.fold_count,
            buffer_deg=args.buffer_deg,
        )
        fold_valid = arrays["valid"] & test_columns[None, :]
        detailed_confusion = evaluator.weighted_confusion(
            observed_classes,
            classes,
            fold_valid,
            area_cell,
            len(evaluator.MODEL_CODES),
        )
        broad_valid = fold_valid & (observed_broad >= 0) & (predicted_broad >= 0)
        broad_confusion = evaluator.weighted_confusion(
            observed_broad,
            predicted_broad,
            broad_valid,
            area_cell,
            len(evaluator.BROAD_CODES),
        )
        phase = evaluator.precipitation_seasonality_metrics(
            observed_precipitation,
            precipitation_oof,
            fold_valid,
            area_cell,
        )
        fold_metrics.append(
            {
                "fold": fold_index,
                "test_longitude_start_deg": -180.0 + fold_index * 360.0 / args.fold_count,
                "test_longitude_end_deg": -180.0 + (fold_index + 1) * 360.0 / args.fold_count,
                "detailed": evaluator.classification_metrics(detailed_confusion),
                "broad": evaluator.classification_metrics(broad_confusion),
                "annual_temperature_c": evaluator.weighted_error(
                    observed_annual_temperature,
                    temperature_oof.mean(axis=0),
                    fold_valid,
                    area_cell,
                ),
                "annual_precipitation_mm": evaluator.weighted_error(
                    observed_annual_precipitation,
                    precipitation_oof.sum(axis=0),
                    fold_valid,
                    area_cell,
                ),
                "phase_error_months": phase["phase_error_months"],
            }
        )
    evaluation["fold_metrics"] = fold_metrics
    evaluation["status"] = "diagnostic_only_not_an_adoption_candidate"
    evaluation["method"] = (
        "Monthly T/P XGB regressors retrained per fold, followed by the deployed rule classifier; "
        f"{args.fold_count} disjoint longitude test sectors with cyclic boundary buffers; "
        "no lore or observed classes in features"
    )
    evaluation["contract"] = {
        "fold_count": args.fold_count,
        "buffer_deg": args.buffer_deg,
        "estimator_scale": args.estimator_scale,
        "regularization_profile": args.profile,
        "target_mode": args.target_mode,
        "device": device,
        "base_npz": base_path.relative_to(ROOT).as_posix() if base_path.is_relative_to(ROOT) else str(base_path),
        "feature_count": len(feature_names),
        "feature_names_match_deployed": feature_names_match(
            feature_names,
            load_json(ROOT / "02_current_models" / "v11_earth" / "models" / "feature_names.json"),
        ),
        "folds": fold_contracts,
        "elapsed_seconds": time.perf_counter() - started,
    }
    evaluator.plot_comparison(arrays, evaluation, output_dir / "comparison.png")
    (output_dir / "summary.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if args.adopt_report:
        if args.profile != "deployed" or args.target_mode != "absolute" or args.estimator_scale != 1.0:
            raise ValueError("Only the full deployed/absolute OOF may be adopted into the official report")
        report_path = ROOT / "reports" / "earth_validation_v11.json"
        report = load_json(report_path)
        compact = {
            key: evaluation[key]
            for key in (
                "status",
                "method",
                "contract",
                "valid_land_area_fraction_of_observed",
                "detailed",
                "broad",
                "boundary_distance_km",
                "annual_temperature_c",
                "annual_precipitation_mm",
                "monthly_precipitation_mm",
                "monthly_precipitation_seasonality",
                "fold_metrics",
            )
        }
        report["v11"]["validation_scope"]["continuous_pipeline_spatial_oof"] = compact
        report["v11"]["validation_scope"]["warning"] = (
            "The full-grid score is calibration fit. Transfer claims must use the deployed continuous-pipeline "
            "buffered longitude OOF diagnostic; the older direct-class OOF remains a separate diagnostic."
        )
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "detailed_accuracy": evaluation["detailed"]["accuracy"],
                "broad_accuracy": evaluation["broad"]["accuracy"],
                "temperature_rmse_c": evaluation["annual_temperature_c"]["rmse"],
                "precipitation_rmse_mm": evaluation["annual_precipitation_mm"]["rmse"],
                "monthly_precipitation_rmse_mm": evaluation["monthly_precipitation_mm"]["rmse"],
                "phase_error_median_months": evaluation["monthly_precipitation_seasonality"]["phase_error_months"]["weighted_median"],
                "phase_error_p90_months": evaluation["monthly_precipitation_seasonality"]["phase_error_months"]["weighted_p90"],
                "output": model_path.relative_to(ROOT).as_posix(),
                "adopted_into_report": args.adopt_report,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
