from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from netCDF4 import Dataset
from PIL import Image


SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shukkai_climate.emulator_v11 import classify_koppen


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Blend deep OOF + shallow OOF + base fields and sweep weights on buffered Earth OOF"
    )
    parser.add_argument(
        "--deep",
        type=Path,
        default=ROOT / "outputs" / "v11_continuous_oof" / "earth_model_v11_continuous_oof.npz",
    )
    parser.add_argument(
        "--shallow",
        type=Path,
        default=ROOT
        / "outputs"
        / "v11_continuous_oof_candidate_shallow_absolute"
        / "earth_model_v11_continuous_oof.npz",
    )
    parser.add_argument(
        "--base",
        type=Path,
        default=ROOT / "02_current_models" / "v11_earth" / "models" / "base_earth_physics.npz",
    )
    parser.add_argument(
        "--output-name",
        default="v11_oof_blend_sweep",
        help="outputs/ 直下の出力ディレクトリ名（既定は従来と同じ）",
    )
    args = parser.parse_args()
    evaluator = load_module(ROOT / "scripts" / "evaluate_earth_models.py", "v11_oof_blend_evaluator")
    config = load_json(ROOT / "config" / "v11_earth.json")
    deep_path = args.deep
    shallow_path = args.shallow
    base_path = args.base
    with np.load(deep_path) as source:
        deep = {key: np.asarray(source[key]) for key in source.files}
    with np.load(shallow_path) as source:
        shallow = {key: np.asarray(source[key]) for key in source.files}
    with np.load(base_path) as source:
        base = {key: np.asarray(source[key]) for key in source.files}
    for key in ("land", "lat", "lon", "elev"):
        if not np.array_equal(deep[key], shallow[key]) or not np.array_equal(deep[key], base[key]):
            raise ValueError(f"Blend input grid mismatch for {key}")

    land = deep["land"].astype(bool)
    weights = evaluator.area_weights(deep["lat"], len(deep["lon"]))
    observed_raw = np.asarray(Image.open(evaluator.OBSERVED_TIF), dtype=np.uint8)
    observed_classes = evaluator.map_observed(observed_raw)
    observed_broad = evaluator.map_broad(observed_classes)
    with Dataset(evaluator.OBSERVED_CLIMATE) as climate:
        observed_precipitation = np.asarray(climate.variables["precipitation"][:].filled(np.nan))
        observed_temperature = np.asarray(climate.variables["air_temperature"][:].filled(np.nan))
    temperature_count = np.isfinite(observed_temperature).sum(axis=0)
    observed_annual_temperature = np.divide(
        np.nansum(observed_temperature, axis=0),
        temperature_count,
        out=np.full(temperature_count.shape, np.nan, dtype=float),
        where=temperature_count > 0,
    )
    observed_annual_precipitation = np.nansum(observed_precipitation, axis=0)
    classifier = config["classifier"]
    valid_observed = (observed_classes >= 0) & land
    candidates: list[dict[str, object]] = []

    for shallow_weight in np.linspace(0.0, 1.0, 11):
        machine_temperature = (1.0 - shallow_weight) * deep["Tm"] + shallow_weight * shallow["Tm"]
        machine_precipitation = (1.0 - shallow_weight) * deep["Pm"] + shallow_weight * shallow["Pm"]
        for base_weight in np.linspace(0.0, 1.0, 11):
            temperature = (1.0 - base_weight) * machine_temperature + base_weight * base["Tm"]
            precipitation = np.clip(
                (1.0 - base_weight) * machine_precipitation + base_weight * base["Pm"],
                0.0,
                2500.0,
            )
            classes = classify_koppen(
                temperature,
                precipitation,
                deep["elev"],
                land,
                deep["lat"],
                c_boundary_c=float(classifier["c_boundary_c"]),
                highland_min_m=float(classifier["highland_min_m"]),
                dry_threshold_scale=float(classifier["dry_threshold_scale"]),
                desert_fraction=float(classifier["desert_fraction"]),
            )
            predicted_broad = evaluator.map_broad(classes)
            detailed_confusion = evaluator.weighted_confusion(
                observed_classes,
                classes,
                valid_observed,
                weights,
                len(evaluator.MODEL_CODES),
            )
            broad_valid = valid_observed & (observed_broad >= 0) & (predicted_broad >= 0)
            broad_confusion = evaluator.weighted_confusion(
                observed_broad,
                predicted_broad,
                broad_valid,
                weights,
                len(evaluator.BROAD_CODES),
            )
            fold_detailed: list[float] = []
            fold_broad: list[float] = []
            for fold_index in range(6):
                start = -180.0 + fold_index * 60.0
                end = start + 60.0
                fold_columns = (deep["lon"] >= start) & (deep["lon"] < end)
                fold_valid = valid_observed & fold_columns[None, :]
                fold_detailed.append(
                    evaluator.classification_metrics(
                        evaluator.weighted_confusion(
                            observed_classes,
                            classes,
                            fold_valid,
                            weights,
                            len(evaluator.MODEL_CODES),
                        )
                    )["accuracy"]
                )
                fold_broad_valid = fold_valid & (observed_broad >= 0) & (predicted_broad >= 0)
                fold_broad.append(
                    evaluator.classification_metrics(
                        evaluator.weighted_confusion(
                            observed_broad,
                            predicted_broad,
                            fold_broad_valid,
                            weights,
                            len(evaluator.BROAD_CODES),
                        )
                    )["accuracy"]
                )
            detailed = evaluator.classification_metrics(detailed_confusion)
            broad = evaluator.classification_metrics(broad_confusion)
            phase = evaluator.precipitation_seasonality_metrics(
                observed_precipitation,
                precipitation,
                valid_observed,
                weights,
            )
            candidates.append(
                {
                    "shallow_weight": float(shallow_weight),
                    "base_physics_weight": float(base_weight),
                    "detailed_accuracy": detailed["accuracy"],
                    "broad_accuracy": broad["accuracy"],
                    "worst_fold_detailed_accuracy": min(fold_detailed),
                    "worst_fold_broad_accuracy": min(fold_broad),
                    "annual_temperature_rmse_c": evaluator.weighted_error(
                        observed_annual_temperature,
                        temperature.mean(axis=0),
                        valid_observed,
                        weights,
                    )["rmse"],
                    "annual_precipitation_rmse_mm": evaluator.weighted_error(
                        observed_annual_precipitation,
                        precipitation.sum(axis=0),
                        valid_observed,
                        weights,
                    )["rmse"],
                    "phase_error_median_months": phase["phase_error_months"]["weighted_median"],
                    "phase_error_p90_months": phase["phase_error_months"]["weighted_p90"],
                }
            )

    for candidate in candidates:
        candidate["robust_score"] = (
            0.4 * candidate["detailed_accuracy"]
            + 0.2 * candidate["broad_accuracy"]
            + 0.2 * candidate["worst_fold_detailed_accuracy"]
            + 0.2 * candidate["worst_fold_broad_accuracy"]
        )
    best_detailed = max(candidates, key=lambda item: item["detailed_accuracy"])
    best_robust = max(candidates, key=lambda item: item["robust_score"])

    shallow_weight = best_robust["shallow_weight"]
    base_weight = best_robust["base_physics_weight"]
    machine_temperature = (1.0 - shallow_weight) * deep["Tm"] + shallow_weight * shallow["Tm"]
    machine_precipitation = (1.0 - shallow_weight) * deep["Pm"] + shallow_weight * shallow["Pm"]
    best_temperature = (1.0 - base_weight) * machine_temperature + base_weight * base["Tm"]
    best_precipitation = np.clip(
        (1.0 - base_weight) * machine_precipitation + base_weight * base["Pm"],
        0.0,
        2500.0,
    )
    best_classes = classify_koppen(
        best_temperature,
        best_precipitation,
        deep["elev"],
        land,
        deep["lat"],
        c_boundary_c=float(classifier["c_boundary_c"]),
        highland_min_m=float(classifier["highland_min_m"]),
        dry_threshold_scale=float(classifier["dry_threshold_scale"]),
        desert_fraction=float(classifier["desert_fraction"]),
    )
    output_dir = ROOT / "outputs" / args.output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "best_robust_oof.npz",
        land=land,
        elev=deep["elev"],
        P=best_precipitation.sum(axis=0),
        Pm=best_precipitation,
        Tann=best_temperature.mean(axis=0),
        Tm=best_temperature,
        K=best_classes,
        lat=deep["lat"],
        lon=deep["lon"],
    )
    report = {
        "method": "Global continuous-field blend selected only on buffered Earth OOF; no region/lore-adaptive weights",
        "inputs": {
            "deep": deep_path.resolve().relative_to(ROOT).as_posix()
            if deep_path.resolve().is_relative_to(ROOT)
            else str(deep_path),
            "shallow": shallow_path.resolve().relative_to(ROOT).as_posix()
            if shallow_path.resolve().is_relative_to(ROOT)
            else str(shallow_path),
            "base_physics": base_path.resolve().relative_to(ROOT).as_posix()
            if base_path.resolve().is_relative_to(ROOT)
            else str(base_path),
        },
        "selection": {
            "robust_score_definition": "0.4*detailed + 0.2*broad + 0.2*worst_fold_detailed + 0.2*worst_fold_broad",
            "best_detailed": best_detailed,
            "best_robust": best_robust,
        },
        "candidates": candidates,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["selection"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
