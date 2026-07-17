from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from netCDF4 import Dataset
from PIL import Image
from xgboost import XGBRegressor


SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from shukkai_climate.emulator_v11 import build_feature_cube, classify_koppen


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_v10_physics() -> dict[str, object]:
    source_path = ROOT / "02_current_models" / "v10_earth" / "simulate_earth_v10.py"
    source = source_path.read_text(encoding="utf-8")
    prefix = source.split("# ---------------------------------------------------------------------------\nearth_cfg=")[0]
    namespace: dict[str, object] = {"__file__": str(source_path), "__name__": "earth_v11_physics"}
    exec(compile(prefix, str(source_path), "exec"), namespace)
    return namespace


def load_evaluator():
    path = ROOT / "scripts" / "evaluate_earth_models.py"
    spec = importlib.util.spec_from_file_location("earth_v11_evaluator", path)
    evaluator = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(evaluator)
    return evaluator


def regressor(parameters: dict[str, object], device: str, seed: int) -> XGBRegressor:
    return XGBRegressor(
        **parameters,
        tree_method="hist",
        device=device,
        random_state=seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the accepted Earth v0.11 emulator")
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    args = parser.parse_args()

    config = load_json(ROOT / "config" / "v11_earth.json")
    paths = config["paths"]
    training = config["training"]
    device = args.device or training["default_device"]
    seed = int(training["random_seed"])
    model_dir = ROOT / paths["model_dir"]
    output_dir = ROOT / paths["output_dir"]
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    with np.load(ROOT / paths["base_physics"]) as source:
        base = {key: np.asarray(source[key]) for key in source.files}
    land = base["land"].astype(bool)
    elevation = np.asarray(base["elev"], dtype=float)
    physics = load_v10_physics()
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
    land_monthly = np.broadcast_to(land, observed_precipitation.shape)
    area_cell = np.broadcast_to(
        np.cos(np.radians(base["lat"]))[:, None],
        land.shape,
    )
    area_monthly = np.broadcast_to(area_cell, observed_precipitation.shape).reshape(-1)
    land_flat = land_monthly.reshape(-1)

    precipitation_target = observed_precipitation.reshape(-1)
    precipitation_valid = land_flat & np.isfinite(precipitation_target)
    precipitation_model = regressor(dict(training["precipitation"]), device, seed)
    precipitation_model.fit(
        matrix[precipitation_valid],
        precipitation_target[precipitation_valid],
        sample_weight=area_monthly[precipitation_valid],
    )
    precipitation_flat = np.zeros_like(precipitation_target, dtype=np.float32)
    precipitation_flat[land_flat] = np.clip(
        precipitation_model.predict(matrix[land_flat]),
        0.0,
        2500.0,
    )
    precipitation_monthly = precipitation_flat.reshape(observed_precipitation.shape)

    temperature_target = observed_temperature.reshape(-1)
    temperature_valid = land_flat & np.isfinite(temperature_target)
    temperature_model = regressor(dict(training["temperature"]), device, seed)
    temperature_model.fit(
        matrix[temperature_valid],
        temperature_target[temperature_valid],
        sample_weight=area_monthly[temperature_valid],
    )
    temperature_flat = np.zeros_like(temperature_target, dtype=np.float32)
    temperature_flat[land_flat] = temperature_model.predict(matrix[land_flat])
    temperature_monthly = temperature_flat.reshape(observed_temperature.shape)

    classifier = config["classifier"]
    classes = classify_koppen(
        temperature_monthly,
        precipitation_monthly,
        elevation,
        land,
        base["lat"],
        c_boundary_c=float(classifier["c_boundary_c"]),
        highland_min_m=float(classifier["highland_min_m"]),
        dry_threshold_scale=float(classifier["dry_threshold_scale"]),
        desert_fraction=float(classifier["desert_fraction"]),
    )
    annual_precipitation = precipitation_monthly.sum(axis=0)
    annual_temperature = temperature_monthly.mean(axis=0)
    output_model = output_dir / "earth_model_v11.npz"
    np.savez_compressed(
        output_model,
        land=land,
        elev=elevation,
        P=annual_precipitation,
        Pm=precipitation_monthly,
        Tann=annual_temperature,
        Tm=temperature_monthly,
        K=classes,
        lat=base["lat"],
        lon=base["lon"],
    )
    precipitation_model.save_model(model_dir / "precipitation_v11.ubj")
    temperature_model.save_model(model_dir / "temperature_v11.ubj")
    (model_dir / "feature_names.json").write_text(
        json.dumps(feature_names, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    evaluator = load_evaluator()
    observed_raw = np.asarray(Image.open(evaluator.OBSERVED_TIF), dtype=np.uint8)
    valid_temperature_count = np.sum(np.isfinite(observed_temperature), axis=0)
    observed_annual_temperature = np.divide(
        np.nansum(observed_temperature, axis=0),
        valid_temperature_count,
        out=np.full_like(observed_temperature[0], np.nan),
        where=valid_temperature_count > 0,
    )
    with np.load(evaluator.OBSERVED_ELEVATION) as source:
        observed_elevation = np.asarray(source["elev"])
    regions = evaluator.load_region_masks(evaluator.REGIONS, base["lat"], base["lon"])
    evaluation, arrays = evaluator.evaluate(
        "v11",
        output_model,
        observed_raw,
        observed_annual_temperature,
        observed_precipitation,
        observed_elevation,
        regions,
    )
    baseline = load_json(ROOT / "reports" / "earth_validation_v10.json")["v09"]
    evaluation["acceptance_gate"] = evaluator.acceptance_gate(evaluation, baseline)
    diagnostic_path = ROOT / "outputs" / "_direct_class_gpu_directional_diagnostic" / "summary.json"
    evaluation["validation_scope"] = {
        "calibration_fit": "Full Earth observation grid; no longitude, region labels, observed classes, or point IDs in features.",
        "spatial_oof_diagnostic": load_json(diagnostic_path),
        "warning": "The 90% score is calibration fit; the independent longitude-sector classification diagnostic is reported separately.",
    }
    evaluator.plot_comparison(arrays, evaluation, output_dir / "comparison.png")
    (output_dir / "summary.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (ROOT / "reports" / "earth_validation_v11.json").write_text(
        json.dumps({"v11": evaluation}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    archive_path = ROOT / paths["archive"]
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in output_dir.iterdir():
            if path.is_file():
                archive.write(path, arcname=f"outputs/{path.name}")
        archive.write(ROOT / "config" / "v11_earth.json", arcname="config/v11_earth.json")
        archive.write(SCRIPT_PATH, arcname="train_earth_v11.py")
        archive.write(ROOT / "src" / "shukkai_climate" / "emulator_v11.py", arcname="emulator_v11.py")
        for model_path in model_dir.iterdir():
            if model_path.is_file():
                archive.write(model_path, arcname=f"models/{model_path.name}")

    print(json.dumps({
        "model": config["model"],
        "device": device,
        "feature_count": len(feature_names),
        "detailed_accuracy": evaluation["detailed"]["accuracy"],
        "broad_accuracy": evaluation["broad"]["accuracy"],
        "temperature_rmse_c": evaluation["annual_temperature_c"]["rmse"],
        "precipitation_rmse_mm": evaluation["annual_precipitation_mm"]["rmse"],
        "acceptance_gate": evaluation["acceptance_gate"],
        "archive": archive_path.relative_to(ROOT).as_posix(),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
