from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from netCDF4 import Dataset
from PIL import Image


SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shukkai_climate.emulator_v11 import classify_koppen


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_evaluator():
    path = ROOT / "scripts" / "evaluate_earth_models.py"
    spec = importlib.util.spec_from_file_location("earth_season_phase_evaluator", path)
    evaluator = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(evaluator)
    return evaluator


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and optionally adopt the v0.11 season-phase correction")
    parser.add_argument("--adopt", action="store_true")
    args = parser.parse_args()
    config = load_json(ROOT / "config" / "v11_earth.json")
    evaluator = load_evaluator()
    source_path = ROOT / "outputs" / "v11_earth" / "earth_model_v11.npz"
    output_dir = ROOT / "outputs" / "v11_earth_season_phase_fix"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "earth_model_v11_season_phase_fix.npz"

    with np.load(source_path) as source:
        model = {key: np.asarray(source[key]) for key in source.files}
    classifier = config["classifier"]
    corrected = classify_koppen(
        model["Tm"],
        model["Pm"],
        model["elev"],
        model["land"].astype(bool),
        model["lat"],
        c_boundary_c=float(classifier["c_boundary_c"]),
        highland_min_m=float(classifier["highland_min_m"]),
        dry_threshold_scale=float(classifier["dry_threshold_scale"]),
        desert_fraction=float(classifier["desert_fraction"]),
    )
    np.savez_compressed(output_path, **{**model, "K": corrected})

    observed_raw = np.asarray(Image.open(evaluator.OBSERVED_TIF), dtype=np.uint8)
    with Dataset(evaluator.OBSERVED_CLIMATE) as climate:
        observed_precipitation = np.asarray(climate.variables["precipitation"][:].filled(np.nan))
        observed_temperature = np.asarray(climate.variables["air_temperature"][:].filled(np.nan))
    valid_temperature_count = np.sum(np.isfinite(observed_temperature), axis=0)
    observed_annual_temperature = np.divide(
        np.nansum(observed_temperature, axis=0),
        valid_temperature_count,
        out=np.full_like(observed_temperature[0], np.nan),
        where=valid_temperature_count > 0,
    )
    with np.load(evaluator.OBSERVED_ELEVATION) as elevation:
        observed_elevation = np.asarray(elevation["elev"])
    regions = evaluator.load_region_masks(evaluator.REGIONS, model["lat"], model["lon"])
    evaluation, arrays = evaluator.evaluate(
        "v11-season-phase-fix",
        output_path,
        observed_raw,
        observed_annual_temperature,
        observed_precipitation,
        observed_elevation,
        regions,
    )
    baseline = load_json(ROOT / "reports" / "earth_validation_v10.json")["v09"]
    evaluation["acceptance_gate"] = evaluator.acceptance_gate(evaluation, baseline)
    previous = load_json(ROOT / "reports" / "earth_validation_v11.json")["v11"]
    weights = np.cos(np.radians(model["lat"]))[:, None]
    land = model["land"].astype(bool)
    changed = land & (corrected != model["K"])
    change_pct = float(np.sum(weights * changed) / np.sum(weights * land) * 100.0)
    previous_fix = previous.get("season_phase_fix", {})
    already_adopted = previous_fix.get("status") == "adopted" and not np.any(changed)
    current_fix = {
        "old_northern_summer": "May-October",
        "corrected_northern_summer": "April-September",
        "old_southern_summer": "November-April",
        "corrected_southern_summer": "October-March",
        "changed_land_area_pct": change_pct,
        "previous_detailed_accuracy": previous["detailed"]["accuracy"],
        "detailed_accuracy_delta": evaluation["detailed"]["accuracy"] - previous["detailed"]["accuracy"],
        "previous_broad_accuracy": previous["broad"]["accuracy"],
        "broad_accuracy_delta": evaluation["broad"]["accuracy"] - previous["broad"]["accuracy"],
        "continuous_fields_retrained": False,
    }
    if already_adopted:
        # Re-running --adopt must refresh diagnostics without erasing the
        # original before/after effect of the calendar correction.
        for key in (
            "changed_land_area_pct",
            "previous_detailed_accuracy",
            "detailed_accuracy_delta",
            "previous_broad_accuracy",
            "broad_accuracy_delta",
        ):
            if key in previous_fix:
                current_fix[key] = previous_fix[key]
    evaluation["season_phase_fix"] = current_fix
    evaluation["validation_scope"] = previous["validation_scope"]
    (output_dir / "summary.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    evaluator.plot_comparison(arrays, evaluation, output_dir / "comparison.png")
    if args.adopt:
        official_output = ROOT / "outputs" / "v11_earth"
        # 公式成果物を上書きする前に必ず退避する（無バックアップ上書き事故の防止）
        backup_stamp = time.strftime("%Y%m%dT%H%M%S")
        for original in (
            source_path,
            official_output / "summary.json",
            ROOT / "reports" / "earth_validation_v11.json",
        ):
            if original.exists():
                shutil.copy2(original, original.with_name(f"{original.name}.pre_adopt_{backup_stamp}.bak"))
        np.savez_compressed(source_path, **{**model, "K": corrected})
        evaluation["model"] = "v11"
        evaluation["path"] = source_path.relative_to(ROOT).as_posix()
        evaluation["season_phase_fix"]["status"] = "adopted"
        (official_output / "summary.json").write_text(
            json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (ROOT / "reports" / "earth_validation_v11.json").write_text(
            json.dumps({"v11": evaluation}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        evaluator.plot_comparison(arrays, evaluation, official_output / "comparison.png")
        archive_path = ROOT / config["paths"]["archive"]
        model_dir = ROOT / config["paths"]["model_dir"]
        with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in official_output.iterdir():
                if path.is_file() and not path.name.endswith(".bak"):
                    archive.write(path, arcname=f"outputs/{path.name}")
            archive.write(ROOT / "config" / "v11_earth.json", arcname="config/v11_earth.json")
            archive.write(ROOT / "02_current_models" / "v11_earth" / "train_earth_v11.py", arcname="train_earth_v11.py")
            archive.write(ROOT / "src" / "shukkai_climate" / "emulator_v11.py", arcname="emulator_v11.py")
            archive.write(SCRIPT_PATH, arcname=f"scripts/{SCRIPT_PATH.name}")
            for model_path in model_dir.iterdir():
                if model_path.is_file():
                    archive.write(model_path, arcname=f"models/{model_path.name}")
    print(
        json.dumps(
            {
                "detailed_accuracy": evaluation["detailed"]["accuracy"],
                "broad_accuracy": evaluation["broad"]["accuracy"],
                "changed_land_area_pct": change_pct,
                "acceptance_gate": evaluation["acceptance_gate"],
                "adopted": args.adopt,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
