from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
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


def main() -> None:
    evaluator = load_module(ROOT / "scripts" / "evaluate_earth_models.py", "v11_oof_classifier_evaluator")
    source_path = ROOT / "outputs" / "v11_oof_blend_sweep" / "best_robust_oof.npz"
    with np.load(source_path) as source:
        data = {key: np.asarray(source[key]) for key in source.files}
    land = data["land"].astype(bool)
    weights = evaluator.area_weights(data["lat"], len(data["lon"]))
    observed = evaluator.map_observed(np.asarray(Image.open(evaluator.OBSERVED_TIF), dtype=np.uint8))
    observed_broad = evaluator.map_broad(observed)
    valid = (observed >= 0) & land
    candidates: list[dict[str, object]] = []

    for dry_scale in (0.89, 0.91, 0.93, 0.94, 0.95, 0.97, 0.99):
        for desert_fraction in (0.50, 0.52, 0.54, 0.56, 0.58):
            for c_boundary in (-3.0, 0.0):
                for highland in (2500.0, 2800.0, 3200.0):
                    classes = classify_koppen(
                        data["Tm"],
                        data["Pm"],
                        data["elev"],
                        land,
                        data["lat"],
                        c_boundary_c=c_boundary,
                        highland_min_m=highland,
                        dry_threshold_scale=dry_scale,
                        desert_fraction=desert_fraction,
                    )
                    predicted_broad = evaluator.map_broad(classes)
                    detailed = evaluator.classification_metrics(
                        evaluator.weighted_confusion(
                            observed,
                            classes,
                            valid,
                            weights,
                            len(evaluator.MODEL_CODES),
                        )
                    )
                    broad_valid = valid & (observed_broad >= 0) & (predicted_broad >= 0)
                    broad = evaluator.classification_metrics(
                        evaluator.weighted_confusion(
                            observed_broad,
                            predicted_broad,
                            broad_valid,
                            weights,
                            len(evaluator.BROAD_CODES),
                        )
                    )
                    fold_detailed: list[float] = []
                    fold_broad: list[float] = []
                    for fold_index in range(6):
                        start = -180.0 + fold_index * 60.0
                        end = start + 60.0
                        columns = (data["lon"] >= start) & (data["lon"] < end)
                        fold_valid = valid & columns[None, :]
                        fold_detailed.append(
                            evaluator.classification_metrics(
                                evaluator.weighted_confusion(
                                    observed,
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
                    candidates.append(
                        {
                            "dry_threshold_scale": dry_scale,
                            "desert_fraction": desert_fraction,
                            "c_boundary_c": c_boundary,
                            "highland_min_m": highland,
                            "detailed_accuracy": detailed["accuracy"],
                            "broad_accuracy": broad["accuracy"],
                            "worst_fold_detailed_accuracy": min(fold_detailed),
                            "worst_fold_broad_accuracy": min(fold_broad),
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
    output_dir = ROOT / "outputs" / "v11_oof_classifier_sweep"
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "diagnostic_selection_on_oof_not_an_independent_score",
        "source": source_path.relative_to(ROOT).as_posix(),
        "grid": {
            "dry_threshold_scale": [0.89, 0.91, 0.93, 0.94, 0.95, 0.97, 0.99],
            "desert_fraction": [0.50, 0.52, 0.54, 0.56, 0.58],
            "c_boundary_c": [-3.0, 0.0],
            "highland_min_m": [2500.0, 2800.0, 3200.0],
        },
        "selection": {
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
