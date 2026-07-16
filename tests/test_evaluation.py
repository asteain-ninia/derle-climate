from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shukkai_climate.evaluation import (
    MODEL_CODES,
    area_weights,
    boundary_distance_km,
    classification_metrics,
    load_region_masks,
    map_observed,
    weighted_confusion,
)


def test_beck_codes_map_to_project_vocabulary() -> None:
    observed = np.arange(31, dtype=np.uint8).reshape(1, 31)
    mapped = map_observed(observed)
    assert mapped[0, 1] == MODEL_CODES.index("RF")
    assert mapped[0, 4] == MODEL_CODES.index("HD")
    assert mapped[0, 26] == MODEL_CODES.index("TC")
    assert mapped[0, 30] == MODEL_CODES.index("IC")
    assert mapped[0, 0] == -1


def test_weighted_confusion_and_metrics_are_exact_for_identity() -> None:
    observed = np.array([[0, 1], [1, 0]])
    valid = np.ones_like(observed, dtype=bool)
    weights = np.ones_like(observed, dtype=float)
    matrix = weighted_confusion(observed, observed, valid, weights, 2)
    assert np.array_equal(matrix, np.diag([2.0, 2.0]))
    metrics = classification_metrics(matrix)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0


def test_identical_boundaries_have_zero_distance() -> None:
    classes = np.array([[0, 0, 1, 1], [0, 0, 1, 1]], dtype=np.int8)
    valid = np.ones_like(classes, dtype=bool)
    distance = boundary_distance_km(classes, classes, valid, np.array([0.5, -0.5]), np.array([-1.5, -0.5, 0.5, 1.5]))
    assert distance["symmetric_mean_km"] == 0.0


def test_audit_regions_rasterize_on_model_grid() -> None:
    lat = 89.5 - np.arange(180)
    lon = -179.5 + np.arange(360)
    regions = load_region_masks(ROOT / "config" / "earth_regions.geojson", lat, lon)
    assert len(regions) == 13
    assert all(np.any(region["mask"]) for region in regions.values())


def test_area_weights_shrink_toward_poles() -> None:
    weights = area_weights(np.array([80.0, 0.0, -80.0]), 2)
    assert weights[1, 0] > weights[0, 0]
    assert weights[0, 0] == weights[2, 0]
