from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "evaluate_v11_continuous_oof.py"
SPEC = importlib.util.spec_from_file_location("v11_continuous_oof", SCRIPT)
OOF = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(OOF)


def test_longitude_oof_folds_cover_each_column_exactly_once() -> None:
    longitude = -179.5 + np.arange(360)
    coverage = np.zeros(360, dtype=int)
    for fold in range(6):
        test, training, excluded = OOF.longitude_fold_masks(longitude, fold, fold_count=6, buffer_deg=24.0)
        coverage += test
        assert not np.any(test & training)
        assert not np.any(test & excluded)
        assert not np.any(training & excluded)
        assert np.all(test | training | excluded)
    assert np.all(coverage == 1)


def test_longitude_oof_buffer_wraps_at_dateline() -> None:
    longitude = -179.5 + np.arange(360)
    test, training, excluded = OOF.longitude_fold_masks(longitude, 0, fold_count=6, buffer_deg=24.0)
    assert test[0]
    assert test[59]
    assert excluded[-1]
    assert excluded[60]
    assert not training[-1]
    assert not training[60]


def test_regularization_profiles_only_change_tree_capacity() -> None:
    original = {
        "n_estimators": 100,
        "max_depth": 8,
        "min_child_weight": 7.0,
        "subsample": 0.92,
        "colsample_bytree": 0.9,
        "reg_lambda": 14.0,
        "reg_alpha": 0.05,
        "objective": "reg:squarederror",
    }
    conservative = OOF.regularized_parameters(original, "conservative")
    shallow = OOF.regularized_parameters(original, "shallow")
    assert original["max_depth"] == 8
    assert conservative["max_depth"] == 5
    assert shallow["max_depth"] == 4
    assert shallow["reg_lambda"] > conservative["reg_lambda"] > original["reg_lambda"]
    assert conservative["objective"] == original["objective"]
