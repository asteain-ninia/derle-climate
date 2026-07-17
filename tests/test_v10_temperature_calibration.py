from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "02_current_models" / "v10_earth" / "simulate_earth_v10.py"
CALIBRATION = ROOT / "config" / "temperature_v10_calibration.json"


def load_v10_definitions() -> dict[str, object]:
    source = SCRIPT.read_text(encoding="utf-8")
    prefix = source.split("# ---------------------------------------------------------------------------\nearth_cfg=")[0]
    namespace: dict[str, object] = {"__file__": str(SCRIPT), "__name__": "v10_test_module"}
    exec(compile(prefix, str(SCRIPT), "exec"), namespace)
    return namespace


def test_calibration_uses_spatial_holdout_and_has_plausible_lapse_rate() -> None:
    calibration = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    assert calibration["annual_temperature_metrics"]["validation"]["rmse"] < 4.2
    elevation_index = calibration["feature_names"].index("elevation_km_land")
    assert -7.0 < calibration["coefficients"][elevation_index] < -5.0
    assert "no region labels" in calibration["holdout"].lower()


def test_v10_is_not_accepted_on_aggregate_metrics_alone() -> None:
    report = json.loads((ROOT / "reports" / "earth_validation_v10.json").read_text(encoding="utf-8"))
    gate = report["v10"]["acceptance_gate"]
    assert gate["decision"] == "rejected"
    assert not gate["checks"]["detailed_accuracy_at_least_70pct"]
    assert not gate["checks"]["precipitation_rmse_not_worse"]
    assert not gate["checks"]["west_siberia_tc_bc_dominant"]
    assert not gate["checks"]["congo_tropical_majority"]


def test_v10_temperature_runs_in_solver_namespace_and_preserves_global_mean() -> None:
    ns = load_v10_definitions()
    land, ocean, elevation, _ = ns["earth_geography_v10"]()
    _, _, sst = ns["currents"](land, ocean)
    legacy_globals = ns["simulate"].__globals__
    original = legacy_globals["temperature"]
    expected = ns["temperature_v10"](land, ocean, elevation, sst, 14.2, 23.44)[0]
    result = ns["simulate_core_v10"](land, ocean, elevation, sst, 14.2, 23.44, 730.0, months=1, niter=1)
    np.testing.assert_allclose(result["Tann"], expected)
    area_weights = ns["area_w"]
    assert abs(float((expected * area_weights).sum() / area_weights.sum()) - 14.2) < 1e-9
    assert legacy_globals["temperature"] is original
