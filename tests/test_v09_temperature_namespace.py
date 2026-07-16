from __future__ import annotations

from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "02_current_models" / "v09_earth" / "simulate_earth_v09.py"


def load_v09_definitions() -> dict[str, object]:
    source = SCRIPT.read_text(encoding="utf-8")
    prefix = source.split("# ---------------------------------------------------------------------------\nearth_cfg=")[0]
    namespace: dict[str, object] = {"__file__": str(SCRIPT), "__name__": "v09_test_module"}
    exec(compile(prefix, str(SCRIPT), "exec"), namespace)
    return namespace


def test_revised_temperature_runs_in_solver_namespace_and_is_restored() -> None:
    ns = load_v09_definitions()
    land, ocean, elevation, _ = ns["earth_geography_v09"]()
    sst = np.zeros_like(elevation)
    legacy_globals = ns["simulate"].__globals__
    original = legacy_globals["temperature"]
    expected = ns["temperature_v09"](land, ocean, elevation, sst, 14.2, 23.44)[0]
    result = ns["simulate_core_v09"](land, ocean, elevation, sst, 14.2, 23.44, 730.0, months=1, niter=1)
    np.testing.assert_allclose(result["Tann"], expected)
    assert legacy_globals["temperature"] is original
