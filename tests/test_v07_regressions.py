from __future__ import annotations

from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "02_current_models" / "v07_earth" / "simulate_earth_v07.py"


def load_v07_definitions() -> dict[str, object]:
    source = SCRIPT.read_text(encoding="utf-8")
    prefix = source.split("# ---------------------------------------------------------------------------\nearth_cfg=")[0]
    namespace: dict[str, object] = {"__file__": str(SCRIPT), "__name__": "v07_test_module"}
    exec(compile(prefix, str(SCRIPT), "exec"), namespace)
    return namespace


def test_monthly_precipitation_sums_to_annual_total() -> None:
    path = ROOT / "outputs" / "v07_earth" / "earth_model_v07.npz"
    assert path.exists(), "Run simulate_earth_v07.py before the regression suite"
    with np.load(path) as data:
        np.testing.assert_allclose(data["Pm"].sum(axis=0), data["P"], rtol=1e-10, atol=1e-8)


def test_tc_is_not_overwritten_by_bc_fallback() -> None:
    ns = load_v07_definitions()
    height, width = int(ns["H"]), int(ns["W"])
    land = np.zeros((height, width), dtype=bool)
    cell = (height // 2, width // 2)
    land[cell] = True
    elev = np.zeros_like(land, dtype=float)
    monthly_temperature = np.zeros((12, height, width), dtype=float)
    monthly_temperature[:, cell[0], cell[1]] = [-5, -3, 0, 5, 12, 18, 22, 20, 14, 8, 2, -2]
    annual_temperature = monthly_temperature.mean(axis=0)
    annual_precipitation = np.full((height, width), 1000.0)
    monthly_precipitation = np.full((12, height, width), 1000.0 / 12)
    result = {"Tm": monthly_temperature, "Tann": annual_temperature, "P": annual_precipitation, "Pm": monthly_precipitation}
    classes = ns["classify_v07"](result, land, elev)
    assert classes[cell] == ns["IDX"]["TC"]


def test_tropical_class_is_not_overwritten_by_mediterranean_rule() -> None:
    ns = load_v07_definitions()
    height, width = int(ns["H"]), int(ns["W"])
    land = np.zeros((height, width), dtype=bool)
    cell = (height // 2 - 20, width // 2)
    land[cell] = True
    elev = np.zeros_like(land, dtype=float)
    monthly_temperature = np.zeros((12, height, width), dtype=float)
    monthly_temperature[:, cell[0], cell[1]] = 24.0
    annual_temperature = monthly_temperature.mean(axis=0)
    annual_precipitation = np.full((height, width), 2000.0)
    monthly_precipitation = np.zeros((12, height, width), dtype=float)
    monthly_precipitation[:, cell[0], cell[1]] = [330, 330, 330, 330, 1, 1, 1, 1, 1, 1, 337, 336]
    result = {"Tm": monthly_temperature, "Tann": annual_temperature, "P": annual_precipitation, "Pm": monthly_precipitation}
    classes = ns["classify_v07"](result, land, elev)
    assert classes[cell] == ns["IDX"]["RF"]

