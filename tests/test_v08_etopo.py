from __future__ import annotations

from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def test_etopo_input_matches_model_grid() -> None:
    with np.load(ROOT / "data" / "processed" / "etopo2022_surface_1deg.npz") as data:
        np.testing.assert_array_equal(data["lat"], 89.5 - np.arange(180))
        np.testing.assert_array_equal(data["lon"], -179.5 + np.arange(360))
        assert data["elev"].shape == (180, 360)
        assert not np.any(data["land"] & data["ocean"])
        assert np.all(data["land"] | data["ocean"])


def test_v08_uses_etopo_without_geography_mutation() -> None:
    output = ROOT / "outputs" / "v08_earth" / "earth_model_v08.npz"
    assert output.exists(), "Run simulate_earth_v08.py before the regression suite"
    with np.load(ROOT / "data" / "processed" / "etopo2022_surface_1deg.npz") as source, np.load(output) as model:
        np.testing.assert_array_equal(model["land"], source["land"])
        np.testing.assert_array_equal(model["elev"], source["elev"])


def test_real_dem_removes_artificial_high_latitude_plateau() -> None:
    with np.load(ROOT / "data" / "processed" / "etopo2022_surface_1deg.npz") as data:
        lat = data["lat"]
        lon = data["lon"]
        murmansk = data["elev"][np.argmin(abs(lat - 69.0)), np.argmin(abs(lon - 33.0))]
        assert murmansk < 500
