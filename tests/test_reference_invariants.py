from __future__ import annotations

from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CODES = ["RF", "MO", "SV", "HD", "CD", "HS", "CS", "MS", "MW", "SW", "TC", "BC", "TU", "IC", "AL"]


def earth_reference() -> np.lib.npyio.NpzFile:
    generated = ROOT / "outputs" / "v06_earth" / "earth_model_v06.npz"
    archived = ROOT / "02_current_models" / "v06_earth" / "earth_model_v06.npz"
    return np.load(generated if generated.exists() else archived)


def test_land_and_ocean_are_disjoint_and_exhaustive() -> None:
    for name in ("earth_geography_1deg.npz", "shukkai_geography_1deg_inferred.npz"):
        with np.load(ROOT / "data" / "processed" / name) as data:
            land = data["land"].astype(bool)
            ocean = data["ocean"].astype(bool)
            assert not np.any(land & ocean)
            assert np.all(land | ocean)


def test_polar_thermal_classes_are_not_overwritten_by_aridity() -> None:
    with earth_reference() as data:
        land = data["land"].astype(bool)
        warmest = data["Tm"].max(axis=0)
        classes = data["K"]
        assert np.all(classes[land & (warmest < 0)] == CODES.index("IC"))
        polar = land & (warmest < 10)
        arid = np.isin(classes, [CODES.index(code) for code in ("HD", "CD", "HS", "CS")])
        assert not np.any(polar & arid)


def test_cold_month_below_18c_is_never_tropical() -> None:
    with earth_reference() as data:
        land = data["land"].astype(bool)
        coldest = data["Tm"].min(axis=0)
        tropical = np.isin(data["K"], [CODES.index(code) for code in ("RF", "MO", "SV")])
        assert not np.any(land & (coldest < 18) & tropical)


def test_ocean_cells_are_unclassified() -> None:
    with earth_reference() as data:
        assert np.all(data["K"][~data["land"].astype(bool)] == -1)


def test_reference_has_no_obvious_tropical_arid_inversion() -> None:
    with earth_reference() as data:
        lat = data["lat"]
        lon = data["lon"]
        classes = data["K"]

        def code_at(longitude: float, latitude: float) -> str:
            i = int(np.argmin(np.abs(lat - latitude)))
            j = int(np.argmin(np.abs(lon - longitude)))
            return CODES[int(classes[i, j])]

        assert code_at(13, 23) in {"HD", "CD", "HS", "CS"}
        assert code_at(45, 24) in {"HD", "CD", "HS", "CS"}
        assert code_at(-60, -3) in {"RF", "MO"}
        assert code_at(23, 0) in {"RF", "MO"}


def test_active_scripts_have_no_mnt_data_paths() -> None:
    scripts = (
        ROOT / "02_current_models" / "v05_shukkai" / "simulate_climate_v05.py",
        ROOT / "02_current_models" / "v06_earth" / "simulate_earth_v06.py",
    )
    for script in scripts:
        assert "/mnt/data" not in script.read_text(encoding="utf-8")

