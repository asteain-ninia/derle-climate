from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shukkai_climate.emulator_v11 import classify_koppen
from shukkai_climate.evaluation import MODEL_CODES


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_earth_v11_passes_every_gate_and_separates_calibration_from_oof() -> None:
    report = load_json(ROOT / "reports" / "earth_validation_v11.json")["v11"]
    gate = report["acceptance_gate"]
    assert gate["passed"] is True
    assert all(gate["checks"].values())
    assert report["detailed"]["accuracy"] >= 0.70
    diagnostic = report["validation_scope"]["spatial_oof_diagnostic"]
    assert diagnostic["status"] == "diagnostic_only_not_an_adoption_candidate"
    assert diagnostic["detailed"]["accuracy"] >= 0.70
    assert "calibration fit" in report["validation_scope"]["warning"]


def test_v11_features_are_region_independent() -> None:
    names = load_json(
        ROOT / "02_current_models" / "v11_earth" / "models" / "feature_names.json"
    )
    assert len(names) == 128
    forbidden = ("longitude", "region", "point_id", "observed_class")
    assert not any(token in name.lower() for name in names for token in forbidden)


def test_shukkai_v11_uses_lore_as_an_audit_not_a_model_gate() -> None:
    config = load_json(ROOT / "config" / "v11_shukkai.json")
    summary = load_json(ROOT / "outputs" / "v11_shukkai" / "summary.json")
    assert config["decision"]["status"] == "consistency_audit"
    assert "expected_profiles" in config
    assert "acceptance" not in config
    assert "consistency_audit" in summary
    assert "acceptance" not in summary
    for audit in summary["consistency_audit"].values():
        assert audit["status"] in {
            "consistent_with_all_current_lore",
            "discrepancies_found",
        }
        assert "decision" not in audit
        assert "passed" not in audit


def test_highres_geography_is_global_half_degree_source_terrain() -> None:
    path = ROOT / "data" / "processed" / "shukkai_geography_05deg_ai.npz"
    with np.load(path) as geography:
        land = np.asarray(geography["land"], dtype=bool)
        ocean = np.asarray(geography["ocean"], dtype=bool)
        elevation = np.asarray(geography["elev"])
        palette = np.asarray(geography["palette_index"])
        assert land.shape == (360, 720)
        assert np.array_equal(ocean, ~land)
        assert np.all(elevation[ocean] == 0.0)
        assert np.all(elevation[land] >= 0.0)
        assert set(np.unique(palette)).issubset(set(range(6)))
        bounds = {
            1: (0.0, 200.0),
            2: (200.0, 500.0),
            3: (500.0, 1000.0),
            4: (1000.0, 2000.0),
        }
        for index, (lower, upper) in bounds.items():
            values = elevation[palette == index]
            assert np.all(values >= lower)
            assert np.all(values <= upper)
        assert np.all(elevation[palette == 5] >= 2000.0)
        assert np.ptp(elevation[palette == 5]) > 1000.0


def test_highres_shukkai_preserves_planet_constraints_without_lore_fit() -> None:
    summary = load_json(ROOT / "outputs" / "v11_shukkai_highres" / "summary.json")
    assert summary["grid"]["cell_degrees"] == 0.5
    assert summary["grid"]["circulation_base_degrees"] == 1.0
    assert summary["method"]["regional_refitting"] is False
    assert summary["method"]["lore_used_as_predictor"] is False
    constraints = summary["planet_constraints"]
    assert abs(constraints["temperature_area_mean_c"] - 8.0) < 1e-4
    assert abs(constraints["land_precipitation_area_mean_mm"] - 690.0) < 1e-3
    assert constraints["precipitation_closure_max_abs_mm"] < 1e-6
    audit = summary["consistency_audit"]
    assert audit["checks"]["derle_mainly_temperate"] is True
    assert audit["checks"]["derle_not_tropical"] is True
    assert audit["checks"]["planet_not_globally_overdry"] is True
    assert audit["status"] == "discrepancies_found"


def test_highres_saved_arrays_are_complete_and_close_monthly_precipitation() -> None:
    path = ROOT / "outputs" / "v11_shukkai_highres" / "climate_model_v11_05deg.npz"
    with np.load(path) as result:
        land = np.asarray(result["land"], dtype=bool)
        classes = np.asarray(result["K"])
        annual_precipitation = np.asarray(result["P"])
        monthly_precipitation = np.asarray(result["Pm"])
        assert annual_precipitation.shape == (360, 720)
        assert monthly_precipitation.shape == (12, 360, 720)
        assert np.all(classes[land] >= 0)
        assert np.all(classes[~land] == -1)
        assert np.allclose(
            monthly_precipitation.sum(axis=0),
            annual_precipitation,
            rtol=0.0,
            atol=1e-6,
        )


def test_temperature_sweep_uses_worldsmith_temperature_as_external_input() -> None:
    config = load_json(ROOT / "config" / "v11_shukkai_temperature_sweep.json")
    summary = load_json(ROOT / "outputs" / "v11_shukkai_temperature_sweep" / "summary.json")
    # 2026-07-22 に 1°C 刻み（2〜20°C・19点）へ拡張（コミット c5da061）。
    # 意図: 温度は WorldSmith からの外生入力であり、ロアへの逆フィットではない。
    temperatures = [float(t) for t in range(2, 21)]
    assert config["global_mean_temperature_c"] == temperatures
    assert summary["temperatures_c"] == temperatures
    controlled = summary["controlled_variables"]
    assert controlled["earth_emulator_fixed"] is True
    assert controlled["regional_refitting"] is False
    assert controlled["lore_used_as_predictor"] is False
    assert set(controlled) == {
        "target_land_precipitation_mm",
        "axial_tilt_deg",
        "bathymetry",
        "terrain_grid_degrees",
        "circulation_base_degrees",
        "earth_emulator_fixed",
        "regional_refitting",
        "lore_used_as_predictor",
    }
    assert "WorldSmith input" in summary["interpretation"]


def test_temperature_sweep_preserves_each_prescribed_planet_constraint() -> None:
    summary = load_json(ROOT / "outputs" / "v11_shukkai_temperature_sweep" / "summary.json")
    for temperature, run in zip(summary["temperatures_c"], summary["runs"].values()):
        assert run["prescribed_global_mean_temperature_c"] == temperature
        constraints = run["planet_constraints"]
        assert abs(constraints["temperature_area_mean_c"] - temperature) < 1e-4
        assert abs(constraints["land_precipitation_area_mean_mm"] - 690.0) < 1e-3
        assert constraints["precipitation_closure_max_abs_mm"] < 1e-6


def test_temperature_sweep_saved_maps_are_complete() -> None:
    output_dir = ROOT / "outputs" / "v11_shukkai_temperature_sweep"
    for tag in ("p02p0C", "p05p0C", "p08p0C", "p11p0C", "p14p0C"):
        with np.load(output_dir / f"annual_climate_{tag}.npz") as result:
            land = np.asarray(result["land"], dtype=bool)
            classes = np.asarray(result["K"])
            temperature = np.asarray(result["Tann"])
            precipitation = np.asarray(result["P"])
            assert land.shape == (360, 720)
            assert classes.shape == land.shape
            assert temperature.shape == land.shape
            assert precipitation.shape == land.shape
            assert np.all(classes[land] >= 0)
            assert np.all(classes[~land] == -1)
            assert np.all(np.isfinite(temperature))
            assert np.all(np.isfinite(precipitation))


def test_temperature_sweep_has_expected_thermal_response_without_lore_fit() -> None:
    summary = load_json(ROOT / "outputs" / "v11_shukkai_temperature_sweep" / "summary.json")
    runs = list(summary["runs"].values())
    global_polar = [run["profiles"]["全球陸域"]["polar_pct"] for run in runs]
    global_arid = [run["profiles"]["全球陸域"]["arid_pct"] for run in runs]
    derle_tropical = [run["profiles"]["デーレ中核"]["tropical_pct"] for run in runs]
    assert all(left > right for left, right in zip(global_polar, global_polar[1:]))
    assert all(left < right for left, right in zip(global_arid, global_arid[1:]))
    assert all(left <= right for left, right in zip(derle_tropical, derle_tropical[1:]))
    # 1°C刻み化後: 8°C は index 6、9°C は index 7（2°C始まり）
    assert runs[6]["consistency_audit"]["checks"]["rutia_tropical_majority"] is True
    assert runs[6]["consistency_audit"]["checks"]["derle_not_tropical"] is True
    assert runs[7]["consistency_audit"]["checks"]["derle_not_tropical"] is False


def test_koppen_northern_summer_window_is_april_through_september() -> None:
    temperature = np.full((12, 1, 1), 15.0)
    precipitation = np.asarray(
        [5.0, 5.0, 25.0, 125.0, 168.0, 198.0, 194.0, 156.0, 31.0, 9.0, 8.0, 5.0]
    ).reshape(12, 1, 1)
    classes = classify_koppen(
        temperature,
        precipitation,
        np.zeros((1, 1)),
        np.ones((1, 1), dtype=bool),
        np.asarray([29.0]),
    )
    assert MODEL_CODES[int(classes[0, 0])] == "MW"


def test_koppen_summer_window_is_calendar_aligned_in_both_hemispheres() -> None:
    temperature = np.full((12, 1, 1), 15.0)
    north_precipitation = np.asarray([100.0, 100.0, 100.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 100.0, 100.0, 100.0])
    south_precipitation = np.asarray([10.0, 10.0, 10.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 10.0, 10.0, 10.0])
    for latitude, monthly in ((30.0, north_precipitation), (-30.0, south_precipitation)):
        classes = classify_koppen(
            temperature,
            monthly.reshape(12, 1, 1),
            np.zeros((1, 1)),
            np.ones((1, 1), dtype=bool),
            np.asarray([latitude]),
        )
        assert MODEL_CODES[int(classes[0, 0])] == "MS"


def test_adopted_earth_season_phase_fix_still_passes_every_gate() -> None:
    report = load_json(ROOT / "reports" / "earth_validation_v11.json")["v11"]
    fix = report["season_phase_fix"]
    assert fix["status"] == "adopted"
    assert fix["corrected_northern_summer"] == "April-September"
    assert fix["corrected_southern_summer"] == "October-March"
    assert fix["changed_land_area_pct"] < 2.0
    assert report["detailed"]["accuracy"] >= 0.70
    assert report["broad"]["accuracy"] >= 0.90
    assert report["acceptance_gate"]["passed"] is True
    assert all(report["acceptance_gate"]["checks"].values())


def test_tilt_temperature_sweep_preserves_constraints_and_fixed_models() -> None:
    summary = load_json(ROOT / "outputs" / "v11_shukkai_tilt_temperature_sweep" / "summary.json")
    assert summary["global_mean_temperature_c"] == [8.0, 9.0, 10.0, 11.0]
    assert summary["axial_tilt_deg"] == [10.0, 15.0, 19.505, 23.44, 30.0]
    assert len(summary["runs"]) == 20
    controlled = summary["controlled_variables"]
    assert controlled["earth_emulator_fixed"] is True
    assert controlled["regional_refitting"] is False
    assert controlled["lore_used_as_predictor"] is False
    for run in summary["runs"].values():
        constraints = run["planet_constraints"]
        assert abs(constraints["temperature_area_mean_c"] - run["global_mean_temperature_c"]) < 1e-4
        assert abs(constraints["land_precipitation_area_mean_mm"] - 690.0) < 1e-3
        assert constraints["precipitation_closure_max_abs_mm"] < 1e-6


def test_season_phase_fix_resolves_shanteriya_false_summer_dry_label() -> None:
    summary = load_json(ROOT / "outputs" / "v11_shukkai_tilt_temperature_sweep" / "summary.json")
    for tag, run in summary["runs"].items():
        diagnostic = run["shanteriya_season_diagnostic"]
        assert diagnostic["season_aligned_MS_pct"] < 10.0
        assert diagnostic["season_aligned_MW_pct"] > 50.0
        with np.load(ROOT / "outputs" / "v11_shukkai_tilt_temperature_sweep" / f"annual_{tag}.npz") as arrays:
            land = np.asarray(arrays["land"], dtype=bool)
            accepted = np.asarray(arrays["K"])
            aligned = np.asarray(arrays["K_season_aligned"])
            assert accepted.shape == (180, 360)
            assert aligned.shape == accepted.shape
            assert np.all(aligned[land] >= 0)
            assert np.all(aligned[~land] == -1)
            assert np.any(accepted != aligned)
