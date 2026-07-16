from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from netCDF4 import Dataset
from scipy.ndimage import distance_transform_edt


ROOT = Path(__file__).resolve().parents[1]
MODEL_SCRIPT = ROOT / "02_current_models" / "v09_earth" / "simulate_earth_v09.py"
OUTPUT = ROOT / "config" / "temperature_v10_calibration.json"


def load_definitions() -> dict[str, object]:
    source = MODEL_SCRIPT.read_text(encoding="utf-8")
    prefix = source.split("# ---------------------------------------------------------------------------\nearth_cfg=")[0]
    namespace: dict[str, object] = {"__file__": str(MODEL_SCRIPT), "__name__": "temperature_calibration"}
    exec(compile(prefix, str(MODEL_SCRIPT), "exec"), namespace)
    return namespace


def metrics(actual: np.ndarray, estimate: np.ndarray, mask: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    difference = estimate[mask] - actual[mask]
    sample_weights = weights[mask]
    return {
        "bias": float(np.average(difference, weights=sample_weights)),
        "mae": float(np.average(np.abs(difference), weights=sample_weights)),
        "rmse": float(np.sqrt(np.average(difference**2, weights=sample_weights))),
    }


def main() -> None:
    ns = load_definitions()
    land, ocean, elevation, _ = ns["earth_geography_v09"]()
    latitude = ns["lat"]
    lat_grid, lon_grid = ns["LAT"], ns["LON"]
    weights = np.cos(np.radians(lat_grid))
    _, _, sst = ns["currents"](land, ocean)
    distance_to_ocean, continentality, *_ = ns["geometry_fields"](land, ocean, elevation)
    _, indices = distance_transform_edt(~ocean, return_indices=True)
    nearby_sst = sst[indices[0], indices[1]]
    coast = np.exp(-distance_to_ocean / 7)
    sst_term = np.where(ocean, sst, nearby_sst * coast * land)

    with Dataset(ROOT / "data" / "processed" / "koppen_climate_1991_2020_1deg.nc") as climate:
        monthly = np.asarray(climate["air_temperature"][:].filled(np.nan))
    count = np.isfinite(monthly).sum(axis=0)
    observed_annual = np.divide(
        np.nansum(monthly, axis=0),
        count,
        out=np.full(count.shape, np.nan),
        where=count > 0,
    )
    safe_monthly = np.where(np.isfinite(monthly), monthly, 0)
    observed_max = np.max(safe_monthly, axis=0)
    observed_min = np.min(np.where(np.isfinite(monthly), monthly, np.inf), axis=0)
    observed_amplitude = np.where(count > 0, (observed_max - observed_min) / 2, np.nan)

    absolute_latitude = np.abs(lat_grid)
    feature_names = ["abs_lat", "abs_lat_sq", "elevation_km_land", "continentality_high_lat_land", "land_offset"]
    features = np.stack([
        absolute_latitude,
        absolute_latitude**2,
        elevation / 1000 * land,
        continentality * (absolute_latitude / 75) ** 1.55 * land,
        land.astype(float),
    ])
    feature_mean = np.array([(feature * weights).sum() / weights.sum() for feature in features])
    centered = features - feature_mean[:, None, None]
    sst_mean = float((sst_term * weights).sum() / weights.sum())
    sst_centered = sst_term - sst_mean

    valid = land & np.isfinite(observed_annual)
    longitude_sector = np.floor((lon_grid + 180) / 20).astype(int)
    validation = valid & (longitude_sector % 5 == 0)
    training = valid & ~validation
    design = centered[:, training].T
    target = observed_annual[training] - 14.2 - sst_centered[training]
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    predicted_annual = 14.2 + np.tensordot(coefficients, centered, axes=(0, 0)) + sst_centered

    amplitude_feature_names = ["intercept", "abs_lat", "continentality", "abs_lat_x_continentality", "elevation_km_land"]
    amplitude_features = np.stack([
        np.ones_like(absolute_latitude),
        absolute_latitude,
        continentality,
        absolute_latitude * continentality,
        elevation / 1000 * land,
    ])
    amplitude_coefficients, *_ = np.linalg.lstsq(amplitude_features[:, training].T, observed_amplitude[training], rcond=None)
    predicted_amplitude = np.clip(np.tensordot(amplitude_coefficients, amplitude_features, axes=(0, 0)), 1.2, 32)

    result = {
        "version": "v10-global-temperature-calibration",
        "source": "Beck et al. 2023 corrected Figshare v2 underpinning climate, 1991-2020, 1 degree",
        "source_doi": "10.6084/m9.figshare.21789074.v2",
        "terrain": "NOAA ETOPO 2022 1-degree processed input",
        "global_mean_constraint_c": 14.2,
        "feature_names": feature_names,
        "coefficients": coefficients.tolist(),
        "feature_global_area_means": feature_mean.tolist(),
        "sst_coefficient": 1.0,
        "sst_global_area_mean": sst_mean,
        "amplitude_feature_names": amplitude_feature_names,
        "amplitude_coefficients": amplitude_coefficients.tolist(),
        "amplitude_clip_c": [1.2, 32.0],
        "amplitude_reference_tilt_deg": 23.44,
        "holdout": "All land cells in every fifth 20-degree longitude sector; no region labels or 44-point targets used as features.",
        "annual_temperature_metrics": {
            "training": metrics(observed_annual, predicted_annual, training, weights),
            "validation": metrics(observed_annual, predicted_annual, validation, weights),
        },
        "seasonal_amplitude_metrics": {
            "training": metrics(observed_amplitude, predicted_amplitude, training, weights),
            "validation": metrics(observed_amplitude, predicted_amplitude, validation, weights),
        },
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
