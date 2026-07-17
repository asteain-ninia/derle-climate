from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from shukkai_climate.evaluation import MODEL_CODES


DRY_THRESHOLD_SCALE = 0.94
DESERT_FRACTION = 0.54
EARTH_REFERENCE_TILT_DEG = 23.44


BASE_FEATURE_NAMES = (
    "abs_lat",
    "abs_lat_sq",
    "seasonal_insolation",
    "itcz",
    "subtropical",
    "storms",
    "polar",
    "base_temperature",
    "warmth",
    "elevation",
    "elevation_sq",
    "continentality",
    "continentality_sq",
    "broad_land",
    "coastal_proximity",
    "west_fetch",
    "east_fetch",
    "west_storm_fetch",
    "east_tropical_fetch",
    "onshore",
    "warm_onshore",
    "upslope",
    "downslope",
    "convergence",
    "cold_coast",
    "west_coast",
    "east_coast",
    "summer_west_coast",
    "summer_east_coast",
    "winter_west_coast",
    "summer_continentality",
    "tropical_basin_recycling",
    "subtropical_interior",
    "storm_continentality",
    "north_fetch",
    "south_fetch",
    "meridional_upwind_fetch",
    "warm_coast",
)


def _physics_value(physics: Mapping[str, Any] | Any, name: str) -> Any:
    return physics[name] if isinstance(physics, Mapping) else getattr(physics, name)


def _cell_size_degrees(field: np.ndarray) -> float:
    """Return the angular cell size for a global 2:1 equirectangular grid."""
    latitude_step = 180.0 / field.shape[-2]
    longitude_step = 360.0 / field.shape[-1]
    if not np.isclose(latitude_step, longitude_step):
        raise ValueError("v0.11 requires square angular cells on a global 2:1 grid")
    return longitude_step


def meridional_fetch(ocean: np.ndarray, direction: str, scale: float = 40.0) -> np.ndarray:
    output = np.zeros_like(ocean, dtype=float)
    distance = np.full(ocean.shape[1], np.inf)
    cell_size_degrees = _cell_size_degrees(ocean)
    rows = range(ocean.shape[0]) if direction == "north" else range(ocean.shape[0] - 1, -1, -1)
    for row in rows:
        distance = np.where(ocean[row], 0.0, distance + cell_size_degrees)
        output[row] = np.exp(-distance / scale)
    return output


def shifted(field: np.ndarray, row_offset: int, column_offset: int) -> np.ndarray:
    row_index = np.clip(np.arange(field.shape[0]) + row_offset, 0, field.shape[0] - 1)
    column_index = (np.arange(field.shape[1]) + column_offset) % field.shape[1]
    return field[np.ix_(row_index, column_index)]


def wind_path_fetch(
    u: np.ndarray,
    v: np.ndarray,
    source: np.ndarray,
    ocean: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Trace an upstream moisture reservoir along a monthly wind field."""
    cell_size_degrees = _cell_size_degrees(ocean)
    magnitude = np.hypot(u, v) + 1e-6
    step = np.clip(0.84 + 0.30 * magnitude, 0.65, 1.55) / cell_size_degrees
    rows = np.arange(ocean.shape[0])[:, None]
    columns = np.arange(ocean.shape[1])[None, :]
    upstream_rows = np.clip(rows + v / magnitude * step, 0, ocean.shape[0] - 1)
    upstream_columns = (columns - u / magnitude * step) % ocean.shape[1]
    reservoir = source.astype(float).copy()
    retention = np.exp(-1.0 / scale)
    for _ in range(100):
        upstream = map_coordinates(reservoir, [upstream_rows, upstream_columns], order=1, mode="nearest")
        reservoir = np.where(ocean, source, upstream * retention)
    return reservoir


def wind_path_average(
    u: np.ndarray,
    v: np.ndarray,
    source: np.ndarray,
    scale: float,
) -> np.ndarray:
    """Exponentially average a land or terrain source along the upstream path."""
    cell_size_degrees = _cell_size_degrees(source)
    magnitude = np.hypot(u, v) + 1e-6
    step = np.clip(0.84 + 0.30 * magnitude, 0.65, 1.55) / cell_size_degrees
    rows = np.arange(source.shape[0])[:, None]
    columns = np.arange(source.shape[1])[None, :]
    upstream_rows = np.clip(rows + v / magnitude * step, 0, source.shape[0] - 1)
    upstream_columns = (columns - u / magnitude * step) % source.shape[1]
    average = source.astype(float).copy()
    retention = np.exp(-1.0 / scale)
    for _ in range(100):
        upstream = map_coordinates(average, [upstream_rows, upstream_columns], order=1, mode="nearest")
        average = (1.0 - retention) * source + retention * upstream
    return average


def static_fields(
    land: np.ndarray,
    elevation: np.ndarray,
    sst: np.ndarray,
    physics: Mapping[str, Any] | Any,
) -> dict[str, Any]:
    ocean = ~land
    geometry = _physics_value(physics, "geometry_fields")(land, ocean, elevation)
    distance_land, continentality, _, drow, dcol, _, broad = geometry
    broad_row_gradient, broad_column_gradient = np.gradient(broad)
    normal_magnitude = np.hypot(broad_column_gradient, -broad_row_gradient) + 1e-8
    _, nearest = distance_transform_edt(~ocean, return_indices=True)
    return {
        "geometry": geometry,
        "distance_land": distance_land,
        "continentality": continentality,
        "broad": broad,
        "drow": drow,
        "dcol": dcol,
        "inward_east": broad_column_gradient / normal_magnitude,
        "inward_north": -broad_row_gradient / normal_magnitude,
        "nearest_sst": sst[nearest[0], nearest[1]],
        "west_fetch": _physics_value(physics, "upwind_fetch")(ocean, "west", 90.0),
        "east_fetch": _physics_value(physics, "upwind_fetch")(ocean, "east", 90.0),
        "north_fetch": meridional_fetch(ocean, "north"),
        "south_fetch": meridional_fetch(ocean, "south"),
    }


def _base_feature_stack(
    land: np.ndarray,
    elevation: np.ndarray,
    sst: np.ndarray,
    temperature_monthly: np.ndarray,
    latitude: np.ndarray,
    month: int,
    tilt_deg: float,
    monsoon_strength: float,
    static: dict[str, Any],
    physics: Mapping[str, Any] | Any,
) -> np.ndarray:
    ocean = ~land
    cell_size_degrees = _cell_size_degrees(land)
    latitude_2d = np.broadcast_to(latitude[:, None], land.shape)
    declination = tilt_deg * np.sin(2.0 * np.pi * (month - 2) / 12.0)
    u, v = _physics_value(physics, "wind_field")(
        land,
        ocean,
        elevation,
        static["geometry"],
        declination,
        sst,
        tilt_deg,
        monsoon_strength=monsoon_strength,
    )
    magnitude = np.hypot(u, v) + 1e-6
    east = u / magnitude
    north = v / magnitude
    absolute_latitude = np.abs(latitude_2d)
    itcz = np.exp(-((latitude_2d - declination * 0.62) / 8.0) ** 2)
    subtropical = np.exp(-((absolute_latitude - 28.0) / 8.0) ** 2)
    storms = np.exp(-((absolute_latitude - 50.0) / 13.0) ** 2)
    polar = np.exp(-((absolute_latitude - 72.0) / 12.0) ** 2)
    trade = np.exp(-((absolute_latitude - 16.0) / 13.0) ** 2)
    terrain_path = east * static["dcol"] + north * (-static["drow"])
    upslope = np.maximum(0.0, terrain_path)
    downslope = np.maximum(0.0, -terrain_path)
    convergence = np.clip(
        -(
            np.gradient(u, axis=1) / cell_size_degrees
            - np.gradient(v, axis=0) / cell_size_degrees
        ) / 0.12,
        0.0,
        2.2,
    )
    onshore = np.clip(
        (u * static["inward_east"] + v * static["inward_north"]) / (0.55 + magnitude),
        0.0,
        1.0,
    ) * np.exp(-static["distance_land"] / 5.5)
    west_coast = np.clip(static["inward_east"], 0.0, 1.0) * np.exp(-static["distance_land"] / 6.0)
    east_coast = np.clip(-static["inward_east"], 0.0, 1.0) * np.exp(-static["distance_land"] / 6.0)
    cold_coast = np.maximum(-static["nearest_sst"], 0.0) / 6.0 * np.exp(-static["distance_land"] / 7.0)
    warm_coast = np.maximum(static["nearest_sst"], 0.0) / 6.0 * np.exp(-static["distance_land"] / 7.0)
    meridional_upwind = np.where(v >= 0.0, static["south_fetch"], static["north_fetch"])
    summer = np.clip((declination / max(tilt_deg, 1e-8)) * np.sign(latitude_2d), 0.0, 1.0)
    winter = np.clip((-declination / max(tilt_deg, 1e-8)) * np.sign(latitude_2d), 0.0, 1.0)
    warm = np.clip((temperature_monthly[month] + 7.0) / 31.0, 0.0, 1.0)
    elevation_km = elevation / 1000.0 * land
    tropical = np.exp(-(latitude_2d / 20.0) ** 2)
    features = np.stack([
        absolute_latitude / 90.0,
        (absolute_latitude / 90.0) ** 2,
        np.cos(np.radians(latitude_2d - declination)),
        itcz,
        subtropical,
        storms,
        polar,
        temperature_monthly[month] / 30.0,
        warm,
        elevation_km,
        elevation_km**2,
        static["continentality"],
        static["continentality"] ** 2,
        static["broad"],
        np.exp(-static["distance_land"] / 10.0),
        static["west_fetch"],
        static["east_fetch"],
        static["west_fetch"] * storms,
        static["east_fetch"] * (trade + itcz),
        onshore,
        onshore * warm,
        np.clip(upslope / 0.06, 0.0, 2.5),
        np.clip(downslope / 0.06, 0.0, 2.5),
        convergence,
        cold_coast,
        west_coast,
        east_coast,
        summer * west_coast,
        summer * east_coast,
        winter * west_coast,
        summer * static["continentality"],
        tropical * static["broad"] * np.maximum(static["west_fetch"], static["east_fetch"]),
        subtropical * static["continentality"],
        storms * static["continentality"],
        static["north_fetch"],
        static["south_fetch"],
        meridional_upwind,
        warm_coast,
    ])
    if features.shape[0] != len(BASE_FEATURE_NAMES):
        raise AssertionError("v11 base feature ordering changed")
    return features


def build_feature_cube(
    base: Mapping[str, np.ndarray],
    land: np.ndarray,
    elevation: np.ndarray,
    sst: np.ndarray,
    physics: Mapping[str, Any] | Any,
    *,
    tilt_deg: float,
    monsoon_strength: float = 2.8,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Build the region-independent monthly feature cube used by v0.11.

    The features contain no longitude, named region, observed class, or point ID.
    Directional samples are relative offsets and therefore transfer to Shukkai.
    """
    ocean = ~land
    cell_size_degrees = _cell_size_degrees(land)
    latitude = np.asarray(base["lat"])
    latitude_2d = np.broadcast_to(latitude[:, None], land.shape)
    temperature_monthly = np.asarray(base["Tm"])
    precipitation_monthly = np.asarray(base["Pm"])
    annual_precipitation = np.asarray(base["P"])
    annual_temperature = np.asarray(base["Tann"])
    static = static_fields(land, elevation, sst, physics)

    morphology_features: list[np.ndarray] = []
    morphology_names: list[str] = []
    wrap_gauss = _physics_value(physics, "wrap_gauss")
    for scale in (3.0, 6.0, 12.0, 24.0):
        land_fraction = wrap_gauss(land.astype(float), scale)
        mean_elevation = np.divide(
            wrap_gauss(elevation * land, scale),
            np.maximum(land_fraction, 1e-4),
        )
        mean_elevation_squared = np.divide(
            wrap_gauss((elevation * land) ** 2, scale),
            np.maximum(land_fraction, 1e-4),
        )
        relief = np.sqrt(np.maximum(mean_elevation_squared - mean_elevation**2, 0.0))
        morphology_features.extend([
            land_fraction,
            mean_elevation / 3000.0,
            (elevation - mean_elevation) / 3000.0,
            relief / 3000.0,
        ])
        morphology_names.extend([
            f"land_fraction_{scale:g}",
            f"mean_elevation_{scale:g}",
            f"relative_elevation_{scale:g}",
            f"relief_{scale:g}",
        ])

    directional_features: list[np.ndarray] = []
    directional_names: list[str] = []
    for distance in (2, 4, 8, 16):
        cell_offset = max(1, int(round(distance / cell_size_degrees)))
        for direction, row_offset, column_offset in (
            ("north", -cell_offset, 0),
            ("south", cell_offset, 0),
            ("west", 0, -cell_offset),
            ("east", 0, cell_offset),
        ):
            directional_features.extend([
                shifted(land.astype(float), row_offset, column_offset),
                (shifted(elevation, row_offset, column_offset) - elevation) / 3000.0,
                shifted(np.log1p(annual_precipitation), row_offset, column_offset),
                shifted(annual_temperature, row_offset, column_offset) / 30.0,
            ])
            directional_names.extend([
                f"{direction}_land_{distance}",
                f"{direction}_elevation_delta_{distance}",
                f"{direction}_base_precipitation_{distance}",
                f"{direction}_base_temperature_{distance}",
            ])

    long_fetch_monthly: list[np.ndarray] = []
    short_fetch_monthly: list[np.ndarray] = []
    warm_fetch_monthly: list[np.ndarray] = []
    land_recycling_monthly: list[np.ndarray] = []
    uplift_history_monthly: list[np.ndarray] = []
    local_upslope_monthly: list[np.ndarray] = []
    local_downslope_monthly: list[np.ndarray] = []
    ocean_temperature = 27.0 - 0.42 * np.abs(latitude_2d) + sst
    warm_source = ocean * np.clip((ocean_temperature + 5.0) / 32.0, 0.05, 1.15)
    wind_field = _physics_value(physics, "wind_field")
    for month in range(12):
        declination = tilt_deg * np.sin(2.0 * np.pi * (month - 2) / 12.0)
        u, v = wind_field(
            land,
            ocean,
            elevation,
            static["geometry"],
            declination,
            sst,
            tilt_deg,
            monsoon_strength=monsoon_strength,
        )
        long_fetch_monthly.append(wind_path_fetch(u, v, ocean.astype(float), ocean, 90.0))
        short_fetch_monthly.append(wind_path_fetch(u, v, ocean.astype(float), ocean, 28.0))
        warm_fetch_monthly.append(wind_path_fetch(u, v, warm_source, ocean, 60.0))
        magnitude = np.hypot(u, v) + 1e-6
        step = np.clip(0.84 + 0.30 * magnitude, 0.65, 1.55) / cell_size_degrees
        rows = np.arange(land.shape[0])[:, None]
        columns = np.arange(land.shape[1])[None, :]
        upstream_rows = np.clip(rows + v / magnitude * step, 0, land.shape[0] - 1)
        upstream_columns = (columns - u / magnitude * step) % land.shape[1]
        upstream_elevation = map_coordinates(
            elevation,
            [upstream_rows, upstream_columns],
            order=1,
            mode="nearest",
        )
        local_upslope = np.clip((elevation - upstream_elevation) / 1200.0, 0.0, 2.0) * land
        local_downslope = np.clip((upstream_elevation - elevation) / 1200.0, 0.0, 2.0) * land
        warm_land_source = land * static["broad"] * np.clip(
            (temperature_monthly[month] + 5.0) / 30.0,
            0.0,
            1.2,
        )
        land_recycling_monthly.append(wind_path_average(u, v, warm_land_source, 45.0))
        uplift_history_monthly.append(wind_path_average(u, v, local_upslope, 35.0))
        local_upslope_monthly.append(local_upslope)
        local_downslope_monthly.append(local_downslope)

    extra_names = (
        "log_base_monthly_precipitation",
        "long_wind_fetch",
        "short_wind_fetch",
        "warm_wind_fetch",
        "land_recycling",
        "upstream_uplift",
        "local_upslope",
        "local_downslope",
        *morphology_names,
        *directional_names,
        "month_sine",
        "month_cosine",
    )
    feature_names = (*BASE_FEATURE_NAMES, *extra_names)
    month_features: list[np.ndarray] = []
    for month in range(12):
        base_features = _base_feature_stack(
            land,
            elevation,
            sst,
            temperature_monthly,
            latitude,
            month,
            tilt_deg,
            monsoon_strength,
            static,
            physics,
        )
        extra_features = np.stack([
            np.log1p(precipitation_monthly[month]),
            long_fetch_monthly[month],
            short_fetch_monthly[month],
            warm_fetch_monthly[month],
            land_recycling_monthly[month],
            uplift_history_monthly[month],
            local_upslope_monthly[month],
            local_downslope_monthly[month],
            *morphology_features,
            *directional_features,
            np.full(land.shape, np.sin(2.0 * np.pi * month / 12.0)),
            np.full(land.shape, np.cos(2.0 * np.pi * month / 12.0)),
        ])
        month_features.append(np.concatenate([base_features, extra_features], axis=0))
    feature_cube = np.stack(month_features).transpose(0, 2, 3, 1)
    if feature_cube.shape[-1] != len(feature_names):
        raise AssertionError("v11 feature names and feature cube disagree")
    return np.ascontiguousarray(feature_cube, dtype=np.float32), feature_names


def classify_koppen(
    temperature_monthly: np.ndarray,
    precipitation_monthly: np.ndarray,
    elevation: np.ndarray,
    land: np.ndarray,
    latitude: np.ndarray,
    *,
    c_boundary_c: float = 0.0,
    highland_min_m: float = 2800.0,
    tropical_monthly: bool = True,
    dry_threshold_scale: float = DRY_THRESHOLD_SCALE,
    desert_fraction: float = DESERT_FRACTION,
) -> np.ndarray:
    """Apply one global Köppen-like rule set to predicted continuous climate."""
    codes = {code: index for index, code in enumerate(MODEL_CODES)}
    temperature_annual = temperature_monthly.mean(axis=0)
    precipitation_annual = precipitation_monthly.sum(axis=0)
    warmest = temperature_monthly.max(axis=0)
    coldest = temperature_monthly.min(axis=0)
    warm_months = (temperature_monthly > 10.0).sum(axis=0)
    predicted = np.full(land.shape, -1, dtype=np.int16)

    predicted[land & (warmest < 0.0)] = codes["IC"]
    predicted[land & (warmest >= 0.0) & (warmest < 10.0)] = codes["TU"]
    predicted[land & (predicted < 0) & (elevation >= highland_min_m)] = codes["AL"]

    remaining = land & (predicted < 0)
    north = latitude[:, None] >= 0.0
    warm_half = np.where(
        north[None, :, :],
        np.isin(np.arange(12)[:, None, None], [3, 4, 5, 6, 7, 8]),
        np.isin(np.arange(12)[:, None, None], [9, 10, 11, 0, 1, 2]),
    )
    warm_precipitation = np.sum(precipitation_monthly * warm_half, axis=0)
    cold_precipitation = precipitation_annual - warm_precipitation
    warm_fraction = warm_precipitation / np.maximum(precipitation_annual, 1e-8)
    cold_fraction = cold_precipitation / np.maximum(precipitation_annual, 1e-8)
    seasonal_addition = np.where(
        warm_fraction >= 0.70,
        280.0,
        np.where(cold_fraction >= 0.70, 0.0, 140.0),
    )
    dry_threshold = dry_threshold_scale * np.maximum(20.0 * temperature_annual + seasonal_addition, 0.0)
    desert = remaining & (precipitation_annual < desert_fraction * dry_threshold)
    steppe = remaining & ~desert & (precipitation_annual < dry_threshold)
    hot = temperature_annual >= 18.0
    predicted[desert & hot] = codes["HD"]
    predicted[desert & ~hot] = codes["CD"]
    predicted[steppe & hot] = codes["HS"]
    predicted[steppe & ~hot] = codes["CS"]

    remaining = land & (predicted < 0)
    tropical = remaining & (coldest >= 18.0)
    if tropical_monthly:
        driest = precipitation_monthly.min(axis=0)
        rainforest = tropical & (driest >= 60.0)
        monsoon_limit = 100.0 - precipitation_annual / 25.0
        monsoon = tropical & ~rainforest & (driest >= monsoon_limit)
        predicted[rainforest] = codes["RF"]
        predicted[monsoon] = codes["MO"]
        predicted[tropical & ~rainforest & ~monsoon] = codes["SV"]
    else:
        predicted[tropical & (precipitation_annual >= 1800.0)] = codes["RF"]
        predicted[tropical & (predicted < 0) & (precipitation_annual >= 900.0)] = codes["MO"]
        predicted[tropical & (predicted < 0)] = codes["SV"]

    remaining = land & (predicted < 0)
    summer = np.where(
        north[None, :, :],
        np.isin(np.arange(12)[:, None, None], [3, 4, 5, 6, 7, 8]),
        np.isin(np.arange(12)[:, None, None], [9, 10, 11, 0, 1, 2]),
    )
    summer_minimum = np.min(np.where(summer, precipitation_monthly, np.inf), axis=0)
    winter_maximum = np.max(np.where(~summer, precipitation_monthly, -np.inf), axis=0)
    mediterranean = (
        remaining
        & (coldest > c_boundary_c)
        & (warmest >= 10.0)
        & (summer_minimum < 40.0)
        & (summer_minimum < 0.34 * winter_maximum)
    )
    predicted[mediterranean] = codes["MS"]

    remaining = land & (predicted < 0)
    temperate = remaining & (coldest > c_boundary_c)
    predicted[temperate & (warm_months >= 4)] = codes["MW"]
    predicted[temperate & (warm_months < 4)] = codes["SW"]
    remaining = land & (predicted < 0)
    predicted[remaining & (warm_months >= 4)] = codes["TC"]
    predicted[remaining & (warm_months < 4)] = codes["BC"]
    return predicted


def recenter_temperature(
    temperature_monthly: np.ndarray,
    target_global_mean_c: float,
    area_weights: np.ndarray,
) -> np.ndarray:
    annual = temperature_monthly.mean(axis=0)
    current = float(np.sum(annual * area_weights) / np.sum(area_weights))
    return temperature_monthly + (target_global_mean_c - current)


def scale_land_precipitation(
    precipitation_monthly: np.ndarray,
    land: np.ndarray,
    target_land_mean_mm: float,
    area_weights: np.ndarray,
) -> np.ndarray:
    annual = precipitation_monthly.sum(axis=0)
    current = float(np.sum(annual * area_weights * land) / np.sum(area_weights * land))
    if current <= 0.0:
        raise ValueError("Predicted land precipitation mean must be positive")
    return precipitation_monthly * (target_land_mean_mm / current)
