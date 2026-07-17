from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.path import Path as MplPath
from scipy.spatial import cKDTree


MODEL_CODES = ["RF", "MO", "SV", "HD", "CD", "HS", "CS", "MS", "MW", "SW", "TC", "BC", "TU", "IC", "AL"]
BROAD_CODES = ["A", "B", "C", "D", "E", "H"]

# Beck et al. numeric KG code -> this project's comparable 15-class vocabulary.
OBSERVED_TO_MODEL = {
    1: "RF", 2: "MO", 3: "SV", 4: "HD", 5: "CD", 6: "HS", 7: "CS",
    8: "MS", 9: "MS", 10: "MS",
    11: "MW", 12: "MW", 13: "SW", 14: "MW", 15: "MW", 16: "SW",
    17: "TC", 18: "TC", 19: "BC", 20: "BC",
    21: "TC", 22: "TC", 23: "BC", 24: "BC",
    25: "TC", 26: "TC", 27: "BC", 28: "BC",
    29: "TU", 30: "IC",
}
MODEL_TO_BROAD = {
    "RF": "A", "MO": "A", "SV": "A",
    "HD": "B", "CD": "B", "HS": "B", "CS": "B",
    "MS": "C", "MW": "C", "SW": "C",
    "TC": "D", "BC": "D", "TU": "E", "IC": "E", "AL": "H",
}


def map_observed(observed: np.ndarray) -> np.ndarray:
    mapped = np.full(observed.shape, -1, dtype=np.int16)
    for value, code in OBSERVED_TO_MODEL.items():
        mapped[observed == value] = MODEL_CODES.index(code)
    return mapped


def map_broad(classes: np.ndarray) -> np.ndarray:
    mapped = np.full(classes.shape, -1, dtype=np.int8)
    for index, code in enumerate(MODEL_CODES):
        mapped[classes == index] = BROAD_CODES.index(MODEL_TO_BROAD[code])
    return mapped


def area_weights(lat: np.ndarray, width: int) -> np.ndarray:
    return np.broadcast_to(np.cos(np.radians(lat))[:, None], (len(lat), width)).copy()


def weighted_confusion(observed: np.ndarray, predicted: np.ndarray, valid: np.ndarray, weights: np.ndarray, class_count: int) -> np.ndarray:
    flat = observed[valid] * class_count + predicted[valid]
    return np.bincount(flat, weights=weights[valid], minlength=class_count * class_count).reshape(class_count, class_count)


def classification_metrics(confusion: np.ndarray) -> dict[str, Any]:
    diagonal = np.diag(confusion)
    observed_support = confusion.sum(axis=1)
    predicted_support = confusion.sum(axis=0)
    precision = np.divide(diagonal, predicted_support, out=np.full_like(diagonal, np.nan), where=predicted_support > 0)
    recall = np.divide(diagonal, observed_support, out=np.full_like(diagonal, np.nan), where=observed_support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.full_like(diagonal, np.nan), where=(precision + recall) > 0)
    total = confusion.sum()
    finite_list = lambda values: [float(value) if np.isfinite(value) else None for value in values]
    return {
        "accuracy": float(diagonal.sum() / total),
        "macro_precision": float(np.nanmean(precision)),
        "macro_recall": float(np.nanmean(recall)),
        "macro_f1": float(np.nanmean(f1)),
        "weighted_f1": float(np.nansum(f1 * observed_support) / observed_support.sum()),
        "precision": finite_list(precision),
        "recall": finite_list(recall),
        "f1": finite_list(f1),
        "observed_support_pct": (observed_support / total * 100).tolist(),
        "predicted_support_pct": (predicted_support / total * 100).tolist(),
    }


def climate_boundary(classes: np.ndarray, valid: np.ndarray) -> np.ndarray:
    boundary = np.zeros_like(valid)
    for shifted_classes, shifted_valid in (
        (np.roll(classes, 1, axis=1), np.roll(valid, 1, axis=1)),
        (np.roll(classes, -1, axis=1), np.roll(valid, -1, axis=1)),
    ):
        boundary |= valid & shifted_valid & (classes != shifted_classes)
    boundary[1:] |= valid[1:] & valid[:-1] & (classes[1:] != classes[:-1])
    boundary[:-1] |= valid[:-1] & valid[1:] & (classes[:-1] != classes[1:])
    return boundary


def sphere_points(lat_grid: np.ndarray, lon_grid: np.ndarray, mask: np.ndarray) -> np.ndarray:
    phi = np.radians(lat_grid[mask])
    lam = np.radians(lon_grid[mask])
    return np.column_stack((np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)))


def boundary_distance_km(observed: np.ndarray, predicted: np.ndarray, valid: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> dict[str, float]:
    observed_boundary = climate_boundary(observed, valid)
    predicted_boundary = climate_boundary(predicted, valid)
    lat_grid, lon_grid = np.meshgrid(lat, lon, indexing="ij")
    observed_points = sphere_points(lat_grid, lon_grid, observed_boundary)
    predicted_points = sphere_points(lat_grid, lon_grid, predicted_boundary)
    if not len(observed_points) or not len(predicted_points):
        return {"observed_to_model_mean_km": float("nan"), "model_to_observed_mean_km": float("nan"), "symmetric_mean_km": float("nan")}

    def query(source: np.ndarray, target: np.ndarray) -> float:
        chord, _ = cKDTree(target).query(source, k=1)
        arc = 2 * np.arcsin(np.clip(chord / 2, 0, 1))
        return float(np.mean(arc) * 6371.0088)

    observed_to_model = query(observed_points, predicted_points)
    model_to_observed = query(predicted_points, observed_points)
    return {
        "observed_to_model_mean_km": observed_to_model,
        "model_to_observed_mean_km": model_to_observed,
        "symmetric_mean_km": (observed_to_model + model_to_observed) / 2,
    }


def weighted_error(observed: np.ndarray, predicted: np.ndarray, valid: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    finite = valid & np.isfinite(observed) & np.isfinite(predicted) & np.isfinite(weights) & (weights > 0)
    if not np.any(finite):
        return {"bias": float("nan"), "mae": float("nan"), "rmse": float("nan")}
    difference = predicted[finite] - observed[finite]
    sample_weights = weights[finite]
    return {
        "bias": float(np.average(difference, weights=sample_weights)),
        "mae": float(np.average(np.abs(difference), weights=sample_weights)),
        "rmse": float(np.sqrt(np.average(difference**2, weights=sample_weights))),
    }


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    finite = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(finite):
        return float("nan")
    ordered = np.argsort(values[finite])
    sorted_values = values[finite][ordered]
    sorted_weights = weights[finite][ordered]
    cumulative = np.cumsum(sorted_weights)
    return float(np.interp(quantile * cumulative[-1], cumulative, sorted_values))


def precipitation_seasonality_metrics(
    observed: np.ndarray,
    predicted: np.ndarray,
    valid: np.ndarray,
    weights: np.ndarray,
    *,
    seasonality_min: float = 0.2,
) -> dict[str, Any]:
    """Compare the first annual harmonic of monthly precipitation.

    Phase is reported as the shortest circular distance in months. Cells must
    have twelve finite months and an observed seasonality index above the
    threshold; nearly uniform rainfall has no stable peak month to evaluate.
    """
    if observed.shape != predicted.shape or observed.shape[0] != 12:
        raise ValueError("Monthly precipitation arrays must share shape (12, ...)")
    expected_shape = observed.shape[1:]
    if valid.shape != expected_shape or weights.shape != expected_shape:
        raise ValueError("valid and weights must match the spatial precipitation grid")

    finite_months = np.isfinite(observed) & np.isfinite(predicted)
    complete = valid & np.all(finite_months, axis=0)
    observed_safe = np.where(finite_months, observed, 0.0)
    predicted_safe = np.where(finite_months, predicted, 0.0)
    angles = 2.0 * np.pi * np.arange(12, dtype=float) / 12.0
    harmonic = np.exp(1j * angles).reshape((12,) + (1,) * len(expected_shape))
    observed_first = np.sum(observed_safe * harmonic, axis=0)
    predicted_first = np.sum(predicted_safe * harmonic, axis=0)
    observed_total = np.sum(observed_safe, axis=0)
    predicted_total = np.sum(predicted_safe, axis=0)
    observed_index = np.divide(
        np.abs(observed_first),
        observed_total,
        out=np.zeros_like(observed_total, dtype=float),
        where=observed_total > 0,
    )
    predicted_index = np.divide(
        np.abs(predicted_first),
        predicted_total,
        out=np.zeros_like(predicted_total, dtype=float),
        where=predicted_total > 0,
    )
    eligible = complete & (observed_total > 0) & (predicted_total > 0) & (observed_index > seasonality_min)
    denominator = float(np.sum(weights[valid & np.isfinite(weights) & (weights > 0)]))
    eligible_weight = float(np.sum(weights[eligible]))

    phase_error = np.abs(np.angle(predicted_first[eligible] * np.conj(observed_first[eligible]))) * 12.0 / (2.0 * np.pi)
    sample_weights = weights[eligible]
    amplitude_ratio = np.divide(
        np.abs(predicted_first[eligible]),
        np.abs(observed_first[eligible]),
        out=np.full(np.count_nonzero(eligible), np.nan, dtype=float),
        where=np.abs(observed_first[eligible]) > 0,
    )
    seasonality_bias = predicted_index[eligible] - observed_index[eligible]

    def weighted_mean(values: np.ndarray) -> float:
        finite = np.isfinite(values) & np.isfinite(sample_weights) & (sample_weights > 0)
        return float(np.average(values[finite], weights=sample_weights[finite])) if np.any(finite) else float("nan")

    return {
        "definition": "first annual harmonic; January angle=0; shortest circular phase distance",
        "seasonality_index_threshold": seasonality_min,
        "eligible_land_area_fraction": eligible_weight / denominator if denominator > 0 else float("nan"),
        "phase_error_months": {
            "weighted_mean": weighted_mean(phase_error),
            "weighted_median": _weighted_quantile(phase_error, sample_weights, 0.5),
            "weighted_p90": _weighted_quantile(phase_error, sample_weights, 0.9),
        },
        "seasonality_index": {
            "observed_weighted_mean": weighted_mean(observed_index[eligible]),
            "predicted_weighted_mean": weighted_mean(predicted_index[eligible]),
            "weighted_bias": weighted_mean(seasonality_bias),
        },
        "first_harmonic_amplitude_ratio": {
            "weighted_mean": weighted_mean(amplitude_ratio),
            "weighted_median": _weighted_quantile(amplitude_ratio, sample_weights, 0.5),
            "weighted_p10": _weighted_quantile(amplitude_ratio, sample_weights, 0.1),
            "weighted_p90": _weighted_quantile(amplitude_ratio, sample_weights, 0.9),
        },
    }


def load_region_masks(path: Path, lat: np.ndarray, lon: np.ndarray) -> dict[str, dict[str, Any]]:
    collection = json.loads(path.read_text(encoding="utf-8"))
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    points = np.column_stack((lon_grid.ravel(), lat_grid.ravel()))
    regions: dict[str, dict[str, Any]] = {}
    for feature in collection["features"]:
        rings = feature["geometry"]["coordinates"]
        if feature["geometry"]["type"] != "Polygon" or len(rings) != 1:
            raise ValueError(f"Only single-ring Polygon regions are supported: {feature['properties']['id']}")
        mask = MplPath(np.asarray(rings[0], dtype=float)).contains_points(points, radius=1e-9).reshape(len(lat), len(lon))
        regions[feature["properties"]["id"]] = {"name_ja": feature["properties"]["name_ja"], "mask": mask}
    return regions


def distribution(classes: np.ndarray, valid: np.ndarray, weights: np.ndarray, labels: list[str]) -> dict[str, float]:
    denominator = weights[valid].sum()
    return {label: float(weights[valid & (classes == index)].sum() / denominator * 100) for index, label in enumerate(labels)}
