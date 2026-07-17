"""base_earth_physics.npz の再生成・照合スクリプト（2026-07-17 引き継ぎ監査 地雷3 対応）.

`02_current_models/v11_earth/models/base_earth_physics.npz`（v0.11 学習の「基礎場」）は
Codex セッション（2026-07-16 16:58）で生成されたが、生成コードが引き継ぎパックに
含まれていなかった。SHA256 照合により、この npz は
`outputs/_precip_hgb_poisson_experiment/earth_precip_hgb_oof.npz` および
`outputs/_annual_precip_stack_experiment/earth_annual_stack_oof.npz` とバイト同一で、
生成元は `docs/codex_session_2026-07-16/work_scripts/precip_hgb_experiment.py`
（アーカイブ・git 追跡外）だと特定された。本スクリプトはその忠実な移植である。

【重要】この「基礎場」は決定論物理ソルバ（simulate_core_v10）の出力では **ない**。
実体は、地球観測 1991-2020（Beck 月別 T/P）に対する経度20°セクター5-fold の
out-of-fold HistGradientBoosting 予測（気温=squared_error、降水=poisson を陸平均
730mm に再スケール）である。観測が無いセル（小島嶼・海洋）は 0 のまま残る。
したがって「学習ゼロの物理場」という記述はこの npz には当てはまらない。
出界側（simulate_core_v10 を都度実行）とは基礎場の生成法そのものが非対称である
ことに注意。

既定は検証モード: 再計算した場を凍結済み npz とキーごとに照合して JSON で報告する
だけで、何も上書きしない。`--save-to PATH` を付けたときだけ別ファイルへ保存する。
凍結 npz 本体の置き換えは想定しない（行う場合は必ず手動でバックアップを取ること）。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from netCDF4 import Dataset
from joblib import Parallel, delayed
from scipy.ndimage import distance_transform_edt
from sklearn.ensemble import HistGradientBoostingRegressor


SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]
FROZEN_PATH = ROOT / "02_current_models" / "v11_earth" / "models" / "base_earth_physics.npz"

FEATURE_NAMES = (
    "abs_lat", "abs_lat_sq", "seasonal_insolation", "itcz", "subtropical", "storms", "polar",
    "temperature", "warmth", "elevation", "elevation_sq", "continentality", "continentality_sq",
    "broad_land", "coastal_proximity", "west_fetch", "east_fetch", "west_storm_fetch",
    "east_tropical_fetch", "onshore", "warm_onshore", "upslope", "downslope", "convergence",
    "cold_coast", "west_coast", "east_coast", "summer_west_coast", "summer_east_coast",
    "winter_west_coast", "summer_continentality", "tropical_basin_recycling", "subtropical_interior",
    "storm_continentality", "north_fetch", "south_fetch", "meridional_upwind_fetch", "warm_coast",
)


def load_v10_physics() -> dict[str, object]:
    source_path = ROOT / "02_current_models" / "v10_earth" / "simulate_earth_v10.py"
    source = source_path.read_text(encoding="utf-8")
    prefix = source.split("# ---------------------------------------------------------------------------\nearth_cfg=")[0]
    namespace: dict[str, object] = {"__file__": str(source_path), "__name__": "base_earth_physics_generator"}
    exec(compile(prefix, str(source_path), "exec"), namespace)
    return namespace


def load_evaluator():
    path = ROOT / "scripts" / "evaluate_earth_models.py"
    spec = importlib.util.spec_from_file_location("base_physics_earth_eval", path)
    evaluator = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(evaluator)
    return evaluator


def classify_koppen_hgb(
    temperature_monthly: np.ndarray,
    precipitation_monthly: np.ndarray,
    elevation: np.ndarray,
    land: np.ndarray,
    latitude: np.ndarray,
    model_codes,
    c_boundary_c: float = 0.0,
    highland_min_m: float = 2800.0,
    tropical_monthly: bool = True,
    dry_threshold_scale: float = 1.0,
    desert_fraction: float = 0.5,
) -> np.ndarray:
    """生成時に使われた分類器（evaluate_hgb_classifier_sweep.py 由来）を忠実に移植."""
    codes = {code: index for index, code in enumerate(model_codes)}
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
    warm_half_precipitation = np.sum(precipitation_monthly * warm_half, axis=0)
    cold_half_precipitation = precipitation_annual - warm_half_precipitation
    warm_fraction = warm_half_precipitation / np.maximum(precipitation_annual, 1e-8)
    cold_fraction = cold_half_precipitation / np.maximum(precipitation_annual, 1e-8)
    seasonal_addition = np.where(warm_fraction >= 0.70, 280.0, np.where(cold_fraction >= 0.70, 0.0, 140.0))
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
        driest_month = precipitation_monthly.min(axis=0)
        rainforest = tropical & (driest_month >= 60.0)
        monsoon_limit = 100.0 - precipitation_annual / 25.0
        monsoon = tropical & ~rainforest & (driest_month >= monsoon_limit)
        predicted[rainforest] = codes["RF"]
        predicted[monsoon] = codes["MO"]
        predicted[tropical & ~rainforest & ~monsoon] = codes["SV"]
    else:
        predicted[tropical & (precipitation_annual >= 1800.0)] = codes["RF"]
        predicted[tropical & (predicted < 0) & (precipitation_annual >= 900.0)] = codes["MO"]
        predicted[tropical & (predicted < 0)] = codes["SV"]

    remaining = land & (predicted < 0)
    dry_summer_months = np.where(
        north[None, :, :],
        np.isin(np.arange(12)[:, None, None], [4, 5, 6, 7, 8, 9]),
        np.isin(np.arange(12)[:, None, None], [10, 11, 0, 1, 2, 3]),
    )
    winter_months = ~dry_summer_months
    summer_minimum = np.min(np.where(dry_summer_months, precipitation_monthly, np.inf), axis=0)
    winter_maximum = np.max(np.where(winter_months, precipitation_monthly, -np.inf), axis=0)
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


def meridional_fetch(ocean: np.ndarray, direction: str, scale: float = 40.0) -> np.ndarray:
    output = np.zeros_like(ocean, dtype=float)
    distance = np.full(ocean.shape[1], np.inf)
    rows = range(ocean.shape[0]) if direction == "north" else range(ocean.shape[0] - 1, -1, -1)
    for row in rows:
        distance = np.where(ocean[row], 0.0, distance + 1.0)
        output[row] = np.exp(-distance / scale)
    return output


def static_fields(ns, land, ocean, elevation, sst):
    geometry = ns["geometry_fields"](land, ocean, elevation)
    distance_land, continentality, terrain, drow, dcol, gradient, broad = geometry
    pyb, pxb = np.gradient(broad)
    normal_magnitude = np.hypot(pxb, -pyb) + 1e-8
    inward_east = pxb / normal_magnitude
    inward_north = -pyb / normal_magnitude
    _, nearest = distance_transform_edt(~ocean, return_indices=True)
    nearest_sst = sst[nearest[0], nearest[1]]
    return {
        "geometry": geometry,
        "distance_land": distance_land,
        "continentality": continentality,
        "broad": broad,
        "drow": drow,
        "dcol": dcol,
        "inward_east": inward_east,
        "inward_north": inward_north,
        "nearest_sst": nearest_sst,
        "west_fetch": ns["upwind_fetch"](ocean, "west", 90.0),
        "east_fetch": ns["upwind_fetch"](ocean, "east", 90.0),
        "north_fetch": meridional_fetch(ocean, "north"),
        "south_fetch": meridional_fetch(ocean, "south"),
    }


def feature_stack(ns, land, ocean, elevation, sst, temperature_monthly, month, static):
    latitude = ns["LAT"]
    tilt = 23.44
    declination = tilt * np.sin(2 * np.pi * (month - 2) / 12)
    geometry = static["geometry"]
    distance_land = static["distance_land"]
    continentality = static["continentality"]
    broad = static["broad"]
    drow = static["drow"]
    dcol = static["dcol"]
    inward_east = static["inward_east"]
    inward_north = static["inward_north"]
    west_fetch = static["west_fetch"]
    east_fetch = static["east_fetch"]
    north_fetch = static["north_fetch"]
    south_fetch = static["south_fetch"]
    u, v = ns["wind_field"](land, ocean, elevation, geometry, declination, sst, tilt, monsoon_strength=2.8)
    magnitude = np.hypot(u, v) + 1e-6
    ux = u / magnitude
    north = v / magnitude
    abs_latitude = np.abs(latitude)
    itcz = np.exp(-((latitude - declination * .62) / 8.0) ** 2)
    subtropical = np.exp(-((abs_latitude - 28) / 8.0) ** 2)
    storms = np.exp(-((abs_latitude - 50) / 13.0) ** 2)
    polar = np.exp(-((abs_latitude - 72) / 12.0) ** 2)
    trade = np.exp(-((abs_latitude - 16) / 13.0) ** 2)
    upslope = np.maximum(0, ux * dcol + north * (-drow))
    downslope = np.maximum(0, -(ux * dcol + north * (-drow)))
    convergence = np.clip(-(np.gradient(u, axis=1) - np.gradient(v, axis=0)) / .12, 0, 2.2)
    onshore = np.clip((u * inward_east + v * inward_north) / (.55 + magnitude), 0, 1) * np.exp(-distance_land / 5.5)
    west_coast = np.clip(inward_east, 0, 1) * np.exp(-distance_land / 6.0)
    east_coast = np.clip(-inward_east, 0, 1) * np.exp(-distance_land / 6.0)
    cold_coast = np.maximum(-static["nearest_sst"], 0) / 6 * np.exp(-distance_land / 7)
    warm_coast = np.maximum(static["nearest_sst"], 0) / 6 * np.exp(-distance_land / 7)
    meridional_upwind = np.where(v >= 0, south_fetch, north_fetch)
    summer = np.clip((declination / tilt) * np.sign(latitude), 0, 1)
    winter = np.clip((-declination / tilt) * np.sign(latitude), 0, 1)
    warm = np.clip((temperature_monthly[month] + 7) / 31, 0, 1)
    elevation_km = elevation / 1000 * land
    tropical = np.exp(-(latitude / 20) ** 2)
    features = np.stack([
        abs_latitude / 90,
        (abs_latitude / 90) ** 2,
        np.cos(np.radians(latitude - declination)),
        itcz,
        subtropical,
        storms,
        polar,
        temperature_monthly[month] / 30,
        warm,
        elevation_km,
        elevation_km ** 2,
        continentality,
        continentality ** 2,
        broad,
        np.exp(-distance_land / 10),
        west_fetch,
        east_fetch,
        west_fetch * storms,
        east_fetch * (trade + itcz),
        onshore,
        onshore * warm,
        np.clip(upslope / .06, 0, 2.5),
        np.clip(downslope / .06, 0, 2.5),
        convergence,
        cold_coast,
        west_coast,
        east_coast,
        summer * west_coast,
        summer * east_coast,
        winter * west_coast,
        summer * continentality,
        tropical * broad * np.maximum(west_fetch, east_fetch),
        subtropical * continentality,
        storms * continentality,
        north_fetch,
        south_fetch,
        meridional_upwind,
        warm_coast,
    ])
    assert len(FEATURE_NAMES) == features.shape[0]
    return features


def temperature_feature_stack(ns, land, elevation, static, month):
    latitude = ns["LAT"]
    abs_latitude = np.abs(latitude)
    tilt = 23.44
    declination = tilt * np.sin(2 * np.pi * (month - 2) / 12)
    seasonal = np.sin(np.radians(latitude)) * np.sin(np.radians(declination))
    elevation_km = elevation / 1000 * land
    continentality = static["continentality"]
    coast = np.exp(-static["distance_land"] / 8)
    return np.stack([
        latitude / 90,
        abs_latitude / 90,
        (abs_latitude / 90) ** 2,
        np.cos(np.radians(latitude - declination)),
        seasonal,
        elevation_km,
        elevation_km ** 2,
        continentality,
        continentality * abs_latitude / 90,
        continentality * seasonal,
        coast,
        static["broad"],
        static["nearest_sst"] * coast,
        static["west_fetch"],
        static["east_fetch"],
        static["north_fetch"],
        static["south_fetch"],
    ])


def build_fields() -> dict[str, np.ndarray]:
    ns = load_v10_physics()
    earth_eval = load_evaluator()
    land, ocean, elevation, _ = ns["earth_geography_v10"]()
    _, _, sst = ns["currents"](land, ocean)
    static = static_fields(ns, land, ocean, elevation, sst)
    with Dataset(earth_eval.OBSERVED_CLIMATE) as climate:
        observed_monthly_precipitation = np.asarray(climate.variables["precipitation"][:].filled(np.nan))
        observed_monthly_temperature = np.asarray(climate.variables["air_temperature"][:].filled(np.nan))

    sector = np.floor((ns["LON"] + 180) / 20).astype(int)
    folds = sector % 5
    area = np.broadcast_to(ns["area_w"], land.shape)

    def fit_temperature_fold(month, fold):
        features = temperature_feature_stack(ns, land, elevation, static, month)
        matrix = features.reshape(features.shape[0], -1).T
        observed = observed_monthly_temperature[month]
        valid = land & np.isfinite(observed)
        training = valid & (folds != fold)
        validation = valid & (folds == fold)
        model = HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=.06, max_iter=180,
            max_leaf_nodes=24, min_samples_leaf=80, l2_regularization=8.0,
            random_state=20260716 + month,
        )
        model.fit(matrix[training.ravel()], observed[training], sample_weight=area[training])
        return month, fold, validation, model.predict(matrix[validation.ravel()])

    temperature_results = Parallel(n_jobs=5, prefer="threads")(
        delayed(fit_temperature_fold)(month, fold) for month in range(12) for fold in range(5)
    )
    temperature_monthly = np.zeros_like(observed_monthly_temperature)
    for month, fold, validation, prediction in temperature_results:
        temperature_monthly[month][validation] = prediction
    temperature_annual = temperature_monthly.mean(axis=0)

    monthly_predictions = []
    for month in range(12):
        features = feature_stack(ns, land, ocean, elevation, sst, temperature_monthly, month, static)
        matrix = features.reshape(features.shape[0], -1).T
        observed = observed_monthly_precipitation[month]
        valid = land & np.isfinite(observed)
        prediction = np.zeros_like(observed)

        def fit_precipitation_fold(fold):
            training = valid & (folds != fold)
            validation = valid & (folds == fold)
            model = HistGradientBoostingRegressor(
                loss="poisson", learning_rate=.05, max_iter=250,
                max_leaf_nodes=32, min_samples_leaf=80, l2_regularization=10.0,
                random_state=20260716,
            )
            model.fit(matrix[training.ravel()], observed[training], sample_weight=area[training])
            fold_prediction = np.clip(model.predict(matrix[validation.ravel()]), 0, 2500)
            return validation, fold_prediction

        for validation, fold_prediction in Parallel(n_jobs=5, prefer="threads")(
            delayed(fit_precipitation_fold)(fold) for fold in range(5)
        ):
            prediction[validation] = fold_prediction
        monthly_predictions.append(prediction)

    monthly_precipitation = np.stack(monthly_predictions)
    annual_precipitation = monthly_precipitation.sum(axis=0)
    scale = 730.0 / ((annual_precipitation * area * land).sum() / (area * land).sum())
    monthly_precipitation *= scale
    annual_precipitation = monthly_precipitation.sum(axis=0)
    classes = classify_koppen_hgb(
        temperature_monthly, monthly_precipitation, elevation, land, ns["lat"],
        earth_eval.MODEL_CODES, 0.0, 2800.0, True,
    )
    return {
        "land": land,
        "elev": elevation,
        "P": annual_precipitation,
        "Pm": monthly_precipitation,
        "Tann": temperature_annual,
        "Tm": temperature_monthly,
        "K": classes,
        "lat": ns["lat"],
        "lon": ns["lon"],
    }


def compare_to_frozen(candidate: dict[str, np.ndarray]) -> dict[str, object]:
    report: dict[str, object] = {}
    with np.load(FROZEN_PATH) as frozen:
        report["key_sets_match"] = sorted(frozen.files) == sorted(candidate)
        per_key: dict[str, object] = {}
        exact = True
        for key in frozen.files:
            frozen_array = np.asarray(frozen[key])
            rebuilt = np.asarray(candidate[key], dtype=frozen_array.dtype)
            if frozen_array.shape != rebuilt.shape:
                per_key[key] = f"shape mismatch: {frozen_array.shape} vs {rebuilt.shape}"
                exact = False
            elif np.array_equal(frozen_array, rebuilt):
                per_key[key] = "exact"
            else:
                exact = False
                if frozen_array.dtype == bool or np.issubdtype(frozen_array.dtype, np.integer):
                    per_key[key] = f"differs at {int(np.count_nonzero(frozen_array != rebuilt))} cells"
                else:
                    per_key[key] = f"max abs diff {float(np.max(np.abs(frozen_array - rebuilt))):.6g}"
    report["exact_match"] = exact
    report["per_key"] = per_key
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild and verify base_earth_physics.npz (HGB OOF fields)")
    parser.add_argument("--save-to", type=Path, default=None, help="再計算結果の保存先（凍結npz本体は指定不可）")
    args = parser.parse_args()
    if args.save_to is not None and args.save_to.resolve() == FROZEN_PATH.resolve():
        raise ValueError("凍結済み base_earth_physics.npz への直接上書きは禁止（別パスに保存して手動で照合すること）")

    fields = build_fields()
    verdict = compare_to_frozen(fields)
    if args.save_to is not None:
        args.save_to.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.save_to, **fields)
    print(
        json.dumps(
            {
                "frozen": FROZEN_PATH.relative_to(ROOT).as_posix(),
                "verdict": verdict,
                "saved_to": args.save_to.as_posix() if args.save_to is not None else None,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
