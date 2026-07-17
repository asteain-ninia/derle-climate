"""次段階1: 出界配備手順の Earth 閉ループ試験（CLAUDE_FABLE_REVIEW_V11 次段階1、最優先）.

出界 v0.11 転用は「simulate_core_v10 の決定論基礎場 + bathy_scenario の SST 寒冷重畳
+ 凍結 .ubj 回帰 + 全球2定数調整（平均気温オフセット・陸降水倍率）+ 規則分類」で
動くが、Earth 学習時は「HGB-OOF 基礎場 + currents() SST（±6.8 クリップ）+ 調整なし」
だった。本スクリプトは配備手順をそのまま Earth 地形へ適用し、観測 1991-2020 で採点
することで、この訓練/配備非対称の実測コストを求める。

変種:
  A hgb_base_currents_raw      — 学習時構成の再現（健全性確認。公式 89.46% と一致するはず）
  B physics_base_currents_raw  — 基礎場のみ配備方式（HGB → simulate_core_v10）へ置換
  C physics_base_currents_adj  — B + 全球2定数調整（14.2°C / 730mm）
  D physics_base_<scenario>_adj — C + bathy_scenario の文字どおりの適用（3案）
  E physics_base_hudson_<scenario>_adj — C + 寒冷重畳式をハドソン湾へ適用（3案）

【D の縮退に注意】出界の狭海探索窓（LON -128..-52, LAT 27..73, seed -69E/50N）を
Earth にそのまま適用すると、deladua_sea の4連結成分探索がセントローレンス河口の
**孤立海1セル**に縮退する（北西大西洋本体 756 セルやハドソン湾 195 セルは別成分）。
したがって D は「文字どおりの適用では再構成器が何もしない」ことの記録であり、
D≈C は構成上の必然。**縁海規模の寒冷重畳の効果測定には使えない**（偽陰性に注意）。
D の沿岸帯局所値（陸23セル）は小標本の参考値にすぎない。

縁海規模の実測は E が担う: 同じ探索窓内のハドソン湾（195 セル、北開口という構造も
デラドゥア類似）に seed のみ変更して bathy_scenario の寒冷重畳式を verbatim 適用する。

注意: いずれの変種も凍結モデルにとって in-sample（Earth 全域で学習済み）なので、
得られる精度は転用汎化の上限側の見積もりである。56.54%（厳格OOF）との直接比較では
なく、A との差分（構成劣化）として読むこと。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from netCDF4 import Dataset
from PIL import Image
from scipy.ndimage import binary_dilation
from xgboost import XGBRegressor


SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shukkai_climate.emulator_v11 import (
    build_feature_cube,
    classify_koppen,
    recenter_temperature,
    scale_land_precipitation,
)


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_v10_physics() -> dict[str, object]:
    source_path = ROOT / "02_current_models" / "v10_earth" / "simulate_earth_v10.py"
    source = source_path.read_text(encoding="utf-8")
    prefix = source.split("# ---------------------------------------------------------------------------\nearth_cfg=")[0]
    namespace: dict[str, object] = {"__file__": str(source_path), "__name__": "closed_loop_physics"}
    exec(compile(prefix, str(source_path), "exec"), namespace)
    return namespace


def load_evaluator():
    path = ROOT / "scripts" / "evaluate_earth_models.py"
    spec = importlib.util.spec_from_file_location("closed_loop_evaluator", path)
    evaluator = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(evaluator)
    return evaluator


def load_regressor(path: Path, device: str) -> XGBRegressor:
    model = XGBRegressor()
    model.load_model(path)
    model.set_params(device=device)
    return model


def predict_fields(
    base: dict[str, np.ndarray],
    land: np.ndarray,
    elevation: np.ndarray,
    sst: np.ndarray,
    physics: dict[str, object],
    precipitation_model: XGBRegressor,
    temperature_model: XGBRegressor,
    *,
    tilt_deg: float,
    monsoon_strength: float,
    apply_global_adjustments: bool,
    global_mean_c: float,
    target_land_precip_mm: float,
) -> tuple[dict[str, np.ndarray], tuple[str, ...]]:
    """simulate_shukkai_v11.predict_scenario の Earth 版（調整の有無を切替可能に）."""
    feature_base = {**base, "lat": physics["lat"], "lon": physics["lon"]}
    feature_cube, feature_names = build_feature_cube(
        feature_base,
        land,
        elevation,
        sst,
        physics,
        tilt_deg=tilt_deg,
        monsoon_strength=monsoon_strength,
    )
    matrix = feature_cube.reshape(-1, feature_cube.shape[-1])
    land_monthly = np.broadcast_to(land, np.asarray(base["Tm"]).shape).reshape(-1)

    precipitation_flat = np.zeros(land_monthly.shape, dtype=np.float32)
    precipitation_flat[land_monthly] = np.clip(
        precipitation_model.predict(matrix[land_monthly]),
        0.0,
        2500.0,
    )
    precipitation_monthly = precipitation_flat.reshape(np.asarray(base["Pm"]).shape)
    if apply_global_adjustments:
        precipitation_monthly = scale_land_precipitation(
            precipitation_monthly,
            land,
            target_land_precip_mm,
            physics["area_w"],
        )

    temperature_monthly = np.asarray(base["Tm"], dtype=np.float32).copy()
    temperature_flat = temperature_monthly.reshape(-1)
    temperature_flat[land_monthly] = temperature_model.predict(matrix[land_monthly])
    temperature_monthly = temperature_flat.reshape(np.asarray(base["Tm"]).shape)
    if apply_global_adjustments:
        temperature_monthly = recenter_temperature(
            temperature_monthly,
            global_mean_c,
            physics["area_w"],
        )

    classes = classify_koppen(
        temperature_monthly,
        precipitation_monthly,
        elevation,
        land,
        physics["lat"],
    )
    return {
        "Tm": temperature_monthly,
        "Pm": precipitation_monthly,
        "Tann": temperature_monthly.mean(axis=0),
        "P": precipitation_monthly.sum(axis=0),
        "K": classes,
    }, feature_names


def marginal_sea_scenario(
    physics: dict[str, object],
    base_sst: np.ndarray,
    ocean: np.ndarray,
    name: str,
    *,
    seed_lon: float,
    seed_lat: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """bathy_scenario の海域選択 seed だけを差し替えた変種（寒冷重畳式は verbatim）.

    出界の deladua_sea は探索窓・seed が出界地形に固有で、Earth では孤立1セルに
    縮退する。Earth の縁海（ハドソン湾など）で再構成器の量的挙動を測るため、
    seed のみ引数化し、窓・開口規則（LAT>=64）・式は v05 bathy_scenario と同一に保つ。
    """
    LON = physics["LON"]
    LAT = physics["LAT"]
    bbox = (LON >= -128) & (LON <= -52) & (LAT >= 27) & (LAT <= 73)
    m = ocean & bbox
    seed = physics["nearest_cell"](m, seed_lon, seed_lat)
    sea = physics["connected_component"](m, seed)
    sources = list(zip(*np.where(sea & (LAT >= 64))))
    if not sources:
        sources = [physics["nearest_cell"](sea, seed_lon, 64)]
    d = physics["bfs_distance"](sea, sources)
    from scipy.ndimage import distance_transform_edt

    cd = distance_transform_edt(sea)
    finite = np.isfinite(d) & sea
    dn = np.zeros_like(d)
    dn[finite] = d[finite]
    channel = np.clip(cd / 3.2, 0, 1)
    if name == "shallow_shelf":
        cold = -1.25 * np.exp(-dn / 55) * (0.65 + 0.35 * channel)
    elif name == "rift_trench":
        cold = -4.4 * np.exp(-dn / 150) * (0.35 + 0.65 * channel)
    elif name == "deep_strait":
        cold = -5.1 * np.exp(-dn / 210) * (0.60 + 0.40 * channel)
    else:
        raise ValueError(name)
    cold = np.where(sea, cold, 0)
    return base_sst + cold, sea, cold


def band_accuracy(arrays: dict[str, np.ndarray], band: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    mask = arrays["valid"] & band
    if not np.any(mask):
        return {"weighted_cells": 0.0, "detailed_accuracy": float("nan")}
    match = (arrays["observed"] == arrays["predicted"]) & mask
    return {
        "weighted_cells": float(weights[mask].sum()),
        "detailed_accuracy": float(weights[match].sum() / weights[mask].sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop test of the Shukkai deployment pipeline on Earth")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--iterations", type=int, default=45, help="simulate_core_v10 反復数（配備既定は45）")
    args = parser.parse_args()
    started = time.perf_counter()

    physics = load_v10_physics()
    evaluator = load_evaluator()
    earth_config = load_json(ROOT / "config" / "v11_earth.json")
    v10_earth = load_json(ROOT / "config" / "v10_earth.json")["earth"]
    tilt_deg = float(earth_config["earth"]["axial_tilt_deg"])
    monsoon_strength = float(earth_config["earth"]["monsoon_strength"])
    global_mean_c = float(v10_earth["global_mean_c"])
    target_precip = float(v10_earth["target_land_precip_mm"])

    model_dir = ROOT / earth_config["paths"]["model_dir"]
    precipitation_model = load_regressor(model_dir / "precipitation_v11.ubj", args.device)
    temperature_model = load_regressor(model_dir / "temperature_v11.ubj", args.device)
    expected_features = tuple(load_json(model_dir / "feature_names.json"))

    land, ocean, elevation, _ = physics["earth_geography_v10"]()
    _, _, sst_currents = physics["currents"](land, ocean)

    with np.load(ROOT / earth_config["paths"]["base_physics"]) as source:
        base_hgb = {key: np.asarray(source[key]) for key in source.files}

    def physics_base(sst: np.ndarray) -> dict[str, np.ndarray]:
        return physics["simulate_core_v10"](
            land,
            ocean,
            elevation,
            sst,
            global_mean_c,
            tilt_deg,
            target_precip,
            months=12,
            niter=args.iterations,
        )

    # 観測（学習・公式評価と同一ソース）
    observed_raw = np.asarray(Image.open(evaluator.OBSERVED_TIF), dtype=np.uint8)
    with Dataset(evaluator.OBSERVED_CLIMATE) as climate:
        observed_precipitation = np.asarray(climate.variables["precipitation"][:].filled(np.nan))
        observed_temperature_monthly = np.asarray(climate.variables["air_temperature"][:].filled(np.nan))
    valid_temperature_count = np.sum(np.isfinite(observed_temperature_monthly), axis=0)
    observed_annual_temperature = np.divide(
        np.nansum(observed_temperature_monthly, axis=0),
        valid_temperature_count,
        out=np.full_like(observed_temperature_monthly[0], np.nan),
        where=valid_temperature_count > 0,
    )
    with np.load(evaluator.OBSERVED_ELEVATION) as source:
        observed_elevation = np.asarray(source["elev"])
    regions = evaluator.load_region_masks(evaluator.REGIONS, physics["lat"], physics["lon"])
    weights = evaluator.area_weights(physics["lat"], len(physics["lon"]))

    output_dir = ROOT / "outputs" / "v11_closed_loop_earth"
    output_dir.mkdir(parents=True, exist_ok=True)

    # D: bathy_scenario の文字どおりの適用（Earth では孤立1セルに縮退 — docstring 参照）。
    # E: seed をハドソン湾へ変えた縁海規模の適用。沿岸帯は各系で共通なので一度だけ求める。
    scenario_names = ("shallow_shelf", "rift_trench", "deep_strait")
    _, sea_literal, _, _, _ = physics["bathy_scenario"](sst_currents, ocean, scenario_names[0])
    band_literal = land & binary_dilation(sea_literal, iterations=3)
    _, sea_hudson, _ = marginal_sea_scenario(
        physics, sst_currents, ocean, scenario_names[0], seed_lon=-85.0, seed_lat=60.0
    )
    band_hudson = land & binary_dilation(sea_hudson, iterations=3)

    variants: dict[str, dict[str, object]] = {}

    def run_variant(
        name: str,
        base: dict[str, np.ndarray],
        sst: np.ndarray,
        *,
        adjust: bool,
    ) -> None:
        fields, feature_names = predict_fields(
            base,
            land,
            elevation,
            sst,
            physics,
            precipitation_model,
            temperature_model,
            tilt_deg=tilt_deg,
            monsoon_strength=monsoon_strength,
            apply_global_adjustments=adjust,
            global_mean_c=global_mean_c,
            target_land_precip_mm=target_precip,
        )
        if feature_names != expected_features:
            raise AssertionError(f"{name}: feature ordering differs from the deployed contract")
        model_path = output_dir / f"earth_closed_loop_{name}.npz"
        np.savez_compressed(
            model_path,
            land=land,
            elev=elevation,
            P=fields["P"],
            Pm=fields["Pm"],
            Tann=fields["Tann"],
            Tm=fields["Tm"],
            K=fields["K"],
            lat=physics["lat"],
            lon=physics["lon"],
        )
        evaluation, arrays = evaluator.evaluate(
            f"closed_loop_{name}",
            model_path,
            observed_raw,
            observed_annual_temperature,
            observed_precipitation,
            observed_elevation,
            regions,
        )
        variants[name] = {
            "detailed_accuracy": evaluation["detailed"]["accuracy"],
            "broad_accuracy": evaluation["broad"]["accuracy"],
            "annual_temperature_rmse_c": evaluation["annual_temperature_c"]["rmse"],
            "annual_precipitation_rmse_mm": evaluation["annual_precipitation_mm"]["rmse"],
            "coastal_band_literal_1cell": band_accuracy(arrays, band_literal, weights),
            "coastal_band_hudson": band_accuracy(arrays, band_hudson, weights),
            "full_evaluation": evaluation,
        }
        print(
            json.dumps(
                {
                    "variant": name,
                    "detailed": evaluation["detailed"]["accuracy"],
                    "broad": evaluation["broad"]["accuracy"],
                    "hudson_band_detailed": variants[name]["coastal_band_hudson"]["detailed_accuracy"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    run_variant("hgb_base_currents_raw", base_hgb, sst_currents, adjust=False)

    base_phys_currents = physics_base(sst_currents)
    run_variant("physics_base_currents_raw", base_phys_currents, sst_currents, adjust=False)
    run_variant("physics_base_currents_adj", base_phys_currents, sst_currents, adjust=True)

    literal_stats = {}
    for scenario in scenario_names:
        sst_scenario, sea_s, depth, cold, _ = physics["bathy_scenario"](sst_currents, ocean, scenario)
        literal_stats[scenario] = {
            "sea_cell_count": int(sea_s.sum()),
            "min_cold_overlay_c": float(cold.min()),
            "min_total_sst_anomaly_c": float(sst_scenario[sea_s].min()) if np.any(sea_s) else None,
            "training_sst_clip_c": 6.8,
        }
        run_variant(
            f"physics_base_{scenario}_adj",
            physics_base(sst_scenario),
            sst_scenario,
            adjust=True,
        )

    hudson_stats = {}
    for scenario in scenario_names:
        sst_scenario, sea_s, cold = marginal_sea_scenario(
            physics, sst_currents, ocean, scenario, seed_lon=-85.0, seed_lat=60.0
        )
        hudson_stats[scenario] = {
            "sea_cell_count": int(sea_s.sum()),
            "min_cold_overlay_c": float(cold.min()),
            "min_total_sst_anomaly_c": float(sst_scenario[sea_s].min()) if np.any(sea_s) else None,
            "training_sst_clip_c": 6.8,
        }
        run_variant(
            f"physics_base_hudson_{scenario}_adj",
            physics_base(sst_scenario),
            sst_scenario,
            adjust=True,
        )

    summary = {
        "status": "diagnostic_only_not_an_adoption_candidate",
        "method": (
            "Shukkai deployment pipeline applied verbatim to Earth geography: deterministic "
            "simulate_core_v10 base fields, frozen v0.11 .ubj regressors, rule classifier, and "
            "optional two-constant global adjustments; scored against Beck 1991-2020 observations. "
            "All variants are in-sample for the frozen models (optimistic bound; see contract)."
        ),
        "contract": {
            "iterations": args.iterations,
            "device": args.device,
            "global_mean_c": global_mean_c,
            "target_land_precip_mm": target_precip,
            "tilt_deg": tilt_deg,
            "monsoon_strength": monsoon_strength,
            "in_sample_for_frozen_models": True,
            "official_calibration_fit_reference": 0.894647405622964,
            "official_strict_oof_reference": 0.5654432493441558,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "bathy_scenario_on_earth": {
            "literal_window": {
                "note": (
                    "出界の狭海探索窓を Earth へ文字どおり適用すると、4連結成分探索が"
                    "セントローレンス河口の孤立海1セルに縮退する（北西大西洋本体756セル・"
                    "ハドソン湾195セルは別成分）。D 変種は C とほぼ同一入力になるのが"
                    "構成上の必然で、縁海規模の寒冷重畳の効果測定には使えない"
                ),
                "coastal_band_land_cell_count": int(band_literal.sum()),
                "scenarios": literal_stats,
            },
            "hudson_bay_adaptation": {
                "note": (
                    "同じ探索窓内のハドソン湾へ seed のみ変更（-85E/60N）し、寒冷重畳式を"
                    "verbatim 適用した縁海規模の実測（E 変種）。開口規則 LAT>=64 も原式のまま"
                ),
                "coastal_band_land_cell_count": int(band_hudson.sum()),
                "scenarios": hudson_stats,
            },
        },
        "variants": {
            name: {key: value for key, value in data.items() if key != "full_evaluation"}
            for name, data in variants.items()
        },
        "full_evaluations": {name: data["full_evaluation"] for name, data in variants.items()},
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": (output_dir / "summary.json").relative_to(ROOT).as_posix(),
                "variants": summary["variants"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
