from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation
from xgboost import XGBRegressor


SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from shukkai_climate.emulator_v11 import (
    build_feature_cube,
    classify_koppen,
    recenter_temperature,
    scale_land_precipitation,
)


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_physics() -> dict[str, object]:
    source_path = ROOT / "02_current_models" / "v10_earth" / "simulate_earth_v10.py"
    source = source_path.read_text(encoding="utf-8")
    prefix = source.split("# ---------------------------------------------------------------------------\nearth_cfg=")[0]
    namespace: dict[str, object] = {"__file__": str(source_path), "__name__": "shukkai_v11_physics"}
    exec(compile(prefix, str(source_path), "exec"), namespace)
    return namespace


def load_regressor(path: Path, device: str) -> XGBRegressor:
    model = XGBRegressor()
    model.load_model(path)
    model.set_params(device=device)
    return model


def predict_scenario(
    base: dict[str, np.ndarray],
    land: np.ndarray,
    elevation: np.ndarray,
    sst: np.ndarray,
    physics: dict[str, object],
    precipitation_model: XGBRegressor,
    temperature_model: XGBRegressor,
    config: dict[str, object],
) -> tuple[dict[str, np.ndarray], tuple[str, ...]]:
    planet = config["shukkai"]
    feature_base = {**base, "lat": physics["lat"], "lon": physics["lon"]}
    feature_cube, feature_names = build_feature_cube(
        feature_base,
        land,
        elevation,
        sst,
        physics,
        tilt_deg=float(planet["axial_tilt_deg"]),
        monsoon_strength=float(planet["monsoon_strength"]),
    )
    matrix = feature_cube.reshape(-1, feature_cube.shape[-1])
    land_monthly = np.broadcast_to(land, base["Tm"].shape).reshape(-1)

    precipitation_flat = np.zeros(land_monthly.shape, dtype=np.float32)
    precipitation_flat[land_monthly] = np.clip(
        precipitation_model.predict(matrix[land_monthly]),
        0.0,
        2500.0,
    )
    precipitation_monthly = precipitation_flat.reshape(base["Pm"].shape)
    precipitation_monthly = scale_land_precipitation(
        precipitation_monthly,
        land,
        float(planet["target_land_precip_mm"]),
        physics["area_w"],
    )

    # The observation-trained emulator is defined over land. Retain the
    # deterministic ocean temperature, replace land, then apply one planetary
    # offset so the independent 8 C global constraint remains exact.
    temperature_monthly = np.asarray(base["Tm"], dtype=np.float32).copy()
    temperature_flat = temperature_monthly.reshape(-1)
    temperature_flat[land_monthly] = temperature_model.predict(matrix[land_monthly])
    temperature_monthly = recenter_temperature(
        temperature_monthly,
        float(planet["global_mean_c"]),
        physics["area_w"],
    )
    annual_temperature = temperature_monthly.mean(axis=0)
    annual_precipitation = precipitation_monthly.sum(axis=0)
    classes = classify_koppen(
        temperature_monthly,
        precipitation_monthly,
        elevation,
        land,
        physics["lat"],
    )
    return {
        "Tann": annual_temperature,
        "Tm": temperature_monthly,
        "P": annual_precipitation,
        "Pm": precipitation_monthly,
        "K": classes,
        "geom": base["geom"],
    }, feature_names


def regional_stats(
    result: dict[str, np.ndarray],
    land: np.ndarray,
    elevation: np.ndarray,
    masks: dict[str, np.ndarray],
    physics: dict[str, object],
) -> dict[str, dict[str, object]]:
    return {
        name: physics["mask_stats"](result, result["K"], land, elevation, mask)
        for name, mask in masks.items()
    }


def consistency_audit(
    stats: dict[str, dict[str, object]],
    thresholds: dict[str, float],
) -> dict[str, object]:
    derle = stats["デーレ中核"]
    rutia = stats["ルティア暫定域"]
    shanteriya = stats["シャンテリャ本体"]
    derle_temperate = sum(derle["class_pct"][code] for code in ("MS", "MW", "SW", "TC"))
    derle_tropical = sum(derle["class_pct"][code] for code in ("RF", "MO", "SV"))
    rutia_tropical = sum(rutia["class_pct"][code] for code in ("RF", "MO", "SV"))
    checks = {
        "will_dry_majority": stats["ウィル地域ポリゴン"]["arid_pct"] >= thresholds["will_min_arid_pct"],
        "deladua_coast_dry_majority": stats["デラドゥア狭海沿岸"]["arid_pct"] >= thresholds["deladua_coast_min_arid_pct"],
        "derle_mainly_temperate": derle_temperate >= thresholds["derle_min_temperate_pct"],
        "derle_not_tropical": derle_tropical < thresholds["derle_max_tropical_pct"],
        "rutia_tropical_majority": rutia_tropical >= thresholds["rutia_min_tropical_pct"],
        "shanteriya_mainly_non_arid": shanteriya["arid_pct"] < thresholds["shanteriya_max_arid_pct"],
        "planet_not_globally_overdry": stats["全球陸域"]["arid_pct"] <= thresholds["global_max_arid_pct"],
    }
    all_expectations_met = all(checks.values())
    return {
        "all_expectations_met": all_expectations_met,
        "status": "consistent_with_all_current_lore" if all_expectations_met else "discrepancies_found",
        "checks": checks,
        "metrics": {
            "global_arid_pct": stats["全球陸域"]["arid_pct"],
            "will_arid_pct": stats["ウィル地域ポリゴン"]["arid_pct"],
            "deladua_coast_arid_pct": stats["デラドゥア狭海沿岸"]["arid_pct"],
            "derle_temperate_pct": derle_temperate,
            "derle_tropical_pct": derle_tropical,
            "rutia_tropical_pct": rutia_tropical,
            "shanteriya_arid_pct": shanteriya["arid_pct"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Transfer accepted Earth v0.11 to Shukkai")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    config = load_json(ROOT / "config" / "v11_shukkai.json")
    physics = load_physics()
    output_dir = ROOT / config["paths"]["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = ROOT / config["paths"]["earth_model_dir"]
    precipitation_model = load_regressor(model_dir / "precipitation_v11.ubj", args.device)
    temperature_model = load_regressor(model_dir / "temperature_v11.ubj", args.device)
    expected_features = tuple(load_json(model_dir / "feature_names.json"))

    land, ocean, elevation, base_map = physics["shukkai_geography"]()
    planet = config["shukkai"]
    will_vertices = [tuple(point) for point in config["regions"]["will_vertices"]]
    will_mask = physics["polygon_mask"](land, will_vertices)
    derle = config["regions"]["derle"]
    rutia = config["regions"]["rutia"]
    shanteriya = config["regions"]["shanteriya"]

    results: dict[str, dict[str, np.ndarray]] = {}
    bathymetry: dict[str, tuple[np.ndarray, ...]] = {}
    stats: dict[str, dict[str, dict[str, object]]] = {}
    audits: dict[str, dict[str, object]] = {}
    for scenario in planet["bathymetry_scenarios"]:
        sst, sea, depth, cold, distance = physics["bathy_scenario"](base_map, ocean, scenario)
        base = physics["simulate_core_v10"](
            land,
            ocean,
            elevation,
            sst,
            float(planet["global_mean_c"]),
            float(planet["axial_tilt_deg"]),
            float(planet["target_land_precip_mm"]),
            months=int(planet["months"]),
            niter=int(planet["iterations"]),
        )
        result, feature_names = predict_scenario(
            base,
            land,
            elevation,
            sst,
            physics,
            precipitation_model,
            temperature_model,
            config,
        )
        if feature_names != expected_features:
            raise AssertionError("Earth and Shukkai v0.11 feature ordering differs")
        masks = {
            "全球陸域": land,
            "ウィル地域ポリゴン": will_mask,
            "デラドゥア狭海沿岸": land & binary_dilation(sea, iterations=3),
            "デーレ中核": physics["ellipse_mask"](land, *derle),
            "ルティア暫定域": physics["ellipse_mask"](land, *rutia),
            "シャンテリャ本体": physics["ellipse_mask"](land, *shanteriya),
        }
        results[scenario] = result
        bathymetry[scenario] = (sst, sea, depth, cold, distance)
        stats[scenario] = regional_stats(result, land, elevation, masks, physics)
        audits[scenario] = consistency_audit(stats[scenario], config["expected_profiles"])

    labels = {
        "shallow_shelf": "全面浅海",
        "rift_trench": "浅棚＋中央リフト海溝",
        "deep_strait": "全面深い狭海",
    }
    points = {
        "ウィル中核": (-120.4, 22.1),
        "デーレ中核": (derle[0], derle[1]),
        "ルティア": (rutia[0], rutia[1]),
        "シャンテリャ本体": (shanteriya[0], shanteriya[1]),
    }
    for scenario, result in results.items():
        physics["plot_map"](
            result["P"],
            land,
            f"出界 v0.11：年降水量／{labels[scenario]}",
            output_dir / f"出界_v11_降水_{scenario}.png",
            vmin=0,
            vmax=2200,
            points=points,
            cbar="mm/年",
        )
        physics["plot_class"](
            result["K"],
            land,
            f"出界 v0.11：熱・生態気候圏／{labels[scenario]}",
            output_dir / f"出界_v11_気候圏_{scenario}.png",
            points,
        )
        moisture, _, _ = physics["moisture_regime"](result, land)
        physics["plot_moisture"](
            moisture,
            land,
            f"出界 v0.11：水分環境／{labels[scenario]}",
            output_dir / f"出界_v11_水分環境_{scenario}.png",
            points,
            will_mask,
        )

    summary = {
        "model": config["model"],
        "device": args.device,
        "earth_source": "v0.11 provisional; 89.46% full-grid calibration, 56.54% deployed continuous-pipeline buffered OOF, and 70.08% separate direct-class OOF diagnostic",
        "feature_count": len(expected_features),
        "planet_constraints": {
            scenario: {
                "temperature_area_mean_c": float(np.sum(result["Tann"] * physics["area_w"]) / np.sum(physics["area_w"])),
                "land_precipitation_area_mean_mm": float(np.sum(result["P"] * physics["area_w"] * land) / np.sum(physics["area_w"] * land)),
                "precipitation_closure_max_abs_mm": float(np.max(np.abs(result["Pm"].sum(axis=0) - result["P"]))),
            }
            for scenario, result in results.items()
        },
        "regions": stats,
        "consistency_audit": audits,
        "provenance": config["provenance"],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    readme = [
        "# 出界気候 v0.11（地球合格モデルの固定転用）",
        "",
        "地球で受入済みの連続気候エミュレータを、地域別再学習なしで出界へ適用した。",
        "出界固有の操作は全球平均8°Cの単一オフセットと全球陸地平均降水690 mmの単一倍率だけである。",
        "下表はモデルの合否ではなく、創作上の期待と地形から自然に生じた気候の整合性監査である。齟齬を埋める地域補正は行わない。",
        "ルティアは原典 Illustrator の地名アンカーから復元した暫定監査域（約73°W, 2.5°N）。",
        "",
        "| 海底仮説 | 設定との整合 | 全球乾燥 | ウィル乾燥 | デラドゥア沿岸乾燥 | デーレ温帯 | ルティア熱帯 | シャンテリャ乾燥 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for scenario in planet["bathymetry_scenarios"]:
        audit = audits[scenario]
        metric = audit["metrics"]
        audit_label = "全項整合" if audit["all_expectations_met"] else "齟齬あり"
        readme.append(
            f"| {labels[scenario]} | {audit_label} | {metric['global_arid_pct']:.1f}% | "
            f"{metric['will_arid_pct']:.1f}% | {metric['deladua_coast_arid_pct']:.1f}% | "
            f"{metric['derle_temperate_pct']:.1f}% | {metric['rutia_tropical_pct']:.1f}% | "
            f"{metric['shanteriya_arid_pct']:.1f}% |"
        )
    (output_dir / "README_v11.md").write_text("\n".join(readme) + "\n", encoding="utf-8")

    arrays: dict[str, np.ndarray] = {
        "land": land,
        "elev": elevation,
        "lat": physics["lat"],
        "lon": physics["lon"],
    }
    for scenario, result in results.items():
        arrays.update({
            f"P_{scenario}": result["P"],
            f"Pm_{scenario}": result["Pm"],
            f"Tann_{scenario}": result["Tann"],
            f"Tm_{scenario}": result["Tm"],
            f"K_{scenario}": result["K"],
            f"deladua_sea_{scenario}": bathymetry[scenario][1],
        })
    np.savez_compressed(output_dir / "climate_model_v11.npz", **arrays)

    archive_path = ROOT / config["paths"]["archive"]
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in output_dir.iterdir():
            if path.is_file():
                archive.write(path, arcname=f"outputs/{path.name}")
        archive.write(SCRIPT_PATH, arcname="simulate_shukkai_v11.py")
        archive.write(ROOT / "config" / "v11_shukkai.json", arcname="config/v11_shukkai.json")
        archive.write(ROOT / "src" / "shukkai_climate" / "emulator_v11.py", arcname="emulator_v11.py")
        for model_path in model_dir.iterdir():
            if model_path.is_file():
                archive.write(model_path, arcname=f"models/{model_path.name}")

    print(json.dumps({
        "model": config["model"],
        "device": args.device,
        "planet_constraints": summary["planet_constraints"],
        "consistency_audit": audits,
        "archive": archive_path.relative_to(ROOT).as_posix(),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
