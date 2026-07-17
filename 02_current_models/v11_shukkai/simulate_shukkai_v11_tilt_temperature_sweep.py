from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import zipfile
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.ndimage import binary_dilation


SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SCRIPT_PATH.parent))

from shukkai_climate.evaluation import MODEL_CODES
from simulate_shukkai_v11 import (
    load_json,
    load_physics,
    load_regressor,
    predict_scenario,
    regional_stats,
)
from simulate_shukkai_v11_highres import CLASS_COLORS, CLASS_INDEX, CLASS_LABELS, class_rgb


def number_tag(prefix: str, value: float) -> str:
    sign = "p" if value >= 0.0 else "m"
    return f"{prefix}{sign}{abs(value):05.1f}".replace(".", "p")


def run_tag(temperature: float, tilt: float) -> str:
    return f"{number_tag('t', temperature)}_{number_tag('o', tilt)}"


def weighted_mean(field: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(field * weights) / np.sum(weights))


def compact_profile(stats: dict[str, object]) -> dict[str, float]:
    classes = stats["class_pct"]
    return {
        "Tann_C": float(stats["Tann_C"]),
        "P_mm": float(stats["P_mm"]),
        "MS_pct": float(classes["MS"]),
        "MW_pct": float(classes["MW"]),
        "temperate_pct": float(sum(classes[code] for code in ("MS", "MW", "SW", "TC"))),
        "tropical_pct": float(sum(classes[code] for code in ("RF", "MO", "SV"))),
        "arid_pct": float(stats["arid_pct"]),
    }


def shanteriya_season_diagnostic(
    result: dict[str, np.ndarray],
    mask: np.ndarray,
    latitude: np.ndarray,
    area_weights: np.ndarray,
) -> tuple[dict[str, object], np.ndarray]:
    weights = area_weights * mask
    precipitation = np.asarray(result["Pm"])
    temperature = np.asarray(result["Tm"])
    classes = np.asarray(result["K"])
    north = latitude[:, None] >= 0.0

    accepted_summer = np.where(
        north[None, :, :],
        np.isin(np.arange(12)[:, None, None], [4, 5, 6, 7, 8, 9]),
        np.isin(np.arange(12)[:, None, None], [10, 11, 0, 1, 2, 3]),
    )
    aligned_summer = np.where(
        north[None, :, :],
        np.isin(np.arange(12)[:, None, None], [3, 4, 5, 6, 7, 8]),
        np.isin(np.arange(12)[:, None, None], [9, 10, 11, 0, 1, 2]),
    )

    def extrema(summer: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        summer_minimum = np.min(np.where(summer, precipitation, np.inf), axis=0)
        winter_maximum = np.max(np.where(~summer, precipitation, -np.inf), axis=0)
        return summer_minimum, winter_maximum

    accepted_summer_minimum, accepted_winter_maximum = extrema(accepted_summer)
    aligned_summer_minimum, aligned_winter_maximum = extrema(aligned_summer)
    coldest = temperature.min(axis=0)
    warmest = temperature.max(axis=0)
    annual_temperature = temperature.mean(axis=0)
    eligible_codes = [CLASS_INDEX[code] for code in ("MS", "MW", "SW", "TC", "BC")]
    eligible = np.isin(classes, eligible_codes)
    aligned_mediterranean = (
        eligible
        & (coldest > 0.0)
        & (warmest >= 10.0)
        & (aligned_summer_minimum < 40.0)
        & (aligned_summer_minimum < 0.34 * aligned_winter_maximum)
    )
    aligned_mw = (
        eligible
        & ~aligned_mediterranean
        & (coldest > 0.0)
        & (annual_temperature >= 8.0)
    )
    aligned_classes = classes.copy()
    warm_months = (temperature > 10.0).sum(axis=0)
    aligned_classes[eligible & (coldest > 0.0) & (annual_temperature >= 8.0)] = CLASS_INDEX["MW"]
    aligned_classes[eligible & (coldest > 0.0) & (annual_temperature < 8.0)] = CLASS_INDEX["SW"]
    aligned_classes[eligible & (coldest <= 0.0) & (warm_months >= 4)] = CLASS_INDEX["TC"]
    aligned_classes[eligible & (coldest <= 0.0) & (warm_months < 4)] = CLASS_INDEX["BC"]
    aligned_classes[aligned_mediterranean] = CLASS_INDEX["MS"]
    monthly_precipitation = [weighted_mean(precipitation[month], weights) for month in range(12)]
    monthly_temperature = [weighted_mean(temperature[month], weights) for month in range(12)]
    diagnostic = {
        "accepted_MS_pct": weighted_mean(classes == CLASS_INDEX["MS"], weights) * 100.0,
        "accepted_MW_pct": weighted_mean(classes == CLASS_INDEX["MW"], weights) * 100.0,
        "season_aligned_MS_pct": weighted_mean(aligned_mediterranean, weights) * 100.0,
        "season_aligned_MW_pct": weighted_mean(aligned_mw, weights) * 100.0,
        "accepted_summer_minimum_mm": weighted_mean(accepted_summer_minimum, weights),
        "accepted_winter_maximum_mm": weighted_mean(accepted_winter_maximum, weights),
        "aligned_summer_minimum_mm": weighted_mean(aligned_summer_minimum, weights),
        "aligned_winter_maximum_mm": weighted_mean(aligned_winter_maximum, weights),
        "monthly_precipitation_mm": monthly_precipitation,
        "monthly_temperature_c": monthly_temperature,
    }
    return diagnostic, aligned_classes


def plot_map_matrix(
    temperatures: list[float],
    tilts: list[float],
    maps: dict[str, np.ndarray],
    land: np.ndarray,
    path: Path,
    font,
    bold_font,
    *,
    title: str,
    zoom: tuple[float, float, float, float] | None = None,
    diagnostics: dict[str, dict[str, object]] | None = None,
    diagnostic_prefix: str = "accepted",
) -> None:
    figure, axes = plt.subplots(
        len(tilts),
        len(temperatures),
        figsize=(18.5, 13.2 if zoom is None else 15.5),
        dpi=170,
        squeeze=False,
    )
    for row, tilt in enumerate(tilts):
        for column, temperature in enumerate(temperatures):
            axis = axes[row, column]
            tag = run_tag(temperature, tilt)
            axis.imshow(
                class_rgb(maps[tag], land),
                extent=[-180.0, 180.0, -90.0, 90.0],
                origin="upper",
                interpolation="nearest",
            )
            if zoom is None:
                axis.set_xlim(-180.0, 180.0)
                axis.set_ylim(-90.0, 90.0)
            else:
                axis.set_xlim(zoom[0], zoom[1])
                axis.set_ylim(zoom[2], zoom[3])
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(f"{temperature:g}°C", fontproperties=bold_font, fontsize=12)
            if column == 0:
                suffix = "（現設定）" if abs(tilt - 19.505) < 1e-6 else ""
                axis.set_ylabel(
                    f"傾斜 {tilt:g}°{suffix}",
                    fontproperties=bold_font if suffix else font,
                    fontsize=10,
                    rotation=90,
                )
            if diagnostics is not None:
                metric = diagnostics[tag]
                axis.text(
                    0.02,
                    0.02,
                    f"MS {metric[f'{diagnostic_prefix}_MS_pct']:.0f}% / "
                    f"MW {metric[f'{diagnostic_prefix}_MW_pct']:.0f}%",
                    transform=axis.transAxes,
                    ha="left",
                    va="bottom",
                    fontproperties=bold_font,
                    fontsize=7.5,
                    color="black",
                    bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 1.5},
                )
            if abs(tilt - 19.505) < 1e-6:
                for spine in axis.spines.values():
                    spine.set_linewidth(2.0)
                    spine.set_color("black")

    figure.suptitle(title, fontproperties=bold_font, fontsize=17)
    handles = [
        Patch(facecolor=CLASS_COLORS[code], label=f"{code} {CLASS_LABELS[code]}")
        for code in MODEL_CODES
        if any(np.any(classes == CLASS_INDEX[code]) for classes in maps.values())
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        prop=font,
        fontsize=7.5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.002),
    )
    figure.subplots_adjust(left=0.07, right=0.99, top=0.94, bottom=0.10, hspace=0.08, wspace=0.04)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def plot_heatmaps(
    temperatures: list[float],
    tilts: list[float],
    diagnostics: dict[str, dict[str, object]],
    path: Path,
    font,
    bold_font,
) -> None:
    panels = (
        ("accepted_MS_pct", "修正前：MS 夏季乾燥", "%", 0.0, 100.0, "YlOrBr"),
        ("season_aligned_MS_pct", "修正版：MS 夏季乾燥", "%", 0.0, 100.0, "YlOrBr"),
        ("accepted_MW_pct", "修正前：MW 湿潤温帯", "%", 0.0, 100.0, "GnBu"),
        ("season_aligned_MW_pct", "修正版：MW 湿潤温帯", "%", 0.0, 100.0, "GnBu"),
        ("aligned_summer_minimum_mm", "4～9月の最少月降水", "mm", 0.0, None, "YlGnBu"),
        ("aligned_winter_maximum_mm", "10～3月の最多月降水", "mm", 0.0, None, "YlGnBu"),
    )
    figure, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=180, squeeze=False)
    for axis, (key, title, unit, minimum, maximum, cmap) in zip(axes.flat, panels):
        values = np.asarray(
            [[diagnostics[run_tag(temperature, tilt)][key] for temperature in temperatures] for tilt in tilts]
        )
        image = axis.imshow(values, aspect="auto", cmap=cmap, vmin=minimum, vmax=maximum)
        axis.set_title(title, fontproperties=bold_font, fontsize=12)
        axis.set_xticks(range(len(temperatures)), [f"{value:g}" for value in temperatures], fontproperties=font)
        axis.set_yticks(range(len(tilts)), [f"{value:g}" for value in tilts], fontproperties=font)
        axis.set_xlabel("全球平均気温 °C", fontproperties=font)
        axis.set_ylabel("地軸傾斜 °", fontproperties=font)
        midpoint = (float(values.min()) + float(values.max())) / 2.0
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                color = "white" if values[row, column] > midpoint else "black"
                axis.text(
                    column,
                    row,
                    f"{values[row, column]:.0f}",
                    ha="center",
                    va="center",
                    color=color,
                    fontproperties=bold_font,
                    fontsize=9,
                )
        colorbar = figure.colorbar(image, ax=axis, shrink=0.78)
        colorbar.set_label(unit, fontproperties=font)
    figure.suptitle(
        "シャンテリャ：温度より季節窓の位相が区分を左右するか",
        fontproperties=bold_font,
        fontsize=17,
    )
    figure.subplots_adjust(left=0.07, right=0.98, top=0.91, bottom=0.08, hspace=0.32, wspace=0.25)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep Shukkai axial tilt and global mean temperature")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    sweep = load_json(ROOT / "config" / "v11_shukkai_tilt_temperature_sweep.json")
    config = load_json(ROOT / "config" / "v11_shukkai.json")
    temperatures = [float(value) for value in sweep["global_mean_temperature_c"]]
    tilts = [float(value) for value in sweep["axial_tilt_deg"]]
    scenario = str(sweep["scenario"])
    output_dir = ROOT / sweep["paths"]["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    physics = load_physics()
    land, ocean, elevation, base_map = physics["shukkai_geography"]()
    sst, sea, _, _, _ = physics["bathy_scenario"](base_map, ocean, scenario)
    area_weights = physics["area_w"]
    planet_template = config["shukkai"]

    model_dir = ROOT / sweep["paths"]["earth_model_dir"]
    precipitation_model = load_regressor(model_dir / "precipitation_v11.ubj", args.device)
    temperature_model = load_regressor(model_dir / "temperature_v11.ubj", args.device)
    expected_features = tuple(load_json(model_dir / "feature_names.json"))

    will_vertices = [tuple(point) for point in config["regions"]["will_vertices"]]
    masks = {
        "全球陸域": land,
        "ウィル地域ポリゴン": physics["polygon_mask"](land, will_vertices),
        "デラドゥア狭海沿岸": land & binary_dilation(sea, iterations=3),
        "デーレ中核": physics["ellipse_mask"](land, *config["regions"]["derle"]),
        "ルティア暫定域": physics["ellipse_mask"](land, *config["regions"]["rutia"]),
        "シャンテリャ本体": physics["ellipse_mask"](land, *config["regions"]["shanteriya"]),
    }
    maps: dict[str, np.ndarray] = {}
    aligned_maps: dict[str, np.ndarray] = {}
    runs: dict[str, dict[str, object]] = {}
    diagnostics: dict[str, dict[str, object]] = {}
    total = len(temperatures) * len(tilts)
    completed = 0
    for tilt in tilts:
        for temperature in temperatures:
            run_config = copy.deepcopy(config)
            run_config["shukkai"]["global_mean_c"] = temperature
            run_config["shukkai"]["axial_tilt_deg"] = tilt
            base = physics["simulate_core_v10"](
                land,
                ocean,
                elevation,
                sst,
                temperature,
                tilt,
                float(planet_template["target_land_precip_mm"]),
                months=int(planet_template["months"]),
                niter=int(planet_template["iterations"]),
            )
            result, feature_names = predict_scenario(
                base,
                land,
                elevation,
                sst,
                physics,
                precipitation_model,
                temperature_model,
                run_config,
            )
            if feature_names != expected_features:
                raise AssertionError("Tilt-temperature sweep changed the accepted Earth feature contract")
            tag = run_tag(temperature, tilt)
            statistics = regional_stats(result, land, elevation, masks, physics)
            diagnostic, aligned_classes = shanteriya_season_diagnostic(
                result,
                masks["シャンテリャ本体"],
                physics["lat"],
                area_weights,
            )
            maps[tag] = np.asarray(result["K"], dtype=np.int16).copy()
            aligned_maps[tag] = np.asarray(aligned_classes, dtype=np.int16).copy()
            diagnostics[tag] = diagnostic
            runs[tag] = {
                "global_mean_temperature_c": temperature,
                "axial_tilt_deg": tilt,
                "planet_constraints": {
                    "temperature_area_mean_c": weighted_mean(result["Tann"], area_weights),
                    "land_precipitation_area_mean_mm": weighted_mean(result["P"], area_weights * land),
                    "precipitation_closure_max_abs_mm": float(
                        np.max(np.abs(result["Pm"].sum(axis=0) - result["P"]))
                    ),
                },
                "regions": {name: compact_profile(stats) for name, stats in statistics.items()},
                "shanteriya_season_diagnostic": diagnostic,
            }
            np.savez_compressed(
                output_dir / f"annual_{tag}.npz",
                land=land,
                lat=physics["lat"],
                lon=physics["lon"],
                K=maps[tag],
                K_season_aligned=aligned_maps[tag],
                Tann=np.asarray(result["Tann"], dtype=np.float32),
                P=np.asarray(result["P"], dtype=np.float32),
            )
            completed += 1
            print(
                json.dumps(
                    {
                        "completed": completed,
                        "total": total,
                        "temperature_c": temperature,
                        "tilt_deg": tilt,
                        "shanteriya_MS_pct": diagnostic["accepted_MS_pct"],
                        "shanteriya_MW_pct": diagnostic["accepted_MW_pct"],
                        "aligned_MS_pct": diagnostic["season_aligned_MS_pct"],
                        "aligned_MW_pct": diagnostic["season_aligned_MW_pct"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            del result, base
            gc.collect()

    font = physics["fp"]
    bold_font = physics["fpb"]
    global_map = output_dir / "出界_v11_平均気温x地軸傾斜_全球気候圏.png"
    aligned_global_map = output_dir / "出界_v11_平均気温x地軸傾斜_全球気候圏_季節整列.png"
    shanteriya_map = output_dir / "出界_v11_平均気温x地軸傾斜_シャンテリャ.png"
    aligned_shanteriya_map = output_dir / "出界_v11_平均気温x地軸傾斜_シャンテリャ_季節整列.png"
    heatmap = output_dir / "出界_v11_平均気温x地軸傾斜_シャンテリャ指標.png"
    plot_map_matrix(
        temperatures,
        tilts,
        maps,
        land,
        global_map,
        font,
        bold_font,
        title="出界 v0.11：平均気温 × 地軸傾斜（修正前区分・1°探索）",
    )
    plot_map_matrix(
        temperatures,
        tilts,
        aligned_maps,
        land,
        aligned_global_map,
        font,
        bold_font,
        title="出界 v0.11：平均気温 × 地軸傾斜（修正版・1°探索）",
    )
    plot_map_matrix(
        temperatures,
        tilts,
        maps,
        land,
        shanteriya_map,
        font,
        bold_font,
        title="シャンテリャ：平均気温 × 地軸傾斜（修正前区分）",
        zoom=(-50.0, -14.0, 10.0, 48.0),
        diagnostics=diagnostics,
    )
    plot_map_matrix(
        temperatures,
        tilts,
        aligned_maps,
        land,
        aligned_shanteriya_map,
        font,
        bold_font,
        title="シャンテリャ：平均気温 × 地軸傾斜（修正版）",
        zoom=(-50.0, -14.0, 10.0, 48.0),
        diagnostics=diagnostics,
        diagnostic_prefix="season_aligned",
    )
    plot_heatmaps(temperatures, tilts, diagnostics, heatmap, font, bold_font)

    payload = {
        "model": sweep["model"],
        "device": args.device,
        "scenario": scenario,
        "grid_degrees": 1.0,
        "global_mean_temperature_c": temperatures,
        "axial_tilt_deg": tilts,
        "controlled_variables": sweep["controlled_variables"],
        "classification_diagnostic": sweep["classification_diagnostic"],
        "interpretation": sweep["interpretation"],
        "runs": runs,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    readme = [
        "# 出界 v0.11：平均気温 × 地軸傾斜",
        "",
        "横軸8～11°C、縦軸10～30°の1°探索。地形・海底・陸域降水690 mm・Earthモデルを固定した。",
        "",
        "修正前v0.11は北半球MS判定で5～10月を夏半年としていた。修正版は4～9月へ直し、Earth再検証後に正式採用した。",
        "",
        "| 傾斜 | 気温 | 現行MS | 現行MW | 整列MS | 整列MW | 4～9月最少雨 | 10～3月最多雨 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tilt in tilts:
        for temperature in temperatures:
            diagnostic = diagnostics[run_tag(temperature, tilt)]
            readme.append(
                f"| {tilt:g}° | {temperature:g}°C | {diagnostic['accepted_MS_pct']:.1f}% | "
                f"{diagnostic['accepted_MW_pct']:.1f}% | {diagnostic['season_aligned_MS_pct']:.1f}% | "
                f"{diagnostic['season_aligned_MW_pct']:.1f}% | {diagnostic['aligned_summer_minimum_mm']:.1f} mm | "
                f"{diagnostic['aligned_winter_maximum_mm']:.1f} mm |"
            )
    (output_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")

    archive_path = ROOT / sweep["paths"]["archive"]
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in output_dir.iterdir():
            if path.is_file():
                archive.write(path, arcname=f"outputs/{path.name}")
        archive.write(SCRIPT_PATH, arcname=f"02_current_models/v11_shukkai/{SCRIPT_PATH.name}")
        archive.write(
            ROOT / "config" / "v11_shukkai_tilt_temperature_sweep.json",
            arcname="config/v11_shukkai_tilt_temperature_sweep.json",
        )
        archive.write(ROOT / "config" / "v11_shukkai.json", arcname="config/v11_shukkai.json")
    print(json.dumps({"summary": str(output_dir / "summary.json"), "archive": str(archive_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
