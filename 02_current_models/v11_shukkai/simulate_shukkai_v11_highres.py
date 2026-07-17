from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, zoom

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SCRIPT_PATH.parent))

from shukkai_climate.evaluation import MODEL_CODES
from simulate_shukkai_v11 import (
    consistency_audit,
    load_json,
    load_physics,
    load_regressor,
    predict_scenario,
)


CLASS_LABELS = {
    "RF": "赤道多雨林",
    "MO": "熱帯・亜熱帯モンスーン",
    "SV": "熱帯季節林・サバナ",
    "HD": "高温砂漠",
    "CD": "冷涼砂漠",
    "HS": "高温ステップ",
    "CS": "冷涼ステップ",
    "MS": "夏季乾燥温帯",
    "MW": "温暖湿潤・海洋性",
    "SW": "冷涼湿潤",
    "TC": "冷涼大陸性",
    "BC": "亜寒帯林",
    "TU": "ツンドラ",
    "IC": "氷雪",
    "AL": "高山帯",
}
CLASS_COLORS = {
    "RF": "#005a32",
    "MO": "#238b45",
    "SV": "#78c679",
    "HD": "#d7301f",
    "CD": "#ef6548",
    "HS": "#fdae61",
    "CS": "#fee08b",
    "MS": "#f6e84c",
    "MW": "#3db7b3",
    "SW": "#4f93c3",
    "TC": "#8c6bb1",
    "BC": "#54278f",
    "TU": "#bdbdbd",
    "IC": "#f7f7f7",
    "AL": "#7f4f24",
}
CLASS_INDEX = {code: index for index, code in enumerate(MODEL_CODES)}


def resize_global(field: np.ndarray, shape: tuple[int, int], order: int) -> np.ndarray:
    if field.ndim == 2:
        factors = (shape[0] / field.shape[0], shape[1] / field.shape[1])
        return zoom(field, factors, order=order)[: shape[0], : shape[1]]
    if field.ndim == 3:
        factors = (1.0, shape[0] / field.shape[1], shape[1] / field.shape[2])
        return zoom(field, factors, order=order)[:, : shape[0], : shape[1]]
    raise ValueError("Only two- and three-dimensional global fields are supported")


def make_highres_physics(latitude: np.ndarray, longitude: np.ndarray) -> dict[str, object]:
    height = latitude.size
    width = longitude.size
    cell_degrees = 360.0 / width
    latitude_2d, longitude_2d = np.meshgrid(latitude, longitude, indexing="ij")
    area_weights = np.cos(np.radians(latitude_2d))

    def wrap_gauss(field: np.ndarray, sigma_y_degrees: float, sigma_x_degrees: float | None = None) -> np.ndarray:
        if sigma_x_degrees is None:
            sigma_x_degrees = sigma_y_degrees
        tiled = np.concatenate([field, field, field], axis=1)
        filtered = gaussian_filter(
            tiled,
            sigma=(sigma_y_degrees / cell_degrees, sigma_x_degrees / cell_degrees),
            mode="nearest",
        )
        return filtered[:, width : 2 * width]

    def geometry_fields(
        land: np.ndarray,
        ocean: np.ndarray,
        elevation: np.ndarray,
    ) -> tuple[np.ndarray, ...]:
        tiled_land = np.concatenate([land, land, land], axis=1)
        distance_land = distance_transform_edt(tiled_land)[:, width : 2 * width] * cell_degrees
        continentality = wrap_gauss(np.clip(distance_land / 30.0, 0.0, 1.0), 1.5)
        terrain = wrap_gauss(elevation / 1000.0, 0.8)
        row_gradient, column_gradient = np.gradient(terrain, cell_degrees, cell_degrees)
        gradient = np.hypot(row_gradient, column_gradient)
        broad_land = wrap_gauss(land.astype(float), 10.0, 18.0)
        return (
            distance_land,
            continentality,
            terrain,
            row_gradient,
            column_gradient,
            gradient,
            broad_land,
        )

    def wind_field(
        land: np.ndarray,
        ocean: np.ndarray,
        elevation: np.ndarray,
        geometry: tuple[np.ndarray, ...],
        declination: float,
        sst: np.ndarray,
        tilt: float,
        monsoon_strength: float = 3.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        del ocean, sst
        _, _, _, row_gradient, column_gradient, gradient, broad_land = geometry
        absolute_latitude = np.abs(latitude_2d)
        trade = np.exp(-((absolute_latitude - 16.0) / 13.0) ** 2)
        westerly = np.exp(-((absolute_latitude - 48.0) / 15.0) ** 2)
        polar = np.exp(-((absolute_latitude - 76.0) / 11.0) ** 2)
        calm = 0.25 + 0.75 * np.tanh(absolute_latitude / 5.0)
        eastward = (-1.25 * trade + 1.50 * westerly - 0.72 * polar) * calm
        northward = (
            -0.52
            * np.tanh((latitude_2d - declination) / 7.0)
            * np.exp(-((latitude_2d - declination) / 26.0) ** 2)
            + 0.11 * np.sign(latitude_2d) * westerly
            - 0.07 * np.sign(latitude_2d) * polar
        )
        phase = declination / max(tilt, 1e-6)
        seasonal = phase * np.sin(np.radians(latitude_2d))
        potential = broad_land * seasonal
        potential_row, potential_column = np.gradient(
            potential,
            cell_degrees,
            cell_degrees,
        )
        potential_east = potential_column
        potential_north = -potential_row
        potential_magnitude = np.hypot(potential_east, potential_north) + 0.012
        gate = np.exp(-(absolute_latitude / 50.0) ** 4)
        eastward += monsoon_strength * gate * potential_east / potential_magnitude
        northward += monsoon_strength * gate * potential_north / potential_magnitude
        cross_equatorial = phase * np.exp(-((latitude_2d - declination * 0.35) / 22.0) ** 2)
        northward += 0.70 * cross_equatorial
        eastward += 0.30 * np.sign(declination + 1e-8) * cross_equatorial

        gradient_east = column_gradient
        gradient_north = -row_gradient
        gradient_magnitude = np.hypot(gradient_east, gradient_north) + 1e-8
        normal_east = gradient_east / gradient_magnitude
        normal_north = gradient_north / gradient_magnitude
        tangent_east = -normal_north
        tangent_north = normal_east
        barrier = np.clip(gradient / 0.045, 0.0, 1.0) * np.clip(
            (elevation - 180.0) / 1300.0,
            0.0,
            1.0,
        )
        barrier = wrap_gauss(barrier, 0.65)
        for _ in range(3):
            cross_barrier = eastward * normal_east + northward * normal_north
            uphill = np.maximum(cross_barrier, 0.0)
            removed = 0.82 * barrier * uphill
            eastward -= removed * normal_east
            northward -= removed * normal_north
            along = eastward * tangent_east + northward * tangent_north
            sign_along = np.where(
                np.abs(along) > 0.05,
                np.sign(along),
                np.sign(latitude_2d + 1e-6),
            )
            eastward += 0.55 * removed * sign_along * tangent_east
            northward += 0.55 * removed * sign_along * tangent_north
            eastward = wrap_gauss(eastward, 0.4)
            northward = wrap_gauss(northward, 0.4)
        return eastward, northward

    def upwind_fetch(ocean: np.ndarray, direction: str = "west", scale: float = 90.0) -> np.ndarray:
        tiled = np.concatenate([ocean, ocean], axis=1)
        distance = np.full(height, np.inf)
        distance_tiled = np.empty(tiled.shape, dtype=float)
        if direction == "west":
            for column in range(2 * width):
                distance = np.where(tiled[:, column], 0.0, distance + 1.0)
                distance_tiled[:, column] = distance
            distance_cells = distance_tiled[:, width:]
        elif direction == "east":
            for column in range(2 * width - 1, -1, -1):
                distance = np.where(tiled[:, column], 0.0, distance + 1.0)
                distance_tiled[:, column] = distance
            distance_cells = distance_tiled[:, :width]
        else:
            raise ValueError(direction)
        return np.exp(-(distance_cells * cell_degrees) / scale)

    return {
        "lat": latitude,
        "lon": longitude,
        "LAT": latitude_2d,
        "LON": longitude_2d,
        "area_w": area_weights,
        "wrap_gauss": wrap_gauss,
        "geometry_fields": geometry_fields,
        "wind_field": wind_field,
        "upwind_fetch": upwind_fetch,
    }


def polygon_mask(
    land: np.ndarray,
    vertices: list[tuple[float, float]],
) -> np.ndarray:
    height, width = land.shape
    points = []
    for longitude, latitude in vertices:
        x = (longitude + 180.0) / 360.0 * width - 0.5
        y = (90.0 - latitude) / 180.0 * height - 0.5
        points.append([int(round(x)), int(round(y))])
    canvas = np.zeros(land.shape, dtype=np.uint8)
    cv2.fillPoly(canvas, [np.asarray(points, dtype=np.int32)], 1)
    return land & (canvas > 0)


def ellipse_mask(
    land: np.ndarray,
    latitude_2d: np.ndarray,
    longitude_2d: np.ndarray,
    longitude: float,
    latitude: float,
    longitude_radius: float,
    latitude_radius: float,
) -> np.ndarray:
    longitude_delta = (longitude_2d - longitude + 180.0) % 360.0 - 180.0
    return land & (
        (longitude_delta / longitude_radius) ** 2
        + ((latitude_2d - latitude) / latitude_radius) ** 2
        <= 1.0
    )


def mask_stats(
    result: dict[str, np.ndarray],
    mask: np.ndarray,
    area_weights: np.ndarray,
) -> dict[str, object]:
    weights = area_weights * mask
    weight_sum = float(weights.sum())
    if weight_sum <= 0.0:
        raise ValueError("Regional mask contains no land cells")
    class_pct = {
        code: float(np.sum(weights * (result["K"] == CLASS_INDEX[code])) / weight_sum * 100.0)
        for code in MODEL_CODES
    }
    return {
        "Tann_C": float(np.sum(result["Tann"] * weights) / weight_sum),
        "P_mm": float(np.sum(result["P"] * weights) / weight_sum),
        "arid_pct": sum(class_pct[code] for code in ("HD", "CD", "HS", "CS")),
        "humid_pct": sum(class_pct[code] for code in ("RF", "MO", "MW", "SW", "TC", "BC")),
        "class_pct": class_pct,
    }


def class_rgb(classes: np.ndarray, land: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*land.shape, 3), dtype=np.uint8)
    rgb[~land] = [84, 110, 181]
    for code in MODEL_CODES:
        color = CLASS_COLORS[code].lstrip("#")
        rgb[classes == CLASS_INDEX[code]] = [int(color[index : index + 2], 16) for index in (0, 2, 4)]
    return rgb


def plot_class_map(
    result: dict[str, np.ndarray],
    land: np.ndarray,
    path: Path,
    font,
    bold_font,
) -> None:
    rgb = class_rgb(result["K"], land)
    figure, axis = plt.subplots(figsize=(15, 8.5), dpi=170)
    axis.imshow(rgb, extent=[-180, 180, -90, 90], origin="upper")
    axis.set_title("出界 v0.11：0.5°気候圏（中央リフト海溝）", fontproperties=bold_font, fontsize=16)
    axis.set_xlabel("経度", fontproperties=font)
    axis.set_ylabel("緯度", fontproperties=font)
    axis.grid(alpha=0.2)
    handles = [
        Patch(facecolor=CLASS_COLORS[code], label=f"{code} {CLASS_LABELS[code]}")
        for code in MODEL_CODES
        if np.any(result["K"] == CLASS_INDEX[code])
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        prop=font,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
    )
    figure.subplots_adjust(bottom=0.16)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def plot_precipitation_map(
    result: dict[str, np.ndarray],
    land: np.ndarray,
    path: Path,
    font,
    bold_font,
) -> None:
    figure, axis = plt.subplots(figsize=(15, 7.8), dpi=170)
    image = axis.imshow(
        np.ma.masked_where(~land, result["P"]),
        extent=[-180, 180, -90, 90],
        origin="upper",
        cmap="YlGnBu",
        vmin=0,
        vmax=2200,
    )
    axis.contour(
        np.linspace(-179.75, 179.75, land.shape[1]),
        np.linspace(89.75, -89.75, land.shape[0]),
        land.astype(float),
        [0.5],
        colors="0.25",
        linewidths=0.25,
    )
    axis.set_title("出界 v0.11：0.5°年降水量（中央リフト海溝）", fontproperties=bold_font, fontsize=16)
    axis.set_xlabel("経度", fontproperties=font)
    axis.set_ylabel("緯度", fontproperties=font)
    axis.grid(alpha=0.2)
    colorbar = figure.colorbar(image, ax=axis, shrink=0.8)
    colorbar.set_label("mm/年", fontproperties=font)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def plot_derle_comparison(
    low_classes: np.ndarray,
    low_land: np.ndarray,
    high_result: dict[str, np.ndarray],
    high_land: np.ndarray,
    path: Path,
    font,
    bold_font,
) -> None:
    low_rgb = class_rgb(low_classes, low_land)
    high_rgb = class_rgb(high_result["K"], high_land)
    figure, axes = plt.subplots(1, 2, figsize=(14, 6.6), dpi=190, sharex=True, sharey=True)
    for axis, rgb, title in (
        (axes[0], low_rgb, "1.0°"),
        (axes[1], high_rgb, "0.5°（原典地形）"),
    ):
        axis.imshow(rgb, extent=[-180, 180, -90, 90], origin="upper", interpolation="nearest")
        axis.set_xlim(-92, -48)
        axis.set_ylim(1, 34)
        axis.set_title(title, fontproperties=bold_font, fontsize=14)
        axis.set_xlabel("経度", fontproperties=font)
        axis.grid(alpha=0.22)
    axes[0].set_ylabel("緯度", fontproperties=font)
    figure.suptitle("デーレ周辺：解像度比較（モデル係数・設定補正なし）", fontproperties=bold_font, fontsize=16)
    handles = [
        Patch(facecolor=CLASS_COLORS[code], label=f"{code} {CLASS_LABELS[code]}")
        for code in MODEL_CODES
        if np.any(high_result["K"] == CLASS_INDEX[code])
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        prop=font,
        fontsize=7.5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
    )
    figure.subplots_adjust(bottom=0.18, top=0.88, wspace=0.08)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 0.5-degree Shukkai consistency audit")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    config = load_json(ROOT / "config" / "v11_shukkai.json")
    highres_config = load_json(ROOT / "config" / "v11_shukkai_highres.json")
    scenario = str(highres_config["scenario"])
    output_dir = ROOT / highres_config["paths"]["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    geography_path = ROOT / highres_config["paths"]["geography"]
    with np.load(geography_path) as geography:
        land = np.asarray(geography["land"], dtype=bool)
        ocean = np.asarray(geography["ocean"], dtype=bool)
        elevation = np.asarray(geography["elev"], dtype=float)
        latitude = np.asarray(geography["lat"], dtype=float)
        longitude = np.asarray(geography["lon"], dtype=float)
    expected_shape = (
        int(highres_config["grid"]["height"]),
        int(highres_config["grid"]["width"]),
    )
    if land.shape != expected_shape or not np.array_equal(ocean, ~land):
        raise ValueError("The high-resolution geography does not match its configured grid")
    highres_physics = make_highres_physics(latitude, longitude)

    low_physics = load_physics()
    low_land, low_ocean, low_elevation, low_base_sst = low_physics["shukkai_geography"]()
    low_sst, low_sea, _, _, _ = low_physics["bathy_scenario"](
        low_base_sst,
        low_ocean,
        scenario,
    )
    planet = config["shukkai"]
    low_base = low_physics["simulate_core_v10"](
        low_land,
        low_ocean,
        low_elevation,
        low_sst,
        float(planet["global_mean_c"]),
        float(planet["axial_tilt_deg"]),
        float(planet["target_land_precip_mm"]),
        months=int(planet["months"]),
        niter=int(planet["iterations"]),
    )
    base = {
        "Pm": resize_global(np.asarray(low_base["Pm"]), expected_shape, 1),
        "Tm": resize_global(np.asarray(low_base["Tm"]), expected_shape, 1),
        "geom": (),
    }
    base["P"] = base["Pm"].sum(axis=0)
    base["Tann"] = base["Tm"].mean(axis=0)
    sst = resize_global(low_sst, expected_shape, 1)

    model_dir = ROOT / highres_config["paths"]["earth_model_dir"]
    precipitation_model = load_regressor(model_dir / "precipitation_v11.ubj", args.device)
    temperature_model = load_regressor(model_dir / "temperature_v11.ubj", args.device)
    result, feature_names = predict_scenario(
        base,
        land,
        elevation,
        sst,
        highres_physics,
        precipitation_model,
        temperature_model,
        config,
    )

    will_vertices = [tuple(point) for point in config["regions"]["will_vertices"]]
    derle = config["regions"]["derle"]
    rutia = config["regions"]["rutia"]
    shanteriya = config["regions"]["shanteriya"]
    sea = resize_global(low_sea.astype(float), expected_shape, 0) > 0.5
    masks = {
        "全球陸域": land,
        "ウィル地域ポリゴン": polygon_mask(land, will_vertices),
        "デラドゥア狭海沿岸": land
        & binary_dilation(
            sea,
            iterations=int(round(3.0 / float(highres_config["grid"]["cell_degrees"]))),
        ),
        "デーレ中核": ellipse_mask(land, highres_physics["LAT"], highres_physics["LON"], *derle),
        "ルティア暫定域": ellipse_mask(land, highres_physics["LAT"], highres_physics["LON"], *rutia),
        "シャンテリャ本体": ellipse_mask(
            land,
            highres_physics["LAT"],
            highres_physics["LON"],
            *shanteriya,
        ),
    }
    statistics = {
        name: mask_stats(result, mask, highres_physics["area_w"])
        for name, mask in masks.items()
    }
    audit = consistency_audit(statistics, config["expected_profiles"])

    with np.load(ROOT / "outputs" / "v11_shukkai" / "climate_model_v11.npz") as low_output:
        low_classes = np.asarray(low_output[f"K_{scenario}"])
    font = low_physics["fp"]
    bold_font = low_physics["fpb"]
    class_map_path = output_dir / "出界_v11_05deg_気候圏_rift_trench.png"
    precipitation_map_path = output_dir / "出界_v11_05deg_降水_rift_trench.png"
    derle_comparison_path = output_dir / "デーレ_v11_1deg_vs_05deg.png"
    plot_class_map(result, land, class_map_path, font, bold_font)
    plot_precipitation_map(result, land, precipitation_map_path, font, bold_font)
    plot_derle_comparison(
        low_classes,
        low_land,
        result,
        land,
        derle_comparison_path,
        font,
        bold_font,
    )

    area_weights = highres_physics["area_w"]
    constraints = {
        "temperature_area_mean_c": float(np.sum(result["Tann"] * area_weights) / np.sum(area_weights)),
        "land_precipitation_area_mean_mm": float(
            np.sum(result["P"] * area_weights * land) / np.sum(area_weights * land)
        ),
        "precipitation_closure_max_abs_mm": float(
            np.max(np.abs(result["Pm"].sum(axis=0) - result["P"]))
        ),
    }
    summary = {
        "model": highres_config["model"],
        "device": args.device,
        "scenario": scenario,
        "grid": highres_config["grid"],
        "method": highres_config["method"],
        "feature_count": len(feature_names),
        "planet_constraints": constraints,
        "regions": statistics,
        "consistency_audit": audit,
        "interpretation": {
            "earth_validation_is_model_gate": True,
            "shukkai_lore_is_hypothesis": True,
            "discrepancy_triggers_regional_refit": False,
            "next_action_for_discrepancy": "Review terrain or lore rather than fitting the climate model to the expectation.",
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    np.savez_compressed(
        output_dir / "climate_model_v11_05deg.npz",
        land=land,
        elev=elevation,
        lat=latitude,
        lon=longitude,
        sst=sst,
        P=result["P"],
        Pm=result["Pm"],
        Tann=result["Tann"],
        Tm=result["Tm"],
        K=result["K"],
    )

    derle_stats = statistics["デーレ中核"]
    derle_temperate = sum(derle_stats["class_pct"][code] for code in ("MS", "MW", "SW", "TC"))
    derle_tropical = sum(derle_stats["class_pct"][code] for code in ("RF", "MO", "SV"))
    derle_summer_dry = derle_stats["class_pct"]["MS"]
    derle_humid_temperate = derle_stats["class_pct"]["MW"]
    readme = [
        "# 出界 v0.11：0.5°整合性監査",
        "",
        "原典 Illustrator の海・五段階標高面を 720×360 格子へ変換し、地球で固定した v0.11 エミュレータを地域再学習なしで適用した。",
        "標高面は原典の 0–200 / 200–500 / 500–1000 / 1000–2000 / 2000m以上を厳守し、2000m以上の内部起伏は保存済み1°連続標高から復元した。",
        "全球循環の基礎場は受入済み 1°ソルバーを補間し、0.5°地形・海岸・風上地形特徴で決定論的にダウンスケールしている。",
        "創作設定は予測入力でも合否基準でもなく、結果との齟齬を発見するための監査仮説である。",
        "",
        f"- デーレ：年平均 {derle_stats['Tann_C']:.2f} °C、年降水 {derle_stats['P_mm']:.0f} mm、温帯 {derle_temperate:.1f}%、熱帯 {derle_tropical:.1f}%",
        f"- デーレ内訳：夏季乾燥温帯 MS {derle_summer_dry:.1f}%、温暖湿潤・海洋性 MW {derle_humid_temperate:.1f}%",
        f"- 全球乾燥気候：{statistics['全球陸域']['arid_pct']:.1f}%",
        f"- 設定との整合：{'全項整合' if audit['all_expectations_met'] else '齟齬あり（モデル不合格を意味しない）'}",
        "",
        "地形・風土設定へ合わせる局所補正は行っていない。",
    ]
    (output_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")

    archive_path = ROOT / highres_config["paths"]["archive"]
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in output_dir.iterdir():
            if path.is_file():
                archive.write(path, arcname=f"outputs/{path.name}")
        archive.write(SCRIPT_PATH, arcname=SCRIPT_PATH.name)
        archive.write(
            ROOT / "scripts" / "build_shukkai_highres_geography.py",
            arcname="scripts/build_shukkai_highres_geography.py",
        )
        archive.write(
            ROOT / "config" / "v11_shukkai_highres.json",
            arcname="config/v11_shukkai_highres.json",
        )
        archive.write(
            ROOT / "config" / "v11_shukkai.json",
            arcname="config/v11_shukkai.json",
        )
        archive.write(geography_path, arcname=f"data/processed/{geography_path.name}")
        source_raster = ROOT / "tmp" / "pdfs" / "shukkai_terrain_only.png"
        if source_raster.exists():
            archive.write(source_raster, arcname="provenance/shukkai_terrain_only.png")
        archive.write(
            ROOT / "src" / "shukkai_climate" / "emulator_v11.py",
            arcname="src/shukkai_climate/emulator_v11.py",
        )
        for model_path in model_dir.iterdir():
            if model_path.is_file():
                archive.write(model_path, arcname=f"models/{model_path.name}")

    print(
        json.dumps(
            {
                "model": highres_config["model"],
                "device": args.device,
                "grid": highres_config["grid"],
                "planet_constraints": constraints,
                "derle": {
                    "Tann_C": derle_stats["Tann_C"],
                    "P_mm": derle_stats["P_mm"],
                    "temperate_pct": derle_temperate,
                    "tropical_pct": derle_tropical,
                },
                "consistency_audit": audit,
                "archive": archive_path.relative_to(ROOT).as_posix(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
