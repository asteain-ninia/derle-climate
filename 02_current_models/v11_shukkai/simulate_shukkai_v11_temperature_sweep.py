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
from scipy.ndimage import binary_dilation

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SCRIPT_PATH.parent))

from simulate_shukkai_v11 import (
    consistency_audit,
    load_json,
    load_physics,
    load_regressor,
    predict_scenario,
)
from simulate_shukkai_v11_highres import (
    CLASS_COLORS,
    CLASS_INDEX,
    CLASS_LABELS,
    MODEL_CODES,
    class_rgb,
    ellipse_mask,
    make_highres_physics,
    mask_stats,
    polygon_mask,
    resize_global,
)


def temperature_tag(value: float) -> str:
    sign = "m" if value < 0 else "p"
    magnitude = f"{abs(value):04.1f}".replace(".", "p")
    return f"{sign}{magnitude}C"


def group_share(stats: dict[str, object], codes: tuple[str, ...]) -> float:
    return float(sum(stats["class_pct"][code] for code in codes))


def compact_profile(stats: dict[str, object]) -> dict[str, float]:
    return {
        "Tann_C": float(stats["Tann_C"]),
        "P_mm": float(stats["P_mm"]),
        "tropical_pct": group_share(stats, ("RF", "MO", "SV")),
        "arid_pct": float(stats["arid_pct"]),
        "summer_dry_temperate_pct": float(stats["class_pct"]["MS"]),
        "humid_temperate_pct": float(stats["class_pct"]["MW"]),
        "temperate_pct": group_share(stats, ("MS", "MW", "SW", "TC")),
        "polar_pct": group_share(stats, ("TU", "IC")),
    }


def plot_single_class_map(
    classes: np.ndarray,
    land: np.ndarray,
    mean_temperature_c: float,
    path: Path,
    font,
    bold_font,
) -> None:
    rgb = class_rgb(classes, land)
    figure, axis = plt.subplots(figsize=(15, 8.1), dpi=165)
    axis.imshow(rgb, extent=[-180, 180, -90, 90], origin="upper", interpolation="nearest")
    axis.set_title(
        f"出界 v0.11：全球平均 {mean_temperature_c:g}°C（0.5°地形・中央リフト海溝）",
        fontproperties=bold_font,
        fontsize=16,
    )
    axis.set_xlabel("経度", fontproperties=font)
    axis.set_ylabel("緯度", fontproperties=font)
    axis.grid(alpha=0.2)
    handles = [
        matplotlib.patches.Patch(
            facecolor=CLASS_COLORS[code],
            label=f"{code} {CLASS_LABELS[code]}",
        )
        for code in MODEL_CODES
        if np.any(classes == CLASS_INDEX[code])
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
    figure.subplots_adjust(bottom=0.16)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def plot_class_panel(
    temperatures: list[float],
    annual_outputs: dict[str, dict[str, np.ndarray]],
    land: np.ndarray,
    path: Path,
    font,
    bold_font,
) -> None:
    rows = int(np.ceil(len(temperatures) / 2))
    figure, axes = plt.subplots(rows, 2, figsize=(17, 5.3 * rows), dpi=165, sharex=True, sharey=True)
    axes_flat = np.asarray(axes).reshape(-1)
    for axis, temperature in zip(axes_flat, temperatures):
        output = annual_outputs[temperature_tag(temperature)]
        axis.imshow(
            class_rgb(output["K"], land),
            extent=[-180, 180, -90, 90],
            origin="upper",
            interpolation="nearest",
        )
        axis.set_title(f"全球平均 {temperature:g}°C", fontproperties=bold_font, fontsize=14)
        axis.set_xlabel("経度", fontproperties=font)
        axis.set_ylabel("緯度", fontproperties=font)
        axis.grid(alpha=0.16)
    for axis in axes_flat[len(temperatures) :]:
        axis.axis("off")
    present_codes = {
        code
        for output in annual_outputs.values()
        for code in MODEL_CODES
        if np.any(output["K"] == CLASS_INDEX[code])
    }
    handles = [
        matplotlib.patches.Patch(
            facecolor=CLASS_COLORS[code],
            label=f"{code} {CLASS_LABELS[code]}",
        )
        for code in MODEL_CODES
        if code in present_codes
    ]
    figure.suptitle(
        "出界 v0.11：全球平均気温感度（地形・海底・Earthモデル固定）",
        fontproperties=bold_font,
        fontsize=18,
    )
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        prop=font,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, 0.005),
    )
    figure.subplots_adjust(bottom=0.11, top=0.94, hspace=0.22, wspace=0.08)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def plot_metrics(
    temperatures: list[float],
    summaries: dict[str, dict[str, object]],
    path: Path,
    font,
    bold_font,
) -> None:
    def values(region: str, metric: str) -> list[float]:
        return [summaries[temperature_tag(value)]["profiles"][region][metric] for value in temperatures]

    figure, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=180)
    axis = axes[0, 0]
    axis.plot(temperatures, values("デーレ中核", "temperate_pct"), marker="o", label="温帯合計")
    axis.plot(temperatures, values("デーレ中核", "humid_temperate_pct"), marker="o", label="MW 湿潤温帯")
    axis.plot(temperatures, values("デーレ中核", "summer_dry_temperate_pct"), marker="o", label="MS 夏季乾燥温帯")
    axis.plot(temperatures, values("デーレ中核", "tropical_pct"), marker="o", label="熱帯")
    axis.axhline(50, color="0.45", linestyle="--", linewidth=1)
    axis.axhline(10, color="0.65", linestyle=":", linewidth=1)
    axis.set_title("デーレの構成", fontproperties=bold_font)

    axis = axes[0, 1]
    axis.plot(temperatures, values("ルティア暫定域", "tropical_pct"), marker="o", label="ルティア熱帯")
    axis.plot(temperatures, values("シャンテリャ本体", "arid_pct"), marker="o", label="シャンテリャ乾燥")
    axis.axhline(50, color="0.45", linestyle="--", linewidth=1)
    axis.set_title("南方・東岸設定", fontproperties=bold_font)

    axis = axes[1, 0]
    axis.plot(temperatures, values("ウィル地域ポリゴン", "arid_pct"), marker="o", label="ウィル乾燥")
    axis.plot(temperatures, values("デラドゥア狭海沿岸", "arid_pct"), marker="o", label="デラドゥア沿岸乾燥")
    axis.axhline(50, color="0.45", linestyle="--", linewidth=1)
    axis.set_title("現在の齟齬候補", fontproperties=bold_font)

    axis = axes[1, 1]
    axis.plot(temperatures, values("全球陸域", "polar_pct"), marker="o", label="TU+IC 極域")
    axis.plot(temperatures, values("全球陸域", "temperate_pct"), marker="o", label="温帯")
    axis.plot(temperatures, values("全球陸域", "tropical_pct"), marker="o", label="熱帯")
    axis.plot(temperatures, values("全球陸域", "arid_pct"), marker="o", label="乾燥")
    axis.set_title("全球陸域の構成", fontproperties=bold_font)

    for axis in axes.flat:
        axis.set_xlabel("全球平均気温 °C", fontproperties=font)
        axis.set_ylabel("面積構成 %", fontproperties=font)
        axis.set_xticks(temperatures)
        axis.set_ylim(0, 100)
        axis.grid(alpha=0.25)
        axis.legend(prop=font, fontsize=8)
    figure.suptitle(
        "平均気温感度：設定は判定仮説であり、モデルの調整目標ではない",
        fontproperties=bold_font,
        fontsize=16,
    )
    figure.tight_layout(rect=[0, 0, 1, 0.96])
    figure.savefig(path)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep Shukkai global mean temperature at fixed geography")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--precip-sensitivity", type=float, default=0.0,
        help="全球陸地平均降水の温度連動（%%/°C）。0.0=690mm固定（既定・従来挙動）。"
        "正値なら target = base * (1 + sens/100 * (T - 8°C)) で温暖化に伴い湿潤化する。"
        "全球平均降水の水文感度は観測で約2〜3%%/°C（エネルギー制約）。",
    )
    parser.add_argument(
        "--out-suffix", type=str, default="",
        help="出力ディレクトリ・アーカイブ名に付ける接尾辞（固定版と連動版を別フォルダに分けるため）。",
    )
    args = parser.parse_args()
    config = load_json(ROOT / "config" / "v11_shukkai.json")
    sweep_config = load_json(ROOT / "config" / "v11_shukkai_temperature_sweep.json")
    temperatures = [float(value) for value in sweep_config["global_mean_temperature_c"]]
    scenario = str(sweep_config["scenario"])
    precip_sensitivity = float(args.precip_sensitivity)
    reference_temperature_c = float(config["shukkai"]["global_mean_c"])  # 690mmを定義する基準温度
    base_land_precip_mm = float(config["shukkai"]["target_land_precip_mm"])

    def precip_target_for(mean_temperature: float) -> float:
        """温度連動の陸地平均降水目標。sens=0なら基準値のまま（固定）。"""
        return base_land_precip_mm * (1.0 + precip_sensitivity / 100.0 * (mean_temperature - reference_temperature_c))

    output_dir = ROOT / (sweep_config["paths"]["output_dir"] + args.out_suffix)
    output_dir.mkdir(parents=True, exist_ok=True)

    geography_path = ROOT / sweep_config["paths"]["geography"]
    with np.load(geography_path) as geography:
        land = np.asarray(geography["land"], dtype=bool)
        ocean = np.asarray(geography["ocean"], dtype=bool)
        elevation = np.asarray(geography["elev"], dtype=float)
        latitude = np.asarray(geography["lat"], dtype=float)
        longitude = np.asarray(geography["lon"], dtype=float)
    if land.shape != (360, 720) or not np.array_equal(ocean, ~land):
        raise ValueError("The temperature sweep requires the accepted 0.5-degree geography")
    physics = make_highres_physics(latitude, longitude)

    low_physics = load_physics()
    low_land, low_ocean, low_elevation, low_base_sst = low_physics["shukkai_geography"]()
    low_sst, low_sea, _, _, _ = low_physics["bathy_scenario"](
        low_base_sst,
        low_ocean,
        scenario,
    )
    sst = resize_global(low_sst, land.shape, 1)
    sea = resize_global(low_sea.astype(float), land.shape, 0) > 0.5

    will_vertices = [tuple(point) for point in config["regions"]["will_vertices"]]
    derle = config["regions"]["derle"]
    rutia = config["regions"]["rutia"]
    shanteriya = config["regions"]["shanteriya"]
    masks = {
        "全球陸域": land,
        "ウィル地域ポリゴン": polygon_mask(land, will_vertices),
        "デラドゥア狭海沿岸": land & binary_dilation(sea, iterations=6),
        "デーレ中核": ellipse_mask(land, physics["LAT"], physics["LON"], *derle),
        "ルティア暫定域": ellipse_mask(land, physics["LAT"], physics["LON"], *rutia),
        "シャンテリャ本体": ellipse_mask(land, physics["LAT"], physics["LON"], *shanteriya),
    }

    model_dir = ROOT / sweep_config["paths"]["earth_model_dir"]
    precipitation_model = load_regressor(model_dir / "precipitation_v11.ubj", args.device)
    temperature_model = load_regressor(model_dir / "temperature_v11.ubj", args.device)
    expected_feature_names = tuple(load_json(model_dir / "feature_names.json"))
    annual_outputs: dict[str, dict[str, np.ndarray]] = {}
    summaries: dict[str, dict[str, object]] = {}
    planet_template = config["shukkai"]

    font = low_physics["fp"]
    bold_font = low_physics["fpb"]
    for mean_temperature in temperatures:
        land_precip_target = precip_target_for(mean_temperature)
        run_config = copy.deepcopy(config)
        run_config["shukkai"]["global_mean_c"] = mean_temperature
        run_config["shukkai"]["target_land_precip_mm"] = land_precip_target
        low_base = low_physics["simulate_core_v10"](
            low_land,
            low_ocean,
            low_elevation,
            low_sst,
            mean_temperature,
            float(planet_template["axial_tilt_deg"]),
            land_precip_target,
            months=int(planet_template["months"]),
            niter=int(planet_template["iterations"]),
        )
        base = {
            "Pm": resize_global(np.asarray(low_base["Pm"]), land.shape, 1),
            "Tm": resize_global(np.asarray(low_base["Tm"]), land.shape, 1),
            "geom": (),
        }
        base["P"] = base["Pm"].sum(axis=0)
        base["Tann"] = base["Tm"].mean(axis=0)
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
        if feature_names != expected_feature_names:
            raise AssertionError("Temperature sweep changed the accepted Earth feature contract")
        statistics = {
            name: mask_stats(result, mask, physics["area_w"])
            for name, mask in masks.items()
        }
        audit = consistency_audit(statistics, config["expected_profiles"])
        area_weights = physics["area_w"]
        exact_global_temperature = float(np.sum(result["Tann"] * area_weights) / np.sum(area_weights))
        exact_land_precipitation = float(
            np.sum(result["P"] * area_weights * land) / np.sum(area_weights * land)
        )
        tag = temperature_tag(mean_temperature)
        profiles = {name: compact_profile(stats) for name, stats in statistics.items()}
        summaries[tag] = {
            "prescribed_global_mean_temperature_c": mean_temperature,
            "planet_constraints": {
                "temperature_area_mean_c": exact_global_temperature,
                "land_precipitation_area_mean_mm": exact_land_precipitation,
                "precipitation_closure_max_abs_mm": float(
                    np.max(np.abs(result["Pm"].sum(axis=0) - result["P"]))
                ),
            },
            "profiles": profiles,
            "consistency_audit": audit,
        }
        # 月別気温Tm・月別降水Pm（雨温図の一次データ）を丸ごと保存し、以後の月別由来指標
        # （海氷の冬夏・生育期間・モンスーン時期・任意のケッペン再計算・各セル雨温図）を
        # GPU再計算なしで導けるようにする。result["Tm"]/["Pm"]=(12,H,W)。
        monthly_temperature = np.asarray(result["Tm"], dtype=np.float32)
        monthly_precipitation = np.asarray(result["Pm"], dtype=np.float32)
        coldest_month_temperature = monthly_temperature.min(axis=0)  # 冬海氷=Tcold<-1.8
        warmest_month_temperature = monthly_temperature.max(axis=0)  # 夏(周年)海氷=Twarm<-1.8
        annual_outputs[tag] = {
            "K": np.asarray(result["K"], dtype=np.int16).copy(),
            "Tann": np.asarray(result["Tann"], dtype=np.float32).copy(),
            "P": np.asarray(result["P"], dtype=np.float32).copy(),
            "Tcold": coldest_month_temperature.copy(),
            "Twarm": warmest_month_temperature.copy(),
        }
        np.savez_compressed(
            output_dir / f"annual_climate_{tag}.npz",
            land=land,
            elev=elevation,
            lat=latitude,
            lon=longitude,
            K=annual_outputs[tag]["K"],
            Tann=annual_outputs[tag]["Tann"],
            P=annual_outputs[tag]["P"],
            Tcold=annual_outputs[tag]["Tcold"],
            Twarm=annual_outputs[tag]["Twarm"],
            Tm=monthly_temperature,   # 月別気温(12,H,W) — 雨温図・月別由来指標の一次データ
            Pm=monthly_precipitation, # 月別降水(12,H,W)
        )
        plot_single_class_map(
            annual_outputs[tag]["K"],
            land,
            mean_temperature,
            output_dir / f"出界_気候圏_平均気温_{tag}.png",
            font,
            bold_font,
        )
        del result, base, low_base
        gc.collect()

    panel_path = output_dir / "出界_v11_平均気温感度_気候圏比較.png"
    metrics_path = output_dir / "出界_v11_平均気温感度_地域指標.png"
    plot_class_panel(temperatures, annual_outputs, land, panel_path, font, bold_font)
    plot_metrics(temperatures, summaries, metrics_path, font, bold_font)

    payload = {
        "model": sweep_config["model"],
        "device": args.device,
        "scenario": scenario,
        "temperatures_c": temperatures,
        "precip_sensitivity_pct_per_c": precip_sensitivity,
        "reference_temperature_c": reference_temperature_c,
        "base_land_precip_mm": base_land_precip_mm,
        "controlled_variables": sweep_config["controlled_variables"],
        "interpretation": sweep_config["interpretation"],
        "runs": summaries,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    rows = [
        "# 出界 v0.11：全球平均気温感度",
        "",
        "地形、中央リフト海溝、地軸傾斜、Earth v0.11モデル、陸域平均降水690 mmを固定し、全球平均気温だけを変えた整合性監査。",
        "設定は学習にも局所補正にも使っていない。",
        "",
        "平均気温は世界織機から受け取る外生入力であり、この計算では恒星放射・温室効果・CO2量を逆算しない。",
        "",
        "| 全球平均 | デーレ温帯 | デーレMS | デーレMW | デーレ熱帯 | ルティア熱帯 | ウィル乾燥 | デラドゥア乾燥 | 全球極域 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for temperature in temperatures:
        run = summaries[temperature_tag(temperature)]
        profiles = run["profiles"]
        rows.append(
            f"| {temperature:g}°C | {profiles['デーレ中核']['temperate_pct']:.1f}% | "
            f"{profiles['デーレ中核']['summer_dry_temperate_pct']:.1f}% | "
            f"{profiles['デーレ中核']['humid_temperate_pct']:.1f}% | "
            f"{profiles['デーレ中核']['tropical_pct']:.1f}% | "
            f"{profiles['ルティア暫定域']['tropical_pct']:.1f}% | "
            f"{profiles['ウィル地域ポリゴン']['arid_pct']:.1f}% | "
            f"{profiles['デラドゥア狭海沿岸']['arid_pct']:.1f}% | "
            f"{profiles['全球陸域']['polar_pct']:.1f}% |"
        )
    rows.extend(
        [
            "",
            "全球降水量を固定した熱的感度実験。大気組成と平均気温の対応は世界織機の担当範囲とする。",
        ]
    )
    (output_dir / "README.md").write_text("\n".join(rows) + "\n", encoding="utf-8")

    archive_path = ROOT / sweep_config["paths"]["archive"]
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in output_dir.iterdir():
            if path.is_file():
                archive.write(path, arcname=f"outputs/{path.name}")
        archive.write(SCRIPT_PATH, arcname=f"02_current_models/v11_shukkai/{SCRIPT_PATH.name}")
        archive.write(
            ROOT / "config" / "v11_shukkai_temperature_sweep.json",
            arcname="config/v11_shukkai_temperature_sweep.json",
        )
        archive.write(
            ROOT / "config" / "v11_shukkai.json",
            arcname="config/v11_shukkai.json",
        )
        archive.write(geography_path, arcname=f"data/processed/{geography_path.name}")
        for model_path in model_dir.iterdir():
            if model_path.is_file():
                archive.write(model_path, arcname=f"models/{model_path.name}")

    print(
        json.dumps(
            {
                "model": sweep_config["model"],
                "device": args.device,
                "temperatures_c": temperatures,
                "runs": {
                    tag: {
                        "derle": run["profiles"]["デーレ中核"],
                        "rutia": run["profiles"]["ルティア暫定域"],
                        "will": run["profiles"]["ウィル地域ポリゴン"],
                        "deladua": run["profiles"]["デラドゥア狭海沿岸"],
                        "global": run["profiles"]["全球陸域"],
                    }
                    for tag, run in summaries.items()
                },
                "archive": archive_path.relative_to(ROOT).as_posix(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
