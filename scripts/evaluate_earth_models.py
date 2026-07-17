from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shukkai_climate.evaluation import (
    BROAD_CODES,
    MODEL_CODES,
    area_weights,
    boundary_distance_km,
    classification_metrics,
    distribution,
    load_region_masks,
    map_broad,
    map_observed,
    precipitation_seasonality_metrics,
    weighted_confusion,
    weighted_error,
)
from shukkai_climate.runtime import japanese_font_properties


REPORTS = ROOT / "reports"
OBSERVED_TIF = ROOT / "data" / "processed" / "koppen_geiger_1991_2020_1deg.tif"
OBSERVED_CLIMATE = ROOT / "data" / "processed" / "koppen_climate_1991_2020_1deg.nc"
OBSERVED_ELEVATION = ROOT / "data" / "processed" / "etopo2022_surface_1deg.npz"
REGIONS = ROOT / "config" / "earth_regions.geojson"
MODELS = {
    "v06": ROOT / "02_current_models" / "v06_earth" / "earth_model_v06.npz",
    "v07": ROOT / "outputs" / "v07_earth" / "earth_model_v07.npz",
    "v08": ROOT / "outputs" / "v08_earth" / "earth_model_v08.npz",
    "v09": ROOT / "outputs" / "v09_earth" / "earth_model_v09.npz",
    "v10": ROOT / "outputs" / "v10_earth" / "earth_model_v10.npz",
}


def serializable_confusion(confusion: np.ndarray, labels: list[str]) -> dict[str, object]:
    total = confusion.sum()
    return {
        "labels": labels,
        "weight_fraction": (confusion / total).tolist(),
        "row_normalized": np.divide(confusion, confusion.sum(axis=1, keepdims=True), out=np.zeros_like(confusion), where=confusion.sum(axis=1, keepdims=True) > 0).tolist(),
    }


def evaluate(name: str, model_path: Path, observed_raw: np.ndarray, observed_temperature: np.ndarray, observed_monthly_precipitation: np.ndarray, observed_elevation: np.ndarray, regions: dict[str, dict[str, object]]) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    with np.load(model_path) as model:
        data = {key: np.asarray(model[key]) for key in model.files}
    observed = map_observed(observed_raw)
    predicted = data["K"].astype(np.int16)
    land = data["land"].astype(bool)
    valid = (observed >= 0) & land & (predicted >= 0)
    weights = area_weights(data["lat"], len(data["lon"]))
    observed_precipitation = np.nansum(observed_monthly_precipitation, axis=0)
    detailed_confusion = weighted_confusion(observed, predicted, valid, weights, len(MODEL_CODES))
    observed_broad = map_broad(observed)
    predicted_broad = map_broad(predicted)
    broad_valid = valid & (observed_broad >= 0) & (predicted_broad >= 0)
    broad_confusion = weighted_confusion(observed_broad, predicted_broad, broad_valid, weights, len(BROAD_CODES))

    temperature_valid = valid & np.isfinite(observed_temperature)
    precipitation_valid = valid & np.isfinite(observed_precipitation)
    closure = float(np.nanmax(np.abs(data["Pm"].sum(axis=0) - data["P"])))
    monthly_precipitation_error = None
    monthly_precipitation_seasonality = None
    if closure < 1e-6:
        monthly_valid = np.broadcast_to(precipitation_valid, data["Pm"].shape) & np.isfinite(observed_monthly_precipitation) & np.isfinite(data["Pm"])
        monthly_weights = np.broadcast_to(weights, data["Pm"].shape)
        monthly_precipitation_error = weighted_error(observed_monthly_precipitation, data["Pm"], monthly_valid, monthly_weights)
        monthly_precipitation_seasonality = precipitation_seasonality_metrics(
            observed_monthly_precipitation,
            data["Pm"],
            precipitation_valid,
            weights,
        )

    region_results = {}
    for region_id, definition in regions.items():
        region_valid = valid & definition["mask"]
        matrix = weighted_confusion(observed, predicted, region_valid, weights, len(MODEL_CODES))
        temperature_region_valid = region_valid & np.isfinite(observed_temperature)
        precipitation_region_valid = region_valid & np.isfinite(observed_precipitation)
        weighted_mean = lambda values, mask: float((values[mask] * weights[mask]).sum() / weights[mask].sum())
        region_results[region_id] = {
            "name_ja": definition["name_ja"],
            "accuracy": classification_metrics(matrix)["accuracy"],
            "observed_pct": distribution(observed, region_valid, weights, MODEL_CODES),
            "predicted_pct": distribution(predicted, region_valid, weights, MODEL_CODES),
            "annual_temperature_c": {
                "observed_mean": weighted_mean(observed_temperature, temperature_region_valid),
                "predicted_mean": weighted_mean(data["Tann"], temperature_region_valid),
            },
            "annual_precipitation_mm": {
                "observed_mean": weighted_mean(observed_precipitation, precipitation_region_valid),
                "predicted_mean": weighted_mean(data["P"], precipitation_region_valid),
            },
        }

    result = {
        "model": name,
        "path": model_path.relative_to(ROOT).as_posix(),
        "valid_land_area_fraction_of_observed": float(weights[valid].sum() / weights[observed >= 0].sum()),
        "detailed": classification_metrics(detailed_confusion),
        "broad": classification_metrics(broad_confusion),
        "boundary_distance_km": boundary_distance_km(observed, predicted, valid, data["lat"], data["lon"]),
        "annual_temperature_c": weighted_error(observed_temperature, data["Tann"], temperature_valid, weights),
        "annual_precipitation_mm": weighted_error(observed_precipitation, data["P"], precipitation_valid, weights),
        "elevation_m": weighted_error(observed_elevation, data["elev"], valid, weights),
        "monthly_precipitation_mm": monthly_precipitation_error,
        "monthly_precipitation_seasonality": monthly_precipitation_seasonality,
        "precipitation_closure_max_abs_mm": closure,
        "confusion": {
            "detailed": serializable_confusion(detailed_confusion, MODEL_CODES),
            "broad": serializable_confusion(broad_confusion, BROAD_CODES),
        },
        "regions": region_results,
    }
    arrays = {"observed": observed, "predicted": predicted, "valid": valid, "lat": data["lat"], "lon": data["lon"]}
    return result, arrays


def write_confusion_csv(path: Path, confusion: dict[str, object]) -> None:
    labels = confusion["labels"]
    values = np.asarray(confusion["weight_fraction"]) * 100
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["observed\\predicted", *labels])
        for label, row in zip(labels, values):
            writer.writerow([label, *[f"{value:.6f}" for value in row]])


def acceptance_gate(result: dict[str, object], baseline: dict[str, object]) -> dict[str, object]:
    """Project-level gate: aggregate gains cannot override critical-region failures."""
    def share(region_id: str, codes: tuple[str, ...]) -> float:
        distribution = result["regions"][region_id]["predicted_pct"]
        return sum(distribution.get(code, 0.0) for code in codes)

    def precipitation_matches_dry_observation(region_id: str, dry_limit_mm: float, tolerance_mm: float) -> bool:
        """Test the dry axis directly when cold/highland labels can mask aridity."""
        precipitation = result["regions"][region_id]["annual_precipitation_mm"]
        observed = precipitation["observed_mean"]
        predicted = precipitation["predicted_mean"]
        return predicted <= dry_limit_mm and abs(predicted - observed) <= tolerance_mm

    checks = {
        "detailed_accuracy_at_least_70pct": result["detailed"]["accuracy"] >= 0.70,
        "precipitation_rmse_not_worse": result["annual_precipitation_mm"]["rmse"] <= baseline["annual_precipitation_mm"]["rmse"],
        "monthly_precipitation_metrics_finite": result["monthly_precipitation_mm"] is not None and all(
            np.isfinite(value) for value in result["monthly_precipitation_mm"].values()
        ),
        "monthly_precipitation_phase_median_within_half_month": (
            result["monthly_precipitation_seasonality"] is not None
            and result["monthly_precipitation_seasonality"]["phase_error_months"]["weighted_median"] <= 0.5
        ),
        "monthly_precipitation_phase_p90_within_one_and_half_months": (
            result["monthly_precipitation_seasonality"] is not None
            and result["monthly_precipitation_seasonality"]["phase_error_months"]["weighted_p90"] <= 1.5
        ),
        "sahara_arid_dominant": share("sahara", ("HD", "CD", "HS", "CS")) >= 90.0,
        "western_sahara_arid_dominant": share("western_sahara", ("HD", "CD", "HS", "CS")) >= 90.0,
        "europe_russia_tc_bc_majority": share("europe_russia", ("TC", "BC")) >= 50.0,
        "west_siberia_tc_bc_dominant": share("western_siberia", ("TC", "BC")) >= 70.0,
        "south_east_siberia_tc_bc_dominant": share("southern_eastern_siberia", ("TC", "BC")) >= 60.0,
        "arabia_arid_majority": share("arabia", ("HD", "CD", "HS", "CS")) >= 70.0,
        "congo_tropical_majority": share("congo", ("RF", "MO", "SV")) >= 80.0,
        "amazon_tropical_majority": share("amazon", ("RF", "MO", "SV")) >= 80.0,
        "australia_interior_arid_majority": share("australia_interior", ("HD", "CD", "HS", "CS")) >= 70.0,
        "namib_arid_dominant": share("namib", ("HD", "CD", "HS", "CS")) >= 80.0,
        # The Atacama polygon includes cold/highland cells. Those thermal and
        # relief labels must not erase a correctly reproduced dry water budget.
        "atacama_precipitation_dry_and_calibrated": precipitation_matches_dry_observation("atacama", 300.0, 75.0),
        "east_asia_humid_majority": share("east_asia", ("RF", "MO", "MW", "SW", "TC", "BC")) >= 60.0,
        "us_southeast_humid_majority": share("us_southeast", ("RF", "MO", "MW", "SW", "TC", "BC")) >= 70.0,
        "california_summer_dry_present": share("california", ("MS",)) >= 25.0,
        "mediterranean_summer_dry_present": share("mediterranean", ("MS",)) >= 20.0,
    }
    return {
        "passed": all(checks.values()),
        "decision": "accepted" if all(checks.values()) else "rejected",
        "checks": checks,
        "rule": "Every critical check must pass; aggregate global metrics alone are insufficient.",
    }


def plot_comparison(arrays: dict[str, np.ndarray], result: dict[str, object], path: Path) -> None:
    fp, fpb = japanese_font_properties()
    colors = np.array([
        [0,90,50],[35,139,69],[120,198,121],[215,48,31],[239,101,72],
        [253,174,97],[254,224,139],[246,232,76],[61,183,179],[79,147,195],
        [140,107,177],[84,39,143],[189,189,189],[247,247,247],[127,79,36],
    ], dtype=np.uint8)
    fig, axes = plt.subplots(2, 1, figsize=(15, 12), dpi=150)
    for ax, key, title in ((axes[0], "observed", "観測 Köppen–Geiger 1991–2020（15分類へ集約）"), (axes[1], "predicted", f"出界モデル地球ベンチマーク {result['model']}")):
        classes = arrays[key]
        rgb = np.full((*classes.shape, 3), [84,110,181], dtype=np.uint8)
        valid = arrays["valid"]
        for index in range(len(MODEL_CODES)):
            rgb[valid & (classes == index)] = colors[index]
        ax.imshow(rgb, extent=[-180,180,-90,90], origin="upper")
        ax.set_title(title, fontproperties=fpb, fontsize=15)
        ax.set_xlabel("経度", fontproperties=fp)
        ax.set_ylabel("緯度", fontproperties=fp)
        ax.grid(alpha=.15)
    broad = result["broad"]
    detailed = result["detailed"]
    decision = result.get("acceptance_gate", {}).get("decision", "not evaluated")
    decision_label = "棄却" if decision == "rejected" else decision
    fig.suptitle(
        f"受入判定: {decision_label} — 大区分一致 {broad['accuracy']*100:.1f}% / 15分類一致 {detailed['accuracy']*100:.1f}%",
        fontproperties=fpb, fontsize=17, color="crimson" if decision == "rejected" else "black",
    )
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def write_markdown(results: dict[str, dict[str, object]], path: Path) -> None:
    versions = list(results)
    latest = versions[-1]
    lines = [
        "# 地球観測ラスター評価",
        "",
        "観測正解は Beck et al. (2023) Köppen–Geiger Figshare v2（2026-01-14訂正版、1991–2020、1°）。",
        "気温・降水は同データセットの観測ベース月別 climatology、標高比較は NOAA ETOPO 2022 を使用する。",
        "",
        f"> 判定: **{results[latest]['acceptance_gate']['decision'].upper()}**。全球集計値ではなく、全ての重点地域ゲートを通過して初めて採用する。",
        "",
        "| 指標 | " + " | ".join(versions) + " |",
        "|---|" + "---:|" * len(versions),
    ]
    for label, path_keys, percent in (
        ("15分類 面積重み付き一致率", ("detailed", "accuracy"), True),
        ("15分類 Macro F1", ("detailed", "macro_f1"), True),
        ("大区分 面積重み付き一致率", ("broad", "accuracy"), True),
        ("大区分 Macro F1", ("broad", "macro_f1"), True),
        ("気候境界 対称平均距離 km", ("boundary_distance_km", "symmetric_mean_km"), False),
        ("年平均気温 RMSE °C", ("annual_temperature_c", "rmse"), False),
        ("年降水量 RMSE mm", ("annual_precipitation_mm", "rmse"), False),
        ("標高 RMSE m", ("elevation_m", "rmse"), False),
    ):
        values = []
        for version in versions:
            value = results[version][path_keys[0]][path_keys[1]]
            values.append(f"{value*100:.2f}%" if percent else f"{value:.1f}")
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    lines.extend(["", f"## {latest} 重点地域", "", "| 地域 | 15分類一致率 | 観測上位 | 予測上位 |", "|---|---:|---|---|"])
    for region in results[latest]["regions"].values():
        observed_top = sorted(region["observed_pct"].items(), key=lambda item: item[1], reverse=True)[:3]
        predicted_top = sorted(region["predicted_pct"].items(), key=lambda item: item[1], reverse=True)[:3]
        fmt = lambda values: ", ".join(f"{code} {value:.1f}%" for code, value in values)
        lines.append(f"| {region['name_ja']} | {region['accuracy']*100:.1f}% | {fmt(observed_top)} | {fmt(predicted_top)} |")
    lines.extend(["", "## 受入ゲート", "", "| 条件 | 結果 |", "|---|---|"])
    for check, passed in results[latest]["acceptance_gate"]["checks"].items():
        lines.append(f"| `{check}` | {'PASS' if passed else 'FAIL'} |")
    lines.extend([
        "",
        "## 注意",
        "",
        "- 15分類は観測30 Köppen–Geigerクラスを本プロジェクトの15コードへ事前定義で集約した比較。",
        "- 大区分Hはモデル独自の高山帯ALで、観測側に対応クラスがないため予測時は誤差として扱う。",
        "- 地域は `config/earth_regions.geojson` の監査用暫定ポリゴン。政治境界・自然地域の厳密境界ではない。",
        "- v0.6/v0.7は疑似標高、v0.8はETOPO 2022へ置換、v0.9は温度関数namespace事故だけを追加修正した比較。",
        "- v0.10は地域ラベル・観測点目標・気候区分を使わず、全球の物理特徴だけで気温を空間ホールドアウト校正した候補。",
        "- v0.6の月降水は単位契約が壊れているため、月別降水誤差は計算しない。",
        "- データ: [Beck et al. Figshare v2](https://doi.org/10.6084/m9.figshare.21789074.v2)、[NOAA ETOPO 2022](https://doi.org/10.25921/fd45-gt74)。",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    REPORTS.mkdir(parents=True, exist_ok=True)
    observed_raw = np.asarray(Image.open(OBSERVED_TIF), dtype=np.uint8)
    with Dataset(OBSERVED_CLIMATE) as climate:
        observed_monthly_precipitation = np.asarray(climate.variables["precipitation"][:].filled(np.nan))
        observed_monthly_temperature = np.asarray(climate.variables["air_temperature"][:].filled(np.nan))
    temperature_count = np.isfinite(observed_monthly_temperature).sum(axis=0)
    observed_temperature = np.divide(
        np.nansum(observed_monthly_temperature, axis=0),
        temperature_count,
        out=np.full(temperature_count.shape, np.nan, dtype=float),
        where=temperature_count > 0,
    )
    with np.load(OBSERVED_ELEVATION) as etopo:
        observed_elevation = np.asarray(etopo["elev"])
    sample = np.load(next(iter(MODELS.values())))
    regions = load_region_masks(REGIONS, sample["lat"], sample["lon"])
    sample.close()
    all_results = {}
    latest_name = next(reversed(MODELS))
    latest_arrays = None
    for name, model_path in MODELS.items():
        result, arrays = evaluate(name, model_path, observed_raw, observed_temperature, observed_monthly_precipitation, observed_elevation, regions)
        all_results[name] = result
        write_confusion_csv(REPORTS / f"earth_{name}_detailed_confusion.csv", result["confusion"]["detailed"])
        if name == latest_name:
            latest_arrays = arrays
    all_results[latest_name]["acceptance_gate"] = acceptance_gate(all_results[latest_name], all_results["v09"])
    report_stem = f"earth_validation_{latest_name}"
    (REPORTS / f"{report_stem}.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(all_results, REPORTS / f"{report_stem}.md")
    plot_comparison(latest_arrays, all_results[latest_name], REPORTS / f"{report_stem}.png")
    print(json.dumps({name: {"detailed": result["detailed"], "broad": result["broad"], "boundary_distance_km": result["boundary_distance_km"], "annual_temperature_c": result["annual_temperature_c"], "annual_precipitation_mm": result["annual_precipitation_mm"], "elevation_m": result["elevation_m"]} for name, result in all_results.items()}, ensure_ascii=False, indent=2))
