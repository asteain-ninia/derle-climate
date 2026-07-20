"""全球類似地マッピング 第2段: 出界全陸域への適用（2026-07-20）.

Earth空間ブロック検証（outputs/analog_blockcv_earth、同日実施）で採点済みの
10記述子kNN類似地推論を、出界の全陸域セルへ海底3案それぞれで適用する。

検証で確定した性質（summary_k40.json、公式厳格OOFと同一分割・同一面積重み）:
- 最良方式でも詳細 42.6% / 大分類 63.3% — ML配備系（56.5%/73.7%）より弱い
- したがって本図は**公式気候図の代替ではない**。用途は
  (a) セルごとの「地球の類似地」参照（創作用の地名つき参照が主目的）
  (b) 合意度マップ（凍結宣言の再開選択肢3）へ供給する独立推論系の1つ
  (c) ML圏外域（デラドゥア狭海沿岸等）で唯一意味を持つ判定手段（公式注記と同役割）
- ゲート意味論はEarth実測で有効（多数決: 圏内43.7% vs 圏外31.4%、+12.3pt）
- kは10/20/40で±0.3ptの無反応。既報のDELADUA_ANALOGS rev.2と同じ k=40 を維持

転写方式は検証済みの2系統を併記保存する:
  A class_majority : 近傍の観測15分類の多数決（ブロック検証 38.7%/63.1%）
  C t_anom_p_direct: T=出界基礎場+近傍残差転写、P=直接転写、idw重み → classify_koppen
                     （ブロック検証 42.6%/63.3%、圏外でも崩れにくい）
どちらも近傍が反対半球なら月配列を6ヶ月ロールして季節位相を合わせる。

出力: outputs/global_analog_map/
  analog_map_<scenario>.npz  分類2種・転写月別T/P・ゲート・類似地トップ8（緯度経度・分類）
  analog_map_<scenario>.png  多数決分類図（圏外セルは灰色減光 — 公式図と同じ読み方）
  summary.json               契約・ゲート統計・分類構成・3案の相互一致率
診断・参考資料 — 公式図（凍結）には一切触れない。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from netCDF4 import Dataset
from PIL import Image

SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shukkai_climate.analogs import (
    DESCRIPTOR_NAMES,
    compute_descriptors,
    gather_aligned_monthly,
    knn_search,
    load_v10_physics,
    majority_class,
    self_knn_median_q95,
)
from shukkai_climate.emulator_v11 import classify_koppen
from shukkai_climate.evaluation import (
    BROAD_CODES,
    MODEL_CODES,
    area_weights,
    map_broad,
    map_observed,
)
from shukkai_climate.runtime import japanese_font_properties

OBSERVED_TIF = ROOT / "data" / "processed" / "koppen_geiger_1991_2020_1deg.tif"
OBSERVED_CLIMATE = ROOT / "data" / "processed" / "koppen_climate_1991_2020_1deg.nc"
BASE_DETERMINISTIC = ROOT / "outputs" / "v11_physics_base_earth" / "base_earth_physics_deterministic.npz"
OUTPUT_DIR = ROOT / "outputs" / "global_analog_map"

# 配色・和名は simulate_shukkai_v11_highres.py と同一（公式図との見比べ用に揃える）
CLASS_LABELS = {
    "RF": "熱帯雨林", "MO": "熱帯モンスーン", "SV": "サバナ",
    "HD": "高温砂漠", "CD": "冷涼砂漠", "HS": "高温ステップ", "CS": "冷涼ステップ",
    "MS": "夏季乾燥温帯", "MW": "温暖湿潤・海洋性", "SW": "冷涼湿潤",
    "TC": "冷涼大陸性", "BC": "亜寒帯林", "TU": "ツンドラ", "IC": "氷雪", "AL": "高山帯",
}
CLASS_COLORS = {
    "RF": "#005a32", "MO": "#238b45", "SV": "#78c679",
    "HD": "#d7301f", "CD": "#ef6548", "HS": "#fdae61", "CS": "#fee08b",
    "MS": "#f6e84c", "MW": "#3db7b3", "SW": "#4f93c3",
    "TC": "#8c6bb1", "BC": "#54278f", "TU": "#bdbdbd", "IC": "#f7f7f7", "AL": "#7f4f24",
}
ARID_CODES = ("HD", "CD", "HS", "CS")
OCEAN_RGB = np.array([0.11, 0.16, 0.22])
DIM_RGB = np.array([0.50, 0.50, 0.50])
DIM_ALPHA = 0.55  # 圏外セルの減光率（公式図の読み方に合わせた表現）


def hex_to_rgb(code: str) -> np.ndarray:
    code = code.lstrip("#")
    return np.array([int(code[i : i + 2], 16) / 255.0 for i in (0, 2, 4)])


def render_map(path: Path, classes: np.ndarray, land: np.ndarray, gate_pass: np.ndarray, title: str) -> None:
    height, width = classes.shape
    rgb = np.broadcast_to(OCEAN_RGB, (height, width, 3)).copy()
    palette = np.stack([hex_to_rgb(CLASS_COLORS[code]) for code in MODEL_CODES])
    on_land = land & (classes >= 0)
    rgb[on_land] = palette[classes[on_land]]
    dim = on_land & ~gate_pass
    rgb[dim] = rgb[dim] * (1.0 - DIM_ALPHA) + DIM_RGB * DIM_ALPHA

    font, _ = japanese_font_properties()
    fig, ax = plt.subplots(figsize=(13.2, 6.4), dpi=140)
    ax.imshow(rgb, extent=(-180, 180, -90, 90), origin="upper", interpolation="nearest")
    ax.set_title(title, fontproperties=font, fontsize=12)
    ax.set_xlabel("経度", fontproperties=font)
    ax.set_ylabel("緯度", fontproperties=font)
    handles = [
        Patch(facecolor=CLASS_COLORS[code], edgecolor="none", label=f"{code} {CLASS_LABELS[code]}")
        for code in MODEL_CODES
    ]
    handles.append(Patch(facecolor="#808080", edgecolor="none", label="減光=類似地ゲート圏外"))
    legend = ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, framealpha=0.9)
    for text in legend.get_texts():
        text.set_fontproperties(font)
        text.set_fontsize(8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def class_distribution(classes: np.ndarray, mask: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    total = float(weights[mask].sum())
    result = {}
    for index, code in enumerate(MODEL_CODES):
        result[code] = float(weights[mask & (classes == index)].sum() / total * 100.0)
    return result


def broad_distribution(classes: np.ndarray, mask: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    broad = map_broad(classes)
    total = float(weights[mask].sum())
    return {
        code: float(weights[mask & (broad == index)].sum() / total * 100.0)
        for index, code in enumerate(BROAD_CODES)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Global Earth-analog map for all Shukkai land cells")
    parser.add_argument("--k", type=int, default=40)
    parser.add_argument("--self-nn-sample", type=int, default=4000)
    parser.add_argument("--idw-shift", type=float, default=0.1)
    parser.add_argument("--top-analogs", type=int, default=8)
    args = parser.parse_args()
    started = time.perf_counter()
    rng = np.random.default_rng(20260720)

    physics = load_v10_physics(ROOT)
    classifier_cfg = json.loads((ROOT / "config" / "v11_earth.json").read_text(encoding="utf-8"))["classifier"]
    shukkai_cfg = json.loads((ROOT / "config" / "v11_shukkai.json").read_text(encoding="utf-8"))
    planet = shukkai_cfg["shukkai"]
    cls_kwargs = {
        "c_boundary_c": float(classifier_cfg["c_boundary_c"]),
        "highland_min_m": float(classifier_cfg["highland_min_m"]),
        "tropical_monthly": True,
        "dry_threshold_scale": float(classifier_cfg["dry_threshold_scale"]),
        "desert_fraction": float(classifier_cfg["desert_fraction"]),
    }
    arid_indices = [MODEL_CODES.index(code) for code in ARID_CODES]

    # --- Earth 参照集合（全体。配備モードなのでfold分割はしない） ---
    earth_land, earth_ocean, earth_elev, _ = physics["earth_geography_v10"]()
    _, _, earth_sst = physics["currents"](earth_land, earth_ocean)
    with np.load(BASE_DETERMINISTIC) as z:
        earth_base_tm = np.asarray(z["Tm"], dtype=float)
    observed = map_observed(np.asarray(Image.open(OBSERVED_TIF), dtype=np.uint8))
    with Dataset(OBSERVED_CLIMATE) as climate:
        obs_p = np.asarray(climate.variables["precipitation"][:].filled(np.nan), dtype=float)
        obs_t = np.asarray(climate.variables["air_temperature"][:].filled(np.nan), dtype=float)

    lat2d = physics["LAT"]
    lon2d = physics["LON"]
    lat1d = lat2d[:, 0]

    earth_valid = (
        earth_land
        & (observed >= 0)
        & np.all(np.isfinite(obs_t), axis=0)
        & np.all(np.isfinite(obs_p), axis=0)
    )
    earth_desc = compute_descriptors(
        physics, earth_land, earth_ocean, earth_elev, earth_sst,
        earth_base_tm.mean(axis=0), earth_base_tm.max(axis=0) - earth_base_tm.min(axis=0),
    )
    e_rows, e_cols = np.where(earth_valid)
    ref_matrix = earth_desc[earth_valid]
    ref_classes = observed[earth_valid]
    ref_lat = lat2d[earth_valid]
    ref_lon = lon2d[earth_valid]
    ref_obs_t = obs_t[:, e_rows, e_cols].T
    ref_obs_p = obs_p[:, e_rows, e_cols].T
    ref_base_t = earth_base_tm[:, e_rows, e_cols].T
    ref_anom_t = ref_obs_t - ref_base_t
    ref_south = ref_lat < 0.0

    mean = ref_matrix.mean(axis=0)
    std = ref_matrix.std(axis=0)
    std_safe = np.where(std > 1e-9, std, 1.0)
    ref_z = (ref_matrix - mean) / std_safe
    gate_q95 = self_knn_median_q95(ref_z, args.k, args.self_nn_sample, rng)

    # --- 出界側 ---
    land, ocean, elevation, base_map = physics["shukkai_geography"]()
    height, width = land.shape
    weights = area_weights(lat1d, width)
    s_rows, s_cols = np.where(land)
    query_south = (lat2d < 0.0)[land]
    n_land = int(land.sum())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    scenario_reports: dict[str, object] = {}
    majority_maps: dict[str, np.ndarray] = {}

    for scenario in planet["bathymetry_scenarios"]:
        scenario_started = time.perf_counter()
        sst, _, _, _, _ = physics["bathy_scenario"](base_map, ocean, scenario)
        base = physics["simulate_core_v10"](
            land, ocean, elevation, sst,
            float(planet["global_mean_c"]),
            float(planet["axial_tilt_deg"]),
            float(planet["target_land_precip_mm"]),
            months=int(planet["months"]),
            niter=int(planet["iterations"]),
        )
        base_tm = np.asarray(base["Tm"], dtype=float)
        desc = compute_descriptors(
            physics, land, ocean, elevation, sst,
            base_tm.mean(axis=0), base_tm.max(axis=0) - base_tm.min(axis=0),
        )
        query_z = (desc[land] - mean) / std_safe
        idx, dist = knn_search(query_z, ref_z, args.k)

        median_nn = np.median(dist, axis=1)
        gate_ratio_cells = median_nn / gate_q95
        gate_pass_cells = median_nn <= gate_q95

        pred_majority = majority_class(ref_classes[idx], len(MODEL_CODES))
        counts = np.zeros((n_land, len(MODEL_CODES)), dtype=np.int32)
        np.add.at(counts, (np.arange(n_land)[:, None], ref_classes[idx]), 1)
        majority_share = counts.max(axis=1) / float(args.k)
        arid_fraction = np.isin(ref_classes[idx], arid_indices).mean(axis=1)

        idw = 1.0 / (dist + args.idw_shift)
        idw /= idw.sum(axis=1, keepdims=True)
        roll_mask = ref_south[idx] != query_south[:, None]
        query_base_t = base_tm[:, s_rows, s_cols].T
        t_anom = query_base_t + np.einsum(
            "qk,qkm->qm", idw, gather_aligned_monthly(ref_anom_t, idx, roll_mask)
        )
        p_direct = np.einsum(
            "qk,qkm->qm", idw, gather_aligned_monthly(ref_obs_p, idx, roll_mask)
        )

        # 全球グリッドへ展開
        majority_grid = np.full((height, width), -1, dtype=np.int16)
        majority_grid[s_rows, s_cols] = pred_majority
        share_grid = np.full((height, width), np.nan, dtype=np.float32)
        share_grid[s_rows, s_cols] = majority_share.astype(np.float32)
        arid_grid = np.full((height, width), np.nan, dtype=np.float32)
        arid_grid[s_rows, s_cols] = arid_fraction.astype(np.float32)
        gate_pass = np.zeros((height, width), dtype=bool)
        gate_pass[s_rows, s_cols] = gate_pass_cells
        gate_ratio = np.full((height, width), np.nan, dtype=np.float32)
        gate_ratio[s_rows, s_cols] = gate_ratio_cells.astype(np.float32)
        trans_t = np.full((12, height, width), np.nan, dtype=np.float32)
        trans_t[:, s_rows, s_cols] = t_anom.T.astype(np.float32)
        trans_p = np.full((12, height, width), np.nan, dtype=np.float32)
        trans_p[:, s_rows, s_cols] = p_direct.T.astype(np.float32)

        anomaly_grid = classify_koppen(
            np.nan_to_num(np.asarray(trans_t, dtype=float), nan=0.0),
            np.maximum(np.nan_to_num(np.asarray(trans_p, dtype=float), nan=0.0), 0.0),
            elevation, land, lat1d, **cls_kwargs,
        )

        top = min(args.top_analogs, args.k)
        analog_lat = np.full((height, width, top), np.nan, dtype=np.float32)
        analog_lon = np.full((height, width, top), np.nan, dtype=np.float32)
        analog_cls = np.full((height, width, top), -1, dtype=np.int16)
        analog_lat[s_rows, s_cols] = ref_lat[idx[:, :top]].astype(np.float32)
        analog_lon[s_rows, s_cols] = ref_lon[idx[:, :top]].astype(np.float32)
        analog_cls[s_rows, s_cols] = ref_classes[idx[:, :top]]

        land_p_mean = float(np.average(p_direct.sum(axis=1), weights=weights[s_rows, s_cols]))
        land_t_mean = float(np.average(t_anom.mean(axis=1), weights=weights[s_rows, s_cols]))
        agreement = float(
            np.average(
                (pred_majority == anomaly_grid[s_rows, s_cols]).astype(float),
                weights=weights[s_rows, s_cols],
            )
        )

        np.savez_compressed(
            OUTPUT_DIR / f"analog_map_{scenario}.npz",
            class_majority=majority_grid,
            majority_share=share_grid,
            class_t_anom=anomaly_grid.astype(np.int16),
            trans_t_monthly=trans_t,
            trans_p_monthly=trans_p,
            arid_fraction=arid_grid,
            gate_pass=gate_pass,
            gate_ratio=gate_ratio,
            analog_top_lat=analog_lat,
            analog_top_lon=analog_lon,
            analog_top_class=analog_cls,
            land=land,
            lat=lat1d,
            lon=lon2d[0, :],
        )
        gate_area_pct = float(weights[land & gate_pass].sum() / weights[land].sum() * 100.0)
        render_map(
            OUTPUT_DIR / f"analog_map_{scenario}.png",
            majority_grid, land, gate_pass,
            f"出界 全球類似地図（近傍多数決・{scenario}） — 減光=ゲート圏外 "
            f"(在圏 {gate_area_pct:.1f}%面積)　参考資料: Earth検証 38.7%/63.1%",
        )

        majority_maps[scenario] = majority_grid
        scenario_reports[scenario] = {
            "land_cells": n_land,
            "gate_pass_pct_cells": float(gate_pass_cells.mean() * 100.0),
            "gate_pass_pct_area": gate_area_pct,
            "gate_ratio_median": float(np.median(gate_ratio_cells)),
            "majority_vs_anomaly_agreement_area": agreement,
            "implied_land_precip_mm": land_p_mean,
            "implied_land_temperature_c": land_t_mean,
            "class_pct_majority": class_distribution(majority_grid, land, weights),
            "broad_pct_majority": broad_distribution(majority_grid, land, weights),
            "class_pct_t_anom": class_distribution(anomaly_grid, land, weights),
            "broad_pct_t_anom": broad_distribution(anomaly_grid, land, weights),
            "elapsed_seconds": time.perf_counter() - scenario_started,
        }
        print(json.dumps({
            "scenario": scenario,
            "gate_pass_pct_area": round(gate_area_pct, 1),
            "arid_pct": round(sum(scenario_reports[scenario]["class_pct_majority"][c] for c in ARID_CODES), 1),
            "implied_land_precip_mm": round(land_p_mean, 1),
            "elapsed": round(scenario_reports[scenario]["elapsed_seconds"], 1),
        }, ensure_ascii=False), flush=True)

    scenarios = list(planet["bathymetry_scenarios"])
    pairwise = {}
    for i, a in enumerate(scenarios):
        for b in scenarios[i + 1 :]:
            same = majority_maps[a] == majority_maps[b]
            pairwise[f"{a}__vs__{b}"] = float(
                weights[land & same].sum() / weights[land].sum() * 100.0
            )

    summary = {
        "status": "reference_product_not_official",
        "purpose": (
            "Per-cell Earth analog reference for creative use, an independent inference system "
            "for the future consensus map, and the only valid estimator inside ML out-of-region "
            "zones. NOT a replacement for the frozen official ML map (Earth block-CV: best "
            "detailed 42.6% / broad 63.3% vs deployed ML strict OOF 56.5%/73.7%)."
        ),
        "contract": {
            "k": args.k,
            "idw_shift": args.idw_shift,
            "top_analogs": args.top_analogs,
            "self_nn_sample": args.self_nn_sample,
            "seed": 20260720,
            "gate_q95": gate_q95,
            "descriptors": list(DESCRIPTOR_NAMES),
            "classifier": cls_kwargs,
            "earth_reference_cells": int(ref_matrix.shape[0]),
            "shukkai_land_cells": n_land,
            "blockcv_source": "outputs/analog_blockcv_earth/summary_k40.json",
            "elapsed_seconds": time.perf_counter() - started,
        },
        "scenarios": scenario_reports,
        "majority_map_pairwise_agreement_area_pct": pairwise,
    }
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"written": str(OUTPUT_DIR / "summary.json"),
                      "pairwise_agreement": {k: round(v, 1) for k, v in pairwise.items()},
                      "elapsed_seconds": round(summary["contract"]["elapsed_seconds"], 1)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
