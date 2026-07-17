"""ハイブリッド統合気候図: ML補正器と部分類似kNNの信頼度ベース継ぎ接ぎ（2026-07-17）.

v0.11 の ML 予測は全球で使えるが約3分の2の陸セルが地球の学習分布外（信頼度レイヤ）。
一方、部分類似推論（8記述子kNN、evaluate_deladua_earth_analogs.py と同方式）は
128特徴が分布外でも8次元で内挿できるセルなら判定できる。両者は**同じ物理基礎場を
入力とする別の推論方法**なので、セルごとに信頼できる方を採る統合が可能:

  1. ML が分布内（信頼度レイヤ in_distribution=1）→ ML の分類
  2. それ以外で、kNN の最近傍が Earth 自己 q95 以内 → 類似地の多数決分類
  3. どちらも無効 → 判定不能（-2）

類似地多数決の正解率は Earth 自身の leave-one-out で測って併記する（誠実な確度表示）。
出力: outputs/v11_hybrid_climate/hybrid_<scenario>.npz と summary.json
（監査地域＋元ネタ地図ラベル由来の暫定地域の分布統計つき）。診断専用。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation


SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


# 地域は原典 .ai のベクター文字アンカー（scripts/extract_map_labels.py →
# config/map_labels_extracted.json）から構築する。中心座標はベクター精度、
# 楕円半径だけは文字サイズからの概算（暫定範囲）。
_RADII_BY_FONT = ((500, (12.0, 8.0)), (400, (10.0, 7.0)), (300, (8.0, 6.0)), (250, (7.0, 5.0)), (200, (6.0, 4.5)), (150, (5.0, 4.0)))
_LABEL_SKIP_PREFIXES = ("？", "?", "（")
_LABEL_SKIP_EXACT = {"同君王国"}  # ラヴィエンド・ウィルの2行目


def load_map_regions(min_font: float = 150.0) -> dict[str, tuple[float, float, float, float]]:
    data = load_json(ROOT / "config" / "map_labels_extracted.json")
    regions: dict[str, tuple[float, float, float, float]] = {}
    for label in data["labels"]:
        text = label["text"].strip()
        size = float(label["font_size"])
        if size < min_font or text in _LABEL_SKIP_EXACT:
            continue
        if any(text.startswith(prefix) for prefix in _LABEL_SKIP_PREFIXES):
            continue
        for threshold, (rx, ry) in _RADII_BY_FONT:
            if size >= threshold:
                break
        if text not in regions:
            regions[text] = (float(label["lon"]), float(label["lat"]), rx, ry)
    return regions


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid climate map: ML corrector + partial-analog kNN spliced by confidence")
    parser.add_argument("--k", type=int, default=40)
    parser.add_argument("--self-nn-sample", type=int, default=4000)
    args = parser.parse_args()
    started = time.perf_counter()
    rng = np.random.default_rng(20260717)

    analogs = load_module(ROOT / "scripts" / "evaluate_deladua_earth_analogs.py", "hybrid_analogs")
    physics = analogs.load_v10_physics()
    evaluator = analogs.load_evaluator()
    shukkai_cfg = load_json(ROOT / "config" / "v11_shukkai.json")
    planet = shukkai_cfg["shukkai"]
    codes = list(evaluator.MODEL_CODES)
    arid_indices = [i for i, c in enumerate(codes) if c in ("HD", "CD", "HS", "CS")]

    # --- Earth 参照（部分類似と同一。気温記述子は決定論基礎場から） ---
    earth_land, earth_ocean, earth_elev, _ = physics["earth_geography_v10"]()
    _, _, earth_sst = physics["currents"](earth_land, earth_ocean)
    with np.load(ROOT / "outputs" / "v11_physics_base_earth" / "base_earth_physics_deterministic.npz") as z:
        earth_base_tm = np.asarray(z["Tm"])
        earth_base_pm = np.asarray(z["Pm"])
    earth_desc = analogs.descriptors(
        physics, earth_land, earth_ocean, earth_elev, earth_sst,
        earth_base_tm.mean(axis=0), earth_base_tm.max(axis=0) - earth_base_tm.min(axis=0),
    )
    observed = evaluator.map_observed(np.asarray(Image.open(evaluator.OBSERVED_TIF), dtype=np.uint8))
    earth_valid = earth_land & (observed >= 0)
    earth_matrix = earth_desc[earth_valid]
    earth_classes = observed[earth_valid]
    mean = earth_matrix.mean(axis=0)
    std_safe = np.where(earth_matrix.std(axis=0) > 1e-9, earth_matrix.std(axis=0), 1.0)
    earth_z = (earth_matrix - mean) / std_safe

    # 自己 q95 閾値と、類似地多数決の Earth 内正解率（leave-one-out）
    sample = rng.choice(earth_z.shape[0], size=min(args.self_nn_sample, earth_z.shape[0]), replace=False)
    d2 = (
        np.einsum("ij,ij->i", earth_z[sample], earth_z[sample])[:, None]
        + np.einsum("ij,ij->i", earth_z, earth_z)[None, :]
        - 2.0 * earth_z[sample] @ earth_z.T
    )
    np.maximum(d2, 0.0, out=d2)
    d2[np.arange(sample.shape[0]), sample] = np.inf
    self_nn_q95 = float(np.quantile(np.sqrt(d2.min(axis=1)), 0.95))
    # 有効性ゲート用: 多数決に使う k 近傍距離の中央値の q95（次数統計量を判定側と揃える）
    self_knn_median_q95 = float(
        np.quantile(np.median(np.sqrt(np.partition(d2, args.k, axis=1)[:, : args.k]), axis=1), 0.95)
    )
    knn_idx = np.argsort(d2, axis=1)[:, : args.k]
    votes = earth_classes[knn_idx]
    majority = np.array([np.bincount(row, minlength=len(codes)).argmax() for row in votes])
    analog_loo_accuracy = float((majority == earth_classes[sample]).mean())
    broad = evaluator.map_broad
    analog_loo_broad_accuracy = float((broad(majority) == broad(earth_classes[sample])).mean())

    # 純物理（第3層）の Earth 参照精度: 決定論基礎場をそのまま規則分類した正解率
    from shukkai_climate.emulator_v11 import classify_koppen

    earth_physics_K = classify_koppen(earth_base_tm, earth_base_pm, earth_elev, earth_land, physics["lat"])
    earth_area = np.cos(np.radians(physics["lat"]))[:, None] * np.ones_like(earth_elev)
    physics_valid = earth_valid & (earth_physics_K >= 0)
    physics_only_accuracy = float(
        (earth_area * (earth_physics_K == observed) * physics_valid).sum() / (earth_area * physics_valid).sum()
    )
    physics_only_broad_accuracy = float(
        (earth_area * (broad(earth_physics_K) == broad(observed)) * physics_valid).sum()
        / (earth_area * physics_valid).sum()
    )

    # --- 出界側 ---
    land, ocean, elevation, base_map = physics["shukkai_geography"]()
    with np.load(ROOT / "outputs" / "v11_shukkai" / "climate_model_v11.npz") as z:
        model = {key: np.asarray(z[key]) for key in z.files}
    lat2d = physics["LAT"]
    area = np.cos(np.radians(physics["lat"]))[:, None] * np.ones_like(elevation)

    regions: dict[str, np.ndarray] = {
        "ウィル地域ポリゴン": physics["polygon_mask"](land, [tuple(p) for p in shukkai_cfg["regions"]["will_vertices"]]),
        "デーレ中核": physics["ellipse_mask"](land, *[float(x) for x in shukkai_cfg["regions"]["derle"]]),
        "ルティア": physics["ellipse_mask"](land, *[float(x) for x in shukkai_cfg["regions"]["rutia"]]),
        "シャンテリャ本体": physics["ellipse_mask"](land, *[float(x) for x in shukkai_cfg["regions"]["shanteriya"]]),
    }
    for name, (lo, la, rx, ry) in load_map_regions().items():
        regions[f"{name}（地図）"] = physics["ellipse_mask"](land, lo, la, rx, ry)

    output_dir = ROOT / "outputs" / "v11_hybrid_climate"
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios_report: dict[str, object] = {}

    for scenario in planet["bathymetry_scenarios"]:
        sst, sea, _, _, _ = physics["bathy_scenario"](base_map, ocean, scenario)
        base = physics["simulate_core_v10"](
            land, ocean, elevation, sst,
            float(planet["global_mean_c"]),
            float(planet["axial_tilt_deg"]),
            float(planet["target_land_precip_mm"]),
            months=int(planet["months"]),
            niter=int(planet["iterations"]),
        )
        base_tm = np.asarray(base["Tm"])
        physics_K = classify_koppen(base_tm, np.asarray(base["Pm"]), elevation, land, physics["lat"])
        desc = analogs.descriptors(
            physics, land, ocean, elevation, sst,
            base_tm.mean(axis=0), base_tm.max(axis=0) - base_tm.min(axis=0),
        )
        query_z = (desc[land] - mean) / std_safe
        idx, dist = analogs.knn(query_z, earth_z, args.k)
        neighbor_classes = earth_classes[idx]
        analog_class_land = np.array(
            [np.bincount(row, minlength=len(codes)).argmax() for row in neighbor_classes],
            dtype=np.int16,
        )
        analog_ok_land = np.median(dist, axis=1) <= self_knn_median_q95

        analog_K = np.full(land.shape, -1, dtype=np.int16)
        analog_K[land] = analog_class_land
        analog_valid = np.zeros(land.shape, dtype=bool)
        analog_valid[land] = analog_ok_land

        with np.load(ROOT / "outputs" / "v11_confidence_layer" / f"confidence_{scenario}.npz") as c:
            ml_ok = np.asarray(c["in_distribution"]) == 1
        ml_K = model[f"K_{scenario}"].astype(np.int16)

        hybrid_K = np.full(land.shape, -2, dtype=np.int16)
        method = np.full(land.shape, -1, dtype=np.int8)  # 0=ML, 1=analog, 2=physics
        use_ml = land & ml_ok
        use_analog = land & ~ml_ok & analog_valid
        use_physics = land & ~ml_ok & ~analog_valid  # 第3層: 純物理（全セルで定義）
        hybrid_K[use_ml] = ml_K[use_ml]
        hybrid_K[use_analog] = analog_K[use_analog]
        hybrid_K[use_physics] = physics_K[use_physics]
        method[use_ml] = 0
        method[use_analog] = 1
        method[use_physics] = 2

        np.savez_compressed(
            output_dir / f"hybrid_{scenario}.npz",
            hybrid_K=hybrid_K,
            analog_K=analog_K,
            analog_valid=analog_valid,
            physics_K=physics_K,
            method=method,
            lat=physics["lat"],
            lon=physics["lon"],
        )

        weight_land = area[land]
        coverage = {
            "ml_pct": float((area * use_ml).sum() / weight_land.sum() * 100),
            "analog_pct": float((area * use_analog).sum() / weight_land.sum() * 100),
            "physics_pct": float((area * use_physics).sum() / weight_land.sum() * 100),
        }

        region_stats = {}
        for name, mask in regions.items():
            m = mask & land
            w = area[m]
            if w.sum() <= 0:
                continue
            cls = hybrid_K[m]
            dist_pct = {
                codes[i]: float((w * (cls == i)).sum() / w.sum() * 100)
                for i in range(len(codes))
                if np.any(cls == i)
            }
            dominant = max(dist_pct, key=dist_pct.get) if dist_pct else None
            region_stats[name] = {
                "dominant_class": dominant,
                "arid_pct": float(sum(dist_pct.get(codes[i], 0.0) for i in arid_indices)),
                "method_ml_pct": float((w * (method[m] == 0)).sum() / w.sum() * 100),
                "method_analog_pct": float((w * (method[m] == 1)).sum() / w.sum() * 100),
                "method_physics_pct": float((w * (method[m] == 2)).sum() / w.sum() * 100),
                "class_pct": {k: round(v, 1) for k, v in sorted(dist_pct.items(), key=lambda kv: -kv[1]) if v >= 3.0},
            }

        scenarios_report[scenario] = {"coverage": coverage, "regions": region_stats}
        print(json.dumps({"scenario": scenario, **{k: round(v, 1) for k, v in coverage.items()}}), flush=True)

    summary = {
        "status": "diagnostic_only",
        "method": (
            "Per-cell splice with full coverage: (1) ML class where the 128-feature confidence layer is "
            "in-distribution; (2) else the k-NN analog majority class where the 10-descriptor nearest "
            "neighbour (incl. base absolute temperature, correcting the planetary mean offset) lies "
            "within Earth's own q95; (3) else the deterministic physics classification"
        ),
        "contract": {
            "k": args.k,
            "self_nn_q95": self_nn_q95,
            "self_knn_median_q95": self_knn_median_q95,
            "analog_validity_gate": "median of k-NN distances <= Earth self kNN-median q95 (order statistics matched)",
            "descriptors": list(analogs.DESCRIPTOR_NAMES),
            "analog_majority_loo_accuracy_on_earth": analog_loo_accuracy,
            "analog_majority_loo_broad_accuracy_on_earth": analog_loo_broad_accuracy,
            "analog_loo_caveat": "leave-one-out with adjacent cells present; optimistic for transfer",
            "physics_only_accuracy_on_earth": {"detailed": physics_only_accuracy, "broad": physics_only_broad_accuracy},
            "ml_reference_accuracy": {"detailed": 0.4967, "broad": 0.6620, "note": "physics-base OOF (CLOSED_LOOP report)"},
            "regions_note": "地域中心は原典.aiの文字アンカー（ベクター精度）。楕円半径のみ文字サイズからの概算",
            "elapsed_seconds": time.perf_counter() - started,
        },
        "scenarios": scenarios_report,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "analog_loo_accuracy": round(analog_loo_accuracy, 4),
                "analog_loo_broad_accuracy": round(analog_loo_broad_accuracy, 4),
                "physics_only_accuracy": round(physics_only_accuracy, 4),
                "physics_only_broad_accuracy": round(physics_only_broad_accuracy, 4),
                "output": str((output_dir / "summary.json").relative_to(ROOT)),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
