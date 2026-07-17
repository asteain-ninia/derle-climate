from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation


ROOT = Path(__file__).resolve().parents[1]
MODEL_SCRIPT = ROOT / "02_current_models" / "v10_earth" / "simulate_earth_v10.py"
source = MODEL_SCRIPT.read_text(encoding="utf-8")
prefix = source.split("# ---------------------------------------------------------------------------\nearth_cfg=")[0]
ns = {"__file__": str(MODEL_SCRIPT), "__name__": "shukkai_ablation_shared"}
exec(compile(prefix, str(MODEL_SCRIPT), "exec"), ns)


def simulate_with_temperature(temperature_function, land, ocean, elevation, sst):
    simulate = ns["simulate"]
    solver_globals = simulate.__globals__
    original = solver_globals["temperature"]
    solver_globals["temperature"] = temperature_function
    try:
        result = simulate(
            land, ocean, elevation, sst, 8.0, 19.505, 690.0,
            months=12, niter=45,
            monsoon_strength=2.8, subsidence_strength=1.05, land_decay=0.021,
        )
    finally:
        solver_globals["temperature"] = original
    out = dict(result)
    monthly = result["Pm"] / 12
    monthly_sum = monthly.sum(axis=0)
    positive = monthly_sum > 0
    correction = np.divide(result["P"], monthly_sum, out=np.zeros_like(result["P"]), where=positive)
    out["Pm"] = monthly * correction[None, :, :]
    out["Pm"][:, ~positive] = 0
    out["Pm"][0, ~positive] = result["P"][~positive]
    return out


def main() -> None:
    land, ocean, elevation, base_sst = ns["shukkai_geography"]()
    sst, sea, _, _, _ = ns["bathy_scenario"](base_sst, ocean, "rift_trench")
    legacy_temperature = ns["temperature"]
    raw_legacy = simulate_with_temperature(legacy_temperature, land, ocean, elevation, sst)
    raw_v10 = simulate_with_temperature(ns["temperature_v10"], land, ocean, elevation, sst)
    variants = {
        "contract_classifier_only": raw_legacy,
        "temperature_v10": raw_v10,
        "temperature_plus_hydro_v10": ns["calibrate_hydroclimate"](raw_v10, land, ocean, 690.0),
    }

    will = ns["polygon_mask"](land, [
        (-140, 31), (-133, 34), (-123, 33), (-113, 31), (-103, 28),
        (-102, 20), (-109, 13), (-121, 11), (-134, 14), (-141, 22),
    ])
    regions = {
        "global_land": land,
        "will": will,
        "deladua_coast": land & binary_dilation(sea, iterations=3),
        "derle": ns["ellipse_mask"](land, -70.0, 17.0, 14, 10),
        "shanteriya": ns["ellipse_mask"](land, -32.0, 29.0, 9, 8),
        "inon": ns["ellipse_mask"](land, -81.0, 47.0, 11, 8),
    }

    results = {}
    for variant, climate in variants.items():
        classes = ns["classify_v10"](climate, land, elevation)
        results[variant] = {
            region: ns["mask_stats"](climate, classes, land, elevation, mask)
            for region, mask in regions.items()
        }

    baseline_path = ROOT / "outputs" / "v05_shukkai_reconstructed" / "診断値_v04c.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))["shukkai"]["regions"]
    with np.load(ROOT / "outputs" / "v05_shukkai_reconstructed" / "climate_model_v05.npz") as baseline_arrays:
        baseline_classes = np.asarray(baseline_arrays["K_rift_trench"])
    weights = ns["area_w"] * land
    weight_sum = weights.sum()
    codes = ns["CODES"]
    index = ns["IDX"]
    baseline_class_pct = {
        code: float((weights * (baseline_classes == index[code])).sum() / weight_sum * 100)
        for code in codes
    }
    results["v05_reconstructed_baseline"] = {
        "global_land": {
            "arid_pct": sum(baseline_class_pct[code] for code in ("HD", "CD", "HS", "CS")),
            "class_pct": baseline_class_pct,
        },
        "will": baseline["ウィル地域ポリゴン"]["rift_trench"],
        "derle": baseline["デーレ中核"]["rift_trench"],
        "shanteriya": baseline["シャンテリャ本体"]["rift_trench"],
        "inon": baseline["イノン・保護領周辺"]["rift_trench"],
    }

    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "shukkai_v10_ablation.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    order = ["v05_reconstructed_baseline", "contract_classifier_only", "temperature_v10", "temperature_plus_hydro_v10"]
    lines = [
        "# 出界 v0.10 転用アブレーション（rift_trench）",
        "",
        "| 変種 | 全球陸域乾燥帯 | ウィル乾燥帯 | デラドゥア沿岸乾燥帯 | デーレ乾燥帯 | シャンテリャ乾燥帯 | シャンテリャ年降水 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in order:
        row = results[variant]
        deladua = row.get("deladua_coast")
        lines.append(
            f"| {variant} | {row['global_land']['arid_pct']:.1f}% | {row['will']['arid_pct']:.1f}% | "
            f"{deladua['arid_pct']:.1f}% | " if deladua else f"| {variant} | {row['global_land']['arid_pct']:.1f}% | {row['will']['arid_pct']:.1f}% | — | "
        )
        lines[-1] += f"{row['derle']['arid_pct']:.1f}% | {row['shanteriya']['arid_pct']:.1f}% | {row['shanteriya']['P_mm']:.0f} mm |"
    lines.extend([
        "",
        "`contract_classifier_only` は旧気温・旧降水場のまま、月降水単位と分類不変条件だけを修正。",
        "`temperature_v10` は全球気温係数を追加。`temperature_plus_hydro_v10` はさらに全球水分輸送補正を追加。",
        "地域別マスクや地域名はモデル入力に使っていない。",
        "",
    ])
    (reports / "shukkai_v10_ablation.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
