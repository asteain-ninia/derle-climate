from __future__ import annotations

import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation


SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]
EARTH_SCRIPT = PROJECT_ROOT / "02_current_models" / "v10_earth" / "simulate_earth_v10.py"
source = EARTH_SCRIPT.read_text(encoding="utf-8")
prefix = source.split("# ---------------------------------------------------------------------------\nearth_cfg=")[0]
namespace = {"__file__": str(EARTH_SCRIPT), "__name__": "shukkai_v10_shared"}
exec(compile(prefix, str(EARTH_SCRIPT), "exec"), namespace)
globals().update({name: value for name, value in namespace.items() if not name.startswith("__")})

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]
CONFIG = load_config(PROJECT_ROOT, "config/v10_shukkai.json")
OUT = PROJECT_ROOT / CONFIG["paths"]["output_dir"]
OUT.mkdir(parents=True, exist_ok=True)


def summarize_acceptance(stats: dict[str, dict[str, dict[str, object]]]) -> dict[str, object]:
    by_scenario = {}
    for scenario in CONFIG["shukkai"]["bathymetry_scenarios"]:
        will = stats["ウィル地域ポリゴン"][scenario]
        coast = stats["デラドゥア狭海沿岸"][scenario]
        derle = stats["デーレ中核"][scenario]
        shanteriya = stats["シャンテリャ本体"][scenario]
        derle_temperate = sum(derle["class_pct"][code] for code in ("MS", "MW", "SW", "TC"))
        derle_tropical = sum(derle["class_pct"][code] for code in ("RF", "MO", "SV"))
        by_scenario[scenario] = {
            "will_dry_majority": will["arid_pct"] >= 50,
            "deladua_coast_dry_majority": coast["arid_pct"] >= 50,
            "derle_mainly_temperate": derle_temperate >= 50 and derle_tropical < 10,
            "shanteriya_mainly_non_desert": shanteriya["arid_pct"] < 50,
            "metrics": {
                "will_arid_pct": will["arid_pct"],
                "deladua_coast_arid_pct": coast["arid_pct"],
                "derle_temperate_pct": derle_temperate,
                "derle_tropical_pct": derle_tropical,
                "shanteriya_arid_pct": shanteriya["arid_pct"],
            },
        }
    return {
        "by_scenario": by_scenario,
        "not_evaluated": {
            "ルティア": "No coordinate or polygon was supplied in the handoff.",
            "北方諸国": "No coordinate or polygon was supplied in the handoff.",
        },
    }


cfg = CONFIG["shukkai"]
sland, socean, selev, sbase = shukkai_geography()
scenarios = {}
classes = {}
bathymetry = {}
for name in cfg["bathymetry_scenarios"]:
    sst, sea, depth, cold, distance = bathy_scenario(sbase, socean, name)
    raw = simulate_core_v10(
        sland,
        socean,
        selev,
        sst,
        cfg["global_mean_c"],
        cfg["axial_tilt_deg"],
        cfg["target_land_precip_mm"],
        months=cfg["months"],
        niter=cfg["iterations"],
    )
    # Ablation showed that the Earth hydro correction over-dries Shanteriya
    # (31.3% -> 63.8% arid). The accepted v0.10 delta is temperature-only.
    result = raw
    scenarios[name] = result
    classes[name] = classify_v10(result, sland, selev)
    bathymetry[name] = (sst, sea, depth, cold, distance)

will_vertices = [
    (-140, 31), (-133, 34), (-123, 33), (-113, 31), (-103, 28),
    (-102, 20), (-109, 13), (-121, 11), (-134, 14), (-141, 22),
]
will_region = polygon_mask(sland, will_vertices)
deladua_sea_mask = bathymetry["rift_trench"][1]
deladua_coast = sland & binary_dilation(deladua_sea_mask, iterations=3)
region_definitions = {
    "ウィル中核": ellipse_mask(sland, -120.4, 22.1, 8, 6),
    "ウィル地域ポリゴン": will_region,
    "デラドゥア狭海沿岸": deladua_coast,
    "シャンテリャ本体": ellipse_mask(sland, -32.0, 29.0, 9, 8),
    "イノン・保護領周辺": ellipse_mask(sland, -81.0, 47.0, 11, 8),
    "デーレ中核": ellipse_mask(sland, -70.0, 17.0, 14, 10),
}
stats = {
    region: {
        scenario: mask_stats(scenarios[scenario], classes[scenario], sland, selev, mask)
        for scenario in cfg["bathymetry_scenarios"]
    }
    for region, mask in region_definitions.items()
}

points = {
    "ウィル中核": (-120.4, 22.1),
    "シャンテリャ本体": (-32.0, 29.0),
    "イノン": (-81.0, 47.0),
    "デーレ中核": (-70.0, 17.0),
}
labels = {
    "shallow_shelf": "全面浅海",
    "rift_trench": "浅棚＋中央リフト海溝",
    "deep_strait": "全面深い狭海",
}
for name in cfg["bathymetry_scenarios"]:
    result = scenarios[name]
    climate = classes[name]
    plot_map(
        result["P"], sland, f"出界 v0.10：年降水量／{labels[name]}",
        OUT / f"出界_v10_降水_{name}.png", vmin=0, vmax=2200, points=points, cbar="mm/年",
    )
    plot_class(climate, sland, f"出界 v0.10：熱・生態気候圏／{labels[name]}", OUT / f"出界_v10_気候圏_{name}.png", points)
    moisture, _, _ = moisture_regime(result, sland)
    plot_moisture(moisture, sland, f"出界 v0.10：水分環境／{labels[name]}", OUT / f"出界_v10_水分環境_{name}.png", points, will_region)

acceptance = summarize_acceptance(stats)
summary = {
    "model": CONFIG["model"],
    "transfer_from_earth": CONFIG["transfer_from_earth"],
    "held_out_after_ablation": CONFIG["held_out_after_ablation"],
    "global_constraints": {
        name: {
            "temperature_area_mean_c": float((scenarios[name]["Tann"] * area_w).sum() / area_w.sum()),
            "land_precipitation_area_mean_mm": float((scenarios[name]["P"] * area_w * sland).sum() / (area_w * sland).sum()),
            "precipitation_closure_max_abs_mm": float(np.max(np.abs(scenarios[name]["Pm"].sum(axis=0) - scenarios[name]["P"]))),
        }
        for name in cfg["bathymetry_scenarios"]
    },
    "regions": stats,
    "acceptance": acceptance,
    "provenance": CONFIG["provenance"],
}
(OUT / "診断値_v10.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

readme = [
    "# 出界気候 v0.10（地球採用変更の転用）",
    "",
    "地球 v0.10 で改善を確認した全球項を、係数の地域別再調整なしで出界へ適用した比較版。",
    "気温特徴量は出界格子上で再中心化し、全球平均 8°C を維持する。",
    "地球用の水分輸送補正はシャンテリャを過乾燥化したため、アブレーション結果に基づき転用していない。",
    "",
    "| 仮説 | ウィル乾燥帯 | デラドゥア沿岸乾燥帯 | デーレ温帯 | シャンテリャ乾燥帯 |",
    "|---|---:|---:|---:|---:|",
]
for name, result in acceptance["by_scenario"].items():
    metric = result["metrics"]
    readme.append(
        f"| {name} | {metric['will_arid_pct']:.1f}% | {metric['deladua_coast_arid_pct']:.1f}% | "
        f"{metric['derle_temperate_pct']:.1f}% | {metric['shanteriya_arid_pct']:.1f}% |"
    )
readme.extend([
    "",
    "ルティアと北方諸国は引継ぎ内に座標・ポリゴンがなく、推測で採点していない。",
    "旧 v0.3 SST 入力が欠落しているため、海底3仮説は復元SSTを用いた感度実験である。",
    "",
])
(OUT / "README_v10.md").write_text("\n".join(readme), encoding="utf-8")

arrays = {"land": sland, "elev": selev, "lat": lat, "lon": lon, "deladua_sea": deladua_sea_mask}
for name in cfg["bathymetry_scenarios"]:
    arrays.update({
        f"P_{name}": scenarios[name]["P"],
        f"Pm_{name}": scenarios[name]["Pm"],
        f"Tann_{name}": scenarios[name]["Tann"],
        f"Tm_{name}": scenarios[name]["Tm"],
        f"K_{name}": classes[name],
    })
np.savez_compressed(OUT / "climate_model_v10.npz", **arrays)

zip_path = PROJECT_ROOT / CONFIG["paths"]["archive"]
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in OUT.iterdir():
        if path.is_file():
            archive.write(path, arcname=path.name)
    archive.write(SCRIPT_PATH, arcname=SCRIPT_PATH.name)
    archive.write(PROJECT_ROOT / "config" / "v10_shukkai.json", arcname="v10_shukkai.json")
    archive.write(PROJECT_ROOT / "config" / "temperature_v10_calibration.json", arcname="temperature_v10_calibration.json")

print(json.dumps({"model": CONFIG["model"], "global_constraints": summary["global_constraints"], "acceptance": acceptance}, ensure_ascii=False, indent=2))
print(zip_path)
