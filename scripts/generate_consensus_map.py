"""合意度マップ — 凍結宣言・再開選択肢3（ユーザー進行順②の中核）2026-07-20.

3推論系 × 海底3案の大分類判定を突き合わせ、セルごとの合意度と被覆層を製品化する。
精度は1ptも上げない。「どこを信じてよく、どこが係争か」を直接出す意思決定支援
（凍結宣言の説明どおり）。後段の係争地ドシエ（generate_contested_dossier.py 予定）の
一次データもここで揃える。

推論系（いずれも凍結資産・既存出力の読み取りのみ。改変しない）:
  ML      : 公式図 outputs/v11_shukkai/climate_model_v11.npz の K_<scenario>
            被覆 = outputs/v11_confidence_layer_deployed の in_distribution（在圏）
  類似地A : outputs/global_analog_map の class_majority（近傍多数決）
            被覆 = 同 gate_pass（内挿ゲート）
  純物理  : simulate_core_v10 の Tm/Pm を配備同一パラメータで classify_koppen
            （本スクリプトで再計算し、参考資料 hybrid npz の physics_K と照合）

Earth実測の性格（大分類）: ML 73.7%（厳格OOF）> 類似地A 63.1%（同分割）>
純物理 50.3%（in-sample）。**合意度は1系1票の多数決**とし、系の重み付けはしない
（重みは精度の押し付けになる。独立な3系が同じ絵を出すことだけを「安定」と呼ぶ）。

出力: outputs/consensus_map/
  consensus_<scenario>.npz  合意大分類・合意度・各系の詳細/大分類・被覆マスク
  consensus_<scenario>.png  合意度つき大分類図（2/3減光・全不一致は暗色）
  coverage_shallow_shelf.png 被覆層の見取り図（両系在圏/ML のみ/類似地のみ/圏外）
  consensus_flips.npz       海底3案間で判定が変わるセル（系別）
  summary.json              全球・地域別の合意/被覆/系別分布статистics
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
from matplotlib.path import Path as MplPath
from scipy.ndimage import binary_dilation

SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shukkai_climate.analogs import load_v10_physics
from shukkai_climate.emulator_v11 import classify_koppen
from shukkai_climate.evaluation import BROAD_CODES, MODEL_CODES, area_weights, map_broad
from shukkai_climate.runtime import japanese_font_properties

OFFICIAL_NPZ = ROOT / "outputs" / "v11_shukkai" / "climate_model_v11.npz"
CONFIDENCE_DIR = ROOT / "outputs" / "v11_confidence_layer_deployed"
ANALOG_DIR = ROOT / "outputs" / "global_analog_map"
HYBRID_DIR = ROOT / "outputs" / "v11_hybrid_climate"
OUTPUT_DIR = ROOT / "outputs" / "consensus_map"

SYSTEMS = ("ml", "analog", "physics")
BROAD_LABELS = {
    "A": "熱帯", "B": "乾燥", "C": "温帯", "D": "冷帯", "E": "寒帯", "H": "高山",
}
BROAD_COLORS = {
    "A": "#238b45", "B": "#e2582e", "C": "#3db7b3",
    "D": "#8c6bb1", "E": "#f4f4f4", "H": "#7f4f24",
}
AGREEMENT_TYPE_COLORS = {
    4: "#2c6e3f",  # 3系一致
    2: "#7fb069",  # ML+類似地（族またぎ）
    1: "#7fb069",  # 類似地+物理（族またぎ）
    3: "#d99a2b",  # ML+物理のみ（同族2票=実質係争）
    0: "#c22f23",  # 全不一致
}
OCEAN_RGB = np.array([0.11, 0.16, 0.22])
SPLIT_RGB = np.array([0.16, 0.16, 0.16])
DIM_RGB = np.array([0.50, 0.50, 0.50])
DIM_ALPHA = 0.45  # 2/3合意セルの減光率


def hex_to_rgb(code: str) -> np.ndarray:
    code = code.lstrip("#")
    return np.array([int(code[i : i + 2], 16) / 255.0 for i in (0, 2, 4)])


def polygon_mask(vertices: list[list[float]], lon2d: np.ndarray, lat2d: np.ndarray) -> np.ndarray:
    path = MplPath(np.asarray(vertices, dtype=float))
    points = np.column_stack([lon2d.ravel(), lat2d.ravel()])
    return path.contains_points(points).reshape(lon2d.shape)


def ellipse_mask(spec: list[float], lon2d: np.ndarray, lat2d: np.ndarray) -> np.ndarray:
    cx, cy, semi_lon, semi_lat = spec
    return ((lon2d - cx) / semi_lon) ** 2 + ((lat2d - cy) / semi_lat) ** 2 <= 1.0


def box_mask(lon_min, lon_max, lat_min, lat_max, lon2d, lat2d) -> np.ndarray:
    return (lon2d >= lon_min) & (lon2d <= lon_max) & (lat2d >= lat_min) & (lat2d <= lat_max)


def broad_distribution(broad: np.ndarray, mask: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    total = float(weights[mask].sum())
    if total <= 0:
        return {code: 0.0 for code in BROAD_CODES}
    return {
        code: float(weights[mask & (broad == index)].sum() / total * 100.0)
        for index, code in enumerate(BROAD_CODES)
    }


def render_consensus(path: Path, consensus: np.ndarray, agreement_type: np.ndarray,
                     land: np.ndarray, title: str) -> None:
    """一致ペアの型で減光段階を分ける: 3系一致=原色 / 族またぎ2系=淡減光 /
    ML+物理のみ（基礎場同族）=強減光 / 全不一致=暗色."""
    height, width = consensus.shape
    rgb = np.broadcast_to(OCEAN_RGB, (height, width, 3)).copy()
    palette = np.stack([hex_to_rgb(BROAD_COLORS[code]) for code in BROAD_CODES])
    agreed = land & (consensus >= 0)
    rgb[agreed] = palette[consensus[agreed]]
    cross_family = agreed & ((agreement_type == 1) | (agreement_type == 2))
    rgb[cross_family] = rgb[cross_family] * 0.75 + DIM_RGB * 0.25
    same_family = agreed & (agreement_type == 3)
    rgb[same_family] = rgb[same_family] * 0.45 + np.array([0.42, 0.40, 0.38]) * 0.55
    rgb[land & (agreement_type == 0)] = SPLIT_RGB

    font, _ = japanese_font_properties()
    fig, ax = plt.subplots(figsize=(12.8, 6.3), dpi=140)
    ax.imshow(rgb, extent=(-180, 180, -90, 90), origin="upper", interpolation="nearest")
    ax.set_title(title, fontproperties=font, fontsize=11)
    handles = [
        Patch(facecolor=BROAD_COLORS[code], label=f"{code} {BROAD_LABELS[code]}")
        for code in BROAD_CODES
    ]
    handles.append(Patch(facecolor="#9a9a9a", label="淡減光=類似地を含む2系一致"))
    handles.append(Patch(facecolor="#5c5c5c", label="強減光=ML+物理のみ（同族2票=実質係争）"))
    handles.append(Patch(facecolor="#282828", label="暗色=3系バラバラ"))
    legend = ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9)
    for text in legend.get_texts():
        text.set_fontproperties(font)
        text.set_fontsize(9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def render_agreement_type(path: Path, agreement_type: np.ndarray, land: np.ndarray, title: str) -> None:
    height, width = agreement_type.shape
    rgb = np.broadcast_to(OCEAN_RGB, (height, width, 3)).copy()
    for value, code in AGREEMENT_TYPE_COLORS.items():
        rgb[land & (agreement_type == value)] = hex_to_rgb(code)
    font, _ = japanese_font_properties()
    fig, ax = plt.subplots(figsize=(12.4, 6.2), dpi=140)
    ax.imshow(rgb, extent=(-180, 180, -90, 90), origin="upper", interpolation="nearest")
    ax.set_title(title, fontproperties=font, fontsize=11)
    handles = [
        Patch(facecolor="#2c6e3f", label="3系一致（安定）"),
        Patch(facecolor="#7fb069", label="族またぎ2系一致（準安定）"),
        Patch(facecolor="#d99a2b", label="ML+物理のみ（同族2票 — 類似地と係争）"),
        Patch(facecolor="#c22f23", label="全不一致（係争）"),
    ]
    legend = ax.legend(handles=handles, loc="lower left", fontsize=9, framealpha=0.9)
    for text in legend.get_texts():
        text.set_fontproperties(font)
        text.set_fontsize(9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def render_coverage(path: Path, ml_in: np.ndarray, analog_in: np.ndarray,
                    land: np.ndarray, title: str) -> None:
    height, width = land.shape
    rgb = np.broadcast_to(OCEAN_RGB, (height, width, 3)).copy()
    rgb[land & ml_in & analog_in] = np.array([0.20, 0.55, 0.30])
    rgb[land & ml_in & ~analog_in] = np.array([0.25, 0.45, 0.75])
    rgb[land & ~ml_in & analog_in] = np.array([0.90, 0.70, 0.25])
    rgb[land & ~ml_in & ~analog_in] = np.array([0.55, 0.22, 0.20])
    font, _ = japanese_font_properties()
    fig, ax = plt.subplots(figsize=(12.4, 6.2), dpi=140)
    ax.imshow(rgb, extent=(-180, 180, -90, 90), origin="upper", interpolation="nearest")
    ax.set_title(title, fontproperties=font, fontsize=11)
    handles = [
        Patch(facecolor="#338c4d", label="両系在圏（最も信頼できる帯）"),
        Patch(facecolor="#4073bf", label="ML在圏のみ"),
        Patch(facecolor="#e6b340", label="類似地在圏のみ"),
        Patch(facecolor="#8c3833", label="両系圏外（判定は参考扱い）"),
    ]
    legend = ax.legend(handles=handles, loc="lower left", fontsize=9, framealpha=0.9)
    for text in legend.get_texts():
        text.set_fontproperties(font)
        text.set_fontsize(9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Consensus map across ML / analog / pure-physics systems")
    parser.add_argument("--skip-physics-crosscheck", action="store_true")
    args = parser.parse_args()
    started = time.perf_counter()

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

    with np.load(OFFICIAL_NPZ) as official:
        land = np.asarray(official["land"]).astype(bool)
        lat1d = np.asarray(official["lat"], dtype=float)
        lon1d = np.asarray(official["lon"], dtype=float)
        ml_detailed = {
            scenario: np.asarray(official[f"K_{scenario}"]).astype(np.int16)
            for scenario in planet["bathymetry_scenarios"]
        }
    height, width = land.shape
    weights = area_weights(lat1d, width)
    lat2d = np.broadcast_to(lat1d[:, None], (height, width))
    lon2d = np.broadcast_to(lon1d[None, :], (height, width))

    # 出界地形（純物理系と デラドゥア沿岸マスク用）
    s_land, s_ocean, s_elev, base_map = physics["shukkai_geography"]()
    if not np.array_equal(s_land, land):
        raise AssertionError("official npz land mask disagrees with physics geography")

    # 地域マスク（configの監査ポリゴン + ラベル由来のイノン暫定方形）
    regions_cfg = shukkai_cfg["regions"]
    static_regions: dict[str, np.ndarray] = {
        "全球陸域": land.copy(),
        "ウィル地域": land & polygon_mask(regions_cfg["will_vertices"], lon2d, lat2d),
        "デーレ中核": land & ellipse_mask(regions_cfg["derle"], lon2d, lat2d),
        "ルティア暫定域": land & ellipse_mask(regions_cfg["rutia"], lon2d, lat2d),
        "シャンテリャ本体": land & ellipse_mask(regions_cfg["shanteriya"], lon2d, lat2d),
        # 上イノン〜中央〜東西イノンの.aiラベル群（-47.6..-38.0, 19.4..29.5）を包む暫定方形
        "イノン一帯(ラベル暫定)": land & box_mask(-50.0, -35.0, 17.0, 33.0, lon2d, lat2d),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    scenario_reports: dict[str, object] = {}
    broad_by_system: dict[str, dict[str, np.ndarray]] = {name: {} for name in SYSTEMS}

    for scenario in planet["bathymetry_scenarios"]:
        # --- 各系の詳細分類 ---
        with np.load(ANALOG_DIR / f"analog_map_{scenario}.npz") as z:
            analog_detailed = np.asarray(z["class_majority"]).astype(np.int16)
            analog_in = np.asarray(z["gate_pass"]).astype(bool)
        with np.load(CONFIDENCE_DIR / f"confidence_{scenario}.npz") as z:
            ml_in = np.asarray(z["in_distribution"]) == 1

        sst, sea, _, _, _ = physics["bathy_scenario"](base_map, s_ocean, scenario)
        base = physics["simulate_core_v10"](
            s_land, s_ocean, s_elev, sst,
            float(planet["global_mean_c"]),
            float(planet["axial_tilt_deg"]),
            float(planet["target_land_precip_mm"]),
            months=int(planet["months"]),
            niter=int(planet["iterations"]),
        )
        physics_detailed = classify_koppen(
            np.asarray(base["Tm"], dtype=float),
            np.maximum(np.asarray(base["Pm"], dtype=float), 0.0),
            s_elev, land, lat1d, **cls_kwargs,
        ).astype(np.int16)

        crosscheck = None
        if not args.skip_physics_crosscheck:
            with np.load(HYBRID_DIR / f"hybrid_{scenario}.npz") as z:
                stored = np.asarray(z["physics_K"]).astype(np.int16)
            both = land & (stored >= 0) & (physics_detailed >= 0)
            crosscheck = float(
                weights[both & (stored == physics_detailed)].sum() / weights[both].sum() * 100.0
            )

        detailed = {"ml": ml_detailed[scenario], "analog": analog_detailed, "physics": physics_detailed}
        broad = {name: map_broad(arr) for name, arr in detailed.items()}
        for name in SYSTEMS:
            broad_by_system[name][scenario] = broad[name]

        # --- 合意度（1系1票・大分類）＋一致ペアの型 ---
        # 重要: MLは物理基礎場+補正の系なので ML と純物理 は独立でない（温度の背骨を共有）。
        # 「ML+物理のみ一致」は同族2票であり、独立確認ではなく実質「基礎場族 vs 類似地」の係争。
        # agreement_type: 4=3系一致 / 3=ML+物理のみ（同族一致=係争扱い） /
        #                 2=ML+類似地のみ（族またぎ一致） / 1=類似地+物理のみ（族またぎ一致） /
        #                 0=全不一致 / -1=海
        stack = np.stack([broad[name] for name in SYSTEMS])  # (3, H, W)
        eq_ml_an = stack[0] == stack[1]
        eq_ml_ph = stack[0] == stack[2]
        eq_an_ph = stack[1] == stack[2]
        agreement = np.where(
            eq_ml_an & eq_ml_ph, 3,
            np.where(eq_ml_an | eq_ml_ph | eq_an_ph, 2, 1),
        ).astype(np.int8)
        agreement[~land] = 0
        agreement_type = np.full((height, width), -1, dtype=np.int8)
        agreement_type[land] = 0
        agreement_type[land & eq_an_ph] = 1
        agreement_type[land & eq_ml_an] = 2
        agreement_type[land & eq_ml_ph] = 3
        agreement_type[land & eq_ml_an & eq_ml_ph] = 4
        # 合意クラス: 3/3は共通値、2/3は一致ペアの値、1はなし(-1)
        consensus = np.full((height, width), -1, dtype=np.int8)
        consensus[land & eq_ml_an] = stack[0][land & eq_ml_an]
        consensus[land & eq_ml_ph] = stack[0][land & eq_ml_ph]
        consensus[land & eq_an_ph] = stack[1][land & eq_an_ph]

        deladua_coast = land & binary_dilation(sea, iterations=3)
        regions = dict(static_regions)
        regions["デラドゥア狭海沿岸"] = deladua_coast

        region_stats: dict[str, object] = {}
        for name, mask in regions.items():
            total = float(weights[mask].sum())
            if total <= 0:
                continue
            region_stats[name] = {
                "area_pct_of_land": total / float(weights[land].sum()) * 100.0,
                "unanimous_pct": float(weights[mask & (agreement == 3)].sum() / total * 100.0),
                "two_of_three_pct": float(weights[mask & (agreement == 2)].sum() / total * 100.0),
                "split_pct": float(weights[mask & (agreement == 1)].sum() / total * 100.0),
                "agreement_type_pct": {
                    "unanimous": float(weights[mask & (agreement_type == 4)].sum() / total * 100.0),
                    "ml_physics_only_same_family": float(
                        weights[mask & (agreement_type == 3)].sum() / total * 100.0
                    ),
                    "ml_analog_only_cross_family": float(
                        weights[mask & (agreement_type == 2)].sum() / total * 100.0
                    ),
                    "analog_physics_only_cross_family": float(
                        weights[mask & (agreement_type == 1)].sum() / total * 100.0
                    ),
                    "split": float(weights[mask & (agreement_type == 0)].sum() / total * 100.0),
                },
                "coverage": {
                    "both_in_pct": float(weights[mask & ml_in & analog_in].sum() / total * 100.0),
                    "ml_only_pct": float(weights[mask & ml_in & ~analog_in].sum() / total * 100.0),
                    "analog_only_pct": float(weights[mask & ~ml_in & analog_in].sum() / total * 100.0),
                    "neither_pct": float(weights[mask & ~ml_in & ~analog_in].sum() / total * 100.0),
                },
                "consensus_broad_pct": broad_distribution(consensus, mask & (agreement >= 2), weights),
                "system_broad_pct": {
                    name_s: broad_distribution(broad[name_s], mask, weights) for name_s in SYSTEMS
                },
            }

        pairwise = {
            "ml_vs_analog": float(weights[land & eq_ml_an].sum() / weights[land].sum() * 100.0),
            "ml_vs_physics": float(weights[land & eq_ml_ph].sum() / weights[land].sum() * 100.0),
            "analog_vs_physics": float(weights[land & eq_an_ph].sum() / weights[land].sum() * 100.0),
        }

        np.savez_compressed(
            OUTPUT_DIR / f"consensus_{scenario}.npz",
            consensus_broad=consensus,
            agreement=agreement,
            agreement_type=agreement_type,
            ml_broad=broad["ml"].astype(np.int8),
            analog_broad=broad["analog"].astype(np.int8),
            physics_broad=broad["physics"].astype(np.int8),
            ml_detailed=detailed["ml"],
            analog_detailed=detailed["analog"],
            physics_detailed=detailed["physics"],
            ml_in=ml_in,
            analog_in=analog_in,
            deladua_coast=deladua_coast,
            land=land,
            lat=lat1d,
            lon=lon1d,
        )
        unanimous_pct = region_stats["全球陸域"]["unanimous_pct"]
        split_pct = region_stats["全球陸域"]["split_pct"]
        type_pct = region_stats["全球陸域"]["agreement_type_pct"]
        cross_pct = (
            type_pct["ml_analog_only_cross_family"] + type_pct["analog_physics_only_cross_family"]
        )
        render_consensus(
            OUTPUT_DIR / f"consensus_{scenario}.png",
            consensus, agreement_type, land,
            f"出界 合意度マップ（ML×類似地×純物理・大分類・{scenario}） "
            f"3系一致 {unanimous_pct:.1f}% / 族またぎ2系 {cross_pct:.1f}% / "
            f"同族のみ {type_pct['ml_physics_only_same_family']:.1f}% / 全不一致 {split_pct:.1f}%",
        )
        render_agreement_type(
            OUTPUT_DIR / f"agreement_type_{scenario}.png",
            agreement_type, land,
            f"合意の型（{scenario}） — 「誰と誰が一致したか」。MLと純物理は基礎場を共有する同族なので、"
            f"同族のみの一致は独立確認ではない",
        )
        if scenario == "shallow_shelf":
            render_coverage(
                OUTPUT_DIR / "coverage_shallow_shelf.png",
                ml_in, analog_in, land,
                "被覆層（shallow_shelf） — ML在圏（HGB基準）と類似地ゲートの重なり",
            )

        scenario_reports[scenario] = {
            "pairwise_broad_agreement_pct": pairwise,
            "physics_vs_hybrid_stored_agreement_pct": crosscheck,
            "regions": region_stats,
        }
        print(json.dumps({
            "scenario": scenario,
            "type_pct": {k: round(v, 1) for k, v in type_pct.items()},
            "pairwise": {k: round(v, 1) for k, v in pairwise.items()},
            "physics_crosscheck": None if crosscheck is None else round(crosscheck, 2),
        }, ensure_ascii=False), flush=True)

    # --- 海底3案間の判定フリップ（系別） ---
    scenarios = list(planet["bathymetry_scenarios"])
    flips = {}
    for name in SYSTEMS:
        grids = [broad_by_system[name][s] for s in scenarios]
        flip = land & ((grids[0] != grids[1]) | (grids[1] != grids[2]))
        flips[name] = flip
    np.savez_compressed(
        OUTPUT_DIR / "consensus_flips.npz",
        flip_ml=flips["ml"], flip_analog=flips["analog"], flip_physics=flips["physics"],
        land=land, lat=lat1d, lon=lon1d,
    )
    flip_stats = {
        name: float(weights[flips[name]].sum() / weights[land].sum() * 100.0) for name in SYSTEMS
    }

    summary = {
        "status": "decision_support_reference",
        "method": (
            "One-system-one-vote broad-class consensus across the frozen official ML map, the "
            "analog majority map, and the freshly recomputed pure-physics classification, for the "
            "three bathymetry scenarios. No system weighting; coverage layers (ML in-distribution, "
            "analog gate) reported alongside. Earth-side broad reliability for context: "
            "ML 73.7 (strict OOF) > analog 63.1 (same split) > physics 50.3 (in-sample)."
        ),
        "contract": {
            "systems": list(SYSTEMS),
            "classifier": cls_kwargs,
            "inon_box_lon_lat": [-50.0, -35.0, 17.0, 33.0],
            "elapsed_seconds": time.perf_counter() - started,
        },
        "scenario_flip_pct_by_system": flip_stats,
        "scenarios": scenario_reports,
    }
    (OUTPUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "written": str(OUTPUT_DIR / "summary.json"),
        "scenario_flip_pct_by_system": {k: round(v, 2) for k, v in flip_stats.items()},
        "elapsed_seconds": round(summary["contract"]["elapsed_seconds"], 1),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
