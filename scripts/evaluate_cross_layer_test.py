"""交差層テスト — 「どの場所でどの推論系を信じるか」の直接実測（2026-07-23）.

`reports/CLIMATE_ESTIMATION_RECIPE_2026-07-22.md` の差し戻し理由5:
「R2（類似地在圏でML圏外→類似地優先）の根拠が手持ちの地球実測と逆。
決定打の交差層テストは未実施」への回答。

地球上で、セルを4層に分けてML/類似地それぞれの正解率を面積重みで測る:

    (ML在圏 or 圏外) × (類似地ゲート内 or 外)

- ML予測: 厳格OOF（60°×6fold・±15°緩衝）。**2系を併記**:
  公式（HGB基礎場; 出界配備より楽観）と決定論基礎場（配備類似; 出界の実態に近い）
- 類似地予測: 空間ブロックCV（同一fold幾何）の多数決クラス
- ML在圏 = 配備128特徴z空間のセル別最悪月LOO最近傍距離 ≤ q95
  （`evaluate_confidence_accuracy_crosstab.py` と同一の方法・同一の閾値定義）
- 類似地ゲート = blockcv の gate_pass（10記述子kNNの品質ゲート）

**判定したいこと**: 「ML圏外×類似地在圏」の層で類似地はMLに勝つか。
勝てば R2（その層で類似地優先）が実測で支持され、負ければ R2 は棄却される。

実行: python scripts/evaluate_cross_layer_test.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shukkai_climate.emulator_v11 import build_feature_cube  # noqa: E402
from shukkai_climate import evaluation as evaluator  # noqa: E402


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_v10_physics() -> dict[str, object]:
    """v10物理のプリミティブ群を exec 連鎖の先頭部分から取り出す（crosstab と同一手続き）."""
    source_path = ROOT / "02_current_models" / "v10_earth" / "simulate_earth_v10.py"
    source = source_path.read_text(encoding="utf-8")
    prefix = source.split(
        "# ---------------------------------------------------------------------------\nearth_cfg="
    )[0]
    namespace: dict[str, object] = {"__file__": str(source_path), "__name__": "cross_layer_physics"}
    exec(compile(prefix, str(source_path), "exec"), namespace)  # noqa: S102 — 既存の読み込み規約
    return namespace


def compute_ml_in_distribution(chunk: int = 1024) -> tuple[np.ndarray, float]:
    """配備(HGB基礎場)128特徴z空間の最悪月LOO最近傍距離 ≤ q95 マスク.

    `evaluate_confidence_accuracy_crosstab.py` と同一手続き。マスクを保存して
    再利用できるようにする（元スクリプトは summary しか残さなかった）。
    """
    config = load_json(ROOT / "config" / "v11_earth.json")
    physics = load_v10_physics()
    with np.load(ROOT / "02_current_models" / "v11_earth" / "models" / "base_earth_physics.npz") as z:
        base = {key: np.asarray(z[key]) for key in z.files}
    land = base["land"].astype(bool)
    elevation = np.asarray(base["elev"], dtype=float)
    _, _, sst = physics["currents"](land, ~land)
    feature_base = {**base, "lat": physics["lat"], "lon": physics["lon"]}
    cube, _ = build_feature_cube(
        feature_base, land, elevation, sst, physics,
        tilt_deg=float(config["earth"]["axial_tilt_deg"]),
        monsoon_strength=float(config["earth"]["monsoon_strength"]),
    )
    months = 12
    rows, cols = land.shape
    features = cube.reshape(months, rows * cols, cube.shape[-1])[:, land.reshape(-1), :].astype(np.float64)
    n_cells = features.shape[1]
    flat = features.reshape(-1, features.shape[-1])
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std_safe = np.where(std > 1e-9, std, 1.0)

    worst = np.zeros(n_cells, dtype=np.float64)
    for month in range(months):
        month_z = (features[month] - mean) / std_safe
        ref_sq = np.einsum("ij,ij->i", month_z, month_z)
        for start in range(0, n_cells, chunk):
            block = month_z[start : start + chunk]
            block_sq = ref_sq[start : start + chunk]
            d2 = block_sq[:, None] + ref_sq[None, :] - 2.0 * block @ month_z.T
            np.maximum(d2, 0.0, out=d2)
            d2[np.arange(block.shape[0]), np.arange(start, start + block.shape[0])] = np.inf
            worst[start : start + chunk] = np.maximum(worst[start : start + chunk], np.sqrt(d2.min(axis=1)))
    threshold = float(np.quantile(worst, 0.95))
    in_dist = np.zeros(land.shape, dtype=bool)
    in_dist[land] = worst <= threshold
    return in_dist, threshold


def main() -> None:
    started = time.perf_counter()
    out_dir = ROOT / "outputs" / "cross_layer_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    mask_path = out_dir / "ml_in_distribution_mask.npz"
    if mask_path.exists():
        with np.load(mask_path) as z:
            in_dist = np.asarray(z["in_dist"]).astype(bool)
            threshold = float(z["threshold_q95"])
    else:
        in_dist, threshold = compute_ml_in_distribution()
        np.savez_compressed(mask_path, in_dist=in_dist, threshold_q95=threshold)

    with np.load(ROOT / "outputs" / "analog_blockcv_earth" / "blockcv_fields.npz") as z:
        analog_pred = np.asarray(z["pred_class_majority"]).astype(np.int16)
        gate_pass = np.asarray(z["gate_pass"]).astype(bool)
        observed = np.asarray(z["observed"]).astype(np.int16)
        valid = np.asarray(z["valid"]).astype(bool)

    ml_variants = {
        "official_hgb_base": ROOT / "outputs" / "v11_continuous_oof" / "earth_model_v11_continuous_oof.npz",
        "deterministic_base_deployed": ROOT / "outputs"
        / "v11_continuous_oof_custom_base_base_earth_physics_deterministic_deployed_absolute"
        / "earth_model_v11_continuous_oof.npz",
    }

    with np.load(ROOT / "02_current_models" / "v11_earth" / "models" / "base_earth_physics.npz") as z:
        lat = np.asarray(z["lat"], dtype=float)
    area = np.cos(np.radians(lat))[:, None] * np.ones(observed.shape)

    broad_obs = evaluator.map_broad(observed)
    analog_broad = evaluator.map_broad(analog_pred)

    def acc(pred, pred_broad, mask):
        m = mask & valid & (pred >= 0) & (observed >= 0)
        w = area[m]
        if w.sum() <= 0:
            return None
        return {
            "weight_pct_of_valid": float(w.sum() / area[valid].sum() * 100.0),
            "detailed": float((w * (pred[m] == observed[m])).sum() / w.sum()),
            "broad": float((w * (pred_broad[m] == broad_obs[m])).sum() / w.sum()),
        }

    strata = {
        "ml_in__gate_in": in_dist & gate_pass,
        "ml_in__gate_out": in_dist & ~gate_pass,
        "ml_out__gate_in": ~in_dist & gate_pass,
        "ml_out__gate_out": ~in_dist & ~gate_pass,
    }

    result: dict[str, object] = {
        "status": "diagnostic_only",
        "question": (
            "レシピR2の決定打: ML圏外×類似地在圏の層で、類似地はMLに勝つか。"
            "勝てばR2支持、負ければR2棄却"
        ),
        "contract": {
            "ml_in_distribution": "worst-month LOO NN distance <= q95 in deployed 128-feature z-space",
            "threshold_q95": threshold,
            "analog": "block-CV pred_class_majority + gate_pass (10-descriptor kNN)",
            "fold_geometry": "identical 60-deg longitude folds, +-15 deg buffer, area weights",
        },
        "strata": {},
    }

    for stratum_name, stratum_mask in strata.items():
        entry: dict[str, object] = {}
        entry["analog"] = acc(analog_pred, analog_broad, stratum_mask)
        for ml_name, path in ml_variants.items():
            with np.load(path) as z:
                ml_pred = np.asarray(z["K"]).astype(np.int16)
            entry[f"ml_{ml_name}"] = acc(ml_pred, evaluator.map_broad(ml_pred), stratum_mask)
        result["strata"][stratum_name] = entry

    key = result["strata"]["ml_out__gate_in"]
    if key.get("analog") and key.get("ml_deterministic_base_deployed"):
        analog_broad_acc = key["analog"]["broad"]
        ml_broad_acc = key["ml_deterministic_base_deployed"]["broad"]
        result["r2_verdict"] = {
            "stratum": "ml_out__gate_in",
            "analog_broad": analog_broad_acc,
            "ml_deployed_analogue_broad": ml_broad_acc,
            "analog_wins": bool(analog_broad_acc > ml_broad_acc),
            "note": (
                "配備類似（決定論基礎場OOF）との比較を主判定にする。"
                "公式HGB基礎場OOFは出界配備より楽観なので参考"
            ),
        }
    result["elapsed_seconds"] = time.perf_counter() - started
    (out_dir / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
