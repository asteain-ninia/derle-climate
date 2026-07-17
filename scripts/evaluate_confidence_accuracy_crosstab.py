"""信頼度レイヤの意味論検証: 「在圏なら本当に精度が高いか」を Earth で実測する.

独立レビュー（2026-07-17）の指摘D対応。信頼度レイヤは特徴空間の新規性を測って
いるが、「在圏セルでは実際に予測精度が高い」ことはこれまで未検証だった。
本スクリプトは Earth 上で:

  1. HGB基礎場特徴（=配備中の凍結.ubjの学習分布）の z 空間で、全陸セルの
     セル別最悪月 leave-one-out 最近傍距離を計算し、q95 閾値で在圏/圏外に分ける
  2. 公式厳格OOF（fold再学習・outputs/v11_continuous_oof）の予測分類を
     観測と突き合わせ、在圏群と圏外群の条件付き正解率を面積重みで比較する

在圏群の正解率が圏外群を明確に上回れば、「減光=低精度」という地図の読み方が
実測で正当化される。出力: outputs/v11_confidence_crosstab/summary.json。診断専用。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shukkai_climate.emulator_v11 import build_feature_cube


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_v10_physics() -> dict[str, object]:
    source_path = ROOT / "02_current_models" / "v10_earth" / "simulate_earth_v10.py"
    source = source_path.read_text(encoding="utf-8")
    prefix = source.split("# ---------------------------------------------------------------------------\nearth_cfg=")[0]
    namespace: dict[str, object] = {"__file__": str(source_path), "__name__": "crosstab_physics"}
    exec(compile(prefix, str(source_path), "exec"), namespace)
    return namespace


def load_evaluator():
    import importlib.util

    path = ROOT / "scripts" / "evaluate_earth_models.py"
    spec = importlib.util.spec_from_file_location("crosstab_evaluator", path)
    evaluator = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(evaluator)
    return evaluator


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-tabulate feature-space coverage vs strict-OOF accuracy on Earth")
    parser.add_argument(
        "--earth-base-npz",
        type=Path,
        default=ROOT / "02_current_models" / "v11_earth" / "models" / "base_earth_physics.npz",
        help="既定=HGB場（配備中モデルの学習分布）",
    )
    parser.add_argument(
        "--oof-npz",
        type=Path,
        default=ROOT / "outputs" / "v11_continuous_oof" / "earth_model_v11_continuous_oof.npz",
    )
    parser.add_argument("--chunk", type=int, default=1024)
    args = parser.parse_args()
    started = time.perf_counter()

    physics = load_v10_physics()
    evaluator = load_evaluator()
    config = load_json(ROOT / "config" / "v11_earth.json")

    with np.load(args.earth_base_npz) as z:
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

    # 全陸セルのセル別最悪月 LOO 最近傍距離
    worst = np.zeros(n_cells, dtype=np.float64)
    for month in range(months):
        month_z = (features[month] - mean) / std_safe
        ref_sq = np.einsum("ij,ij->i", month_z, month_z)
        for start in range(0, n_cells, args.chunk):
            block = month_z[start : start + args.chunk]
            block_sq = ref_sq[start : start + args.chunk]
            d2 = block_sq[:, None] + ref_sq[None, :] - 2.0 * block @ month_z.T
            np.maximum(d2, 0.0, out=d2)
            d2[np.arange(block.shape[0]), np.arange(start, start + block.shape[0])] = np.inf
            distance = np.sqrt(d2.min(axis=1))
            worst[start : start + args.chunk] = np.maximum(worst[start : start + args.chunk], distance)
        print(json.dumps({"nn_month_done": month + 1}), flush=True)

    threshold = float(np.quantile(worst, 0.95))
    in_dist_land = worst <= threshold

    # 公式厳格OOFの予測 vs 観測、在圏/圏外の条件付き正解率
    observed = evaluator.map_observed(np.asarray(Image.open(evaluator.OBSERVED_TIF), dtype=np.uint8))
    with np.load(args.oof_npz) as z:
        predicted = np.asarray(z["K"]).astype(np.int16)
    valid = land & (observed >= 0) & (predicted >= 0)
    area = np.cos(np.radians(base["lat"]))[:, None] * np.ones_like(elevation)

    in_dist = np.zeros(land.shape, dtype=bool)
    in_dist[land] = in_dist_land

    def conditional(mask: np.ndarray) -> dict[str, float]:
        m = valid & mask
        w = area[m]
        if w.sum() <= 0:
            return {"weight_fraction": 0.0}
        detailed = float((w * (predicted[m] == observed[m])).sum() / w.sum())
        broad_pred = evaluator.map_broad(predicted)
        broad_obs = evaluator.map_broad(observed)
        broad = float((w * (broad_pred[m] == broad_obs[m])).sum() / w.sum())
        return {
            "weight_fraction": float(w.sum() / area[valid].sum()),
            "detailed_accuracy": detailed,
            "broad_accuracy": broad,
        }

    result = {
        "status": "diagnostic_only",
        "method": (
            "Per-cell worst-month LOO NN distance in the deployed (HGB-base) 128-feature z-space, "
            "thresholded at its own q95; cross-tabulated against the official strict-OOF predictions"
        ),
        "contract": {
            "earth_base_npz": str(args.earth_base_npz),
            "oof_npz": str(args.oof_npz),
            "threshold_q95": threshold,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "in_distribution": conditional(in_dist),
        "out_of_distribution": conditional(~in_dist),
    }
    output_dir = ROOT / "outputs" / "v11_confidence_crosstab"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("in_distribution", "out_of_distribution")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
