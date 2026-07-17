"""Earth の決定論物理基礎場（出界配備と同方式）を npz に保存する.

出界転用は simulate_core_v10 の出力を基礎場として 128 特徴を作る。一方 Earth 学習は
HGB-OOF 場（base_earth_physics.npz）を使っており、この非対称の実測コストは
evaluate_v11_closed_loop_earth.py で確認された（詳細 89.5%→46.1%）。

本スクリプトは Earth 地形＋currents() SST に simulate_core_v10 を適用した基礎場を
`outputs/v11_physics_base_earth/base_earth_physics_deterministic.npz` に保存する。
`evaluate_v11_continuous_oof.py --base-npz` に渡すことで、「物理基礎場特徴で fold
再学習した補正器」の厳格空間OOF（次段階2のベースライン）を測れる。

キーは凍結 base_earth_physics.npz と互換（K は分類器選択を持ち込まないため省略）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]


def load_v10_physics() -> dict[str, object]:
    source_path = ROOT / "02_current_models" / "v10_earth" / "simulate_earth_v10.py"
    source = source_path.read_text(encoding="utf-8")
    prefix = source.split("# ---------------------------------------------------------------------------\nearth_cfg=")[0]
    namespace: dict[str, object] = {"__file__": str(source_path), "__name__": "deterministic_base_generator"}
    exec(compile(prefix, str(source_path), "exec"), namespace)
    return namespace


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the deterministic Earth physics base fields")
    parser.add_argument("--iterations", type=int, default=45, help="simulate_core_v10 反復数（出界配備の既定は45）")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "v11_physics_base_earth" / "base_earth_physics_deterministic.npz",
    )
    args = parser.parse_args()

    earth = json.loads((ROOT / "config" / "v10_earth.json").read_text(encoding="utf-8"))["earth"]
    tilt = json.loads((ROOT / "config" / "v11_earth.json").read_text(encoding="utf-8"))["earth"]["axial_tilt_deg"]
    physics = load_v10_physics()
    land, ocean, elevation, _ = physics["earth_geography_v10"]()
    _, _, sst = physics["currents"](land, ocean)
    base = physics["simulate_core_v10"](
        land,
        ocean,
        elevation,
        sst,
        float(earth["global_mean_c"]),
        float(tilt),
        float(earth["target_land_precip_mm"]),
        months=12,
        niter=args.iterations,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        land=np.asarray(land, dtype=bool),
        elev=np.asarray(elevation, dtype=np.float64),
        P=np.asarray(base["P"]),
        Pm=np.asarray(base["Pm"]),
        Tann=np.asarray(base["Tann"]),
        Tm=np.asarray(base["Tm"]),
        lat=np.asarray(physics["lat"], dtype=np.float64),
        lon=np.asarray(physics["lon"], dtype=np.float64),
    )
    print(
        json.dumps(
            {
                "output": args.output.relative_to(ROOT).as_posix() if args.output.is_relative_to(ROOT) else str(args.output),
                "iterations": args.iterations,
                "global_mean_c": earth["global_mean_c"],
                "target_land_precip_mm": earth["target_land_precip_mm"],
                "tilt_deg": tilt,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
