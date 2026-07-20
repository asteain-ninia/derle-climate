"""ExoPlaSim の並列スケーリング計測（2026-07-21）.

OpenMPI へ切り替えた後の ncpus 別の実測時間を測る。出界ランの現実性
（何案×何年を一晩で回せるか）の見積もりに使う。

実行:
  wsl -d Ubuntu-24.04 -u root -- bash -lc \
    "export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1; \
     /opt/gcm/venv/bin/python /mnt/e/WORKSPACE/derle-climate/03_gcm_track/bench_mpi.py"
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import traceback
from pathlib import Path

WIN_OUTPUT = Path("/mnt/e/WORKSPACE/derle-climate/outputs/gcm_smoke")
RUN_ROOT = Path("/opt/gcm/runs")


def bench(ncpus: int, years: int, resolution: str, layers: int) -> dict:
    import exoplasim as exo

    name = f"bench_{resolution}_p{ncpus}"
    for path in (RUN_ROOT / name, RUN_ROOT / f"{name}_crashed"):
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)

    started = time.perf_counter()
    model = exo.Model(
        workdir=str(RUN_ROOT / name), modelname=name, ncpus=ncpus,
        resolution=resolution, layers=layers, outputtype=".nc", crashtolerant=False,
    )
    model.configure()
    compile_seconds = time.perf_counter() - started

    run_started = time.perf_counter()
    model.run(years=years, crashifbroken=True)
    run_seconds = time.perf_counter() - run_started
    return {
        "ncpus": ncpus, "resolution": resolution, "layers": layers, "years": years,
        "compile_seconds": compile_seconds, "run_seconds": run_seconds,
        "seconds_per_year": run_seconds / years, "status": "ok",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ExoPlaSim MPI scaling benchmark")
    parser.add_argument("--ncpus", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--years", type=int, default=1)
    parser.add_argument("--resolution", default="T21")
    parser.add_argument("--layers", type=int, default=10)
    args = parser.parse_args()

    WIN_OUTPUT.mkdir(parents=True, exist_ok=True)
    results = []
    for ncpus in args.ncpus:
        try:
            entry = bench(ncpus, args.years, args.resolution, args.layers)
        except Exception as error:  # noqa: BLE001 — 失敗も記録が目的
            entry = {"ncpus": ncpus, "status": "failed", "error": repr(error),
                     "traceback": traceback.format_exc()[-1500:]}
        results.append(entry)
        (WIN_OUTPUT / "bench_mpi.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps({k: v for k, v in entry.items() if k != "traceback"},
                         ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
