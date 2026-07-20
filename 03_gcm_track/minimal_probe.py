"""ExoPlaSim 最小プローブ — クラッシュ原因の切り分け（2026-07-21）.

smoke_earth.py が「runtime crash」で落ちたため、変数を1つずつ足して切り分ける。
段階:
  A: 既定Earth設定・1CPU・0.25年（MPIと自作configureを両方外す）
  B: A + ncpus=8（MPIの是非）
  C: B + fixedorbit=True と明示軌道（軌道パラメータの渡し方の是非）

各段階の成否と所要時間を outputs/gcm_smoke/minimal_probe.json に残す。
"""

from __future__ import annotations

import json
import shutil
import time
import traceback
from pathlib import Path

WIN_OUTPUT = Path("/mnt/e/WORKSPACE/derle-climate/outputs/gcm_smoke")
RUN_ROOT = Path("/opt/gcm/runs")
STAGES = (
    {"name": "A_default_1cpu", "ncpus": 1, "fixedorbit": False, "explicit_orbit": False},
    {"name": "B_default_8cpu", "ncpus": 8, "fixedorbit": False, "explicit_orbit": False},
    {"name": "C_fixedorbit_8cpu", "ncpus": 8, "fixedorbit": True, "explicit_orbit": True},
)


def run_stage(stage: dict, years: float) -> dict:
    import exoplasim as exo

    workdir = RUN_ROOT / stage["name"]
    for path in (workdir, RUN_ROOT / f"{stage['name']}_crashed"):
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)

    result: dict[str, object] = {"stage": stage["name"], "ncpus": stage["ncpus"]}
    started = time.perf_counter()
    model = exo.Model(
        workdir=str(workdir),
        modelname=stage["name"],
        ncpus=stage["ncpus"],
        resolution="T21",
        layers=10,
        outputtype=".nc",
        crashtolerant=False,
    )
    kwargs: dict[str, object] = {}
    if stage["explicit_orbit"]:
        kwargs.update(eccentricity=0.01675, obliquity=23.441, lonvernaleq=102.7)
    if stage["fixedorbit"]:
        kwargs["fixedorbit"] = True
    model.configure(**kwargs)
    result["configure_seconds"] = time.perf_counter() - started

    run_started = time.perf_counter()
    model.run(years=years, crashifbroken=True)
    result["run_seconds"] = time.perf_counter() - run_started
    result["status"] = "ok"
    result["outputs"] = [path.name for path in sorted(workdir.glob("*.nc"))]
    return result


def main() -> None:
    WIN_OUTPUT.mkdir(parents=True, exist_ok=True)
    summary_path = WIN_OUTPUT / "minimal_probe.json"
    report: list[dict] = []
    for stage in STAGES:
        try:
            entry = run_stage(stage, years=1)
        except Exception as error:  # noqa: BLE001 — 切り分けが目的
            entry = {
                "stage": stage["name"], "ncpus": stage["ncpus"], "status": "failed",
                "error": repr(error), "traceback": traceback.format_exc()[-2000:],
            }
        report.append(entry)
        summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in entry.items() if k != "traceback"}, ensure_ascii=False), flush=True)
        if entry.get("status") == "ok":
            # 最初に成功した構成が分かれば十分（以降は情報量が少ない）
            break


if __name__ == "__main__":
    main()
