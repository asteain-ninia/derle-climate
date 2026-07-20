"""地球コントロールラン（スピンアップ）— GCM検証の土台（2026-07-21）.

どの検証設計を採るにせよ「平衡に達した地球ラン」は必要になるので、設計確定を待たずに
先に回しておく（no-regret な計算）。ExoPlaSim 内蔵の地球設定を使う。

**注意**: これは*コントロール*であって、v05物理やMLとの公平比較用ではない。
公平比較には本プロジェクトの `data/processed/earth_geography_1deg.npz` を同じ経路で
T21 に落とした地形が要る（未実施。独立レビューの設計助言待ち）。

実行:
  wsl -d Ubuntu-24.04 -u root -- bash -lc \
    "export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1; \
     /opt/gcm/venv/bin/python /mnt/e/WORKSPACE/derle-climate/03_gcm_track/run_earth_spinup.py --years 30"
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import traceback
from pathlib import Path

WIN_OUTPUT = Path("/mnt/e/WORKSPACE/derle-climate/outputs/gcm_earth_control")
RUN_ROOT = Path("/opt/gcm/runs")


def main() -> None:
    parser = argparse.ArgumentParser(description="Earth control spinup for the GCM track")
    parser.add_argument("--years", type=int, default=30)
    parser.add_argument("--ncpus", type=int, default=8, help="T21の最適は8")
    parser.add_argument("--resolution", default="T21")
    parser.add_argument("--layers", type=int, default=10)
    parser.add_argument("--fresh", action="store_true", help="既存の作業ディレクトリを消してから開始")
    args = parser.parse_args()

    started = time.perf_counter()
    WIN_OUTPUT.mkdir(parents=True, exist_ok=True)
    summary_path = WIN_OUTPUT / "spinup_summary.json"
    report: dict[str, object] = {
        "status": "started",
        "purpose": "equilibrium Earth control run; foundation for whichever validation design is chosen",
        "config": {"years": args.years, "ncpus": args.ncpus,
                   "resolution": args.resolution, "layers": args.layers},
        "caveat": "ExoPlaSim内蔵の地球地形。v05/MLとの公平比較には本プロジェクトの地形を使う別ランが要る",
    }

    def flush(extra: dict[str, object] | None = None) -> None:
        if extra:
            report.update(extra)
        report["elapsed_seconds"] = time.perf_counter() - started
        summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    flush()
    try:
        import numpy as np
        import exoplasim as exo
        from netCDF4 import Dataset

        workdir = RUN_ROOT / "earth_control"
        if args.fresh and workdir.exists():
            shutil.rmtree(workdir, ignore_errors=True)

        model = exo.Model(
            workdir=str(workdir), modelname="EarthControl", ncpus=args.ncpus,
            resolution=args.resolution, layers=args.layers,
            outputtype=".nc", crashtolerant=True,
        )
        model.configure()
        model.exportcfg(str(workdir / "earth_control.cfg"))
        run_started = time.perf_counter()
        model.run(years=args.years, crashifbroken=True)
        flush({"status": "ran", "run_seconds": time.perf_counter() - run_started})

        # 年ごとの全球平均気温 → 平衡到達の判定材料
        series = []
        for path in sorted(workdir.glob("MOST.*.nc")):
            try:
                with Dataset(path) as ds:
                    if "tas" not in ds.variables:
                        continue
                    lat = np.asarray(ds.variables["lat"][:], dtype=float)
                    weights = np.cos(np.radians(lat))[:, None]
                    field = np.asarray(ds.variables["tas"][:], dtype=float)
                    while field.ndim > 3:
                        field = field.mean(axis=1)
                    annual = field.mean(axis=0) if field.ndim == 3 else field
                    value = float(np.average(annual, weights=np.broadcast_to(weights, annual.shape)))
                    series.append({"file": path.name, "global_mean_tas_c": value - 273.15})
            except Exception:  # noqa: BLE001 — 壊れた年があっても系列は残す
                continue
        report["annual_series"] = series
        if len(series) >= 10:
            tail = [entry["global_mean_tas_c"] for entry in series[-10:]]
            drift = (tail[-1] - tail[0]) / max(len(tail) - 1, 1)
            report["last10_mean_c"] = float(sum(tail) / len(tail))
            report["last10_drift_c_per_year"] = float(drift)
            report["equilibrium_reached"] = bool(abs(drift) < 0.02)
        flush({"status": "ok"})
        print(json.dumps({k: v for k, v in report.items() if k != "annual_series"},
                         ensure_ascii=False, indent=2))

    except Exception as error:  # noqa: BLE001
        flush({"status": "failed", "error": repr(error), "traceback": traceback.format_exc()[-2500:]})
        print(json.dumps({"status": "failed", "error": repr(error)}, ensure_ascii=False))
        raise


if __name__ == "__main__":
    main()
