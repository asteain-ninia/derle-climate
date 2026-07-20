"""ExoPlaSim 環境のスモークテスト — 地球設定の最小ラン（2026-07-21）.

目的は科学ではなく**環境の動作確認**:
  1. Fortran ソースのコンパイルが通るか
  2. T21 で1年回るか / 何秒かかるか（出界ランの見積もりの基礎）
  3. netCDF 出力が読めて、全球平均気温が地球らしい値になるか

実行（WSL側）:
  wsl -d Ubuntu-24.04 -u root -- /opt/gcm/venv/bin/python \
      /mnt/e/WORKSPACE/derle-climate/03_gcm_track/smoke_earth.py --years 1 --ncpus 8

結果は /opt/gcm/runs/earth_smoke/ に出る（WSL内。Windows側は汚さない）。
要約 JSON だけ /mnt/e/... の outputs/gcm_smoke/ へ書き出す。
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

WIN_OUTPUT = Path("/mnt/e/WORKSPACE/derle-climate/outputs/gcm_smoke")
RUN_ROOT = Path("/opt/gcm/runs")


def main() -> None:
    parser = argparse.ArgumentParser(description="ExoPlaSim environment smoke test (Earth)")
    parser.add_argument("--years", type=int, default=1)
    parser.add_argument("--ncpus", type=int, default=8)
    parser.add_argument("--resolution", default="T21")
    parser.add_argument("--layers", type=int, default=10)
    args = parser.parse_args()

    started = time.perf_counter()
    report: dict[str, object] = {
        "status": "started",
        "config": {
            "years": args.years, "ncpus": args.ncpus,
            "resolution": args.resolution, "layers": args.layers,
        },
    }
    WIN_OUTPUT.mkdir(parents=True, exist_ok=True)
    summary_path = WIN_OUTPUT / "smoke_earth_summary.json"

    def flush(extra: dict[str, object] | None = None) -> None:
        if extra:
            report.update(extra)
        report["elapsed_seconds"] = time.perf_counter() - started
        summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    try:
        import exoplasim as exo

        workdir = RUN_ROOT / "earth_smoke"
        workdir.parent.mkdir(parents=True, exist_ok=True)

        compile_started = time.perf_counter()
        model = exo.Model(
            workdir=str(workdir),
            modelname="EarthSmoke",
            ncpus=args.ncpus,
            resolution=args.resolution,
            layers=args.layers,
            outputtype=".nc",
            crashtolerant=True,
        )
        flush({"compile_seconds": time.perf_counter() - compile_started, "status": "compiled"})

        # 引数名は exoplasim.Model.configure の実シグネチャに合わせること
        # （'snow' は存在しない。積雪は snowicealbedo/maxsnow で制御する）
        model.configure(
            startemp=5772.0,
            flux=1367.0,
            eccentricity=0.01675,
            obliquity=23.441,
            # fixedorbit=True が無いと NFIXORB=0 のまま Berger 軌道計算に落ち、
            # Year AD=2000000000 から傾斜0・離心率0が算出される（2026-07-21に実際に踏んだ）
            fixedorbit=True,
            rotationperiod=1.0,
            radius=1.0,
            gravity=9.80665,
            aquaplanet=False,
            seaice=True,
            vegetation=0,
            wetsoil=False,
            physicsfilter="gp|exp|sp",
        )
        model.exportcfg(str(workdir / "earth_smoke.cfg"))

        run_started = time.perf_counter()
        model.run(years=args.years, crashifbroken=True)
        run_seconds = time.perf_counter() - run_started
        flush({"run_seconds": run_seconds, "status": "ran"})

        # --- 出力の読み取り ---
        import numpy as np
        from netCDF4 import Dataset

        candidates = sorted(workdir.glob("*.nc"))
        report["output_files"] = [path.name for path in candidates]
        if candidates:
            with Dataset(candidates[-1]) as ds:
                variables = list(ds.variables.keys())
                report["variables_sample"] = variables[:30]
                lat = np.asarray(ds.variables["lat"][:], dtype=float)
                weights = np.cos(np.radians(lat))[:, None]
                stats: dict[str, object] = {}
                # 単位に注意（2026-07-21の独立レビュー指摘）:
                #   pyburn の pr は **m/s**。mm/年 にするには ×86400×(暦日数)×1000。
                #   PlaSim の暦は **360日**（calmod.f90 n_days_per_year=360）。365で割ると1.4%ずれる
                for key, scale, offset, name in (
                    ("tas", 1.0, -273.15, "surface_air_temperature_c"),
                    ("ts", 1.0, -273.15, "surface_temperature_c"),
                    ("pr", 86400.0 * 360.0 * 1000.0, 0.0, "precipitation_mm_per_year"),
                ):
                    if key not in ds.variables:
                        continue
                    field = np.asarray(ds.variables[key][:], dtype=float)
                    while field.ndim > 3:
                        field = field.mean(axis=1)
                    annual = field.mean(axis=0) if field.ndim == 3 else field
                    value = float(np.average(annual, weights=np.broadcast_to(weights, annual.shape)))
                    stats[name] = value * scale + offset
                report["global_means"] = stats
        flush({"status": "ok"})
        print(json.dumps(report, ensure_ascii=False, indent=2))

    except Exception as error:  # noqa: BLE001 — スモークテストは失敗理由を残すのが仕事
        flush({"status": "failed", "error": repr(error), "traceback": traceback.format_exc()})
        print(json.dumps({"status": "failed", "error": repr(error)}, ensure_ascii=False))
        raise


if __name__ == "__main__":
    main()
