"""出界地形を ExoPlaSim に読ませる最小ラン（2026-07-21）.

**科学ではなく配管の確認**: export_shukkai_surface.py が書いた .sra を ExoPlaSim が
実際に受け取り、出界の海陸配置で計算が回るかだけを見る。惑星条件（8°C・19.505°）の
検証や地球検証はまだ行わない。

規約（03_gcm_track/README.md）:
- 全球平均8.0°C・地軸傾斜19.505°・陸平均降水690mm は AGENTS.md により変更禁止。
  GCM は全球平均気温を**結果として**出すので、合わない場合に地形や設定を
  いじってはならない。合わない事実の方を報告する。

実行:
  wsl -d Ubuntu-24.04 -u root -- bash -lc \
    "export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1; \
     /opt/gcm/venv/bin/python /mnt/e/WORKSPACE/derle-climate/03_gcm_track/smoke_shukkai.py --years 2"
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import traceback
from pathlib import Path

REPO = Path("/mnt/e/WORKSPACE/derle-climate")
SRA_DIR = REPO / "outputs" / "gcm_shukkai"
WIN_OUTPUT = REPO / "outputs" / "gcm_smoke"
RUN_ROOT = Path("/opt/gcm/runs")

# 出界の惑星条件（config/v11_shukkai.json 由来。変更禁止）
AXIAL_TILT_DEG = 19.505
TARGET_GLOBAL_MEAN_C = 8.0
TARGET_LAND_PRECIP_MM = 690.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Shukkai terrain plumbing test for ExoPlaSim")
    parser.add_argument("--years", type=int, default=2)
    parser.add_argument("--ncpus", type=int, default=8, help="T21の最適は8（16は逆に遅い）")
    parser.add_argument("--resolution", default="T21")
    parser.add_argument("--layers", type=int, default=10)
    args = parser.parse_args()

    started = time.perf_counter()
    report: dict[str, object] = {
        "status": "started",
        "purpose": "plumbing only: does ExoPlaSim accept the Shukkai .sra terrain?",
        "config": {
            "years": args.years, "ncpus": args.ncpus,
            "resolution": args.resolution, "layers": args.layers,
            "axial_tilt_deg": AXIAL_TILT_DEG,
        },
        "planet_targets_not_inputs": {
            "global_mean_c": TARGET_GLOBAL_MEAN_C,
            "land_precip_mm": TARGET_LAND_PRECIP_MM,
            "note": "これらは検証目標であり入力ではない。合わなくても地形・設定を調整しない",
        },
    }
    WIN_OUTPUT.mkdir(parents=True, exist_ok=True)
    summary_path = WIN_OUTPUT / "smoke_shukkai_summary.json"

    def flush(extra: dict[str, object] | None = None) -> None:
        if extra:
            report.update(extra)
        report["elapsed_seconds"] = time.perf_counter() - started
        summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    try:
        import exoplasim as exo

        topo = SRA_DIR / f"shukkai_{args.resolution}_surf_0129.sra"
        mask = SRA_DIR / f"shukkai_{args.resolution}_surf_0172.sra"
        for path in (topo, mask):
            if not path.exists():
                raise FileNotFoundError(f"{path} がない。先に export_shukkai_surface.py --write を実行")

        workdir = RUN_ROOT / f"shukkai_{args.resolution}"
        for path in (workdir, RUN_ROOT / f"Shukkai{args.resolution}_crashed"):
            if path.exists():
                shutil.rmtree(path, ignore_errors=True)

        model = exo.Model(
            workdir=str(workdir), modelname=f"Shukkai{args.resolution}",
            ncpus=args.ncpus, resolution=args.resolution, layers=args.layers,
            outputtype=".nc", crashtolerant=False,
        )
        # topomap/landmap で自作地形を渡す。fixedorbit=True でないと軌道要素が
        # カレンダー計算に落ちて obliquity が 0 になる（2026-07-21に踏んだ罠）
        model.configure(
            topomap=str(topo),
            landmap=str(mask),
            obliquity=AXIAL_TILT_DEG,
            eccentricity=0.0,
            fixedorbit=True,
            aquaplanet=False,
            seaice=True,
            vegetation=0,
        )
        model.exportcfg(str(workdir / "shukkai.cfg"))
        flush({"status": "configured"})

        run_started = time.perf_counter()
        model.run(years=args.years, crashifbroken=True)
        flush({"status": "ran", "run_seconds": time.perf_counter() - run_started})

        import numpy as np
        from netCDF4 import Dataset

        candidates = sorted(workdir.glob("*.nc"))
        report["output_files"] = [path.name for path in candidates]
        if candidates:
            with Dataset(candidates[-1]) as ds:
                lat = np.asarray(ds.variables["lat"][:], dtype=float)
                weights = np.cos(np.radians(lat))[:, None]
                measured: dict[str, float] = {}
                # ExoPlaSim の pr は m/s。×86400×360日 で m/年、さらに×1000 で mm/年
                for key, name, scale, offset in (
                    ("tas", "global_mean_surface_air_temperature_c", 1.0, -273.15),
                    ("pr", "global_mean_precipitation_mm_per_year", 86400.0 * 360.0 * 1000.0, 0.0),
                ):
                    if key not in ds.variables:
                        continue
                    field = np.asarray(ds.variables[key][:], dtype=float)
                    while field.ndim > 3:
                        field = field.mean(axis=1)
                    annual = field.mean(axis=0) if field.ndim == 3 else field
                    value = float(np.average(annual, weights=np.broadcast_to(weights, annual.shape)))
                    measured[name] = value * scale + offset
                report["measured"] = measured
                if "global_mean_surface_air_temperature_c" in measured:
                    report["temperature_gap_vs_target_c"] = (
                        measured["global_mean_surface_air_temperature_c"] - TARGET_GLOBAL_MEAN_C
                    )
                report["spinup_warning"] = (
                    f"{args.years}年しか回していない。海洋・土壌が平衡に達しておらず、"
                    "この気温・降水から科学的結論を出してはならない（30年以上が必要）"
                )
        flush({"status": "ok"})
        print(json.dumps(report, ensure_ascii=False, indent=2))

    except Exception as error:  # noqa: BLE001 — 配管テストは失敗理由を残すのが仕事
        flush({"status": "failed", "error": repr(error), "traceback": traceback.format_exc()[-2500:]})
        print(json.dumps({"status": "failed", "error": repr(error)}, ensure_ascii=False))
        raise


if __name__ == "__main__":
    main()
