"""海洋水平熱拡散（nhdiff/hdiffk）の1次元スキャン — 地球で決める（2026-07-21）.

地球検証（`reports/GCM_TRACK_2026-07-21.md`）で撤退条件3に落ちた主因は
**スラブ海洋に海洋熱輸送が無い**ことと推定した（西欧が温帯0%・シベリアが冷帯18.9%・
冬雨型4件が全滅）。ExoPlaSim の `nhdiff`（スイッチ）と `hdiffk`（係数 m²/s）は
**全球スカラー**なので、AGENTS.md「パラメータ調整は世界個別の点フィットではなく、
物理的に説明できる全球項で行う」に該当する。

**規約上の条件**: ここで決めた値は**地球で決めて出界へそのまま持ち込む**こと。
出界側で再調整したら地域フィットになり、規約違反になる。

平衡済みの Earth-minimal からリスタートするので、各ケース30年で足りる想定
（スラブの熱時定数は1.3〜3.4年）。

実行（1ケース。並列に複数起動してよい。T21の最適は8CPUなので24コアで3並列）:
  wsl ... /opt/gcm/venv/bin/python .../scan_ocean_diffusion.py --hdiffk 1e4 --years 30
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import traceback
from pathlib import Path

REPO = Path("/mnt/e/WORKSPACE/derle-climate")
WIN_OUTPUT = REPO / "outputs" / "gcm_ocean_scan"
RUN_ROOT = Path("/opt/gcm/runs")
BASE_RUN = RUN_ROOT / "earth_minimal"
TERRAIN = REPO / "outputs" / "gcm_earth_input"


def find_restart(run_dir: Path) -> str | None:
    """平衡済みランの**最終年**のリスタートを返す（連番の最大を取る）."""
    rests = sorted(run_dir.glob("MOST_REST.*"))
    if rests:
        return str(rests[-1])
    for name in ("plasim_restart", "restart"):
        candidate = run_dir / name
        if candidate.exists():
            return str(candidate)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan ocean horizontal heat diffusion on Earth")
    parser.add_argument("--hdiffk", type=float, required=True,
                        help="水平拡散係数 m^2/s（0 を渡すと nhdiff=0 = 熱輸送なし）")
    parser.add_argument("--mldepth", type=float, default=None,
                        help="混合層深度[m]（既定50）。**全球スカラー**なので規約適合。"
                             "モンスーン位相の遅れ（約3ヶ月）はスラブの熱慣性が疑わしく、"
                             "浅くすると応答が速くなるはず")
    parser.add_argument("--years", type=int, default=30)
    parser.add_argument("--ncpus", type=int, default=8)
    parser.add_argument("--resolution", default="T21")
    parser.add_argument("--layers", type=int, default=10)
    parser.add_argument("--no-restart", action="store_true", help="平衡状態から始めずゼロから")
    parser.add_argument("--restart-from", default=None,
                        help="リスタート元のランのディレクトリ（既定は earth_minimal）。"
                             "**ヒステリシス検査に使う**: 全ケースが無輸送平衡（＝北大西洋が"
                             "最も凍った状態）からの継続なので、暖側から入ると別解に落ち着く"
                             "可能性がある。西欧の失点が『原理的限界』か『初期値依存』かを分ける")
    parser.add_argument("--timestep", type=float, default=None,
                        help="時間刻み[分]。既定45。**混合層を浅くすると熱容量が減って"
                             "応答が速くなるため、45分のままだと発散する**"
                             "（2026-07-21: mldepth=20 が1年目で停止）")
    args = parser.parse_args()

    tag = "off" if args.hdiffk <= 0 else f"{args.hdiffk:.0e}".replace("+", "")
    label = f"hdiffk_{tag}"
    if args.mldepth is not None:
        label += f"_mld{int(args.mldepth)}"
    if args.restart_from:
        label += "_warmstart"
    started = time.perf_counter()
    WIN_OUTPUT.mkdir(parents=True, exist_ok=True)
    summary_path = WIN_OUTPUT / f"{label}.json"
    report: dict[str, object] = {
        "status": "started", "label": label,
        "hdiffk_m2_s": args.hdiffk, "nhdiff": 0 if args.hdiffk <= 0 else 1,
        "config": {"years": args.years, "ncpus": args.ncpus,
                   "resolution": args.resolution, "layers": args.layers},
        "rationale": (
            "Ocean horizontal heat diffusion is a single GLOBAL scalar, so tuning it on Earth "
            "is admissible under AGENTS.md. Whatever value wins here must be carried to Shukkai "
            "unchanged - re-tuning per planet would be a regional fit."
        ),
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

        # **リスタートは切らないこと**（2026-07-21の失敗から）。
        # 「深さを変えたら熱容量が変わるので継げない」と考えて冷スタートにしたところ、
        # mldepth 20m/30m とも **同じ模擬日付 15-Dec（年1の冬）で停止**した。
        # 時間刻みを半減しても同じ日付で止まるのでCFL不安定ではなく、
        # 「冷スタート＋海洋拡散ON」で冬の海氷生成時に壊れるのが原因と見られる
        # （動いた実績のあるランはすべて平衡状態からのリスタート）。
        # PlaSim のリスタートは海洋の**温度場**を保持するので、深さを変えても
        # 状態としては有効。過渡は出るが、冷スタートで落ちるよりはるかに良い。
        workdir = RUN_ROOT / f"earth_{label}"
        if workdir.exists():
            shutil.rmtree(workdir, ignore_errors=True)

        model = exo.Model(
            workdir=str(workdir), modelname=f"Earth_{label}", ncpus=args.ncpus,
            resolution=args.resolution, layers=args.layers,
            outputtype=".nc", crashtolerant=True,
        )
        kwargs: dict[str, object] = {
            "topomap": str(TERRAIN / f"earth_{args.resolution}_surf_0129.sra"),
            "landmap": str(TERRAIN / f"earth_{args.resolution}_surf_0172.sra"),
            "obliquity": 23.441, "eccentricity": 0.01675, "fixedorbit": True,
            "aquaplanet": False, "seaice": True, "vegetation": 0,
        }
        if args.hdiffk > 0:
            # oceanmod_nl の NHDIFF / HDIFFK を otherargs で直接指定する
            kwargs["otherargs"] = {
                "NHDIFF@oceanmod_namelist": "1",
                "HDIFFK@oceanmod_namelist": f"{args.hdiffk:.6e}",
            }
        if args.mldepth is not None:
            kwargs["mldepth"] = args.mldepth
            report["mldepth_m"] = args.mldepth
        if args.timestep is not None:
            kwargs["timestep"] = args.timestep
            report["timestep_minutes"] = args.timestep
        if not args.no_restart:
            source = Path(args.restart_from) if args.restart_from else BASE_RUN
            restart = find_restart(source)
            if restart:
                kwargs["restartfile"] = restart
                report["restart_from"] = restart
        model.configure(**kwargs)
        model.exportcfg(str(workdir / f"{label}.cfg"))
        flush({"status": "configured"})

        run_started = time.perf_counter()
        model.run(years=args.years, crashifbroken=True)
        flush({"status": "ran", "run_seconds": time.perf_counter() - run_started})

        series = []
        for path in sorted(workdir.glob("MOST.*.nc"), key=lambda p: p.stat().st_mtime):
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
                    series.append(float(np.average(annual, weights=np.broadcast_to(weights, annual.shape))) - 273.15)
            except Exception:  # noqa: BLE001
                continue
        report["annual_series"] = series
        if len(series) >= 10:
            drift = (series[-1] - series[-10]) / 9.0
            report["last10_mean_c"] = float(sum(series[-10:]) / 10)
            report["drift_c_per_decade"] = float(drift * 10.0)
            report["equilibrium_reached"] = bool(abs(drift * 10.0) < 0.02)
        flush({"status": "ok"})
        print(json.dumps({k: v for k, v in report.items() if k != "annual_series"},
                         ensure_ascii=False), flush=True)

    except Exception as error:  # noqa: BLE001
        flush({"status": "failed", "error": repr(error), "traceback": traceback.format_exc()[-2000:]})
        print(json.dumps({"label": label, "status": "failed", "error": repr(error)}, ensure_ascii=False))
        raise


if __name__ == "__main__":
    main()
