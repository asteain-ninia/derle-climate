"""地球ラン（スピンアップ）— GCM検証の土台（2026-07-21）.

2モードある。**採点に使うのは minimal の方**（独立レビュー2026-07-21の設計助言）:

- `--mode control`: ExoPlaSim 内蔵の地球設定。境界条件を **15本** の .sra で受け取る
  （地形・陸海に加え、粗度・氷河・森林・土壌保水・土壌気候値・アルベド気候値・
  気候値SST・気候値海氷）。**観測をすべてもらえた場合の上限**を測るためのもの
- `--mode minimal`: 地形と陸海マスクの **2本だけ**（出界ランと同じ条件）。他は既定値。
  **採点はこちらで行う**

**なぜ2つ要るか**: control の成績を「GCMの実力」として出界に持ち込むと、地球だけが
観測由来の境界条件をもらう**訓練/配備非対称**になる。これは base_earth_physics.npz が
HGB学習場だった問題（TAKEOVER_AUDIT 追記）と同型で、③はそれを構造的に解消するために
始めた。**2つの差が非対称の大きさそのもの**なので、両方回して併記する。

実行:
  wsl -d Ubuntu-24.04 -u root -- bash -lc \
    "export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1; \
     /opt/gcm/venv/bin/python /mnt/e/WORKSPACE/derle-climate/03_gcm_track/run_earth_spinup.py \
       --mode minimal --years 30"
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
    parser = argparse.ArgumentParser(description="Earth spinup for the GCM track")
    parser.add_argument("--mode", choices=("control", "minimal"), default="minimal",
                        help="minimal=地形2本のみ（採点用・出界と同条件） / control=内蔵15本（上限測定用）")
    parser.add_argument("--years", type=int, default=30)
    parser.add_argument("--ncpus", type=int, default=8, help="T21の最適は8")
    parser.add_argument("--resolution", default="T21")
    parser.add_argument("--layers", type=int, default=10)
    parser.add_argument("--fresh", action="store_true", help="既存の作業ディレクトリを消してから開始")
    parser.add_argument("--resume", action="store_true",
                        help="同じ作業ディレクトリの最終リスタートから続きを回す。"
                             "**セッション断で中断したランの復旧用**（1年ごとにリスタートを"
                             "書いているので、失うのは最大1年ぶん）")
    parser.add_argument("--hdiffk", type=float, default=1.0e4,
                        help="海洋水平熱拡散係数 m^2/s（0で無効）。既定1e4は地球スキャンで決めた値。"
                             "**出界へはこの値をそのまま持ち込むこと**（再調整は地域フィット）")
    parser.add_argument("--suffix", default="", help="作業ディレクトリ名の接尾辞")
    parser.add_argument("--nfluko", type=int, default=0, choices=(0, 1, 2),
                        help="フラックス補正。**0以外は診断専用で配備禁止**。"
                             "2=気候値SSTへのNewton緩和。`--mode control` と組み合わせて"
                             "『スラブ海洋が完全情報下で到達できる天井』を実測するために使う"
                             "（解像度の天井と同じ論法）。出界には観測が無いので転用不可")
    parser.add_argument("--timestep", type=float, default=None,
                        help="時間刻み[分]。未指定なら解像度から決める（T21=45, T42=22.5, T63=15）。"
                             "**ExoPlaSimは解像度を上げても既定45分のまま**なので明示が必要")
    args = parser.parse_args()

    # CFL条件: 格子間隔が半分になれば時間刻みも半分。ExoPlaSim は解像度を変えても
    # MPSTEP=45分のままなので、T42 を既定のまま回すと4年目で数値発散する
    # （2026-07-21に実際に踏んだ: 最上層気温が −105〜−120°C の非物理値になって停止）。
    default_timestep = {"T21": 45.0, "T42": 22.5, "T63": 15.0}
    timestep = args.timestep or default_timestep.get(args.resolution, 45.0)

    started = time.perf_counter()
    WIN_OUTPUT.mkdir(parents=True, exist_ok=True)
    # suffix を含めないと T21/T42 が同名になり互いに上書きする（実害確認済み:
    # T21 minimal 60年の summary は T42 ランに上書きされて失われた）
    summary_path = WIN_OUTPUT / f"spinup_summary_{args.mode}{args.suffix}.json"
    report: dict[str, object] = {
        "status": "started",
        "mode": args.mode,
        "purpose": (
            "scoring run: same boundary-condition budget as the Shukkai run (terrain only)"
            if args.mode == "minimal"
            else "upper bound: full observed boundary conditions, NOT comparable to Shukkai"
        ),
        "config": {"years": args.years, "ncpus": args.ncpus,
                   "resolution": args.resolution, "layers": args.layers},
        "caveat": (
            "controlは観測由来の境界条件15本を受け取るため、出界（2本）と非対称。"
            "採点は minimal で行い、control は上限として併記するだけにすること"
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

        workdir = RUN_ROOT / f"earth_{args.mode}{args.suffix}"
        if args.fresh and workdir.exists():
            shutil.rmtree(workdir, ignore_errors=True)
        resume_from = None
        if args.resume:
            # **名前順は誤り**: --resume 後のランは番号を0から振り直すので、
            # 2回目の再開で名前順 max を取ると古い状態（例: 60年ランの33年目）から
            # 黙って再開して以後の年を捨てる。必ず mtime で最新を選ぶ
            # （MOST.*.nc の採点と同じ理由。2026-07-23に実害を確認）。
            rests = sorted(workdir.glob("MOST_REST.*"), key=lambda p: p.stat().st_mtime)
            if not rests:
                raise SystemExit(f"{workdir} にリスタートがない。--resume は使えない")
            resume_from = str(rests[-1])
            done = len(sorted(workdir.glob("MOST.*.nc")))
            report["resumed_from"] = resume_from
            report["years_already_done"] = done
            args.years = max(args.years - done, 1)
            print(json.dumps({"resuming": resume_from, "already_done": done,
                              "remaining_years": args.years}, ensure_ascii=False), flush=True)

        model = exo.Model(
            workdir=str(workdir), modelname=f"Earth{args.mode.capitalize()}{args.suffix}",
            ncpus=args.ncpus, resolution=args.resolution, layers=args.layers,
            outputtype=".nc", crashtolerant=True,
        )
        # 地球・出界で軌道の与え方を揃える（fixedorbit が無いと NFIXORB=0 のまま
        # カレンダーから傾斜が算出され、出界側の 19.505° 指定と非対称になる）
        common = {
            "obliquity": 23.441, "eccentricity": 0.01675, "fixedorbit": True,
            "aquaplanet": False, "seaice": True, "vegetation": 0,
            "timestep": timestep,
        }
        report["timestep_minutes"] = timestep
        if args.nfluko:
            if args.mode != "control":
                raise SystemExit("--nfluko は観測気候値を要するので --mode control でのみ使える")
            common.setdefault("otherargs", {})
            common["otherargs"]["NFLUKO@oceanmod_namelist"] = str(args.nfluko)
            report["nfluko"] = args.nfluko
            report["diagnostic_only"] = (
                "フラックス補正は観測SSTへ寄せる仕組み。出界に観測は無いので配備禁止。"
                "この結果は『スラブ海洋の天井』の実測としてのみ使う"
            )
        if args.hdiffk > 0:
            # 海洋水平熱拡散。地球スキャン（outputs/gcm_ocean_scan）で決めた全球スカラー。
            # ON/OFF が冬雨型ゲート 0/5→4/5 を決め、値の大小はほぼ効かなかった。
            common["otherargs"] = {
                "NHDIFF@oceanmod_namelist": "1",
                "HDIFFK@oceanmod_namelist": f"{args.hdiffk:.6e}",
            }
            report["hdiffk_m2_s"] = args.hdiffk
        if resume_from:
            common["restartfile"] = resume_from
        if args.mode == "minimal":
            # 出界ランと同じ境界条件予算にする: 地形と陸海マスクだけを与える。
            # 内蔵の粗度・アルベド・森林・氷河・土壌・気候値SST/海氷は使わない。
            topo = Path("/mnt/e/WORKSPACE/derle-climate/outputs/gcm_earth_input")
            model.configure(
                topomap=str(topo / f"earth_{args.resolution}_surf_0129.sra"),
                landmap=str(topo / f"earth_{args.resolution}_surf_0172.sra"),
                **common,
            )
        else:
            model.configure(**common)
        model.exportcfg(str(workdir / f"earth_{args.mode}.cfg"))
        run_started = time.perf_counter()
        model.run(years=args.years, crashifbroken=True)
        flush({"status": "ran", "run_seconds": time.perf_counter() - run_started})

        # 年ごとの全球平均気温 → 平衡到達の判定材料
        series = []
        # 時系列順に読む（--resume で番号が0から振り直されるため名前順は誤り）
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
            # 平衡規準は **0.02 K/10年 = 0.002 K/年**（独立レビュー2026-07-21）。
            # 初版は 0.02 K/年 と10倍緩く、まだ冷え続けているランを「平衡」と判定していた。
            report["drift_c_per_decade"] = float(drift * 10.0)
            report["equilibrium_reached"] = bool(abs(drift * 10.0) < 0.02)
            report["equilibrium_criterion"] = "|dT/dt| < 0.02 K/decade"
        flush({"status": "ok"})
        print(json.dumps({k: v for k, v in report.items() if k != "annual_series"},
                         ensure_ascii=False, indent=2))

    except Exception as error:  # noqa: BLE001
        flush({"status": "failed", "error": repr(error), "traceback": traceback.format_exc()[-2500:]})
        print(json.dumps({"status": "failed", "error": repr(error)}, ensure_ascii=False))
        raise


if __name__ == "__main__":
    main()
