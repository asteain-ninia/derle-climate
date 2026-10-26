"""出界の本ラン — flux逆算スキャン・ヒステリシス検査用ランナー（2026-07-23）.

`smoke_shukkai.py`（配管確認専用）と違い、以下を扱う:

- **恒星光度 flux のスキャン**: 出界の設定は 8.0°C を与えるが恒星光度を与えていない。
  未指定パラメータを拘束から逆算する行為であり帳尻合わせではない
  （`reports/GCM_TRACK_2026-07-21.md`「出界ランの設計」で事前確定済み）。
  flux を 8°C に合わせた瞬間、8.0°C は検証量から入力拘束に変わる（二重使用の禁止。
  `03_gcm_track/ADOPTION_RULES.md` §6）。
- **海洋熱輸送 hdiffk=1e4 を既定で持ち込む**（地球で決めた値。再調整は規約違反）。
- **リスタート**: 冷スタート＋海洋拡散ONは冬の海氷生成で壊れる既知の罠があるため、
  既存ランの状態から継ぐ。リスタート選択は **mtime 順**（番号振り直しの罠）。
- **ヒステリシス検査**: --restart-from に暖側/冷側の平衡ランを指定して同一 flux を
  両側から回す。一致しなければ「出界の8°Cは一意に定義できない」（撤退条件4）。

規約: 傾斜19.505°・地形・陸海マスクは変更禁止。全球8°C・陸平均690mmは検証量。
出力への事後オフセット禁止。

実行例（flux スキャン 1本）:
  wsl -d Ubuntu-24.04 -u root -- bash -lc \
    "export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1; \
     /opt/gcm/venv/bin/python /mnt/e/WORKSPACE/derle-climate/03_gcm_track/run_shukkai_spinup.py \
       --flux 1367 --years 40"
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
WIN_OUTPUT = REPO / "outputs" / "gcm_shukkai_runs"
RUN_ROOT = Path("/opt/gcm/runs")

# 出界の惑星条件（config/v11_shukkai.json 由来。変更禁止）
AXIAL_TILT_DEG = 19.505
TARGET_GLOBAL_MEAN_C = 8.0
TARGET_LAND_PRECIP_MM = 690.0

# --- WorldSmith 原典の惑星パラメータ（2026-07-23に初めて参照） ---
# 出所: 01_source/The WorldSmith 5.00 -derle.xlsx シート「惑星」「恒星」。
# **これまでの出界ランは傾斜以外すべて地球既定で回していた**（flux 1367・自転1.0日・
# 重力9.80665・半径1.0）。原典が値を持っているのに使っていなかった、という単純な見落とし。
#
# flux は逆算値ではなく **L/(4πd²) の計算値**:
#   L = 1.287916503 Lsol = 4.93014e26 W（恒星シート。主星質量からの主系列関係で導出）
#   d = 1.225 AU（惑星シート C31。ユーザーが直接入れた値）
#   → S = 1168.2 W/m²（地球1361の85.8%）
# WorldSmith の 8°C 自体も、この flux とアルベド0.29348・温室強度1.2 から
# **1層グレイ模型**（Calculations!C127-C135）で導いた値である。GCMの放射伝達とは
# 別物なので、GCMが8°Cを再現しなくても「設定が誤り」ではない（模型差である）。
_P_BAR = 1.0208 * 1.01325  # 全圧 bar（原典 1.0208 気圧）

# **大気組成は4気体すべて渡すこと（2026-07-23の回帰）**。
# ExoPlaSim は渡された分圧だけから平均分子量を出す（`__init__.py` 2581行
# `self.gascon = 8314.46/self.mmw`）。`pCO2` だけ渡すと **100% CO2 大気**と解釈され、
# GASCON が 287.05 → 188.92（= 8314.46/44.01）に落ちる。乾燥大気の気体定数は
# スケールハイト H=RT/g・静水圧・気温減率・地位高度に効くので、
# **0.658倍＝スケールハイトが34%縮んだ別の惑星**を計算してしまう。
# 実際 2026-07-23 の worldsmith_energy / worldsmith_full / earth_defaults の3本は
# この状態で回っており、結果（全球凍結）は無効として破棄した。
WORLDSMITH = {
    "flux": 1168.2,            # W/m^2  L/(4*pi*d^2)。恒星!F10 の 3.828e26 W 系
    "rotationperiod": 1.186241,  # 地球日（28.46978438 地球時間）
    "gravity": 10.60229115,    # m/s^2
    "radius": 1.048879429,     # 地球半径
    "startemp": 6043.236804,   # K（恒星シート。主星 F9.7V。太陽5772より青い＝寒側に効く）
    "pressure": _P_BAR,
    "pN2": _P_BAR * 0.78089367,
    "pO2": _P_BAR * 0.2081592,
    "pAr": _P_BAR * 0.01054713,
    "pCO2": _P_BAR * 0.0004,   # 惑星シート大気組成（約400ppm）
    "eccentricity": 0.01561283,
    "obliquity": AXIAL_TILT_DEG,
}
# 近点黄経 MVELP は原典5.00に存在しない自由度で、全ランが地球既定 102.7 のまま。
# 離心率0.0156を投入した今、初めて意味を持つ（年周で日射が±3.1%振れる位相を決める）。
# **未設定であることを報告に残す**（世界織機8.00の PLANET!C40 で決められる）。
MVELP_IS_EARTH_DEFAULT = 102.7
WORLDSMITH_YEAR_EARTH_DAYS = 479.7848206  # 公転周期（地球日）

# --- 暦の罠（2026-07-23、独立レビューが発見。**実害が出ていた**） ---
# ExoPlaSim の `configure()` は `rotationperiod != 1.0` を渡すと、**`year` の設定を
# 後から上書きして** `N_DAYS_PER_YEAR = max(int(360/rotationperiod/12+0.5),1)*12` を
# 書き込む（site-packages/exoplasim/__init__.py 2616-2619行）。
# 出界の 1.186241 では **300** になり、さらに `N_RUN_STEPS` は 360日分のまま残るので
# 「暦は300日・1ランは360日ぶん回す」という二重の食い違いになる。
#
# 実際 2026-07-23 の最初の worldsmith ランは N_DAYS_PER_YEAR=300 / N_RUN_STEPS=17280
# で走っていた（実測確認済み・破棄）。
#
# **暦の1日は 86400 秒に固定**（`calmod.f90`）なので、`N_DAYS_PER_YEAR` は
# 「1年が地球日で何日か」を意味する。したがって出界の正典 479.78 地球日は
# **480**（=12×40、誤差+0.045%）でぴったり載る。「暦は360日固定」という
# 従来の理解（CLAUDE.md・過去報告）は誤りで、namelist で可変である。
#
# 対策: configure 後に N_DAYS_PER_YEAR を明示的に書き戻し、runsteps も暦に合わせ、
# **走行前にネームリストを読み返して検証する**（`audit_calendar`）。
CALENDAR_DAYS = {"worldsmith_full": 480, "worldsmith_energy": 360, "earth_defaults": 360}


def audit_calendar(workdir: Path, expected_days: int, expected_runsteps: int) -> dict[str, object]:
    """吐かれたネームリストを読み返して暦を検証する（APIの文書ではなく実物を正とする）."""
    found: dict[str, object] = {}
    for name, keys in (("plasim_namelist", ("N_DAYS_PER_YEAR", "N_RUN_STEPS", "MPSTEP")),
                       ("planet_namelist",
                        ("ROTSPD", "SIDEREAL_YEAR", "GSOL0", "GA", "PLARAD", "GASCON", "MVELP"))):
        path = workdir / name
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            # **前方一致は誤り**: キー "GA" が "GASCON" にもマッチして値が上書きされる。
            # 実際 2026-07-23 に「重力を検証したように見えて GASCON の値を見ていた」
            # 状態になっていた（純CO2大気の回帰を見逃す寸前だった）。完全一致にする。
            head = line.strip().upper().split("=", 1)[0].strip()
            if head in keys:
                found[head] = line.split("=", 1)[-1].strip()
    problems = []
    try:
        # 乾燥大気の気体定数。組成を全部渡していれば地球とほぼ同じ 287 付近になる。
        # 188.9 なら pCO2 だけ渡した回帰（100% CO2 大気）
        gascon = float(str(found.get("GASCON", "nan")))
        if not (270.0 <= gascon <= 300.0):
            problems.append(
                f"GASCON={gascon} が空気の範囲(270-300)にない。"
                "pN2/pO2 を渡し忘れると純CO2大気(188.92)になる")
    except ValueError:
        problems.append("GASCON を読めなかった")
    if str(found.get("N_DAYS_PER_YEAR", "")).strip() != str(expected_days):
        problems.append(f"N_DAYS_PER_YEAR={found.get('N_DAYS_PER_YEAR')} 期待={expected_days}")
    if str(found.get("N_RUN_STEPS", "")).strip() != str(expected_runsteps):
        problems.append(f"N_RUN_STEPS={found.get('N_RUN_STEPS')} 期待={expected_runsteps}")
    return {"namelist_values": found, "problems": problems, "ok": not problems}


def newest_restart(run_dir: Path) -> str | None:
    """mtime で最新のリスタートを返す（--resume 後は番号が振り直されるため名前順は誤り）."""
    rests = sorted(run_dir.glob("MOST_REST.*"), key=lambda p: p.stat().st_mtime)
    return str(rests[-1]) if rests else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Shukkai spinup run (flux scan / hysteresis)")
    parser.add_argument("--planet",
                        choices=("worldsmith_full", "worldsmith_energy", "earth_defaults"),
                        default="worldsmith_full",
                        help="惑星パラメータ一式の出所。**帰属診断のための3脚**（採否のためではない。"
                             "最終判定は worldsmith_full でのみ下す）: "
                             "worldsmith_energy=エネルギー系のみ（flux/pCO2/気圧/離心率。自転は地球の"
                             "ままなので暦360日が無傷で既存採点ハーネスがそのまま使える） / "
                             "worldsmith_full=力学系込み（+自転/重力/半径、暦480日=正典479.78日） / "
                             "earth_defaults=傾斜以外を地球既定にする対照（2026-07-22以前の構成）")
    parser.add_argument("--flux", type=float, default=None,
                        help="恒星定数 W/m^2 の明示上書き。**通常は指定しない** — "
                             "既定では WorldSmith の光度と軌道長半径から計算した 1168.2 を使う。"
                             "指定すると『8°Cへの逆算』になり ADOPTION_RULES §6 の会計規則が発動する"
                             "（8.0°Cが検証量から入力拘束に変わる）")
    parser.add_argument("--years", type=int, default=40)
    parser.add_argument("--ncpus", type=int, default=8)
    parser.add_argument("--resolution", default="T21")
    parser.add_argument("--layers", type=int, default=10)
    parser.add_argument("--hdiffk", type=float, default=1.0e4,
                        help="海洋水平熱拡散 m^2/s。地球スキャンで決めた1e4を**そのまま**使う。"
                             "出界側での再調整は地域フィットで規約違反")
    parser.add_argument("--restart-from", default=str(RUN_ROOT / "shukkai_T21"),
                        help="リスタート元ラン。冷側=shukkai_T21(約-2.8°C状態) / "
                             "暖側=高fluxランの平衡。'none' でリスタートなし（危険: "
                             "冷スタート+海洋拡散ONは冬の海氷生成で壊れる既知の罠）")
    parser.add_argument("--label", default=None,
                        help="ラン名（既定: flux<値>_<解像度>）。ヒステリシス検査では "
                             "flux1450_T21_warmstart のように明示する")
    parser.add_argument("--resume", action="store_true",
                        help="同じ作業ディレクトリの最新リスタート（mtime）から継続")
    parser.add_argument("--timestep", type=float, default=None,
                        help="時間刻み[分]。未指定なら T21=45 / T42=22.5 / T63=15")
    parser.add_argument("--pco2-bar", type=float, default=None,
                        help="CO2分圧[bar]の上書き。**指定すると ADOPTION_RULES §6 の会計規則が"
                             "発動し、8.0°Cは検証量から入力拘束に変わる**。"
                             "原典のCO2 400ppmでは全球凍結することが2026-07-23に実測されたので、"
                             "『8°Cを保つのに必要なCO2はいくらか』を逆算するためのノブ。"
                             "Fable裁定によりfluxではなくpCO2を調整ノブとする"
                             "（fluxはKepler則経由で公転周期に波及するため）")
    parser.add_argument("--calendar-days", type=int, default=None,
                        help="1年の日数（暦の1日は86400秒固定なので『地球日で何日か』）。"
                             "未指定なら --planet から決める（worldsmith_full=480≒正典479.78日 / "
                             "他=360）。**ExoPlaSimが黙って上書きしてくるので明示指定が必須**")
    args = parser.parse_args()

    default_timestep = {"T21": 45.0, "T42": 22.5, "T63": 15.0}
    timestep = args.timestep or default_timestep.get(args.resolution, 45.0)

    # 惑星パラメータ一式を決める。earth_defaults は 2026-07-22 以前の構成の再現用対照で、
    # 「原典の値を入れたことがどれだけ効いたか」を分離して測るために残す
    if args.planet == "worldsmith_full":
        planet = dict(WORLDSMITH)
    elif args.planet == "worldsmith_energy":
        # エネルギー系だけ。自転・重力・半径は地球のまま＝暦が無傷で既存ハーネスが使える
        planet = {k: v for k, v in WORLDSMITH.items()
                  if k not in ("rotationperiod", "gravity", "radius")}
    else:
        # 対照も**同じ扱い**にする（組成4気体・恒星温度を明示）。片側だけ既定にすると
        # 「WorldSmith投入の効果」ではなく「明示/既定の差」を測ってしまう
        planet = {"flux": 1367.0, "gravity": 9.80665, "radius": 1.0,
                  "startemp": 5772.0,
                  "pressure": 1.01325,
                  "pN2": 1.01325 * 0.78084, "pO2": 1.01325 * 0.20946,
                  "pAr": 1.01325 * 0.00934, "pCO2": 1.01325 * 360e-6,
                  "eccentricity": 0.0, "obliquity": AXIAL_TILT_DEG}
    calendar_days = args.calendar_days or CALENDAR_DAYS[args.planet]
    runsteps = int(round(calendar_days * 1440.0 / timestep))
    flux_overridden = args.flux is not None
    if flux_overridden:
        planet["flux"] = args.flux
    pco2_overridden = args.pco2_bar is not None
    if pco2_overridden:
        # CO2を増やすぶんはN2で埋め合わせず、全圧を増やす（原典の他の気体は動かさない）
        planet["pCO2"] = args.pco2_bar
        planet["pressure"] = (planet.get("pN2", 0.0) + planet.get("pO2", 0.0)
                              + planet.get("pAr", 0.0) + args.pco2_bar)
    label = args.label or f"{args.planet}_{args.resolution}"
    if pco2_overridden:
        label += f"_co2_{args.pco2_bar:g}bar"

    started = time.perf_counter()
    WIN_OUTPUT.mkdir(parents=True, exist_ok=True)
    summary_path = WIN_OUTPUT / f"{label}.json"
    report: dict[str, object] = {
        "status": "started", "label": label,
        "planet_parameter_source": args.planet,
        "config": {
            **{f"planet_{k}": v for k, v in planet.items()},
            "years": args.years, "ncpus": args.ncpus,
            "resolution": args.resolution, "layers": args.layers,
            "hdiffk_m2_s": args.hdiffk, "timestep_minutes": timestep,
            "calendar_days_per_year": calendar_days,
            "runsteps_per_year": runsteps,
            "canonical_year_earth_days": WORLDSMITH_YEAR_EARTH_DAYS,
            "seconds_per_year": calendar_days * 86400.0,
        },
        "unset_in_canon": {
            "mvelp_perihelion_longitude_deg": MVELP_IS_EARTH_DEFAULT,
            "note": "近点黄経は原典5.00に存在しない。地球既定102.7のまま走っている。"
                    "離心率0.0156を投入したので初めて意味を持つ（日射の年周±3.1%の位相）。"
                    "世界織機8.00の PLANET!C40 で決められる",
        },
        "planet_targets_not_inputs": {
            "global_mean_c": TARGET_GLOBAL_MEAN_C,
            "land_precip_mm": TARGET_LAND_PRECIP_MM,
            "accounting": (
                "flux未上書き（既定）なら 8.0°C は**検証量のまま**: fluxは原典の光度と"
                "軌道長半径から計算した値で、8°Cから逆算したものではない。"
                "--flux を明示した場合のみ ADOPTION_RULES §6 の会計規則が発動し、"
                "8.0°Cは入力拘束に変わる（この報告のこのフィールドで判別できる）"
                if not flux_overridden else
                "**--flux を明示したので 8.0°C は検証量ではなく入力拘束**（ADOPTION_RULES §6）"
            ),
            "flux_overridden": flux_overridden,
            "pco2_overridden": pco2_overridden,
            "accounting_rule_6_triggered": bool(flux_overridden or pco2_overridden),
            "land_precip_690_is_verification": False,
            "land_precip_note": "690mmは原典に存在しない出所不明値（PROVENANCE_690MM_2026-07-23）。"
                                "検証量ではなく、GCMの創発値を記録するだけ",
        },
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

        topo = SRA_DIR / f"shukkai_{args.resolution}_surf_0129.sra"
        mask = SRA_DIR / f"shukkai_{args.resolution}_surf_0172.sra"
        for path in (topo, mask):
            if not path.exists():
                raise FileNotFoundError(f"{path} がない。先に export_shukkai_surface.py --write")

        workdir = RUN_ROOT / f"shukkai_{label}"
        resume_from = None
        if args.resume:
            resume_from = newest_restart(workdir)
            if resume_from is None:
                raise SystemExit(f"{workdir} にリスタートがない。--resume は使えない")
            done = len(sorted(workdir.glob("MOST.*.nc")))
            report["resumed_from"] = resume_from
            report["years_already_done_in_dir"] = done
            args.years = max(args.years - done, 1)
        elif workdir.exists():
            shutil.rmtree(workdir, ignore_errors=True)

        model = exo.Model(
            workdir=str(workdir), modelname=f"Shukkai_{label}", ncpus=args.ncpus,
            resolution=args.resolution, layers=args.layers,
            outputtype=".nc", crashtolerant=True,
        )
        kwargs: dict[str, object] = {
            "topomap": str(topo), "landmap": str(mask),
            **planet,
            # fixedorbit が無いと軌道要素がカレンダー計算に落ちて傾斜が0になる（既知の罠）
            "fixedorbit": True,
            "aquaplanet": False, "seaice": True, "vegetation": 0,
            "timestep": timestep,
            # year は SIDEREAL_YEAR と stepsperyear を正しく設定する。
            # N_DAYS_PER_YEAR も一旦ここで入るが、rotationperiod 分岐に上書きされるので
            # configure 後に書き戻す（下記）。runsteps は上書き分岐の**後**に効くので
            # ここで渡せば勝つ。
            "year": float(calendar_days),
            "runsteps": runsteps,
        }
        if args.hdiffk > 0:
            kwargs["otherargs"] = {
                "NHDIFF@oceanmod_namelist": "1",
                "HDIFFK@oceanmod_namelist": f"{args.hdiffk:.6e}",
            }
        if resume_from:
            kwargs["restartfile"] = resume_from
        elif args.restart_from and args.restart_from.lower() != "none":
            source_restart = newest_restart(Path(args.restart_from))
            if source_restart is None:
                raise SystemExit(f"{args.restart_from} にリスタートがない")
            kwargs["restartfile"] = source_restart
            report["restart_from"] = source_restart
        model.configure(**kwargs)
        # **暦の書き戻し**: rotationperiod 分岐が N_DAYS_PER_YEAR を勝手に
        # max(int(360/rot/12+0.5),1)*12 にするので、正典値へ戻す。
        model._edit_namelist("plasim_namelist", "N_DAYS_PER_YEAR", str(int(calendar_days)))
        model.exportcfg(str(workdir / f"{label}.cfg"))

        calendar = audit_calendar(workdir, int(calendar_days), runsteps)
        report["calendar_audit"] = calendar
        if not calendar["ok"]:
            flush({"status": "failed", "error": "calendar audit failed"})
            raise SystemExit(f"暦監査に失敗: {calendar['problems']}")
        flush({"status": "configured"})

        run_started = time.perf_counter()
        model.run(years=args.years, crashifbroken=True)
        flush({"status": "ran", "run_seconds": time.perf_counter() - run_started})

        # 年ごとの全球平均気温・降水・海氷率（mtime順 — 番号振り直し対策）
        series: list[dict[str, float | str]] = []
        for path in sorted(workdir.glob("MOST.*.nc"), key=lambda p: p.stat().st_mtime):
            try:
                with Dataset(path) as ds:
                    if "tas" not in ds.variables:
                        continue
                    lat = np.asarray(ds.variables["lat"][:], dtype=float)
                    weights = np.cos(np.radians(lat))[:, None]
                    entry: dict[str, float | str] = {"file": path.name}
                    for key, name, scale, offset in (
                        ("tas", "tas_c", 1.0, -273.15),
                        ("pr", "pr_mm_yr", 86400.0 * 360.0 * 1000.0, 0.0),
                        ("sic", "seaice_frac", 1.0, 0.0),
                        ("ci", "seaice_frac", 1.0, 0.0),
                    ):
                        if key not in ds.variables or name in entry:
                            continue
                        field = np.asarray(ds.variables[key][:], dtype=float)
                        while field.ndim > 3:
                            field = field.mean(axis=1)
                        annual = field.mean(axis=0) if field.ndim == 3 else field
                        value = float(np.average(annual, weights=np.broadcast_to(weights, annual.shape)))
                        entry[name] = value * scale + offset
                    series.append(entry)
            except Exception:  # noqa: BLE001 — 壊れた年があっても系列は残す
                continue
        report["annual_series"] = series
        temps = [e["tas_c"] for e in series if "tas_c" in e]
        if len(temps) >= 10:
            tail = temps[-10:]
            drift = (tail[-1] - tail[0]) / 9.0
            report["last10_mean_c"] = float(sum(tail) / 10)
            report["drift_c_per_decade"] = float(drift * 10.0)
            report["equilibrium_reached"] = bool(abs(drift * 10.0) < 0.02)
            report["equilibrium_criterion"] = "|dT/dt| < 0.02 K/decade"
            report["gap_vs_8c"] = float(report["last10_mean_c"]) - TARGET_GLOBAL_MEAN_C
        flush({"status": "ok"})
        print(json.dumps({k: v for k, v in report.items() if k != "annual_series"},
                         ensure_ascii=False, indent=2))

    except Exception as error:  # noqa: BLE001
        flush({"status": "failed", "error": repr(error), "traceback": traceback.format_exc()[-2500:]})
        print(json.dumps({"status": "failed", "error": repr(error)}, ensure_ascii=False))
        raise


if __name__ == "__main__":
    main()
