"""GCM出力 → v11 の「基礎場npz」への変換（2026-07-21）.

撤退条件6（`03_gcm_track/ADOPTION_RULES.md`）を実行するための前段。
GCMランの平衡窓を1°格子へ落とし、`evaluate_v11_continuous_oof.py --base-npz` が
そのまま受け取れる形（Tm/Pm/Tann/P/land/elev/lat/lon）で書き出す。

**ADOPTION_RULES の規律をコードで守る**:
- 出所ランは採用海洋構成の平衡窓のみ。`earth_control`（境界条件15本）を渡すと**拒否**
  （訓練/配備非対称の再発防止。うっかり流用が最も起きやすい箇所）
- land/elev/lat/lon は**既存1°資産をそのまま使う**（有効陸セル21,553を不変に保つ）
- npz名に構成を埋め込む（出力ディレクトリ名がstemから生成されるので自己文書化になる）
- スプライス変種（T+P / P-only / T-only）を明示的に選ばせる。主変種は T+P

実行:
  /opt/gcm/venv/bin/python 03_gcm_track/make_gcm_base_field.py \
      --run-dir /opt/gcm/runs/earth_hdiffk_1e04 --last-years 20 \
      --tag T21_hdiffk1e4_mld50 --variant tp
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/mnt/e/WORKSPACE/derle-climate")
if not REPO.exists():
    REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "03_gcm_track"))

# 暦は**ランごとに違う**（出界正典480日 / 地球型360日）。この定数は
# 「namelistが読めなかった場合の従来既定」に降格した。実値は run_calendar から取る
# （2026-07-23: ExoPlaSimがrotationperiodに応じてN_DAYS_PER_YEARを黙って書き換える罠）。
DEFAULT_DAYS_PER_YEAR = 360.0
SECONDS_PER_YEAR = 86400.0 * DEFAULT_DAYS_PER_YEAR
MM_PER_M = 1000.0
FORBIDDEN = ("earth_control",)  # 観測由来の境界条件15本を持つラン


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a GCM run into a v11 base-field npz")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--last-years", type=int, default=20)
    parser.add_argument("--tag", required=True,
                        help="構成を表す短い識別子（例 T21_hdiffk1e4_mld50）。npz名に入る")
    parser.add_argument("--variant", choices=("tp", "p_only", "t_only"), default="tp",
                        help="スプライス変種。主変種は tp（力学的に整合）")
    parser.add_argument("--allow-control", action="store_true",
                        help="安全装置の解除（通常使わない）")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if any(bad in run_dir.name for bad in FORBIDDEN) and not args.allow_control:
        raise SystemExit(
            f"{run_dir.name} は観測由来の境界条件を持つランです。ここから基礎場を作ると"
            "訓練/配備の非対称が再発します（TAKEOVER_AUDIT のHGB基礎場問題と同型）。"
            "採用海洋構成の Earth-minimal 系ランを使ってください。"
        )

    from netCDF4 import Dataset
    from run_calendar import run_seconds_per_year
    from score_gcm_earth import regrid_to_1deg, run_outputs

    files = run_outputs(run_dir)[-args.last_years:]
    seconds_per_year = run_seconds_per_year(run_dir, DEFAULT_DAYS_PER_YEAR)
    if not files:
        raise SystemExit(f"{run_dir} に MOST.*.nc がない")
    monthly_t, monthly_p = [], []
    for path in files:
        with Dataset(path) as ds:
            lat = np.asarray(ds.variables["lat"][:], dtype=float)
            lon = np.asarray(ds.variables["lon"][:], dtype=float)
            t = np.asarray(ds.variables["tas"][:], dtype=float) - 273.15
            p = np.asarray(ds.variables["pr"][:], dtype=float) * seconds_per_year * MM_PER_M / 12.0
            if t.shape[0] == 12:
                monthly_t.append(t)
                monthly_p.append(p)
    if not monthly_t:
        raise SystemExit("12ヶ月出力が見つからない")

    gcm_t, _, _ = regrid_to_1deg(np.mean(monthly_t, axis=0), lat, lon)
    gcm_p, lat1d, lon1d = regrid_to_1deg(np.mean(monthly_p, axis=0), lat, lon)
    gcm_p = np.maximum(gcm_p, 0.0)

    # land/elev/lat/lon は既存1°資産をそのまま使う（有効陸セル数を不変に保つ）
    reference = REPO / "outputs" / "v11_physics_base_earth" / "base_earth_physics_deterministic.npz"
    with np.load(reference) as ref:
        land = np.asarray(ref["land"])
        elevation = np.asarray(ref["elev"], dtype=float)
        ref_lat = np.asarray(ref["lat"], dtype=float)
        ref_lon = np.asarray(ref["lon"], dtype=float)
        ref_tm = np.asarray(ref["Tm"], dtype=float)
        ref_pm = np.asarray(ref["Pm"], dtype=float)
    if not np.allclose(ref_lat, lat1d) or not np.allclose(ref_lon, lon1d):
        raise SystemExit("再格子化した緯度経度が既存1°資産と一致しない")

    # スプライス変種（ADOPTION_RULES 3節で事前登録済み）
    if args.variant == "tp":
        out_tm, out_pm = gcm_t, gcm_p
    elif args.variant == "p_only":
        out_tm, out_pm = ref_tm, gcm_p
    else:
        out_tm, out_pm = gcm_t, ref_pm

    payload = {
        "Tm": out_tm, "Pm": out_pm,
        "Tann": out_tm.mean(axis=0), "P": out_pm.sum(axis=0),
        "land": land, "elev": elevation, "lat": ref_lat, "lon": ref_lon,
    }
    name = f"base_earth_gcm_{args.tag}_{args.variant}_{len(monthly_t)}yr"
    out_dir = REPO / "outputs" / "gcm_base_fields"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.npz"
    np.savez_compressed(out_path, **payload)

    meta = {
        "npz": str(out_path.relative_to(REPO)),
        "source_run": str(run_dir),
        "years_averaged": len(monthly_t),
        "variant": args.variant,
        "land_cells": int(land.sum()),
        "global_mean_tann_c": float(np.average(
            payload["Tann"], weights=np.broadcast_to(
                np.cos(np.radians(ref_lat))[:, None], land.shape))),
        "land_mean_p_mm": float(np.average(
            payload["P"][land.astype(bool)],
            weights=np.broadcast_to(np.cos(np.radians(ref_lat))[:, None], land.shape)[land.astype(bool)])),
        "next_step": (
            "python scripts/evaluate_v11_continuous_oof.py "
            f"--base-npz {out_path.relative_to(REPO).as_posix()} "
            "--buffer-deg 15 --profile deployed --target-mode absolute --fold-count 6"
        ),
        "threshold": {"detailed": 0.49665, "broad": 0.66203,
                      "source": "outputs/v11_continuous_oof_custom_base_base_earth_physics_deterministic_deployed_absolute/summary.json"},
        "reminder": "OOF超過だけでは採用しない。製品レベルの重点地域ゲート全通過が必須（ADOPTION_RULES 2節）",
    }
    (out_dir / f"{name}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
