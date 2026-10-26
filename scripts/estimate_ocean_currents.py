"""風応力から海流の定性構造を推定する — スラブ海洋が捨てた情報の回収（2026-07-24）.

ユーザーの問い（2026-07-24）:
> 海流の考察が必要ですね。海流の考察って自動化出来ませんかねぇ……

**できる。海面の流れは大部分が風で駆動されるから。** ExoPlaSim はスラブ海洋で
海流を解かないが、**風応力（tauu/tauv）は計算している**。ここから古典的な理論式で:

1. **エクマン輸送**: 表層水は風応力の 90°右（北半球）/左（南半球）へ流れる。
   M = (τ × k̂)/(ρf)、すなわち Mx = τy/(ρf), My = −τx/(ρf)
2. **沿岸湧昇指数**: 岸から沖へ向かうエクマン輸送があると、冷たい深層水が湧き上がる
   → 寒流 → 沿岸砂漠（ナミブ・アタカマ・カリフォルニア・カナリア）。
   **アフィン・アシャン砂漠の機構そのもの**（ユーザーの想定を物理式で表す）
3. **エクマン湧昇（外洋）**: w = curl(τ/ρf)/ρ。負（沈降）=亜熱帯環流の暖水核

**惑星ごとに自転速度が違う**ので、コリオリ f = 2Ω sin(φ) の Ω を惑星から取る
（出界は自転1.186日で地球より遅く、f が小さい＝エクマン輸送が大きい）。

出力は「暖流/寒流の傾向」であって流速の絶対値ではない。狭海のような細い水路は
T21/T42 の解像度では表現しきれない（注記する）。

実行:
  wsl ... /opt/gcm/venv/bin/python scripts/estimate_ocean_currents.py \
      --run-dir /opt/gcm/runs/earth_minimal_T42 --label earth --omega-earth
  ...  --run-dir /opt/gcm/runs/shukkai_canon8_... --label canon8   # 出界（自転から Ω）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not ROOT.exists():
    ROOT = Path("/mnt/e/WORKSPACE/derle-climate")
sys.path.insert(0, str(ROOT / "03_gcm_track"))

RHO_WATER = 1025.0        # kg/m^3
OMEGA_EARTH = 7.2921159e-5  # rad/s
SHUKKAI_ROT_DAYS = 1.186241  # 出界の自転周期（地球日）


def coriolis(lat_deg: np.ndarray, omega: float) -> np.ndarray:
    f = 2.0 * omega * np.sin(np.radians(lat_deg))
    # 赤道帯（|lat|<3°）は f≈0 でエクマン理論が破綻するので下限でクリップ
    floor = 2.0 * omega * np.sin(np.radians(3.0))
    return np.where(np.abs(f) < floor, np.sign(f) * floor + (f == 0) * floor, f)


def offshore_normal(land: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """各セルで『陸→海』方向の単位ベクトル（沖向き法線）を返す.

    平滑化した陸率の勾配は陸の増える向きを指すので、その逆が沖向き。
    """
    from scipy.ndimage import gaussian_filter

    land_frac = gaussian_filter(land.astype(float), sigma=1.0, mode=("nearest", "wrap"))
    grad_y, grad_x = np.gradient(land_frac)  # y=緯度（北で増）, x=経度
    nx, ny = -grad_x, -grad_y  # 沖向き（陸が減る向き）
    norm = np.hypot(nx, ny)
    norm = np.where(norm < 1e-9, 1.0, norm)
    return nx / norm, ny / norm


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate ocean current tendencies from wind stress")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--last-years", type=int, default=20)
    parser.add_argument("--omega-earth", action="store_true",
                        help="地球の自転を使う（地球ランの検証用）。既定は出界の自転1.186日")
    args = parser.parse_args()

    from netCDF4 import Dataset
    from score_gcm_earth import regrid_to_1deg, run_outputs

    omega = OMEGA_EARTH if args.omega_earth else OMEGA_EARTH / SHUKKAI_ROT_DAYS

    files = run_outputs(Path(args.run_dir))[-args.last_years:]
    if not files:
        raise SystemExit(f"{args.run_dir} に MOST.*.nc がない")
    taux, tauy, ts = [], [], []
    for path in files:
        with Dataset(path) as ds:
            lat = np.asarray(ds.variables["lat"][:], dtype=float)
            lon = np.asarray(ds.variables["lon"][:], dtype=float)
            taux.append(np.asarray(ds.variables["tauu"][:], dtype=float))
            tauy.append(np.asarray(ds.variables["tauv"][:], dtype=float))
            if "ts" in ds.variables:
                ts.append(np.asarray(ds.variables["ts"][:], dtype=float) - 273.15)
    tx = np.mean(taux, axis=0).mean(axis=0)   # 年平均（12ヶ月→年）（nlat,nlon）
    ty = np.mean(tauy, axis=0).mean(axis=0)
    sst = np.mean(ts, axis=0).mean(axis=0) if ts else None

    # 1°格子へ
    tx1, glat, glon = regrid_to_1deg(tx, lat, lon)
    ty1, _, _ = regrid_to_1deg(ty, lat, lon)
    sst1 = regrid_to_1deg(sst, lat, lon)[0] if sst is not None else None

    # 陸海マスクは出界/地球の1°資産に合わせる
    if args.label.startswith("earth"):
        geo = np.load(ROOT / "data/processed/earth_geography_1deg.npz")
        land = np.asarray(geo["land"]).astype(bool)
    else:
        official = np.load(ROOT / "outputs/v11_shukkai/climate_model_v11.npz")
        land = np.asarray(official["land"]).astype(bool)
    ocean = ~land

    f = coriolis(glat, omega)[:, None] * np.ones_like(tx1)

    # エクマン輸送（体積輸送 m^2/s）: Mx = τy/(ρf), My = −τx/(ρf)
    ekman_x = ty1 / (RHO_WATER * f)
    ekman_y = -tx1 / (RHO_WATER * f)

    # 沿岸湧昇指数 = 沖向きエクマン輸送（正＝湧昇＝寒流傾向）
    nx, ny = offshore_normal(land)
    upwelling = (ekman_x * nx + ekman_y * ny)  # m^2/s
    # 海側の沿岸セルだけを対象にする（陸から2セル以内の海）
    from scipy.ndimage import binary_dilation
    coastal = ocean & binary_dilation(land, iterations=2)
    upwelling_coast = np.where(coastal, upwelling, np.nan)

    # エクマン湧昇（外洋）: w = curl(M) / ... の符号だけ使う（curl τ の符号）
    dty_dx = np.gradient(ty1, axis=1)
    dtx_dy = np.gradient(tx1, axis=0)
    curl_tau = dty_dx - dtx_dy
    ekman_pumping = curl_tau / (RHO_WATER * f)  # 正=湧昇

    # SST残差（帯状平均を除く）: 湧昇域が本当に冷たいかの参照。ただしスラブSSTは
    # 海流を持たないので「湧昇域が既に冷たい」とは限らない（回収すべき信号）
    sst_resid = None
    if sst1 is not None:
        zonal = np.array([np.nanmean(np.where(ocean, sst1, np.nan)[r]) for r in range(sst1.shape[0])])
        sst_resid = sst1 - zonal[:, None]

    out_dir = ROOT / "outputs" / "ocean_currents"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"currents_{args.label}.npz",
        ekman_x=ekman_x, ekman_y=ekman_y, upwelling=upwelling,
        upwelling_coast=upwelling_coast, ekman_pumping=ekman_pumping,
        taux=tx1, tauy=ty1, sst=sst1 if sst1 is not None else np.zeros((0,)),
        sst_resid=sst_resid if sst_resid is not None else np.zeros((0,)),
        land=land, lat=glat, lon=glon, omega=omega,
    )

    # 強い沿岸湧昇域（寒流・沿岸砂漠候補）を列挙
    weights = np.cos(np.radians(glat))[:, None] * np.ones_like(land, dtype=float)
    lat2 = np.broadcast_to(glat[:, None], land.shape)
    lon2 = np.broadcast_to(glon[None, :], land.shape)
    strong = coastal & (upwelling > np.nanpercentile(upwelling_coast, 85))
    zones = []
    from scipy.ndimage import label as cc_label
    comp, n = cc_label(strong)
    for c in range(1, n + 1):
        m = comp == c
        if m.sum() < 3:
            continue
        zones.append({
            "centroid_lat": round(float(np.average(lat2[m], weights=weights[m])), 1),
            "centroid_lon": round(float(np.average(lon2[m], weights=weights[m])), 1),
            "cells": int(m.sum()),
            "mean_upwelling_m2_s": round(float(np.nanmean(upwelling[m])), 3),
            "sst_resid_c": (round(float(np.nanmean(sst_resid[m])), 2)
                            if sst_resid is not None else None),
        })
    zones.sort(key=lambda z: -z["mean_upwelling_m2_s"])

    summary = {
        "status": "diagnostic_wind_driven_currents",
        "label": args.label,
        "omega_rad_s": omega,
        "rotation_note": ("地球の自転" if args.omega_earth
                          else f"出界の自転（{SHUKKAI_ROT_DAYS}地球日）。fが地球より小さい"),
        "method": (
            "風応力→エクマン輸送→沿岸湧昇指数（沖向き輸送=寒流傾向）。"
            "スラブ海洋が捨てた海流の定性構造を風から回収する診断。流速の絶対値ではない"
        ),
        "strong_upwelling_zones_cold_coasts": zones[:20],
        "caveats": [
            "定性的な**向き**のみ（湧昇favorable/沈降favorable）。流速・SSTの絶対値は出さない",
            "**これは風から出した代理指標**。スラブ海洋に深さはなく、実際に冷水が湧くわけではない",
            "**沿岸湧昇には数百km級の幅と深い冷水が要る。真に狭く浅い海峡では成立しない**"
            "（デラドゥア狭海の貫流寒流はこの解像度・この海洋モデルでは判定不能）",
            "単一点の半径平均は遠方セルを拾うので誤る。陸に隣接するセルを方角別に集計すること",
            "赤道帯|lat|<3°はエクマン理論が破綻するのでクリップしている",
            "西岸境界流（暖流）はSverdrup平衡が要るので本スクリプトでは未算出",
        ],
    }
    (out_dir / f"summary_{args.label}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in
                      ("label", "rotation_note", "strong_upwelling_zones_cold_coasts")},
                     ensure_ascii=True, indent=2)[:2500])


if __name__ == "__main__":
    main()
