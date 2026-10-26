"""風応力から風成環流と西岸境界流を推定する — 海底地形なしで湾流を出す（2026-07-24）.

ユーザーの懸念（2026-07-24）:
> スラブじゃない海底地形が必要か……いっそ設定から逆算するか？いやあんまし良くない…
> でも海底地形ってなかなか資料がなくて……地図書きしないといけないかな

**海底地形は要らない。** 気候に効く海流（湾流・黒潮・亜熱帯環流）は**風と海岸線**で決まる。
Sverdrup / Stommel の環流理論は**平らな海底**を仮定して湾流を導く。西岸境界流が極向きに
強まるのは海底地形ではなく **β効果（コリオリが緯度で変わる）と大陸の壁**による。

**これは「気候からの逆算」ではない**（それは循環論法）。風（GCMが計算済み）と海岸線
（地図にある）から**前向きに**導くので、欲しい気候を仮定していない。

## 理論（バロトロピック風成環流）

- Sverdrup 平衡: β·V = curl_z(τ)/ρ   （V=南北の深さ積分質量輸送）
- 流線関数 ψ: ∂ψ/∂x = V。各海盆の**東端から西へ**積分（東端で ψ=0）
- 西岸境界流が循環を閉じる（狭く強い南北流）。ψ の西向き勾配が大きい岸が境界流
- 西岸境界流が極向き（亜熱帯環流の西縁）＝暖流。東岸の赤道向き＝寒流

これで「湾流相当の暖流がどこに出て北をどれだけ暖めうるか」が見える。

実行（地球検証→出界）:
  wsl ... python scripts/estimate_wind_driven_gyres.py --run-dir /opt/gcm/runs/earth_minimal_T42 --label earth --omega-earth
  wsl ... python scripts/estimate_wind_driven_gyres.py --run-dir /opt/gcm/runs/shukkai_canon8_... --label canon8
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

EARTH_RADIUS = 6.371e6      # m（環流は無次元化して符号と相対強度を見るので厳密でなくてよい）
OMEGA_EARTH = 7.2921159e-5
SHUKKAI_ROT_DAYS = 1.186241
RHO = 1025.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Wind-driven gyre / boundary current from wind stress")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--last-years", type=int, default=20)
    parser.add_argument("--omega-earth", action="store_true")
    parser.add_argument("--radius", type=float, default=EARTH_RADIUS,
                        help="惑星半径[m]。出界は1.0489地球半径")
    args = parser.parse_args()

    from netCDF4 import Dataset
    from score_gcm_earth import regrid_to_1deg, run_outputs

    omega = OMEGA_EARTH if args.omega_earth else OMEGA_EARTH / SHUKKAI_ROT_DAYS
    radius = args.radius if args.omega_earth else EARTH_RADIUS * 1.048879429

    files = run_outputs(Path(args.run_dir))[-args.last_years:]
    taux, tauy = [], []
    for path in files:
        with Dataset(path) as ds:
            lat = np.asarray(ds.variables["lat"][:], dtype=float)
            lon = np.asarray(ds.variables["lon"][:], dtype=float)
            taux.append(np.asarray(ds.variables["tauu"][:], dtype=float))
            tauy.append(np.asarray(ds.variables["tauv"][:], dtype=float))
    tx = np.mean(taux, axis=0).mean(axis=0)
    ty = np.mean(tauy, axis=0).mean(axis=0)

    tx1, glat, glon = regrid_to_1deg(tx, lat, lon)
    ty1, _, _ = regrid_to_1deg(ty, lat, lon)

    if args.label.startswith("earth"):
        geo = np.load(ROOT / "data/processed/earth_geography_1deg.npz")
        land = np.asarray(geo["land"]).astype(bool)
    else:
        official = np.load(ROOT / "outputs/v11_shukkai/climate_model_v11.npz")
        land = np.asarray(official["land"]).astype(bool)
    ocean = ~land
    rows, cols = land.shape

    # curl_z(τ) = ∂τy/∂x − ∂τx/∂y （球面。dx は緯度で縮む）
    dlon = np.radians(glon[1] - glon[0])
    dlat = np.radians(glat[1] - glat[0])  # 負（北→南）
    coslat = np.cos(np.radians(glat))[:, None]
    dtauy_dx = np.gradient(ty1, axis=1) / (radius * coslat * dlon)
    dtaux_dy = np.gradient(tx1, axis=0) / (radius * dlat)
    curl_tau = dtauy_dx - dtaux_dy

    beta = 2.0 * omega * np.cos(np.radians(glat))[:, None] / radius  # df/dy
    beta = np.where(np.abs(beta) < 1e-13, 1e-13, beta)

    # Sverdrup 南北輸送 V = curl(τ)/(ρβ)  [m^2/s の質量輸送/ρ ≈ 体積輸送]
    sverdrup_v = curl_tau / (RHO * beta)
    sverdrup_v = np.where(ocean, sverdrup_v, 0.0)

    # 流線関数 ψ: ∂ψ/∂x = V → 各行、海盆の東端から西へ積分（東端 ψ=0）
    # 海盆 = 連続する海セルの run。陸で ψ をリセット
    dx = radius * coslat * dlon  # 各緯度のセル東西幅[m]
    psi = np.zeros_like(sverdrup_v)
    for r in range(rows):
        c = cols - 1
        while c >= 0:
            if land[r, c]:
                c -= 1
                continue
            # この行の海盆（東端 c から西へ連続する海）を探す
            east = c
            west = c
            while west - 1 >= 0 and ocean[r, west - 1]:
                west -= 1
            # 東端で ψ=0、西へ積分: ψ(x) = ψ(x+dx) − V(x)·dx
            acc = 0.0
            for cc in range(east, west - 1, -1):
                acc -= sverdrup_v[r, cc] * dx[r, 0]
                psi[r, cc] = acc
            c = west - 1
    psi = np.where(ocean, psi, np.nan)

    # 西岸境界流の強さ = 各海盆西端での |ψ|（そこで返さねばならない輸送）
    # 岸ごとに: 西岸境界（西側が陸）で ψ が大 → 強い境界流
    boundary = np.full(land.shape, np.nan)
    for r in range(rows):
        for c in range(cols):
            if not ocean[r, c]:
                continue
            west_is_land = (c == 0) or land[r, c - 1]
            east_is_land = (c == cols - 1) or land[r, c + 1]
            if west_is_land:   # 西岸境界流（海の西縁＝大陸の東岸）
                boundary[r, c] = psi[r, c]  # 符号で極向き/赤道向き

    # 西岸境界流の向き: ψ の南北勾配 U=−∂ψ/∂y ではなく、亜熱帯環流(ψ<0 NH)の西縁は極向き
    # 判定は SST への含意で: 極向き西岸境界流 = 暖流。ここでは boundary ψ の符号と半球で分類
    # **符号規約（地球で検証して確定）**: 東端 ψ=0 から西へ ∂ψ/∂x=V を積分すると、
    # NH亜熱帯環流（Sverdrup内部は赤道向き V<0）では西岸境界で ψ>0 になり、
    # その西岸境界流は極向き＝暖流（メキシコ湾流・黒潮）。SHは符号反転。
    # → 極向き暖流 = (ψ>0 かつ北半球) または (ψ<0 かつ南半球)
    lat2 = np.broadcast_to(glat[:, None], land.shape)
    lon2 = np.broadcast_to(glon[None, :], land.shape)
    weights = np.abs(coslat) * np.ones_like(land, dtype=float)

    def is_poleward_warm(psi_val, la):
        return (psi_val > 0 and la > 0) or (psi_val < 0 and la < 0)

    # 出界/地球の主要西岸境界流をクラスタで列挙
    from scipy.ndimage import label as cc_label
    strength = np.abs(np.where(np.isnan(boundary), 0.0, boundary))
    thr = np.nanpercentile(strength[strength > 0], 80) if (strength > 0).any() else 0.0
    strong = strength > thr
    comp, n = cc_label(strong)
    wbc = []
    for k in range(1, n + 1):
        m = comp == k
        if m.sum() < 2:
            continue
        la = float(np.average(lat2[m], weights=weights[m]))
        lo = float(np.average(lon2[m], weights=weights[m]))
        psi_mean = float(np.nanmean(boundary[m]))
        poleward = is_poleward_warm(psi_mean, la)
        wbc.append({"centroid_lat": round(la, 1), "centroid_lon": round(lo, 1),
                    "cells": int(m.sum()), "psi": round(psi_mean, 3),
                    "type": "暖流（極向き西岸境界流）" if poleward else "寒流（赤道向き）"})
    wbc.sort(key=lambda z: -abs(z["psi"]))

    out_dir = ROOT / "outputs" / "ocean_currents"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"gyres_{args.label}.npz",
                        psi=psi, sverdrup_v=sverdrup_v, curl_tau=curl_tau,
                        boundary=boundary, land=land, lat=glat, lon=glon)
    summary = {
        "status": "diagnostic_wind_driven_gyres_flat_bottom",
        "label": args.label,
        "method": (
            "Sverdrup平衡（平らな海底）で風成環流の流線関数を東端から積分。"
            "西岸境界流＝湾流相当。海底地形は不要（β効果と海岸線で決まる）。"
            "気候からの逆算ではなく風＋海岸線からの前向き導出"
        ),
        "western_boundary_currents": wbc[:15],
        "caveats": [
            "バロトロピック・平底の第0近似。流路の細部・熱塩循環は含まない",
            "T21/T42の風なので境界流の幅は解像されない（存在と向きのみ）",
            "熱輸送の絶対値は出さない（環流の存在・暖寒の別まで）",
            "これでも狭海の貫流は疑わしい（海盆積分が狭水路で破綻しうる）",
        ],
    }
    (out_dir / f"gyres_{args.label}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"label": args.label, "western_boundary_currents": wbc[:12]},
                     ensure_ascii=True, indent=2)[:2600])


if __name__ == "__main__":
    main()
