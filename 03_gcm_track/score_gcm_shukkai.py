"""出界GCMランの診断採点 — 帯状構造・地域別組成・ML公式図との突き合わせ（2026-07-23）.

**位置づけ: 診断であって公式図ではない。** GCMは地球検証で分類図としては不採用が
確定している（`03_gcm_track/ADOPTION_RULES.md` 条件3・恒久）。ここで出すのは:

- 全球平衡量（平均気温・陸平均降水・海氷率）— flux逆算と設定検証（690mmは検証量）
- 帯状気温構造 — 係争帯（高緯度の冷帯/寒帯）へ「実物理の8°C・傾斜19.5°惑星は
  どちら側か」という独立証言を足す
- ITCZ・ストームトラックの位置 — 経度方向の降水構造（③が狙った律速）
- 地域別（ルティア/デーレ/ウィル/シャンテリャ）の大分類組成 — ML公式図と比較
- **デラドゥア圏は対象外**（スラブ海洋は海流を持たない。事前確定済み）

割引規則（ADOPTION_RULES 5節）: WBC下流型の場所は寒側に最大1-2大分類ズレうる。
出界は海氷が多く氷アルベドが強いので、Earthでの誤差量は**下限**として読む。

実行（WSL側。netCDF4 と /opt/gcm/runs が要る）:
  wsl -d Ubuntu-24.04 -e /opt/gcm/venv/bin/python \
      /mnt/e/WORKSPACE/derle-climate/03_gcm_track/score_gcm_shukkai.py \
      --run-dir /opt/gcm/runs/shukkai_flux1450_T21 --last-years 20 --label flux1450_T21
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

MM_PER_M = 1000.0
TARGET_GLOBAL_MEAN_C = 8.0
TARGET_LAND_PRECIP_MM = 690.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnostic scoring of a Shukkai GCM run")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--last-years", type=int, default=20)
    parser.add_argument("--label", required=True)
    parser.add_argument("--scenario", default="rift_trench",
                        help="比較するML公式図のシナリオ（公式表記は rift_trench）")
    args = parser.parse_args()

    from netCDF4 import Dataset
    from matplotlib.path import Path as MplPath

    from run_calendar import earth_year_scale, read_days_per_year, run_seconds_per_year
    from score_gcm_earth import harmonic_peak_month, regrid_to_1deg, run_outputs
    from shukkai_climate.emulator_v11 import classify_koppen
    from shukkai_climate.evaluation import BROAD_CODES, area_weights, map_broad

    run_dir = Path(args.run_dir)
    files = run_outputs(run_dir)[-args.last_years:]
    if not files:
        raise SystemExit(f"{run_dir} に MOST.*.nc がない")

    # **暦はランごとに違う**（出界正典は480日／地球型は360日）。定数を焼き込まない
    days_per_year = read_days_per_year(run_dir)
    seconds_per_year = run_seconds_per_year(run_dir)
    p_to_earth_year = earth_year_scale(run_dir)

    monthly_t, monthly_p, monthly_ice = [], [], []
    # 水収支用（トルエ大湖の可否判定に使う。evap=蒸発, mrro=表面流出。ともに m/s）
    monthly_evap, monthly_runoff = [], []
    gcm_lsm_raw = None  # GCM自身の陸海マスク（ML図の1°マスクとは別物。混ぜると海が陸に混入する）
    # 創発量（**適合させてはならない**。原典のアルベド0.29348・温室強度1.2と並べて
    # 「モデルが自分で出した値」として報告するだけ）
    toa_up_sw, toa_dn_sw, toa_up_lw = [], [], []
    for path in files:
        with Dataset(path) as ds:
            lat = np.asarray(ds.variables["lat"][:], dtype=float)
            lon = np.asarray(ds.variables["lon"][:], dtype=float)
            t = np.asarray(ds.variables["tas"][:], dtype=float) - 273.15
            p = np.asarray(ds.variables["pr"][:], dtype=float) * seconds_per_year * MM_PER_M / 12.0
            if t.shape[0] != 12:
                continue
            monthly_t.append(t)
            monthly_p.append(p)
            for key, sink in (("evap", monthly_evap), ("mrro", monthly_runoff)):
                if key in ds.variables:
                    # PlaSim は地表から出る流束を**負**で格納する（蒸発も流出も）。
                    # 水収支では「失われる量」を正で扱いたいので絶対値にする
                    sink.append(np.abs(np.asarray(ds.variables[key][:], dtype=float))
                                * seconds_per_year * MM_PER_M / 12.0)
            for ice_key in ("sic", "ci"):
                if ice_key in ds.variables:
                    monthly_ice.append(np.asarray(ds.variables[ice_key][:], dtype=float))
                    break
            # rsut=大気上端の外向き短波、rst=大気上端の正味短波（入射−反射）
            # → 入射 = rst + rsut、惑星アルベド = rsut / 入射
            if "rsut" in ds.variables and "rst" in ds.variables:
                toa_up_sw.append(np.asarray(ds.variables["rsut"][:], dtype=float))
                toa_dn_sw.append(np.asarray(ds.variables["rst"][:], dtype=float))
            if "rlut" in ds.variables:
                toa_up_lw.append(np.asarray(ds.variables["rlut"][:], dtype=float))
            if gcm_lsm_raw is None and "lsm" in ds.variables:
                field = np.asarray(ds.variables["lsm"][:], dtype=float)
                gcm_lsm_raw = field.mean(axis=0) if field.ndim == 3 else field
    if not monthly_t:
        raise SystemExit("12ヶ月出力が見つからない")

    clim_t = np.mean(monthly_t, axis=0)   # (12, nlat, nlon) ガウス格子
    clim_p = np.mean(monthly_p, axis=0)
    clim_ice = np.mean(monthly_ice, axis=0) if monthly_ice else None

    gcm_t, _, _ = regrid_to_1deg(clim_t, lat, lon)
    gcm_p, lat1d, lon1d = regrid_to_1deg(clim_p, lat, lon)
    gcm_p = np.maximum(gcm_p, 0.0)
    gcm_evap = gcm_runoff = None
    if monthly_evap:
        gcm_evap, _, _ = regrid_to_1deg(np.mean(monthly_evap, axis=0), lat, lon)
    if monthly_runoff:
        gcm_runoff, _, _ = regrid_to_1deg(np.mean(monthly_runoff, axis=0), lat, lon)
    gcm_lsm = None
    if gcm_lsm_raw is not None:
        gcm_lsm, _, _ = regrid_to_1deg(gcm_lsm_raw[None, :, :], lat, lon)
        gcm_lsm = np.clip(gcm_lsm[0], 0.0, 1.0)
    gcm_ice = None
    if clim_ice is not None:
        gcm_ice, _, _ = regrid_to_1deg(clim_ice, lat, lon)
        gcm_ice = np.clip(gcm_ice, 0.0, 1.0)

    # 出界の1°地理・ML公式図（rift_trench）
    official = np.load(REPO / "outputs" / "v11_shukkai" / "climate_model_v11.npz")
    land = np.asarray(official["land"]).astype(bool)
    elevation = np.asarray(official["elev"], dtype=float)
    ref_lat = np.asarray(official["lat"], dtype=float)
    ref_lon = np.asarray(official["lon"], dtype=float)
    ml_k = np.asarray(official[f"K_{args.scenario}"]).astype(np.int16)
    ml_tm = np.asarray(official[f"Tm_{args.scenario}"], dtype=float)
    deladua = np.asarray(official[f"deladua_sea_{args.scenario}"]).astype(bool)
    if not np.allclose(ref_lat, lat1d) or not np.allclose(ref_lon, lon1d):
        raise SystemExit("再格子化した緯度経度がML公式図の1°格子と一致しない")

    weights = area_weights(ref_lat, ref_lon.size)

    # 分類器はEarth校正と同一パラメータ（配備と揃える。教科書Köppenは使わない）
    cls_cfg = json.loads((REPO / "config" / "v11_earth.json").read_text(encoding="utf-8"))["classifier"]
    # **Köppen は地球年で較正された経験式**（乾燥閾値は年降水を T の1次関数と比べる）。
    # 出界の1年は地球の1.31倍なので、降水を**地球年あたりの率**へ正規化してから当てる。
    # 気温には年長依存がないのでそのまま。地球型暦のランでは係数がほぼ1で無害。
    gcm_p_earth_year = gcm_p * p_to_earth_year
    gcm_k = classify_koppen(
        gcm_t, gcm_p_earth_year, elevation, land, ref_lat,
        c_boundary_c=float(cls_cfg["c_boundary_c"]),
        highland_min_m=float(cls_cfg["highland_min_m"]),
        tropical_monthly=True,
        dry_threshold_scale=float(cls_cfg["dry_threshold_scale"]),
        desert_fraction=float(cls_cfg["desert_fraction"]),
    )

    # --- 全球平衡量（8°Cは flux逆算後は入力拘束。690mmは検証量のまま） ---
    w2 = np.broadcast_to(np.cos(np.radians(ref_lat))[:, None], land.shape)
    global_t = float(np.average(gcm_t.mean(axis=0), weights=w2))
    land_p = float(np.average(gcm_p.sum(axis=0)[land], weights=w2[land]))
    ice_frac = float(np.average(gcm_ice.mean(axis=0), weights=w2)) if gcm_ice is not None else None
    ice_seasonal = None
    if gcm_ice is not None:
        by_month = [float(np.average(gcm_ice[m], weights=w2)) for m in range(12)]
        ice_seasonal = {"min": min(by_month), "max": max(by_month),
                        "min_month_0based": int(np.argmin(by_month)),
                        "max_month_0based": int(np.argmax(by_month))}

    # --- 創発量: 惑星アルベドと温室効果（原典値と並べるだけ。適合させない） ---
    emergent: dict[str, object] = {}
    if toa_up_sw and toa_dn_sw:
        # PlaSim は上向き放射を**負**で格納する（rsut も rlut も）。絶対値で扱う
        up = np.abs(np.mean(toa_up_sw, axis=0).mean(axis=0))
        net = np.mean(toa_dn_sw, axis=0).mean(axis=0)
        w_gauss = np.cos(np.radians(lat))[:, None] * np.ones_like(up)
        up_mean = float(np.average(up, weights=w_gauss))
        net_mean = float(np.average(net, weights=w_gauss))
        incoming = net_mean + up_mean
        if incoming > 0:
            emergent["planetary_albedo"] = up_mean / incoming
            emergent["worldsmith_albedo"] = 0.29348
        emergent["toa_net_sw_w_m2"] = net_mean
    if toa_up_lw:
        olr = float(np.average(
            np.abs(np.mean(toa_up_lw, axis=0).mean(axis=0)),
            weights=np.cos(np.radians(lat))[:, None] * np.ones((lat.size, lon.size))))
        emergent["olr_w_m2"] = olr
        # 実効放射温度と地表温度の差 = 実現した温室効果
        sigma = 5.670374419e-8
        emergent["t_effective_k"] = float((olr / sigma) ** 0.25)
        # 実現した温室効果 = 地表気温 − 実効放射温度（地球は 288−255 = 33 K）
        emergent["greenhouse_delta_k"] = (global_t + 273.15) - emergent["t_effective_k"]
        emergent["worldsmith_greenhouse_strength_earth"] = 1.2
        emergent["earth_greenhouse_delta_k_reference"] = 33.0
    emergent["do_not_fit"] = (
        "アルベドも温室効果も気候の**結果**であって入力ではない。"
        "原典値に合わせにいくことは禁止（創発量への適合）。並べて報告するだけ"
    )

    # --- 帯状構造（陸のみ・面積重み） ---
    zonal = []
    for lo in range(-90, 90, 10):
        band = land & (np.broadcast_to(ref_lat[:, None], land.shape) >= lo) \
                    & (np.broadcast_to(ref_lat[:, None], land.shape) < lo + 10)
        if not band.any():
            continue
        zonal.append({
            "lat_band": [lo, lo + 10],
            "gcm_t_ann_c": float(np.average(gcm_t.mean(axis=0)[band], weights=w2[band])),
            "ml_t_ann_c": float(np.average(ml_tm.mean(axis=0)[band], weights=w2[band])),
            "gcm_p_ann_mm": float(np.average(gcm_p.sum(axis=0)[band], weights=w2[band])),
        })

    # --- ITCZ: 月別の帯状平均降水の最大緯度（海陸込み） ---
    itcz = []
    zonal_p = gcm_p.mean(axis=2)  # (12, nlat)
    for month in range(12):
        itcz.append(float(ref_lat[int(np.argmax(zonal_p[month]))]))

    # --- ハドレー端の代理指標（事前登録 PREREGISTRATION_WORLDSMITH_PARAMS 2-a） ---
    # 帯状平均の年降水が赤道最大値から最小へ落ちる緯度（＝亜熱帯乾燥帯の中心）を
    # 半球ごとに取る。自転が遅い惑星ではこれが極側へ移動するはず。
    annual_zonal_p = gcm_p.sum(axis=0).mean(axis=1)
    subtropical_dry = {}
    for hemi, sel in (("north", ref_lat > 0), ("south", ref_lat < 0)):
        band = sel & (np.abs(ref_lat) <= 60.0)
        if band.sum() == 0:
            continue
        lats = ref_lat[band]
        values = annual_zonal_p[band]
        subtropical_dry[hemi] = {
            "driest_lat": float(lats[int(np.argmin(values))]),
            "driest_zonal_p_mm": float(values.min()),
        }

    # --- 地域別（config規約の領域定義） ---
    regions_cfg = json.loads((REPO / "config" / "v11_shukkai.json").read_text(encoding="utf-8"))["regions"]
    lat2 = np.broadcast_to(ref_lat[:, None], land.shape)
    lon2 = np.broadcast_to(ref_lon[None, :], land.shape)

    def ellipse(spec):
        cx, cy, sl, sh = spec
        return land & (((lon2 - cx) / sl) ** 2 + ((lat2 - cy) / sh) ** 2 <= 1.0)

    poly = MplPath(np.asarray(regions_cfg["will_vertices"], dtype=float))
    masks = {
        "will": land & poly.contains_points(
            np.column_stack([lon2.ravel(), lat2.ravel()])).reshape(land.shape),
        "derle": ellipse(regions_cfg["derle"]),
        "rutia": ellipse(regions_cfg["rutia"]),
        "shanteriya": ellipse(regions_cfg["shanteriya"]),
    }

    gcm_broad = map_broad(gcm_k)
    ml_broad = map_broad(ml_k)

    def broad_comp(broad_field, mask):
        total = float(weights[mask].sum())
        if total <= 0:
            return {}
        return {c: round(float(weights[mask & (broad_field == i)].sum() / total * 100.0), 1)
                for i, c in enumerate(BROAD_CODES)}

    region_report = {}
    for name, mask in masks.items():
        peak_cont, peak_idx, amp, _ = harmonic_peak_month(gcm_p, mask, weights)
        region_report[name] = {
            "gcm_broad_pct": broad_comp(gcm_broad, mask),
            "ml_broad_pct": broad_comp(ml_broad, mask),
            "gcm_t_ann_c": float(np.average(gcm_t.mean(axis=0)[mask], weights=weights[mask])),
            "ml_t_ann_c": float(np.average(ml_tm.mean(axis=0)[mask], weights=weights[mask])),
            "gcm_p_ann_mm": float(np.average(gcm_p.sum(axis=0)[mask], weights=weights[mask])),
            "gcm_precip_peak_month_harmonic": round(peak_cont, 2),
            "gcm_precip_annual_amplitude_ratio": round(amp, 3),
        }

    # --- ML公式図との一致（デラドゥア圏を除く陸。参考値 — GCM図は公式ではない） ---
    comparable = land & ~deladua
    agree_broad = float(weights[comparable & (gcm_broad == ml_broad)].sum()
                        / weights[comparable].sum() * 100.0)

    out_dir = REPO / "outputs" / "gcm_shukkai_runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"climate_gcm_{args.label}.npz",
        Tm=gcm_t, Pm=gcm_p, K=gcm_k, land=land, elev=elevation,
        lat=ref_lat, lon=ref_lon,
        seaice_monthly=gcm_ice if gcm_ice is not None else np.zeros((0,)),
        Em=gcm_evap if gcm_evap is not None else np.zeros((0,)),
        Rm=gcm_runoff if gcm_runoff is not None else np.zeros((0,)),
        gcm_land_fraction=gcm_lsm if gcm_lsm is not None else np.zeros((0,)),
        days_per_year=days_per_year,
    )
    summary = {
        "status": "diagnostic_not_official",
        "label": args.label,
        "source_run": str(run_dir),
        "years_averaged": len(monthly_t),
        "ml_scenario": args.scenario,
        "calendar": {
            "days_per_year": days_per_year,
            "seconds_per_year": seconds_per_year,
            "canonical_year_earth_days": 479.7848206,
            "koppen_precip_normalized_to_earth_year_by": p_to_earth_year,
            "note": "暦はランのnamelistから読む。定数を焼き込むと物差しから地球が漏れる",
        },
        "global": {
            "mean_t_c": global_t,
            "land_mean_p_mm_per_planet_year": land_p,
            "land_mean_p_mm_per_earth_year": land_p * p_to_earth_year,
            "seaice_annual_mean_frac": ice_frac,
            "seaice_seasonal": ice_seasonal,
            "targets": {
                "global_mean_c": TARGET_GLOBAL_MEAN_C,
                "land_precip_mm_is_verification_not_input": TARGET_LAND_PRECIP_MM,
                "land_precip_year_basis_UNRESOLVED": (
                    "ロアの690mmが『出界の1年あたり』か『地球1年あたり』か未確定。"
                    "1.31倍違うので両方を併記する。ユーザー確認事項"
                ),
            },
            "accounting": (
                "8.0°Cは観測ではなく、WorldSmithが地球287Kに較正した0次元グレイ模型"
                "（Calculations!C127-C135）で出したモデル出力。よってこの比較は"
                "『検証』ではなく**独立モデル間の整合検査**である。"
                "温室効果の強さ1.2はGCMに気体在庫として渡せない（CO2 400ppmは温室1.0相当）"
                "ため、GCMは8°Cより2〜5K寒く出ると事前予測している"
                "（03_gcm_track/PREREGISTRATION_WORLDSMITH_PARAMS.md）"
            ),
        },
        "emergent_not_inputs": emergent,
        "zonal_land": zonal,
        "itcz_lat_by_month": itcz,
        "subtropical_dry_belt": subtropical_dry,
        "regions": region_report,
        "broad_agreement_with_ml_pct_excl_deladua": agree_broad,
        "deladua_note": "デラドゥア圏はGCMの判定対象外（スラブ海洋に海流がない。事前確定）",
    }
    (out_dir / f"score_{args.label}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("zonal_land",)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
