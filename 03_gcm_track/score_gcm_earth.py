"""GCM地球ランの採点 — 既存モデルと同じ物差しで測る（2026-07-21）.

独立レビュー（2026-07-21）の設計に従い、素朴な「一致率を出すだけ」を避ける:

1. **分類器を揃える**: 配備と同一パラメータの classify_koppen（config/v11_earth.json）
2. **格子を揃える**: GCM T21 → 1°へ再格子化し、既存評価と同じ有効陸セル・cos(lat)重み
3. **解像度の天井を測る**: 観測T/Pを同じ T21 に落として1°へ戻し、同手順で採点。
   これが「T21のどんなモデルでも超えられない上限」。**GCMの点は天井の何%かで読む**
4. **ノイズ床を測る**: 評価期間を前半/後半に割って互いの一致率を出す。Köppen境界は
   階段関数なので内部変動で面積構成が振れる。**この床より小さい差を有意と呼ばない**
5. **経度構造を主指標にする**: 帯平均を除いた残差場 T'/P' の空間相関、降水位相誤差
   （既存と同定義なので類似地系0.47月・ML配備系0.076月と直接比較できる）
6. **重点地域ゲート**: 事前登録した地域判定（全球%が良くてもゲート落ちは不採用）

単位の注意: pyburn の `pr` は **m/s**、暦は **360日**（mm/年 = ×86400×360×1000）。

実行（WSL側）:
  /opt/gcm/venv/bin/python 03_gcm_track/score_gcm_earth.py --run-dir /opt/gcm/runs/earth_minimal
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/mnt/e/WORKSPACE/derle-climate")
if not REPO.exists():  # Windows から実行された場合
    REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_calendar import run_seconds_per_year  # noqa: E402 — パス設定後に読む

# 暦は**ランごとに違う**（出界正典480日 / 地球型360日）。この定数は
# 「namelistが読めなかった場合の従来既定」に降格した。実値は run_calendar から取る
# （2026-07-23: ExoPlaSimがrotationperiodに応じてN_DAYS_PER_YEARを黙って書き換える罠）。
DEFAULT_DAYS_PER_YEAR = 360.0
SECONDS_PER_YEAR = 86400.0 * DEFAULT_DAYS_PER_YEAR
MM_PER_M = 1000.0

# 重点地域ゲート（**GCM出力を見る前に**確定させたもの。config/earth_analog_regions.json 準拠）
# box = [lon_min, lon_max, lat_min, lat_max], expect = 期待する大分類
REGION_GATES = [
    {"name": "サハラ", "box": [-5.0, 25.0, 20.0, 28.0], "expect": "B"},
    {"name": "アラビア半島", "box": [40.0, 55.0, 15.0, 27.0], "expect": "B"},
    {"name": "アマゾン盆地", "box": [-70.0, -55.0, -8.0, 0.0], "expect": "A"},
    {"name": "コンゴ盆地", "box": [15.0, 28.0, -4.0, 3.0], "expect": "A"},
    {"name": "インドネシア多島海", "box": [100.0, 135.0, -6.0, 5.0], "expect": "A"},
    {"name": "西欧低地", "box": [0.0, 12.0, 45.0, 53.0], "expect": "C"},
    {"name": "シベリア内陸", "box": [80.0, 120.0, 55.0, 65.0], "expect": "D"},
    {"name": "南極内陸", "box": [-180.0, 180.0, -85.0, -72.0], "expect": "E"},
    {"name": "グリーンランド", "box": [-45.0, -25.0, 68.0, 80.0], "expect": "E"},
]
# 経度構造ゲート（③の存在理由。ここを落としたら全球%が何でも不採用）
PHASE_GATES = [
    {"name": "インドモンスーン（夏雨）", "box": [72.0, 86.0, 12.0, 26.0], "peak_month_range": [5, 8]},
    {"name": "カリフォルニア（冬雨）", "box": [-123.0, -118.0, 34.0, 40.0], "peak_month_range": [10, 2]},
    {"name": "地中海（冬雨）", "box": [5.0, 25.0, 36.0, 43.0], "peak_month_range": [10, 2]},
    {"name": "ケープ地方（冬雨）", "box": [17.0, 24.0, -35.0, -31.0], "peak_month_range": [4, 8]},
    {"name": "豪州南西（冬雨）", "box": [114.0, 122.0, -35.0, -29.0], "peak_month_range": [4, 8]},
]
CONTRAST_GATE = {
    "name": "パタゴニア東西コントラスト",
    "wet_box": [-75.0, -71.5, -50.0, -41.0],   # チリ南部（多雨）
    "dry_box": [-70.0, -66.0, -50.0, -41.0],   # パタゴニア東岸（乾燥）
    "min_ratio": 2.0,
}


def run_outputs(run_dir: Path) -> list[Path]:
    """ランの年次出力を**時系列順**で返す.

    **名前順で並べてはいけない**（2026-07-21に踏んだ）。`--resume` で再開すると
    ExoPlaSim は出力番号を 00000 から振り直すため、ディレクトリ内には
    「新しい年（小さい番号）」と「古い年（大きい番号）」が混在する。
    名前順に取ると `[-N:]` が**古い年**を拾って採点が静かに間違う。
    更新時刻順なら通常ランでも再開ランでも正しい年代順になる。
    """
    return sorted(Path(run_dir).glob("MOST.*.nc"), key=lambda p: p.stat().st_mtime)


def box_mask(box, lat2d, lon2d):
    lon_min, lon_max, lat_min, lat_max = box
    return (lon2d >= lon_min) & (lon2d <= lon_max) & (lat2d >= lat_min) & (lat2d <= lat_max)


def regrid_to_1deg(field, src_lat, src_lon):
    """ガウス格子(T21等) → 1°等間隔格子。緯度経度とも線形内挿."""
    target_lat = np.arange(89.5, -90.0, -1.0)
    target_lon = np.arange(-179.5, 180.0, 1.0)
    src_lon_sorted = np.mod(src_lon, 360.0)
    order = np.argsort(src_lon_sorted)
    stack = field[..., order]
    lon_query = np.mod(target_lon, 360.0)
    out_lon = np.empty(field.shape[:-1] + (target_lon.size,), dtype=float)
    for index in np.ndindex(field.shape[:-1]):
        out_lon[index] = np.interp(lon_query, src_lon_sorted[order], stack[index], period=360.0)
    ascending = src_lat[::-1]
    out = np.empty(field.shape[:-2] + (target_lat.size, target_lon.size), dtype=float)
    for index in np.ndindex(field.shape[:-2]):
        column = out_lon[index][::-1, :]
        for col in range(target_lon.size):
            out[index][:, col] = np.interp(target_lat[::-1], ascending, column[:, col])[::-1]
    return out, target_lat, target_lon


def coarsen_to_gaussian_and_back(field, target_lat_count, valid_mask):
    """観測を T21 相当へ粗視化してから 1°へ戻す（解像度の天井を測るため）.

    **重要**: 観測場は海上が NaN。素朴に zoom すると NaN が隣接陸セルへ伝播し、
    その後 nan_to_num で 0°C になって沿岸を壊す（2026-07-21に実際に踏んだ）。
    マスク重み付きで粗視化する: (値×マスク) と マスク を別々に粗視化して割る。
    """
    from scipy.ndimage import zoom

    factor_lat = target_lat_count / field.shape[-2]
    factor_lon = (target_lat_count * 2) / field.shape[-1]
    zoom_in = (1,) * (field.ndim - 2) + (factor_lat, factor_lon)
    zoom_out = (1,) * (field.ndim - 2) + (1 / factor_lat, 1 / factor_lon)

    mask = np.broadcast_to(valid_mask, field.shape).astype(float)
    filled = np.where(np.isfinite(field) & (mask > 0), field, 0.0)
    coarse_value = zoom(filled, zoom_in, order=1)
    coarse_mask = zoom(mask, zoom_in, order=1)
    coarse = np.divide(coarse_value, coarse_mask,
                       out=np.zeros_like(coarse_value), where=coarse_mask > 1e-6)

    back_value = zoom(coarse * (coarse_mask > 1e-6), zoom_out, order=1)
    back_mask = zoom((coarse_mask > 1e-6).astype(float), zoom_out, order=1)
    back = np.divide(back_value, back_mask, out=np.zeros_like(back_value), where=back_mask > 1e-6)
    return back[..., : field.shape[-2], : field.shape[-1]]


def peak_month(monthly_precip, mask, weights):
    """面積重み平均の月別降水の最大月（0-11）."""
    series = np.array([
        float(np.average(monthly_precip[month][mask], weights=weights[mask]))
        for month in range(12)
    ])
    return int(series.argmax()), series


def harmonic_peak_month(monthly_precip, mask, weights):
    """第1年周調和の位相から最大雨月を推定する（0〜12の連続値と月インデックス）.

    argmax月は窓の取り方・平衡状態に敏感すぎることが実測で判明した
    （同一構成でも暖スタート0/5 vs 冷スタート4/5。`reports/GCM_TRACK_2026-07-21.md`）。
    年周期の正弦成分の位相は系列全体を使うため、単月のノイズで飛ばない。

    返り値: (連続ピーク位置 0〜12, 月インデックス 0-11, 振幅比 amp1/mean, 月別系列)
    振幅比が小さい（≲0.1）場合は年周期性自体が弱く、位相判定は信頼できない。
    """
    series = np.array([
        float(np.average(monthly_precip[month][mask], weights=weights[mask]))
        for month in range(12)
    ])
    angles = 2.0 * np.pi * (np.arange(12) + 0.5) / 12.0  # 月中心
    cos_part = float((series * np.cos(angles)).sum())
    sin_part = float((series * np.sin(angles)).sum())
    phase = np.arctan2(sin_part, cos_part) % (2.0 * np.pi)
    peak_continuous = float(phase * 12.0 / (2.0 * np.pi))
    month_index = int(peak_continuous) % 12
    mean = float(series.mean())
    amplitude_ratio = float(2.0 * np.hypot(cos_part, sin_part) / 12.0 / max(mean, 1e-9))
    return peak_continuous, month_index, amplitude_ratio, series


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a GCM Earth run against observations")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--last-years", type=int, default=30, help="末尾何年を気候値にするか")
    parser.add_argument("--label", default=None)
    args = parser.parse_args()

    from netCDF4 import Dataset
    from PIL import Image

    from shukkai_climate.emulator_v11 import classify_koppen
    from shukkai_climate.evaluation import (
        BROAD_CODES, MODEL_CODES, area_weights, classification_metrics,
        map_broad, map_observed, weighted_confusion,
    )

    run_dir = Path(args.run_dir)
    label = args.label or run_dir.name
    files = run_outputs(run_dir)
    seconds_per_year = run_seconds_per_year(run_dir, DEFAULT_DAYS_PER_YEAR)
    if not files:
        raise SystemExit(f"{run_dir} に MOST.*.nc がない")
    files = files[-args.last_years:]

    monthly_t, monthly_p = [], []
    for path in files:
        with Dataset(path) as ds:
            lat = np.asarray(ds.variables["lat"][:], dtype=float)
            lon = np.asarray(ds.variables["lon"][:], dtype=float)
            tas = np.asarray(ds.variables["tas"][:], dtype=float) - 273.15
            pr = np.asarray(ds.variables["pr"][:], dtype=float) * seconds_per_year * MM_PER_M / 12.0
            if tas.shape[0] != 12:
                continue
            monthly_t.append(tas)
            monthly_p.append(pr)
    if not monthly_t:
        raise SystemExit("12ヶ月出力が見つからない（writefrequency の設定を確認）")

    gcm_t = np.mean(monthly_t, axis=0)
    gcm_p = np.mean(monthly_p, axis=0)
    half = max(len(monthly_t) // 2, 1)
    first_t, first_p = np.mean(monthly_t[:half], axis=0), np.mean(monthly_p[:half], axis=0)
    second_t, second_p = np.mean(monthly_t[half:], axis=0), np.mean(monthly_p[half:], axis=0)

    gcm_t_1deg, lat1d, lon1d = regrid_to_1deg(gcm_t, lat, lon)
    gcm_p_1deg, _, _ = regrid_to_1deg(gcm_p, lat, lon)
    first_t_1deg, _, _ = regrid_to_1deg(first_t, lat, lon)
    first_p_1deg, _, _ = regrid_to_1deg(first_p, lat, lon)
    second_t_1deg, _, _ = regrid_to_1deg(second_t, lat, lon)
    second_p_1deg, _, _ = regrid_to_1deg(second_p, lat, lon)

    from netCDF4 import Dataset as NC
    with NC(REPO / "data" / "processed" / "koppen_climate_1991_2020_1deg.nc") as climate:
        obs_p = np.asarray(climate.variables["precipitation"][:].filled(np.nan), dtype=float)
        obs_t = np.asarray(climate.variables["air_temperature"][:].filled(np.nan), dtype=float)
    observed = map_observed(np.asarray(
        Image.open(REPO / "data" / "processed" / "koppen_geiger_1991_2020_1deg.tif"), dtype=np.uint8))

    with np.load(REPO / "data" / "processed" / "earth_geography_1deg.npz") as z:
        land = np.asarray(z["land"]).astype(bool)
        elevation = np.asarray(z["elev"], dtype=float)

    weights = area_weights(lat1d, lon1d.size)
    valid = land & (observed >= 0) & np.all(np.isfinite(obs_t), axis=0) & np.all(np.isfinite(obs_p), axis=0)
    lat2d = np.broadcast_to(lat1d[:, None], land.shape)
    lon2d = np.broadcast_to(lon1d[None, :], land.shape)

    cfg = json.loads((REPO / "config" / "v11_earth.json").read_text(encoding="utf-8"))["classifier"]
    cls_kwargs = {
        "c_boundary_c": float(cfg["c_boundary_c"]), "highland_min_m": float(cfg["highland_min_m"]),
        "tropical_monthly": True, "dry_threshold_scale": float(cfg["dry_threshold_scale"]),
        "desert_fraction": float(cfg["desert_fraction"]),
    }

    def score(t_field, p_field, mask=None):
        predicted = classify_koppen(t_field, np.maximum(p_field, 0.0), elevation, land, lat1d, **cls_kwargs)
        use = (valid if mask is None else mask) & (predicted >= 0)
        detailed = classification_metrics(
            weighted_confusion(observed, predicted, use, weights, len(MODEL_CODES)))["accuracy"]
        broad = classification_metrics(
            weighted_confusion(map_broad(observed), map_broad(predicted), use, weights, len(BROAD_CODES)))["accuracy"]
        return float(detailed), float(broad), predicted

    gcm_detailed, gcm_broad, gcm_class = score(gcm_t_1deg, gcm_p_1deg)

    # 分類器の天井: **観測T/Pをそのまま**分類器に通して観測Köppen図と比べる。
    # 規則ベース分類器が完璧な入力から Beck図をどこまで再現できるかの上限で、
    # このフレームワーク全体の天井。解像度の天井はこれと比べて読む。
    classifier_detailed, classifier_broad, _ = score(np.nan_to_num(obs_t), np.nan_to_num(obs_p))

    # 解像度の天井: 観測を T21 相当に粗視化して戻し、同じ分類器で採点
    ceil_t = coarsen_to_gaussian_and_back(obs_t, lat.size, valid)
    ceil_p = coarsen_to_gaussian_and_back(obs_p, lat.size, valid)
    ceiling_detailed, ceiling_broad, _ = score(ceil_t, ceil_p)

    # ノイズ床: 前半 vs 後半の相互一致（同じモデル・同じ設定なので差は内部変動のみ）
    _, _, class_first = score(first_t_1deg, first_p_1deg)
    _, _, class_second = score(second_t_1deg, second_p_1deg)
    ok = valid & (class_first >= 0) & (class_second >= 0)
    floor_detailed = float(weights[ok & (class_first == class_second)].sum() / weights[ok].sum())
    floor_broad = float(
        weights[ok & (map_broad(class_first) == map_broad(class_second))].sum() / weights[ok].sum())

    # 経度構造: 帯平均を除いた残差場の空間相関
    def zonal_residual(field):
        """帯平均（陸のみ）を引いた残差。陸が1セルも無い緯度行は NaN にする.

        海だけの緯度帯では平均が定義できない（重み和0）。np.average は例外を投げるので
        自前で割る。残差場スキルは valid セルのみで評価するので NaN 行は落ちる。
        """
        mask = valid.astype(float)
        total = mask.sum(axis=1)
        summed = np.where(valid, field, 0.0).sum(axis=1)
        zonal = np.divide(summed, total, out=np.full_like(summed, np.nan), where=total > 0)
        return field - zonal[:, None]

    t_annual_gcm = gcm_t_1deg.mean(axis=0)
    t_annual_obs = obs_t.mean(axis=0)
    p_annual_gcm = gcm_p_1deg.sum(axis=0)
    p_annual_obs = obs_p.sum(axis=0)
    def residual_skill(model_field, obs_field):
        with np.errstate(invalid="ignore"):
            a = zonal_residual(model_field)[valid]
            b = zonal_residual(obs_field)[valid]
        good = np.isfinite(a) & np.isfinite(b)
        return {
            "spatial_correlation": float(np.corrcoef(a[good], b[good])[0, 1]),
            "rmse": float(np.sqrt(np.average((a[good] - b[good]) ** 2, weights=weights[valid][good]))),
        }

    residuals = {
        "temperature": residual_skill(t_annual_gcm, t_annual_obs),
        "precipitation": residual_skill(p_annual_gcm, p_annual_obs),
    }

    # 撤退条件2の対照: simulate_core_v10 の決定論基礎場を同じ物差しで測る。
    #
    # **呼称に注意（2026-07-21訂正、docs/VERSION_LINEAGE.md 参照）**:
    # かつてこれを「v05手調整物理」と呼んでいたが二重に誤り。
    #   - 気温は v05 のものではなく `temperature_v10`（simulate 直前に差し替えられる）
    #   - しかも手調整ではなく **地球観測1991-2020への線形回帰**
    # したがって:
    #   降水の比較は公平（v05の手調整ソルバ vs GCM）
    #   気温の比較は**不公平**（Earthにフィット済みの回帰 vs ゼロショット物理）
    # 採否判定では降水側だけを条件2として使うこと。
    baseline = None
    base_path = REPO / "outputs" / "v11_physics_base_earth" / "base_earth_physics_deterministic.npz"
    if base_path.exists():
        with np.load(base_path) as z:
            base_tm = np.asarray(z["Tm"], dtype=float)
            base_pm = np.asarray(z["Pm"], dtype=float)
        baseline = {
            "source": str(base_path.relative_to(REPO)),
            "what_it_is": (
                "simulate_core_v10 = v05手調整の循環/降水ソルバ + temperature_v10"
                "（地球観測1991-2020への線形回帰）。降水の比較は公平、気温の比較は"
                "Earthフィット済み回帰 vs ゼロショット物理なので不公平。"
            ),
            "temperature": residual_skill(base_tm.mean(axis=0), t_annual_obs),
            "precipitation": residual_skill(base_pm.sum(axis=0), p_annual_obs),
        }
        base_detailed, base_broad, _ = score(base_tm, base_pm)
        baseline["accuracy"] = {"detailed": base_detailed, "broad": base_broad}

    # --- ゲート評価 ---
    # **ゲートは3系統で測る**（2026-07-21）: GCM / 解像度の天井場 / 観測そのまま。
    # 天井場（=観測をT21相当に潰して戻したもの）が落とすゲートは **T21では原理的に
    # 通せない**ので、GCMの失敗として数えるのは不当。この区別をしないと、格子より
    # 細い特徴（幅3.5°のチリ多雨帯など）をモデルの責任にしてしまう。
    ceiling_class = classify_koppen(ceil_t, np.maximum(ceil_p, 0.0), elevation, land, lat1d, **cls_kwargs)
    obs_class = classify_koppen(np.nan_to_num(obs_t), np.maximum(np.nan_to_num(obs_p), 0.0),
                                elevation, land, lat1d, **cls_kwargs)

    def evaluate_gates(broad_field, precip_monthly, precip_annual):
        regions, phases = [], []
        for gate in REGION_GATES:
            mask = valid & box_mask(gate["box"], lat2d, lon2d)
            if not mask.any():
                regions.append({"name": gate["name"], "status": "no_cells"})
                continue
            expected = BROAD_CODES.index(gate["expect"])
            share = float(weights[mask & (broad_field == expected)].sum() / weights[mask].sum() * 100.0)
            regions.append({"name": gate["name"], "expect": gate["expect"],
                            "share_pct": share, "pass": bool(share >= 50.0)})
        for gate in PHASE_GATES:
            mask = valid & box_mask(gate["box"], lat2d, lon2d)
            if not mask.any():
                phases.append({"name": gate["name"], "status": "no_cells"})
                continue
            argmax_peak, _ = peak_month(precip_monthly, mask, weights)
            peak_cont, peak, amp_ratio, _ = harmonic_peak_month(precip_monthly, mask, weights)
            low, high = gate["peak_month_range"]
            ok_phase = (low <= peak <= high) if low <= high else (peak >= low or peak <= high)
            # 判定は第1年周調和位相（2026-07-23切替。argmax月は窓に敏感すぎた）
            phases.append({"name": gate["name"], "peak_month_0based": peak,
                           "harmonic_peak_continuous": round(peak_cont, 2),
                           "argmax_month_0based": argmax_peak,
                           "annual_harmonic_amplitude_ratio": round(amp_ratio, 3),
                           "phase_estimator": "first_annual_harmonic",
                           "expected_range": gate["peak_month_range"], "pass": bool(ok_phase)})
        wet = valid & box_mask(CONTRAST_GATE["wet_box"], lat2d, lon2d)
        dry = valid & box_mask(CONTRAST_GATE["dry_box"], lat2d, lon2d)
        contrast = None
        if wet.any() and dry.any():
            wet_p = float(np.average(precip_annual[wet], weights=weights[wet]))
            dry_p = float(np.average(precip_annual[dry], weights=weights[dry]))
            ratio = wet_p / max(dry_p, 1e-6)
            contrast = {"name": CONTRAST_GATE["name"], "wet_mm": wet_p, "dry_mm": dry_p,
                        "ratio": ratio, "pass": bool(ratio >= CONTRAST_GATE["min_ratio"])}
        return regions, phases, contrast

    gate_results, phase_results, contrast = evaluate_gates(
        map_broad(gcm_class), gcm_p_1deg, p_annual_gcm)
    ceil_regions, ceil_phases, ceil_contrast = evaluate_gates(
        map_broad(ceiling_class), ceil_p, ceil_p.sum(axis=0))
    obs_regions, obs_phases, obs_contrast = evaluate_gates(
        map_broad(obs_class), np.nan_to_num(obs_p), np.nan_to_num(obs_p).sum(axis=0))

    def attribute(gcm_gates, ceil_gates, obs_gates):
        """各ゲートを「GCMの失点」か「T21では原理的に無理」かに分類する."""
        out = []
        for g, c, o in zip(gcm_gates, ceil_gates, obs_gates):
            entry = dict(g)
            entry["ceiling_pass"] = c.get("pass")
            entry["observed_pass"] = o.get("pass")
            if g.get("pass"):
                entry["verdict"] = "pass"
            elif c.get("pass") is False:
                entry["verdict"] = "unfair_at_T21"  # 天井場でも落ちる = 解像度の限界
            else:
                entry["verdict"] = "gcm_failure"
            out.append(entry)
        return out

    gate_results = attribute(gate_results, ceil_regions, obs_regions)
    phase_results = attribute(phase_results, ceil_phases, obs_phases)
    if contrast and ceil_contrast and obs_contrast:
        contrast["ceiling_ratio"] = ceil_contrast["ratio"]
        contrast["ceiling_pass"] = ceil_contrast["pass"]
        contrast["observed_ratio"] = obs_contrast["ratio"]
        contrast["verdict"] = ("pass" if contrast["pass"]
                               else "unfair_at_T21" if not ceil_contrast["pass"]
                               else "gcm_failure")

    summary = {
        "label": label,
        "run_dir": str(run_dir),
        "years_used": len(monthly_t),
        "accuracy": {"detailed": gcm_detailed, "broad": gcm_broad},
        "classifier_ceiling": {
            "detailed": classifier_detailed, "broad": classifier_broad,
            "meaning": "観測T/Pをそのまま分類器に通した値。フレームワーク全体の上限",
        },
        "resolution_ceiling": {
            "detailed": ceiling_detailed, "broad": ceiling_broad,
            "meaning": "観測をT21相当に粗視化して戻した値。T21のどのモデルも超えられない上限",
        },
        "fraction_of_ceiling": {
            "detailed": gcm_detailed / ceiling_detailed if ceiling_detailed else None,
            "broad": gcm_broad / ceiling_broad if ceiling_broad else None,
        },
        "internal_variability_floor": {"detailed": floor_detailed, "broad": floor_broad},
        "zonal_residual_skill": residuals,
        "simulate_core_v10_baseline": baseline,
        "region_gates": gate_results,
        "phase_gates": phase_results,
        "contrast_gate": contrast,
        "reference_numbers": {
            "pure_physics_earth_in_sample": {"detailed": 0.279, "broad": 0.503},
            "physics_base_retrain_oof": {"detailed": 0.4967, "broad": 0.6620},
            "ml_deployed_strict_oof": {"detailed": 0.565443, "broad": 0.736608},
            "note": "GCMはKöppen場に対しゼロショット（フィット0）。既存はin-sampleまたは空間OOF",
        },
    }
    out_dir = REPO / "outputs" / "gcm_scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"score_{label}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "label": label, "years": len(monthly_t),
        "detailed": round(gcm_detailed * 100, 2), "broad": round(gcm_broad * 100, 2),
        "ceiling_broad": round(ceiling_broad * 100, 2),
        "floor_broad": round(floor_broad * 100, 2),
        "gates_passed": sum(1 for g in gate_results if g.get("pass")),
        "gates_total": len(gate_results),
        "phase_passed": sum(1 for g in phase_results if g.get("pass")),
        "phase_total": len(phase_results),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
