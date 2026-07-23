"""全球温度スイープの分析＋スライダー版ビューア用データ書き出し（2026-07-22）.

温度1°C刻みスイープ（simulate_shukkai_v11_temperature_sweep.py）の出力を読み、
「どの全球平均温度が設定（ロア期待）と最も整合するか」を探索する。

**位置づけ（重要）**: 全球平均8°Cは設定値であり、モデルが否定するものではない。
本分析は、世界の作者が「他の地域ロア期待に最も合う全球温度はどれか」を探索するための
創作判断支援である（AGENTS.md: ロアは予測特徴量・学習目標に使わない。ここでも温度を
モデルに逆フィットするのではなく、外部入力としての温度を掃引して整合性を測るだけ）。

設定整合スコア = consistency_audit の7項目（ウィル乾燥・デラドゥア乾燥・デーレ温帯・
デーレ非熱帯・ルティア熱帯・シャンテリャ非乾燥・全球非過乾燥）の通過数。
加えてユーザー関心の「ルティアの雨林(RF)率」など詳細分類の温度応答も追跡する。

出力:
  outputs/atlas/temperature_data.js   スライダー版ビューア用（各温度のK[1°]・ロア指標・最良値）
  outputs/atlas/figures/temp_consistency.png  温度 vs 整合スコア・主要指標の図
  outputs/v11_shukkai_temperature_sweep/analysis.json  数値サマリ
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shukkai_climate.evaluation import BROAD_CODES, MODEL_CODES, MODEL_TO_BROAD, area_weights
from shukkai_climate.runtime import japanese_font_properties

GEO_05 = ROOT / "data" / "processed" / "shukkai_geography_05deg_ai.npz"
ATLAS = ROOT / "outputs" / "atlas"

CLASS_COLORS = {
    "RF": "#005a32", "MO": "#238b45", "SV": "#78c679",
    "HD": "#d7301f", "CD": "#ef6548", "HS": "#fdae61", "CS": "#fee08b",
    "MS": "#f6e84c", "MW": "#3db7b3", "SW": "#4f93c3",
    "TC": "#8c6bb1", "BC": "#54278f", "TU": "#bdbdbd", "IC": "#f7f7f7", "AL": "#7f4f24",
}
CLASS_LABELS = {
    "RF": "熱帯雨林", "MO": "熱帯モンスーン", "SV": "サバナ",
    "HD": "高温砂漠", "CD": "冷涼砂漠", "HS": "高温ステップ", "CS": "冷涼ステップ",
    "MS": "夏季乾燥温帯", "MW": "温暖湿潤・海洋性", "SW": "冷涼湿潤",
    "TC": "冷涼大陸性", "BC": "亜寒帯林", "TU": "ツンドラ", "IC": "氷雪", "AL": "高山帯",
}
ARID = ("HD", "CD", "HS", "CS")
TROPICAL = ("RF", "MO", "SV")
CHECK_LABELS = {
    "will_dry_majority": "ウィル乾燥≥50%",
    "deladua_coast_dry_majority": "デラドゥア沿岸乾燥≥50%",
    "derle_mainly_temperate": "デーレ温帯≥50%",
    "derle_not_tropical": "デーレ非熱帯<10%",
    "rutia_tropical_majority": "ルティア熱帯≥50%",
    "shanteriya_mainly_non_arid": "シャンテリャ非乾燥",
    "planet_not_globally_overdry": "全球非過乾燥",
}


def region_masks(lat, lon, land):
    cfg = json.loads((ROOT / "config" / "v11_shukkai.json").read_text(encoding="utf-8"))["regions"]
    lat2 = np.broadcast_to(lat[:, None], land.shape)
    lon2 = np.broadcast_to(lon[None, :], land.shape)

    def ellipse(spec):
        cx, cy, sl, sh = spec
        return land & (((lon2 - cx) / sl) ** 2 + ((lat2 - cy) / sh) ** 2 <= 1.0)

    poly = MplPath(np.asarray(cfg["will_vertices"], dtype=float))
    will = land & poly.contains_points(np.column_stack([lon2.ravel(), lat2.ravel()])).reshape(land.shape)
    return {
        "will": will, "derle": ellipse(cfg["derle"]),
        "rutia": ellipse(cfg["rutia"]), "shanteriya": ellipse(cfg["shanteriya"]),
        "global": land,
    }


def comp(K, mask, w):
    total = float(w[mask].sum())
    if total <= 0:
        return {c: 0.0 for c in MODEL_CODES}
    return {c: float(w[mask & (K == i)].sum() / total * 100.0) for i, c in enumerate(MODEL_CODES)}


def b64_u8(a):
    return base64.b64encode(np.where(a < 0, 255, a).astype(np.uint8).tobytes()).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description="温度スイープ分析＋スライダーデータ書き出し")
    parser.add_argument("--sweep-dir", default="outputs/v11_shukkai_temperature_sweep",
                        help="スイープ出力フォルダ（固定版 or 連動版）")
    parser.add_argument("--label", default="fixed",
                        help="出力ファイル接尾辞（fixed / coupled など）と図タイトルに使う")
    args = parser.parse_args()
    SWEEP = ROOT / args.sweep_dir
    OUT_JS = ATLAS / f"temperature_data_{args.label}.js"
    OUT_FIG = ATLAS / "figures" / f"temp_consistency_{args.label}.png"
    OUT_ANALYSIS = SWEEP / "analysis.json"

    summary = json.loads((SWEEP / "summary.json").read_text(encoding="utf-8"))
    sens = summary.get("precip_sensitivity_pct_per_c", 0.0)
    precip_note = ("降水690mm固定（温度による再分配のみ）" if sens == 0.0
                   else f"降水は温度連動 {sens:g}%/°C（8°C・690mm基準の水文感度）")
    sweep_summaries = summary.get("runs", summary)
    # summary構造: {"runs": {tag: {...}}}（本体）。実データを走査して拾う
    tags = sorted([k for k in sweep_summaries if isinstance(sweep_summaries.get(k), dict)
                   and "consistency_audit" in sweep_summaries[k]],
                  key=lambda t: sweep_summaries[t]["prescribed_global_mean_temperature_c"])
    if not tags:
        raise SystemExit("summary.json に温度別データが見つからない")

    with np.load(GEO_05) as z:
        land = np.asarray(z["land"]).astype(bool)
        lat = np.asarray(z["lat"]); lon = np.asarray(z["lon"])
    w = area_weights(lat, land.shape[1])
    masks = region_masks(lat, lon, land)

    monthly_dir = ATLAS / "monthly"
    monthly_dir.mkdir(parents=True, exist_ok=True)
    per_temp = []
    k_1deg_b64 = []
    nh_summer_b64 = []   # 北半球夏の月の全球気温スナップショット（南半球は冬）
    sh_summer_b64 = []   # 南半球夏の月の全球気温スナップショット（北半球は冬）
    p_1deg_b64 = []
    tag_list = []
    elev_1deg_b64 = None
    season_months = {"nh": None, "sh": None}
    nh_rows = lat > 0
    sh_rows = lat < 0
    for tag in tags:
        s = sweep_summaries[tag]
        temp = s["prescribed_global_mean_temperature_c"]
        with np.load(SWEEP / f"annual_climate_{tag}.npz") as z:
            K = np.asarray(z["K"]).astype(np.int16)
            tcold = np.asarray(z["Tcold"]).astype(np.float32) if "Tcold" in z.files else None
            twarm = np.asarray(z["Twarm"]).astype(np.float32) if "Twarm" in z.files else None
            P = np.asarray(z["P"]).astype(np.float32)
            Tm = np.asarray(z["Tm"]).astype(np.float32) if "Tm" in z.files else None
            Pm = np.asarray(z["Pm"]).astype(np.float32) if "Pm" in z.files else None
            if elev_1deg_b64 is None:
                elev = np.asarray(z["elev"]).astype(np.float32)
                ev = np.clip(np.round(elev[::2, ::2]), -32000, 32000).astype("<i2")
                elev_1deg_b64 = base64.b64encode(ev.tobytes()).decode("ascii")
        audit = s["consistency_audit"]
        checks = audit["checks"] if "checks" in audit else audit
        passed = int(sum(1 for v in checks.values() if v is True))
        rutia = comp(K, masks["rutia"], w)
        will = comp(K, masks["will"], w)
        derle = comp(K, masks["derle"], w)
        shant = comp(K, masks["shanteriya"], w)
        glob = comp(K, masks["global"], w)
        per_temp.append({
            "temp": temp, "passed": passed, "checks": {k: bool(v) for k, v in checks.items()},
            "rutia_RF": rutia["RF"], "rutia_tropical": sum(rutia[c] for c in TROPICAL),
            "rutia_arid": sum(rutia[c] for c in ARID),
            "will_arid": sum(will[c] for c in ARID),
            "derle_temperate": derle["MS"] + derle["MW"] + derle["SW"] + derle["TC"],
            "shanteriya_arid": sum(shant[c] for c in ARID),
            "global_arid": sum(glob[c] for c in ARID),
            "global_tropical": sum(glob[c] for c in TROPICAL),
            "global_polar": glob["TU"] + glob["IC"],
        })
        # スライダー用に1°へ間引き
        k_1deg_b64.append(b64_u8(K[::2, ::2]))
        # 海氷は「特定の1ヶ月スナップショット」で描く（両半球が同時に冬/夏になる非現実を避ける）。
        # 北半球夏の月＝北半球平均気温が最大の月（この時 南半球は冬で海氷最大）。逆も同様。
        if Tm is not None:
            nh_month = int(np.argmax(Tm[:, nh_rows, :].mean(axis=(1, 2))))
            sh_month = int(np.argmax(Tm[:, sh_rows, :].mean(axis=(1, 2))))
            season_months["nh"] = nh_month + 1  # 1始まりの月（表示用）
            season_months["sh"] = sh_month + 1
            nh_snap = np.clip(np.round(Tm[nh_month][::2, ::2]), -128, 127).astype(np.int8)
            sh_snap = np.clip(np.round(Tm[sh_month][::2, ::2]), -128, 127).astype(np.int8)
            nh_summer_b64.append(base64.b64encode(nh_snap.tobytes()).decode("ascii"))
            sh_summer_b64.append(base64.b64encode(sh_snap.tobytes()).decode("ascii"))
        # 年降水量を1°へ間引き→int16(mm,clip)でbase64（乾燥限界250mm用）
        pv = np.clip(np.round(P[::2, ::2]), 0, 32000).astype("<i2")
        p_1deg_b64.append(base64.b64encode(pv.tobytes()).decode("ascii"))
        tag_list.append(tag)
        # 雨温図用の月別データを1°でこの温度専用ファイルに遅延ロード書き出し
        # （全温度分を主データに埋めると重いので、クリック時に必要な温度だけ<script>注入で読む）
        if Tm is not None and Pm is not None:
            tm8 = np.clip(np.round(Tm[:, ::2, ::2]), -128, 127).astype(np.int8)   # (12,h1,w1)
            pm16 = np.clip(np.round(Pm[:, ::2, ::2]), 0, 32000).astype("<i2")
            key = f"{args.label}_{tag}"
            (monthly_dir / f"mon_{key}.js").write_text(
                f'(window.MON=window.MON||{{}})["{key}"]={{'
                f'"Tm":"{base64.b64encode(tm8.tobytes()).decode("ascii")}",'
                f'"Pm":"{base64.b64encode(pm16.tobytes()).decode("ascii")}"}};\n',
                encoding="utf-8")

    # 最良温度: 通過数最大、同数なら8°Cに近い方
    best = max(per_temp, key=lambda r: (r["passed"], -abs(r["temp"] - 8.0)))

    analysis = {
        "note": ("全球平均8°Cは設定値。本分析はロア期待に最も整合する外部温度の探索であり、"
                 "モデルへのロア逆フィットではない（AGENTS.md準拠）。"),
        "precip_regime": precip_note, "precip_sensitivity_pct_per_c": sens,
        "scenario": "rift_trench", "system": "ML（公式エミュレータ）",
        "checks_legend": CHECK_LABELS,
        "best_fit": {"temp": best["temp"], "passed": best["passed"], "of": len(CHECK_LABELS)},
        "current_setting": next((r for r in per_temp if abs(r["temp"] - 8.0) < 0.01), None),
        "per_temperature": per_temp,
    }
    OUT_ANALYSIS.write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # --- スライダー用データ書き出し ---
    h1, w1 = K[::2, ::2].shape
    payload = {
        "temps": [r["temp"] for r in per_temp],
        "tags": tag_list,  # 雨温図遅延ロードのファイル名解決用（monthly/mon_<label>_<tag>.js）
        "w1": w1, "h1": h1,
        "classColors": [CLASS_COLORS[c] for c in MODEL_CODES],
        "classLabels": [CLASS_LABELS[c] for c in MODEL_CODES],
        "classCodes": MODEL_CODES,
        "broadCodes": BROAD_CODES,
        "broadLabels": [{"A": "熱帯", "B": "乾燥", "C": "温帯", "D": "冷帯", "E": "寒帯", "H": "高山"}[c] for c in BROAD_CODES],
        "broadColors": [{"A": "#238b45", "B": "#e2582e", "C": "#3db7b3", "D": "#8c6bb1", "E": "#e6e6e2", "H": "#7f4f24"}[c] for c in BROAD_CODES],
        "detailedToBroad": [BROAD_CODES.index(MODEL_TO_BROAD[c]) for c in MODEL_CODES],
        "checkLabels": CHECK_LABELS,
        "bestFit": best["temp"],
        "precipRegime": precip_note, "precipSensitivity": sens,
        "metrics": per_temp,
        "K": k_1deg_b64,
        # 海氷ライン用: 最寒月気温(int8,°C)。海洋セル(K==255)でTcold<seaIceThreshで海氷
        # 全温度分そろっている時だけ有効化（部分的だと温度と対応がずれるため）
        # 海氷: 北半球夏／南半球夏の1ヶ月スナップショット気温（海洋含む全球, int8°C）。
        # 海洋セルで気温<seaIceThresholdなら海氷。単一月なので両半球同時冬の非現実を避けられる。
        "TnhSummer": nh_summer_b64 if len(nh_summer_b64) == len(per_temp) else None,
        "TshSummer": sh_summer_b64 if len(sh_summer_b64) == len(per_temp) else None,
        "nhSummerMonth": season_months["nh"], "shSummerMonth": season_months["sh"],
        "seaIceThreshold": -1.8,
        # アネクメーネ(非居住域)を地理学の3限界で直接定義するためのデータ:
        #   寒冷限界 = 穀物栽培限界 ≒ 最暖月10°C ＝ 寒帯E（分類TU12,IC13）で判定
        #   乾燥限界 = 年降水量 <= 250mm（P配列で判定）
        #   高距限界 = 標高 >= 5000m（elev配列で判定）
        "P": p_1deg_b64,
        "elev": elev_1deg_b64,
        "coldAnecumeneCodes": [12, 13],  # 寒帯E: ツンドラ・氷雪（最暖月<10°C）
        "dryLimitMm": 250, "altLimitM": 5000,
    }
    var = f"window.TEMPS_{args.label}"
    OUT_JS.write_text(f"{var} = " + json.dumps(payload, ensure_ascii=False) + ";\n", encoding="utf-8")

    # --- 図: 温度 vs 整合スコア・主要指標 ---
    font, bold = japanese_font_properties()
    temps = [r["temp"] for r in per_temp]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6), dpi=160)
    ax1.plot(temps, [r["passed"] for r in per_temp], "-o", color="#2a6f4b", lw=2.5)
    ax1.axvline(8.0, color="#888", ls="--", lw=1); ax1.text(8.0, 0.2, " 現設定8°C", fontproperties=font, color="#555")
    ax1.axvline(best["temp"], color="#d99a2b", ls="-", lw=1.5)
    ax1.text(best["temp"], len(CHECK_LABELS) - 0.4, f" 最良{best['temp']:g}°C", fontproperties=font, color="#b45309")
    ax1.set_xlabel("全球平均気温 [°C]", fontproperties=font)
    ax1.set_ylabel("設定整合スコア（7項目中の通過数）", fontproperties=font)
    ax1.set_title("温度 vs ロア整合スコア", fontproperties=bold, fontsize=13)
    ax1.set_ylim(0, len(CHECK_LABELS) + 0.3); ax1.grid(alpha=0.25)

    ax2.plot(temps, [r["rutia_RF"] for r in per_temp], "-o", color="#005a32", label="ルティア 雨林RF%")
    ax2.plot(temps, [r["rutia_arid"] for r in per_temp], "-s", color="#d7301f", label="ルティア 乾燥%")
    ax2.plot(temps, [r["global_arid"] for r in per_temp], "-^", color="#eb6834", label="全球 乾燥%")
    ax2.plot(temps, [r["global_polar"] for r in per_temp], "-d", color="#8c6bb1", label="全球 寒帯%")
    ax2.axvline(8.0, color="#888", ls="--", lw=1)
    ax2.set_xlabel("全球平均気温 [°C]", fontproperties=font)
    ax2.set_ylabel("面積率 [%]", fontproperties=font)
    ax2.set_title(f"温度と主要指標（{precip_note}）", fontproperties=bold, fontsize=13)
    leg = ax2.legend(prop=font, fontsize=10); ax2.grid(alpha=0.25)
    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(json.dumps({
        "temps": temps, "best_fit_temp": best["temp"], "best_passed": best["passed"],
        "current_8C_passed": analysis["current_setting"]["passed"] if analysis["current_setting"] else None,
        "rutia_RF_by_temp": {r["temp"]: round(r["rutia_RF"], 1) for r in per_temp},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
