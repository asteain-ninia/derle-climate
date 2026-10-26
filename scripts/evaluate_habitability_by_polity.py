"""政体ごとの居住可能性判定 — 「全土アネクメーネになる国」を数える（2026-07-23）.

ユーザー指摘（2026-07-23）:
> 実は平均気温8度というのも怪しくて……デーレとかの30度以下の低緯度地域に主要国が
> やたらあるのは8度説で説明できるのですが、南極北部のコルニア地域とか、デラドゥア
> 大陸でも北部に結構国がありそうってのと矛盾するんですよ。
> **国土が100パーアネクメーネになる国が結構出てしまう**と言いますか。

原典地図から抽出した政体ラベル171件（`config/map_labels_extracted.json`）の位置に
GCMの気候場を当て、**各政体がアネクメーネ（非居住域）に入るか**を判定する。

## アネクメーネの3限界（既存定義を踏襲）

- **寒冷限界**: 穀物栽培限界 ≒ 最暖月10°C ≒ 森林限界。ケッペン寒帯E（TU/IC）で判定。
  **ツンドラは含める**（穀物栽培限界の外側だから）
- **乾燥限界**: 年降水 ≤ 250mm
- **高距限界**: 標高 ≥ 5000m

（`outputs/atlas/temperature.html` の温度エクスプローラと同一定義）

## 使い方の注意

- ラベル位置は**点**であって領土ではない。政体名の文字アンカー座標なので、
  首都や中心付近を指すことが多いが、領域の代表点として使うのは近似である
- したがって半径 `--radius-deg` の円内で集計し、**その円のアネクメーネ率**を出す
- 「全土アネクメーネ」は「円内100%が3限界のいずれかに該当」を意味する

実行:
  python scripts/evaluate_habitability_by_polity.py \
      --gcm-npz outputs/gcm_shukkai_runs/climate_gcm_earth_defaults_T21.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "config" / "map_labels_extracted.json"
OUT_DIR = ROOT / "outputs" / "habitability"

COLD_LIMIT_WARMEST_MONTH_C = 10.0
DRY_LIMIT_MM = 250.0
ALTITUDE_LIMIT_M = 5000.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-polity habitability from a GCM climate field")
    parser.add_argument("--gcm-npz", default=None,
                        help="score_gcm_shukkai.py が書いた climate_gcm_*.npz（--source gcm のとき必須）")
    parser.add_argument("--label", default=None)
    parser.add_argument("--radius-deg", type=float, default=3.0,
                        help="ラベル点まわりの集計半径[度]。領土の代表として使う近似")
    parser.add_argument("--source", choices=("gcm", "ml"), default="gcm",
                        help="ml を選ぶと公式ML図（climate_model_v11.npz, rift_trench）で同じ判定を行う")
    args = parser.parse_args()

    if args.source == "ml":
        with np.load(ROOT / "outputs" / "v11_shukkai" / "climate_model_v11.npz") as z:
            monthly_t = np.asarray(z["Tm_rift_trench"], dtype=float)
            monthly_p = np.asarray(z["Pm_rift_trench"], dtype=float)
            land = np.asarray(z["land"]).astype(bool)
            elevation = np.asarray(z["elev"], dtype=float)
            lat = np.asarray(z["lat"], dtype=float)
            lon = np.asarray(z["lon"], dtype=float)
        label = args.label or "ml_official_rift_trench"
    else:
        if not args.gcm_npz:
            parser.error("--source gcm には --gcm-npz が要る")
        with np.load(args.gcm_npz) as z:
            monthly_t = np.asarray(z["Tm"], dtype=float)
            monthly_p = np.asarray(z["Pm"], dtype=float)
            land = np.asarray(z["land"]).astype(bool)
            elevation = np.asarray(z["elev"], dtype=float)
            lat = np.asarray(z["lat"], dtype=float)
            lon = np.asarray(z["lon"], dtype=float)
        label = args.label or Path(args.gcm_npz).stem.replace("climate_gcm_", "")

    warmest_month = monthly_t.max(axis=0)
    annual_precip = monthly_p.sum(axis=0)
    cold = warmest_month < COLD_LIMIT_WARMEST_MONTH_C
    dry = annual_precip <= DRY_LIMIT_MM
    high = elevation >= ALTITUDE_LIMIT_M
    anecumene = (cold | dry | high) & land

    weights = np.cos(np.radians(lat))[:, None] * np.ones(land.shape)
    lat2d = np.broadcast_to(lat[:, None], land.shape)
    lon2d = np.broadcast_to(lon[None, :], land.shape)

    payload = json.loads(LABELS.read_text(encoding="utf-8"))
    entries = payload["labels"] if isinstance(payload, dict) and "labels" in payload else payload

    records = []
    for entry in entries:
        name = str(entry.get("text", "")).strip()
        if not name or name.startswith("？") or name.startswith("?"):
            continue
        centre_lon, centre_lat = entry.get("lon"), entry.get("lat")
        if centre_lon is None or centre_lat is None:
            continue
        delta_lon = np.abs(((lon2d - centre_lon + 180.0) % 360.0) - 180.0) * np.cos(np.radians(centre_lat))
        delta_lat = np.abs(lat2d - centre_lat)
        disc = (np.hypot(delta_lon, delta_lat) <= args.radius_deg) & land
        if not disc.any():
            records.append({"name": name, "lon": centre_lon, "lat": centre_lat,
                            "status": "no_land_within_radius"})
            continue
        total = float(weights[disc].sum())
        share = lambda mask: round(float(weights[disc & mask].sum() / total * 100.0), 1)  # noqa: E731
        records.append({
            "name": name, "lon": centre_lon, "lat": centre_lat,
            "land_cells": int(disc.sum()),
            "anecumene_pct": share(anecumene),
            "cold_pct": share(cold), "dry_pct": share(dry), "high_pct": share(high),
            "t_ann_c": round(float(np.average(monthly_t.mean(axis=0)[disc], weights=weights[disc])), 1),
            "t_warmest_month_c": round(float(np.average(warmest_month[disc], weights=weights[disc])), 1),
            "p_ann_mm": round(float(np.average(annual_precip[disc], weights=weights[disc])), 0),
        })

    scored = [r for r in records if "anecumene_pct" in r]
    fully = [r for r in scored if r["anecumene_pct"] >= 99.5]
    mostly = [r for r in scored if 50.0 <= r["anecumene_pct"] < 99.5]

    result = {
        "status": "diagnostic_not_official",
        "label": label,
        "source": args.source,
        "radius_deg": args.radius_deg,
        "definition": {
            "cold_limit": f"最暖月 < {COLD_LIMIT_WARMEST_MONTH_C}°C（穀物栽培限界≒森林限界）",
            "dry_limit": f"年降水 <= {DRY_LIMIT_MM} mm",
            "altitude_limit": f"標高 >= {ALTITUDE_LIMIT_M} m",
        },
        "global": {
            "anecumene_pct_of_land": round(float(weights[anecumene].sum() / weights[land].sum() * 100.0), 1),
            "cold_pct_of_land": round(float(weights[cold & land].sum() / weights[land].sum() * 100.0), 1),
            "dry_pct_of_land": round(float(weights[dry & land].sum() / weights[land].sum() * 100.0), 1),
        },
        "polity_counts": {
            "scored": len(scored),
            "fully_anecumene": len(fully),
            "mostly_anecumene": len(mostly),
        },
        "fully_anecumene_polities": sorted(
            [{"name": r["name"], "lat": round(r["lat"], 1), "t_warmest_month_c": r["t_warmest_month_c"],
              "p_ann_mm": r["p_ann_mm"]} for r in fully],
            key=lambda r: r["lat"]),
        "polities": sorted(scored, key=lambda r: -r["anecumene_pct"]),
        "caveats": [
            "ラベル座標は文字アンカーであり領土ではない。半径円は領域の粗い代表",
            "アネクメーネ判定は前近代の技術水準を前提（穀物栽培限界）",
            "GCM由来の場合、湖沼・灌漑・局地地形は解像していない",
        ],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"polities_{label}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in
                      ("label", "source", "global", "polity_counts")}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
