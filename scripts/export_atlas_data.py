"""インタラクティブ・アトラス用のデータ書き出し（2026-07-22）.

レイヤー切替・合成方法選択ができるHTMLビューア（outputs/atlas/viewer.html）が
読む `atlas_data.js` を生成する。各配列を base64（uint8）で埋め込む自己完結ファイル。

解像度の方針は render_atlas.py と同じ:
- 気候分類の情報は1°が上限（Earth参照が1°）→ 分類配列は1°で書き出す
- 地形（海岸線）は0.5°が本物 → land マスクだけ0.5°でビット詰めして書き出す
  ビューア側で「1°分類を0.5°海岸線でクリップ」して鮮明に描く

出力: outputs/atlas/atlas_data.js
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shukkai_climate.evaluation import BROAD_CODES, MODEL_CODES, MODEL_TO_BROAD

CONSENSUS = ROOT / "outputs" / "consensus_map" / "consensus_shallow_shelf.npz"
GEO_05 = ROOT / "data" / "processed" / "shukkai_geography_05deg_ai.npz"
OUT = ROOT / "outputs" / "atlas" / "atlas_data.js"

CLASS_LABELS = {
    "RF": "熱帯雨林", "MO": "熱帯モンスーン", "SV": "サバナ",
    "HD": "高温砂漠", "CD": "冷涼砂漠", "HS": "高温ステップ", "CS": "冷涼ステップ",
    "MS": "夏季乾燥温帯", "MW": "温暖湿潤・海洋性", "SW": "冷涼湿潤",
    "TC": "冷涼大陸性", "BC": "亜寒帯林", "TU": "ツンドラ", "IC": "氷雪", "AL": "高山帯",
}
CLASS_COLORS = {
    "RF": "#005a32", "MO": "#238b45", "SV": "#78c679",
    "HD": "#d7301f", "CD": "#ef6548", "HS": "#fdae61", "CS": "#fee08b",
    "MS": "#f6e84c", "MW": "#3db7b3", "SW": "#4f93c3",
    "TC": "#8c6bb1", "BC": "#54278f", "TU": "#bdbdbd", "IC": "#f7f7f7", "AL": "#7f4f24",
}
BROAD_LABELS = {"A": "熱帯", "B": "乾燥", "C": "温帯", "D": "冷帯", "E": "寒帯", "H": "高山"}
BROAD_COLORS = {"A": "#238b45", "B": "#e2582e", "C": "#3db7b3",
                "D": "#8c6bb1", "E": "#e6e6e2", "H": "#7f4f24"}

# 地域ズームプリセット（.aiラベル・国名優先。box=[lon0,lon1,lat0,lat1]）
# デラドゥア狭海は deladua_coast マスク実範囲（lon -128.5〜-49.5=東のセクエンロ沿岸込み）に
# 余白を足したもの。トルエ大陸は北大陸本体の枠（旧デラドゥアズームの範囲）。
REGIONS = [
    {"key": "global", "name": "全球", "box": [-180, 180, -90, 90]},
    {"key": "will", "name": "ウィル", "box": [-145, -100, 8, 45]},
    {"key": "inon", "name": "イノン一帯", "box": [-58, -28, 10, 36]},
    {"key": "shanteriya", "name": "シャンテリャ", "box": [-48, -14, 14, 40]},
    {"key": "deladua", "name": "デラドゥア狭海（セクエンロ含む）", "box": [-132, -46, 20, 78]},
    {"key": "torue", "name": "トルエ大陸", "box": [-125, -60, 25, 72]},
    {"key": "derle", "name": "デーレ", "box": [-92, -52, 4, 32]},
]


def b64_u8(arr: np.ndarray) -> str:
    """int系配列を uint8（-1→255=nodata）で base64 化."""
    a = np.asarray(arr)
    u = np.where(a < 0, 255, a).astype(np.uint8)
    return base64.b64encode(u.tobytes()).decode("ascii")


def b64_bits(mask: np.ndarray) -> str:
    """bool配列をビット詰め（行優先）して base64 化."""
    packed = np.packbits(np.asarray(mask, dtype=bool).ravel())
    return base64.b64encode(packed.tobytes()).decode("ascii")


def main() -> None:
    with np.load(CONSENSUS) as z:
        d = {k: np.asarray(z[k]) for k in z.files}
    with np.load(GEO_05) as z:
        land05 = np.asarray(z["land"]).astype(bool)

    # 「詳細15分類でも3系一致」するセル（合意×15分類レイヤー用）。
    # 合意の型(agreement_type)は大分類での判定なので、詳細まで全員一致する所は
    # さらに狭い。ここが「最も強い意味での確定」になる。
    ml_d, an_d, ph_d = d["ml_detailed"], d["analog_detailed"], d["physics_detailed"]
    consensus_detailed = np.where((ml_d == an_d) & (an_d == ph_d) & (ml_d >= 0), ml_d, -1)
    d["consensus_detailed"] = consensus_detailed

    h1, w1 = d["land"].shape          # 1° (180,360)
    h5, w5 = land05.shape             # 0.5° (360,720)

    labels = json.loads((ROOT / "config" / "map_labels_extracted.json").read_text(encoding="utf-8"))["labels"]
    # 主要ラベル（font_size上位）だけ渡す
    big_labels = [
        {"t": e["text"], "lon": round(e["lon"], 2), "lat": round(e["lat"], 2)}
        for e in labels if float(e.get("font_size", 0)) >= 130
    ]

    payload = {
        "w1": w1, "h1": h1, "w5": w5, "h5": h5,
        "classLabels": [CLASS_LABELS[c] for c in MODEL_CODES],
        "classColors": [CLASS_COLORS[c] for c in MODEL_CODES],
        "classCodes": MODEL_CODES,
        "broadLabels": [BROAD_LABELS[c] for c in BROAD_CODES],
        "broadColors": [BROAD_COLORS[c] for c in BROAD_CODES],
        "broadCodes": BROAD_CODES,
        "detailedToBroad": [BROAD_CODES.index(MODEL_TO_BROAD[c]) for c in MODEL_CODES],
        # 合意の型: 4=3系一致 2/1=族またぎ2系 3=同族のみ(係争) 0=不一致
        "agreementLabels": {"4": "3系一致（確実）", "2": "類似地含む2系", "1": "類似地含む2系",
                            "3": "ML+物理のみ（係争）", "0": "3系バラバラ"},
        "regions": REGIONS,
        "labels": big_labels,
        # データ本体（1°）
        "land5_bits": b64_bits(land05),
        "ml_detailed": b64_u8(d["ml_detailed"]),
        "analog_detailed": b64_u8(d["analog_detailed"]),
        "physics_detailed": b64_u8(d["physics_detailed"]),
        "consensus_broad": b64_u8(d["consensus_broad"]),
        "consensus_detailed": b64_u8(d["consensus_detailed"]),
        "agreement_type": b64_u8(d["agreement_type"]),
        "ml_in": b64_bits(d["ml_in"].astype(bool)),
        "analog_in": b64_bits(d["analog_in"].astype(bool)),
        "deladua_coast": b64_bits(d["deladua_coast"].astype(bool)),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("window.ATLAS = " + json.dumps(payload, ensure_ascii=False) + ";\n",
                   encoding="utf-8")
    kb = OUT.stat().st_size / 1024
    print(f"written {OUT} ({kb:.0f} KB)")


if __name__ == "__main__":
    main()
