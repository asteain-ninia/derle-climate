"""原典 .ai（PDF互換）から地名ラベルの文字アンカーを抽出して経緯度に変換する.

2026-07-17: PNG目測による地名の誤読（例: ハルナ君主国→イルレナ君主国）が判明した
ため、原典 Illustrator ファイルのベクター文字を直接読む。ルティアの位置決定で
使われた「Illustrator文字アンカー」方式の一般化。

- 入力: shukkai_map.ai（既定は Codex 原本フォルダ。--ai-path で変更可）
- 座標変換: ページ座標 → 経緯度。既定はページ全体が 360°x180° に対応すると仮定し、
  既知アンカー（デーレ共和国 ≈ -70E/17N、ルティア ≈ -73E/2.5N）で検証値を出力する
- 出力: config/map_labels_extracted.json（ラベル文字列・経緯度・生座標）
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import fitz  # PyMuPDF


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AI = Path(
    r"C:\Users\asteain-ninia\Documents\Codex\2026-07-16\files-mentioned-by-the-user-codex\work\xlsx_inspect\shukkai_map.ai"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract text anchors from the source .ai map")
    parser.add_argument("--ai-path", type=Path, default=DEFAULT_AI)
    parser.add_argument("--min-size", type=float, default=0.0, help="この文字サイズ未満は無視")
    parser.add_argument("--output", type=Path, default=ROOT / "config" / "map_labels_extracted.json")
    args = parser.parse_args()

    document = fitz.open(args.ai_path)
    page = document[0]
    rect = page.rect
    width, height = rect.width, rect.height

    labels = []
    data = page.get_text("dict")
    for block in data.get("blocks", []):
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line.get("spans", []))
            if not text.strip():
                continue
            sizes = [span["size"] for span in line.get("spans", [])]
            x0, y0, x1, y1 = line["bbox"]
            cx = (x0 + x1) / 2.0
            cy = (y0 + y1) / 2.0
            lon = -180.0 + (cx - rect.x0) / width * 360.0
            lat = 90.0 - (cy - rect.y0) / height * 180.0
            labels.append(
                {
                    "text": text.strip(),
                    "lon": round(lon, 2),
                    "lat": round(lat, 2),
                    "font_size": round(max(sizes), 2),
                    "bbox": [round(v, 1) for v in (x0, y0, x1, y1)],
                }
            )

    labels = [l for l in labels if l["font_size"] >= args.min_size]
    labels.sort(key=lambda l: -l["font_size"])

    checks = {}
    for anchor, (exp_lon, exp_lat) in (("デーレ", (-70.0, 17.0)), ("ルティア", (-73.0, 2.5))):
        hits = [l for l in labels if anchor in l["text"]]
        if hits:
            best = min(hits, key=lambda l: (l["lon"] - exp_lon) ** 2 + (l["lat"] - exp_lat) ** 2)
            checks[anchor] = {"expected": [exp_lon, exp_lat], "found": [best["lon"], best["lat"]], "text": best["text"]}

    output = {
        "source": str(args.ai_path),
        "page_size_pt": [round(width, 1), round(height, 1)],
        "coordinate_note": "ページ全体=360x180度の等距円筒と仮定。calibration_checksで妥当性を確認すること",
        "calibration_checks": checks,
        "label_count": len(labels),
        "labels": labels,
    }
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"labels": len(labels), "checks": checks, "output": str(args.output.relative_to(ROOT))}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
