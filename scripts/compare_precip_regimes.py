"""固定 vs 連動（降水レジーム）の温度応答を1枚に重ねる比較図（2026-07-22）."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shukkai_climate.runtime import japanese_font_properties

FIX = ROOT / "outputs" / "v11_shukkai_temperature_sweep" / "analysis.json"
CPL = ROOT / "outputs" / "v11_shukkai_temperature_sweep_coupled" / "analysis.json"
OUT = ROOT / "outputs" / "atlas" / "figures" / "temp_compare_regimes.png"


def load(p):
    d = json.loads(p.read_text(encoding="utf-8"))
    r = d["per_temperature"]
    return {
        "T": [x["temp"] for x in r],
        "pass": [x["passed"] for x in r],
        "ruRF": [x["rutia_RF"] for x in r],
        "glArid": [x["global_arid"] for x in r],
        "best": d["best_fit"]["temp"],
    }


def main() -> None:
    font, bold = japanese_font_properties()
    f, c = load(FIX), load(CPL)
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), dpi=160)

    ax[0].plot(f["T"], f["pass"], "-o", color="#8c6bb1", label="降水固定690mm")
    ax[0].plot(c["T"], c["pass"], "-s", color="#2a6f4b", label="降水連動2%/°C")
    ax[0].axvline(8, color="#c3ccd4", ls="--"); ax[0].set_ylim(0, 7.3)
    ax[0].set_title("設定整合スコア（7項目）", fontproperties=bold, fontsize=13)
    ax[0].set_xlabel("全球平均気温 [°C]", fontproperties=font)
    ax[0].set_ylabel("通過数", fontproperties=font)
    ax[0].legend(prop=font); ax[0].grid(alpha=0.25)

    ax[1].plot(f["T"], f["ruRF"], "-o", color="#8c6bb1", label="降水固定")
    ax[1].plot(c["T"], c["ruRF"], "-s", color="#005a32", label="降水連動")
    ax[1].axvline(8, color="#c3ccd4", ls="--")
    ax[1].set_title("ルティア 熱帯雨林RF%", fontproperties=bold, fontsize=13)
    ax[1].set_xlabel("全球平均気温 [°C]", fontproperties=font)
    ax[1].set_ylabel("面積率 [%]", fontproperties=font)
    ax[1].legend(prop=font); ax[1].grid(alpha=0.25)

    ax[2].plot(f["T"], f["glArid"], "-o", color="#eb6834", label="降水固定")
    ax[2].plot(c["T"], c["glArid"], "-s", color="#b03a1e", label="降水連動")
    ax[2].axhline(23.9, color="#999", ls=":", label="過乾燥しきい23.9%")
    ax[2].axvline(8, color="#c3ccd4", ls="--")
    ax[2].set_title("全球 乾燥域%（連動は暖化を相殺）", fontproperties=bold, fontsize=13)
    ax[2].set_xlabel("全球平均気温 [°C]", fontproperties=font)
    ax[2].set_ylabel("面積率 [%]", fontproperties=font)
    ax[2].legend(prop=font); ax[2].grid(alpha=0.25)

    fig.suptitle("降水レジームの比較 — 整数最良は両者8°C（縁差。連続最良は~10°C）、連動は暖かい側の破綻を緩和",
                 fontproperties=bold, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print("written", OUT)


if __name__ == "__main__":
    main()
