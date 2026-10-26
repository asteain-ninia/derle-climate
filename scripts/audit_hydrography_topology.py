"""水系トポロジーの脆弱性監査 — 「終端湖」判定はベクタの隙間で壊れる（2026-07-23）.

ユーザー指摘（2026-07-23）:
> ベクタの関係上線が間違ってギリ海岸線に届いてない場合がありそう。
> 支流と本流の接続もですね。
> 終端湖多すぎじゃない？ってのは割りと前から考えられてたことでは……伏流してるだけかも

つまり `scripts/extract_hydrography.py` が出した「終端湖4つ」は、
**作図上の隙間を水文学的な終端と読み違えている可能性がある**。

本スクリプトは連結判定の**許容ギャップを振って**、判定がどれだけ動くかを測る。
判定が許容量に強く依存するなら、終端湖に基づく水収支の等式は使えない
（`reports/HYDROGRAPHIC_PRECIP_DERIVATION_PLAN_2026-07-23.md` の手法2-a は棄却）。

実行: python scripts/audit_hydrography_topology.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HYDRO = ROOT / "outputs" / "hydrography"


def main() -> None:
    from scipy.ndimage import binary_dilation, label

    with np.load(HYDRO / "hydrography.npz") as z:
        river = np.asarray(z["river_mask"]).astype(bool)
        lake_id = np.asarray(z["lake_id"]).astype(np.int16)
        land = np.asarray(z["land"]).astype(bool)
        lat = np.asarray(z["lat"], dtype=float)
        grid_deg = float(z["grid_deg"])

    ocean = ~land
    freshwater = river | (lake_id > 0)
    lake_ids = sorted(int(i) for i in np.unique(lake_id) if i > 0)

    km_per_cell = grid_deg * 110.57
    rows = []
    for iterations in range(0, 7):
        connected = binary_dilation(freshwater, iterations=iterations) if iterations else freshwater
        components, _ = label(connected)
        touching = set(np.unique(components[binary_dilation(ocean, iterations=1)])) - {0}
        endorheic = []
        for identifier in lake_ids:
            comps = set(np.unique(components[lake_id == identifier])) - {0}
            if not (comps & touching):
                endorheic.append(identifier)
        rows.append({
            "dilation_cells": iterations,
            "gap_tolerance_km": round(iterations * km_per_cell, 1),
            "endorheic_lake_ids": endorheic,
            "endorheic_count": len(endorheic),
            "river_component_count": int(label(connected)[1]),
        })

    verdict_stable = len({r["endorheic_count"] for r in rows}) == 1
    result = {
        "status": "fragility_audit",
        "question": "『終端湖』判定は作図上の隙間に対して頑健か",
        "cell_km": round(km_per_cell, 1),
        "sweep": rows,
        "verdict_stable_across_tolerance": verdict_stable,
        "interpretation": (
            "許容ギャップを変えても終端湖の集合が変わらないなら、判定は作図の隙間に頑健。"
            "変わるなら、終端湖に基づく水収支の等式（A_lake*E_lake = A_basin*R）は"
            "**使ってはならない** — 位相が観測ではなく作図の産物だから"
        ),
        "user_caveats_2026_07_23": [
            "河川・湖は作者の予断であり気候で棄却されうる（＝入力ではなく監査仮説）",
            "終端湖が多すぎるのは既知の懸念。伏流の可能性がある",
            "有名な池を大きな湖として描いている可能性がある",
            "地図の設定上の位置づけは『デーレ人に聞き取りして描かせた図』＝作中の伝聞資料",
            "確度は『あのへんにあるんじゃん？』程度として使うこと",
        ],
    }
    (HYDRO / "topology_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # コンソールは cp932 のことがあるので ensure_ascii=True で落ちないようにする
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
