"""①②の見出し数値を固定するガードテスト（2026-07-21）.

独立レビュー指摘C: `outputs/analog_blockcv_earth/summary.json` は `--k` 再実行で
黙って上書きされる（TAKEOVER_AUDIT 地雷2と同型の再発リスク）。正は k=40 版であり、
報告書 `reports/GLOBAL_ANALOGS_2026-07-20.md` が引く数値をここで固定する。

意図的に値を更新する場合は、報告書と本テストを同時に書き換えること。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLOCKCV_K40 = ROOT / "outputs" / "analog_blockcv_earth" / "summary_k40.json"
ANALOG_MAP = ROOT / "outputs" / "global_analog_map" / "summary.json"
SCENARIO_AGREEMENT = ROOT / "outputs" / "global_analog_map" / "scenario_agreement.json"

pytestmark = pytest.mark.skipif(
    not BLOCKCV_K40.exists(), reason="analog outputs not generated in this checkout"
)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_blockcv_contract_is_k40_official_split():
    contract = load(BLOCKCV_K40)["contract"]
    assert contract["k"] == 40
    assert contract["fold_count"] == 6
    # 公式厳格OOFの再現条件（スクリプト既定の24.0ではない）
    assert contract["buffer_deg"] == 15.0
    assert len(contract["descriptors"]) == 10
    # 分類器は配備と同一
    assert contract["classifier"]["dry_threshold_scale"] == 0.94
    assert contract["classifier"]["desert_fraction"] == 0.54
    assert contract["classifier"]["highland_min_m"] == 2800.0


def test_blockcv_headline_accuracies():
    variants = load(BLOCKCV_K40)["variants"]
    expected = {
        "class_majority": (0.3874, 0.6308),
        "tp_direct_idw": (0.3683, 0.6182),
        "t_anom_p_direct_idw": (0.4263, 0.6331),
    }
    for name, (detailed, broad) in expected.items():
        assert variants[name]["detailed_accuracy"] == pytest.approx(detailed, abs=5e-5), name
        assert variants[name]["broad_accuracy"] == pytest.approx(broad, abs=5e-5), name


def test_gate_semantics_ordering_holds():
    """採用系(A)はゲート差が最大、C変種はゲートがほぼ効かない — A採用の根拠そのもの."""
    variants = load(BLOCKCV_K40)["variants"]
    gate_a = variants["class_majority"]["gate_conditional"]["in_minus_out_detailed_pt"]
    gate_c = variants["t_anom_p_direct_idw"]["gate_conditional"]["in_minus_out_detailed_pt"]
    assert gate_a == pytest.approx(12.34, abs=0.05)
    assert gate_c == pytest.approx(1.92, abs=0.05)
    assert gate_a > gate_c * 5, "A のゲート意味論優位が失われている"
    assert load(BLOCKCV_K40)["contract"]["gate_pass_area_weighted_pct"] == pytest.approx(59.67, abs=0.05)


@pytest.mark.skipif(not ANALOG_MAP.exists(), reason="global analog map not generated")
def test_shukkai_analog_map_headline():
    summary = load(ANALOG_MAP)
    assert summary["contract"]["k"] == 40
    expected_gate = {"shallow_shelf": 65.34, "rift_trench": 64.00, "deep_strait": 63.51}
    for scenario, gate in expected_gate.items():
        report = summary["scenarios"][scenario]
        assert report["gate_pass_pct_area"] == pytest.approx(gate, abs=0.05), scenario
        # 転写Pは惑星拘束690mmを大きく超える（絶対量を使わない根拠）
        assert report["implied_land_precip_mm"] > 900.0, scenario


@pytest.mark.skipif(not SCENARIO_AGREEMENT.exists(), reason="scenario agreement not generated")
def test_bathymetry_scenarios_agree_outside_deladua():
    stats = load(SCENARIO_AGREEMENT)
    assert stats["detailed_unanimous_pct"] == pytest.approx(93.48, abs=0.05)
    assert stats["broad_unanimous_pct"] == pytest.approx(93.84, abs=0.05)
    # 係争は少数かつ局在（海底1案化が全球に波及しないことの根拠）
    assert stats["detailed_all_differ_pct"] < 5.0
