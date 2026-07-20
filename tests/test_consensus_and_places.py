"""合意度マップ・地名解決のガードテスト（2026-07-20）.

データ生成物に依存しない純関数と、成果物の構造契約のみを検査する。
重い再計算はしない（テスト全体の軽量性を守る）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shukkai_climate.analogs import load_analog_regions, resolve_region_indices

REGIONS_JSON = ROOT / "config" / "earth_analog_regions.json"
CONSENSUS_SUMMARY = ROOT / "outputs" / "consensus_map" / "summary.json"
DOSSIER = ROOT / "outputs" / "consensus_map" / "contested_dossier.json"


def test_region_boxes_are_wellformed():
    regions = load_analog_regions(REGIONS_JSON)
    assert len(regions) >= 50
    for region in regions:
        lon_min, lon_max, lat_min, lat_max = region["box"]
        assert -180.0 <= lon_min < lon_max <= 180.0, region["name"]
        assert -90.0 <= lat_min < lat_max <= 90.0, region["name"]
        assert region["name"].strip()


def test_resolve_region_indices_priority_and_misses():
    regions = load_analog_regions(REGIONS_JSON)
    names = [region["name"] for region in regions]
    # 特殊ボックスが一般ボックスより先に当たる（順序＝優先度）
    lat = np.array([-47.0, 40.0, np.nan])
    lon = np.array([-68.0, -100.0, 0.0])
    resolved = resolve_region_indices(lat, lon, regions)
    assert names[resolved[0]] == "パタゴニア東岸（雨陰の乾燥地）"
    assert resolved[1] >= 0  # 北米のどこか（一般受け皿でも可）
    assert resolved[2] == -1  # 非有限は未解決


def test_resolve_region_indices_shape_and_ocean_default():
    regions = load_analog_regions(REGIONS_JSON)
    lat = np.full((3, 4), 0.0)
    lon = np.full((3, 4), -30.0)  # 大西洋中央: どの陸ボックスにも入らない想定
    resolved = resolve_region_indices(lat, lon, regions)
    assert resolved.shape == (3, 4)
    assert resolved.dtype == np.int16


@pytest.mark.skipif(not CONSENSUS_SUMMARY.exists(), reason="consensus outputs not generated")
def test_consensus_summary_contract():
    summary = json.loads(CONSENSUS_SUMMARY.read_text(encoding="utf-8"))
    assert summary["status"] == "decision_support_reference"
    assert summary["contract"]["systems"] == ["ml", "analog", "physics"]
    for scenario, report in summary["scenarios"].items():
        # 純物理の再計算が参考資料の保存値と一致していること（出自の健全性）
        assert report["physics_vs_hybrid_stored_agreement_pct"] == pytest.approx(100.0, abs=1e-6), scenario
        global_stats = report["regions"]["全球陸域"]
        types = global_stats["agreement_type_pct"]
        # 5型の合計は100%
        assert sum(types.values()) == pytest.approx(100.0, abs=1e-6), scenario
        # 素朴な3分類とも整合
        assert types["unanimous"] == pytest.approx(global_stats["unanimous_pct"], abs=1e-6)
        assert types["split"] == pytest.approx(global_stats["split_pct"], abs=1e-6)
        # 被覆4区分の合計も100%
        coverage = global_stats["coverage"]
        assert sum(coverage.values()) == pytest.approx(100.0, abs=1e-6), scenario


@pytest.mark.skipif(not DOSSIER.exists(), reason="dossier not generated")
def test_dossier_contract():
    dossier = json.loads(DOSSIER.read_text(encoding="utf-8"))
    assert dossier["base_scenario"] == "shallow_shelf"
    assert dossier["region_dossiers"], "region dossiers must not be empty"
    for region in dossier["region_dossiers"]:
        agreement = region["agreement_pct"]
        assert sum(agreement.values()) == pytest.approx(100.0, abs=1e-6), region["name"]
        assert region["confidence"]
        assert region["claims_summary"].count("/") == 2
    for cluster in dossier["clusters"]:
        assert cluster["dispute_kind"] in {"split", "family_vs_analog", "ml_vs_physics", "other"}
        assert cluster["what_would_settle_it"]
