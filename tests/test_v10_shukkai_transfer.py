from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_temperature_transfer_improves_will_without_overdrying_shanteriya() -> None:
    results = json.loads((ROOT / "reports" / "shukkai_v10_ablation.json").read_text(encoding="utf-8"))
    temperature = results["temperature_v10"]
    full_hydro = results["temperature_plus_hydro_v10"]
    assert temperature["will"]["arid_pct"] >= 50
    assert temperature["shanteriya"]["arid_pct"] < 50
    assert temperature["global_land"]["arid_pct"] - results["v05_reconstructed_baseline"]["global_land"]["arid_pct"] > 5
    assert full_hydro["shanteriya"]["arid_pct"] - temperature["shanteriya"]["arid_pct"] > 20


def test_rejected_hydro_transfer_is_documented() -> None:
    config = json.loads((ROOT / "config" / "v10_shukkai.json").read_text(encoding="utf-8"))
    assert len(config["held_out_after_ablation"]) == 1
    assert "moisture" in config["held_out_after_ablation"][0].lower()
