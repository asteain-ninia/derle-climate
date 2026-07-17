from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np


SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]
sys.path.insert(0, str(ROOT / "02_current_models" / "v11_shukkai"))

from simulate_shukkai_v11 import load_physics
from simulate_shukkai_v11_tilt_temperature_sweep import (
    plot_heatmaps,
    plot_map_matrix,
    run_tag,
)


def main() -> None:
    output_dir = ROOT / "outputs" / "v11_shukkai_tilt_temperature_sweep"
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    temperatures = [float(value) for value in summary["global_mean_temperature_c"]]
    tilts = [float(value) for value in summary["axial_tilt_deg"]]
    maps: dict[str, np.ndarray] = {}
    corrected_maps: dict[str, np.ndarray] = {}
    diagnostics: dict[str, dict[str, object]] = {}
    land = None
    for tilt in tilts:
        for temperature in temperatures:
            tag = run_tag(temperature, tilt)
            with np.load(output_dir / f"annual_{tag}.npz") as arrays:
                if land is None:
                    land = np.asarray(arrays["land"], dtype=bool)
                maps[tag] = np.asarray(arrays["K"], dtype=np.int16)
                corrected_maps[tag] = np.asarray(arrays["K_season_aligned"], dtype=np.int16)
            diagnostics[tag] = summary["runs"][tag]["shanteriya_season_diagnostic"]
    assert land is not None
    physics = load_physics()
    font = physics["fp"]
    bold_font = physics["fpb"]
    plot_map_matrix(
        temperatures,
        tilts,
        maps,
        land,
        output_dir / "出界_v11_平均気温x地軸傾斜_全球気候圏_修正前.png",
        font,
        bold_font,
        title="出界 v0.11：平均気温 × 地軸傾斜（修正前区分・1°探索）",
    )
    plot_map_matrix(
        temperatures,
        tilts,
        corrected_maps,
        land,
        output_dir / "出界_v11_平均気温x地軸傾斜_全球気候圏_修正版.png",
        font,
        bold_font,
        title="出界 v0.11：平均気温 × 地軸傾斜（修正版・1°探索）",
    )
    plot_map_matrix(
        temperatures,
        tilts,
        maps,
        land,
        output_dir / "出界_v11_平均気温x地軸傾斜_シャンテリャ_修正前.png",
        font,
        bold_font,
        title="シャンテリャ：平均気温 × 地軸傾斜（修正前区分）",
        zoom=(-50.0, -14.0, 10.0, 48.0),
        diagnostics=diagnostics,
    )
    plot_map_matrix(
        temperatures,
        tilts,
        corrected_maps,
        land,
        output_dir / "出界_v11_平均気温x地軸傾斜_シャンテリャ_修正版.png",
        font,
        bold_font,
        title="シャンテリャ：平均気温 × 地軸傾斜（修正版）",
        zoom=(-50.0, -14.0, 10.0, 48.0),
        diagnostics=diagnostics,
        diagnostic_prefix="season_aligned",
    )
    plot_heatmaps(
        temperatures,
        tilts,
        diagnostics,
        output_dir / "出界_v11_平均気温x地軸傾斜_シャンテリャ指標_修正版.png",
        font,
        bold_font,
    )
    archive_path = ROOT / "outputs" / "shukkai_tilt_temperature_sweep_v11.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in output_dir.iterdir():
            if path.is_file():
                archive.write(path, arcname=f"outputs/{path.name}")
        for path, arcname in (
            (
                ROOT / "02_current_models" / "v11_shukkai" / "simulate_shukkai_v11_tilt_temperature_sweep.py",
                "02_current_models/v11_shukkai/simulate_shukkai_v11_tilt_temperature_sweep.py",
            ),
            (ROOT / "scripts" / "render_v11_tilt_temperature_sweep.py", "scripts/render_v11_tilt_temperature_sweep.py"),
            (ROOT / "scripts" / "evaluate_v11_season_phase_fix.py", "scripts/evaluate_v11_season_phase_fix.py"),
            (ROOT / "config" / "v11_shukkai_tilt_temperature_sweep.json", "config/v11_shukkai_tilt_temperature_sweep.json"),
            (ROOT / "config" / "v11_shukkai.json", "config/v11_shukkai.json"),
            (ROOT / "src" / "shukkai_climate" / "emulator_v11.py", "src/shukkai_climate/emulator_v11.py"),
            (ROOT / "reports" / "SHUKKAI_TILT_TEMPERATURE_SWEEP_V11.md", "reports/SHUKKAI_TILT_TEMPERATURE_SWEEP_V11.md"),
            (ROOT / "reports" / "earth_validation_v11.json", "reports/earth_validation_v11.json"),
        ):
            archive.write(path, arcname=arcname)
        model_dir = ROOT / "02_current_models" / "v11_earth" / "models"
        for model_path in model_dir.iterdir():
            if model_path.is_file():
                archive.write(model_path, arcname=f"models/{model_path.name}")


if __name__ == "__main__":
    main()
