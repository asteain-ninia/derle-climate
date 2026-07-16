from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)

    earth_source = ROOT / "02_current_models" / "v06_earth" / "earth_model_v06.npz"
    shukkai_source = ROOT / "02_current_models" / "v05_shukkai" / "climate_model_v05.npz"

    with np.load(earth_source) as source:
        earth_path = PROCESSED / "earth_geography_1deg.npz"
        np.savez_compressed(
            earth_path,
            land=source["land"].astype(bool),
            ocean=(~source["land"].astype(bool)),
            elev=source["elev"],
            lat=source["lat"],
            lon=source["lon"],
        )

    with np.load(shukkai_source) as source:
        land = source["shukkai_land"].astype(bool)
        shukkai_path = PROCESSED / "shukkai_geography_1deg_inferred.npz"
        np.savez_compressed(
            shukkai_path,
            land=land,
            ocean=~land,
            elev=source["shukkai_elev"],
            lat=source["lat"],
            lon=source["lon"],
        )

    manifest = {
        "generated_by": "scripts/bootstrap_processed_inputs.py",
        "datasets": [
            {
                "path": earth_path.relative_to(ROOT).as_posix(),
                "sha256": sha256(earth_path),
                "source": earth_source.relative_to(ROOT).as_posix(),
                "derivation": "land, ocean, elevation and coordinates copied without resampling",
            },
            {
                "path": shukkai_path.relative_to(ROOT).as_posix(),
                "sha256": sha256(shukkai_path),
                "source": shukkai_source.relative_to(ROOT).as_posix(),
                "derivation": "land and elevation copied without resampling; ocean is logical complement; SST anomaly remains inferred at runtime",
            },
        ],
    }
    manifest_path = ROOT / "data" / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

