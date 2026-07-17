from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import zoom


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "tmp" / "pdfs" / "shukkai_terrain_only.png"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "shukkai_geography_05deg_ai.npz"
DEFAULT_REFERENCE = ROOT / "data" / "processed" / "shukkai_geography_1deg_inferred.npz"

# Exact Illustrator fills recovered from the source map. The five land fills
# are ordered from 第一分高面 (lowland) to 第五分高面 (highest terrain).
PALETTE_RGB = np.asarray(
    [
        [85, 111, 181],
        [127, 184, 110],
        [199, 219, 122],
        [204, 154, 69],
        [153, 90, 50],
        [102, 51, 1],
    ],
    dtype=np.int16,
)

# Numeric bounds are specified in 00_read_me/PROJECT_CONTEXT.md. The fifth
# face is open-ended; it must not be turned into a uniform 3000 m plateau.
ELEVATION_MIN_M_BY_PALETTE = np.asarray([0.0, 0.0, 200.0, 500.0, 1000.0, 2000.0])
ELEVATION_MAX_M_BY_PALETTE = np.asarray([0.0, 200.0, 500.0, 1000.0, 2000.0, np.inf])


def build(
    source: Path,
    reference: Path,
    output: Path,
    width: int,
    height: int,
) -> dict[str, object]:
    source_image = Image.open(source).convert("RGB")
    image = source_image.resize(
        (width, height),
        Image.Resampling.NEAREST,
    )
    rgb = np.asarray(image, dtype=np.int16)
    squared_distance = np.sum(
        (rgb[:, :, None, :] - PALETTE_RGB[None, None, :, :]) ** 2,
        axis=3,
    )
    palette_index = np.argmin(squared_distance, axis=2).astype(np.uint8)
    land = palette_index > 0
    ocean = ~land

    # The archived 1-degree model contains the continuous ridge/foothill
    # structure that was used before this source-map recovery. Interpolate that
    # structure, then clamp every high-resolution source face to its documented
    # numeric interval. This adds no named-region or climate-setting adjustment.
    with np.load(reference) as reference_geography:
        reference_elevation = np.asarray(reference_geography["elev"], dtype=float)
    reference_highres = zoom(
        reference_elevation,
        (height / reference_elevation.shape[0], width / reference_elevation.shape[1]),
        order=1,
    )[:height, :width]
    elevation = np.zeros(land.shape, dtype=float)
    for index in range(1, len(PALETTE_RGB)):
        face = palette_index == index
        lower = ELEVATION_MIN_M_BY_PALETTE[index]
        upper = ELEVATION_MAX_M_BY_PALETTE[index]
        elevation[face] = np.clip(reference_highres[face], lower, upper)
    elevation = np.where(land, elevation, 0.0).astype(np.float32)
    longitude = -180.0 + (np.arange(width) + 0.5) * 360.0 / width
    latitude = 90.0 - (np.arange(height) + 0.5) * 180.0 / height

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        land=land,
        ocean=ocean,
        elev=elevation,
        lat=latitude,
        lon=longitude,
        palette_index=palette_index,
        palette_rgb=PALETTE_RGB.astype(np.uint8),
        elevation_min_m_by_palette=ELEVATION_MIN_M_BY_PALETTE,
        elevation_max_m_by_palette=ELEVATION_MAX_M_BY_PALETTE,
        reference_elevation_1deg=reference_highres.astype(np.float32),
        source_artboard_pixels=np.asarray([source_image.width, source_image.height]),
    )
    cell_degrees = 360.0 / width
    return {
        "source": str(source),
        "continuous_elevation_reference": str(reference),
        "output": str(output),
        "shape": [height, width],
        "cell_degrees": cell_degrees,
        "land_cells": int(land.sum()),
        "land_fraction": float(land.mean()),
        "elevation_m": {
            "minimum_land": float(elevation[land].min()),
            "median_land": float(np.median(elevation[land])),
            "maximum_land": float(elevation[land].max()),
        },
        "regional_adjustments": False,
        "numeric_contract": "0-200, 200-500, 500-1000, 1000-2000, and >2000 m; the open fifth face retains the archived continuous ridge structure.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the 0.5-degree Shukkai terrain grid from the source Illustrator fills"
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=360)
    args = parser.parse_args()
    if args.width != 2 * args.height:
        raise ValueError("The global equirectangular grid must have a 2:1 aspect ratio")
    print(
        json.dumps(
            build(args.source, args.reference, args.output, args.width, args.height),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
