from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
from netCDF4 import Dataset


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ACCESSED = date(2026, 7, 16).isoformat()

KOPPEN_ARTICLE = "https://api.figshare.com/v2/articles/21789074"
KOPPEN_TIF = {
    "url": "https://ndownloader.figshare.com/files/61012822",
    "name": "koppen_geiger_tif_v2.zip",
    "md5": "7fc2f5a15d4f5fe0ce59c9a9b502aa09",
    "figshare_file_id": 61012822,
}
KOPPEN_CLIMATE = {
    "url": "https://ndownloader.figshare.com/files/61012813",
    "name": "climate_data_1p0_v2.zip",
    "md5": "127f33b2eb642f83384038f76e88a210",
    "figshare_file_id": 61012813,
}
ETOPO_DAP = (
    "https://www.ngdc.noaa.gov/thredds/dodsC/global/ETOPO2022/60s/"
    "60s_surface_elev_netcdf/ETOPO_2022_v1_60s_N90W180_surface.nc"
)


def digest(path: Path, algorithm: str = "sha256") -> str:
    value = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def download(spec: dict[str, object]) -> Path:
    destination = RAW / str(spec["name"])
    if destination.exists() and digest(destination, "md5") == spec["md5"]:
        print(f"verified {destination.relative_to(ROOT)}")
        return destination
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(str(spec["url"]), headers={"User-Agent": "shukkai-climate/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)
    if digest(temporary, "md5") != spec["md5"]:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"MD5 mismatch for {spec['url']}")
    temporary.replace(destination)
    print(f"downloaded {destination.relative_to(ROOT)}")
    return destination


def find_member(archive: zipfile.ZipFile, suffix: str) -> str:
    matches = [name for name in archive.namelist() if name.replace("\\", "/").endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one archive member ending in {suffix!r}; found {matches}")
    return matches[0]


def extract_member(archive_path: Path, suffix: str, destination: Path) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        member = find_member(archive, suffix)
        with archive.open(member) as source, destination.open("wb") as output:
            shutil.copyfileobj(source, output)
    print(f"extracted {destination.relative_to(ROOT)}")


def fetch_etopo() -> Path:
    destination = PROCESSED / "etopo2022_surface_1deg.npz"
    indices_lat = np.arange(29, 10800, 60)
    indices_lon = np.arange(29, 21600, 60)
    with Dataset(ETOPO_DAP) as dataset:
        lat_ascending = np.asarray(dataset.variables["lat"][indices_lat])
        lon = np.asarray(dataset.variables["lon"][indices_lon])
        elevation_ascending = np.asarray(dataset.variables["z"][indices_lat, indices_lon])
    source_lat = lat_ascending[::-1]
    source_lon = lon
    lat = 89.5 - np.arange(180)
    lon = -179.5 + np.arange(360)
    elevation = elevation_ascending[::-1].astype(np.float32)
    land = elevation > 0
    np.savez_compressed(
        destination,
        elev=elevation,
        land=land,
        ocean=~land,
        lat=lat,
        lon=lon,
        source_sample_lat=source_lat,
        source_sample_lon=source_lon,
        sampling="nearest source cell to each 1-degree model-cell center from ETOPO 2022 60 arc-second ice-surface elevation",
    )
    print(f"fetched {destination.relative_to(ROOT)}")
    return destination


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    tif_archive = download(KOPPEN_TIF)
    climate_archive = download(KOPPEN_CLIMATE)
    koppen_tif = PROCESSED / "koppen_geiger_1991_2020_1deg.tif"
    legend = PROCESSED / "koppen_geiger_legend.txt"
    climate_nc = PROCESSED / "koppen_climate_1991_2020_1deg.nc"
    extract_member(tif_archive, "1991_2020/koppen_geiger_1p0.tif", koppen_tif)
    extract_member(tif_archive, "legend.txt", legend)
    extract_member(climate_archive, "1991_2020/ensemble_mean_1p0.nc", climate_nc)
    etopo = fetch_etopo()

    manifest_path = ROOT / "data" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    external = [
        {
            "id": "beck-koppen-geiger-v2-1991-2020-1deg",
            "path": koppen_tif.relative_to(ROOT).as_posix(),
            "sha256": digest(koppen_tif),
            "source_url": KOPPEN_TIF["url"],
            "source_archive_md5": KOPPEN_TIF["md5"],
            "figshare_file_id": KOPPEN_TIF["figshare_file_id"],
            "article_api": KOPPEN_ARTICLE,
            "doi": "10.6084/m9.figshare.21789074.v2",
            "publication_doi": "10.1038/s41597-023-02549-6",
            "version": "Figshare version 2, corrected 2026-01-14",
            "period": "1991-2020",
            "resolution": "1 degree",
            "license": "CC BY 4.0",
            "accessed": ACCESSED,
        },
        {
            "id": "beck-underpinning-climate-v2-1991-2020-1deg",
            "path": climate_nc.relative_to(ROOT).as_posix(),
            "sha256": digest(climate_nc),
            "source_url": KOPPEN_CLIMATE["url"],
            "source_archive_md5": KOPPEN_CLIMATE["md5"],
            "figshare_file_id": KOPPEN_CLIMATE["figshare_file_id"],
            "doi": "10.6084/m9.figshare.21789074.v2",
            "version": "Figshare version 2, corrected 2026-01-14",
            "period": "1991-2020",
            "resolution": "1 degree",
            "license": "CC BY 4.0",
            "accessed": ACCESSED,
        },
        {
            "id": "noaa-etopo-2022-surface-1deg-sample",
            "path": etopo.relative_to(ROOT).as_posix(),
            "sha256": digest(etopo),
            "source_url": ETOPO_DAP,
            "doi": "10.25921/fd45-gt74",
            "version": "ETOPO 2022 v1",
            "resolution": "1 degree cell-center sample from 60 arc-second source",
            "vertical_datum": "EGM2008",
            "license": "CC0-1.0 / U.S. public domain",
            "accessed": ACCESSED,
        },
    ]
    manifest["external_datasets"] = external
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"external_datasets": external}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
