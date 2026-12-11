"""Acquire bounded SPW historical RGB views for checking the available road deck."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlencode
from warnings import catch_warnings, simplefilter

import rasterio
import requests
from rasterio.errors import NotGeoreferencedWarning
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds

from scripts.acquire_spa_spw import (
    AOI,
    ARCGIS,
    CATALOGUE,
    CC_BY,
    collect_features,
    dates_from_milliseconds,
    source_is_cached,
    store_source,
    write_json,
)

IMAGE_ID = "65a07fc7-b1d8-4bb3-b5c6-d0019a782097"
INDEX_ID = "1850e4a7-dd0f-4af3-8c77-441b67e6951e"
BOXES = {
    "eau_rouge": (263690, 126875, 263840, 127065),
    "raidillon": (263850, 126600, 264035, 126850),
    "middle_sector": (263690, 125930, 264015, 126100),
    "grid": (263385, 126905, 263565, 127125),
    "boundary_check": (263040, 125365, 263255, 125565),
}


def acquire(output: Path) -> None:
    output.mkdir(exist_ok=True, parents=True)
    manifest_path = output / "spw_historical_ortho_manifest.json"
    manifest = (
        json.loads(manifest_path.read_bytes())
        if manifest_path.exists()
        else {"files": {}}
    )
    with requests.Session() as session:
        index_file = output / "orthophoto_2022_spring_grid.json"
        if not source_is_cached(index_file, manifest):
            index, urls = collect_features(
                session,
                "IMAGERIE/ORTHO_MAILLAGE_TUILAGE_2022_PRINTEMPS/MapServer/1",
                AOI,
            )
            tiles = [feature["attributes"] for feature in index["features"]]
            epochs = sorted(
                set(
                    dates_from_milliseconds(
                        [tile["DATE_FIRST"] for tile in tiles]
                        + [tile["DATE_LAST"] for tile in tiles]
                    )
                )
            )
            if epochs != ["2022-04-18"]:
                raise ValueError(f"Unexpected historical image epochs: {epochs}")
            write_json(index_file, index)
            store_source(
                index_file,
                {
                    "source_urls": urls,
                    "catalogue": f"{CATALOGUE}/{INDEX_ID}.html",
                    "license": CC_BY,
                    "measurement_dates": epochs,
                    "tile_ids": [tile["IMAGE_NAME"] for tile in tiles],
                },
                manifest,
            )
            write_json(manifest_path, manifest)

        service = ARCGIS.replace("/rest/services", "/services")
        for label, bounds in BOXES.items():
            path = output / f"orthophoto_2022_map_{label}.tif"
            if source_is_cached(path, manifest):
                continue
            xmin, ymin, xmax, ymax = bounds
            width, height = (xmax - xmin) * 4, (ymax - ymin) * 4
            params = {
                "service": "WMS",
                "request": "GetMap",
                "version": "1.1.1",
                "format": "image/png24",
                "layers": "0",
                "styles": "",
                "srs": "EPSG:31370",
                "bbox": ",".join(map(str, bounds)),
                "width": width,
                "height": height,
            }
            url = f"{service}/IMAGERIE/ORTHO_2022_PRINTEMPS/MapServer/WMSServer?{urlencode(params)}"
            response = session.get(url, timeout=60)
            response.raise_for_status()
            if not response.content.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError(f"WMS did not return the expected RGB image at {url}.")
            with catch_warnings():
                simplefilter("ignore", NotGeoreferencedWarning)
                with MemoryFile(response.content) as memory, memory.open() as image:
                    pixels = image.read()
            if (
                pixels.shape != (3, height, width)
                or not pixels.any()
                or pixels.min() == pixels.max()
            ):
                raise ValueError(f"WMS returned blank or invalid image at {url}.")
            tmp = path.with_suffix(".tif.part")
            with rasterio.open(
                tmp,
                "w",
                driver="GTiff",
                width=width,
                height=height,
                count=3,
                dtype="uint8",
                crs="EPSG:31370",
                transform=from_bounds(*bounds, width, height),
                compress="deflate",
            ) as file:
                file.write(pixels)
                file.update_tags(
                    source_url=url, attribution=CC_BY, acquisition_date="2022-04-18"
                )
            tmp.replace(path)
            store_source(
                path,
                {
                    "catalogue": f"{CATALOGUE}/{IMAGE_ID}.html",
                    "source_url": url,
                    "source_png_sha256": sha256(response.content).hexdigest(),
                    "licence": CC_BY,
                    "horizontal_epsg": 31370,
                    "native_tile_planimetric_accuracy_m": 1.0,
                    "local_acquired": "2022-04-18",
                    "bounds": bounds,
                    "resolution_m": 0.25,
                    "limitations": "Rendered RGB view. Imagery postdates the February/March 2022 elevation campaign.",
                },
                manifest,
            )
            write_json(manifest_path, manifest)
            print(f"{path.name}: {path.stat().st_size} bytes", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("cache/independent/spa"))
    acquire(parser.parse_args().output)


if __name__ == "__main__":
    main()
