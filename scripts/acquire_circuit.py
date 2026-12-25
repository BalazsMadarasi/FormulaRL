"""Download open elevation and map data around a circuit of ``configs/circuits.toml``.

Elevation comes from Mapterhorn, which mirrors national terrain models such as the
Environment Agency's 1 m LiDAR and falls back to the 30 m Copernicus model. The map is
OpenStreetMap through Overpass. Files and a manifest with checksums go to
``cache/independent/<circuit>``.
"""

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from formularl.circuits import load_circuit

TILES = "https://tiles.mapterhorn.com/{z}/{x}/{y}.webp"
OVERPASS = "https://overpass-api.de/api/interpreter"
AGENT = {"User-Agent": "circuit-geometry-research"}
TILE_PX = 512
# Finest zoom the service holds, and one that shows the horizon.
DETAIL_ZOOM, RELIEF_ZOOM = 16, 12
RELIEF_MARGIN_DEG = 0.06


def tile_place(lat: float, lon: float, zoom: int) -> tuple[float, float]:
    scale = 2**zoom
    mercator = math.asinh(math.tan(math.radians(lat))) / math.pi
    return (lon + 180) / 360 * scale, (1 - mercator) / 2 * scale


def elevation(bounds, zoom: int, path: Path) -> dict:
    """Mosaic terrain tiles into one Web Mercator GeoTIFF."""
    from rasterio import open as open_raster
    from rasterio.transform import from_origin

    south, west, north, east = bounds
    x0, y0 = map(int, tile_place(north, west, zoom))
    x1, y1 = map(int, tile_place(south, east, zoom))
    session = requests.Session()

    def fetch(tile):
        x, y = tile
        # Zooms above the best local source are missing, so take the parent there.
        for up in range(5):
            url = TILES.format(z=zoom - up, x=x >> up, y=y >> up)
            answer = session.get(url, headers=AGENT, timeout=30)
            if answer.status_code == 200:
                break
        answer.raise_for_status()
        rgb = Image.open(BytesIO(answer.content)).convert("RGB")
        r, g, b = np.moveaxis(np.asarray(rgb, dtype=np.float32), -1, 0)
        z = r * 256 + g + b / 256 - 32768
        if up:
            size = TILE_PX >> up
            i, j = (y % 2**up) * size, (x % 2**up) * size
            part = Image.fromarray(z[i : i + size, j : j + size])
            z = np.asarray(part.resize((TILE_PX, TILE_PX), Image.Resampling.BILINEAR))
        return x, y, z, zoom - up

    tiles = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
    grid = np.empty(((y1 - y0 + 1) * TILE_PX, (x1 - x0 + 1) * TILE_PX), np.float32)
    levels = set()
    with ThreadPoolExecutor(8) as pool:
        for x, y, z, level in pool.map(fetch, tiles):
            i, j = (y - y0) * TILE_PX, (x - x0) * TILE_PX
            grid[i : i + TILE_PX, j : j + TILE_PX] = z
            levels.add(level)
    world = 2 * math.pi * 6378137
    pixel = world / 2**zoom / TILE_PX
    transform = from_origin(
        x0 * TILE_PX * pixel - world / 2, world / 2 - y0 * TILE_PX * pixel, pixel, pixel
    )
    with open_raster(
        path,
        "w",
        driver="GTiff",
        height=grid.shape[0],
        width=grid.shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:3857",
        transform=transform,
        compress="deflate",
    ) as file:
        file.write(grid, 1)
    return {
        "url": TILES,
        "tiles": len(tiles),
        "zoom_levels": sorted(levels),
        "cell_m": pixel * math.cos(math.radians((south + north) / 2)),
    }


def land_cover(bounds, path: Path) -> dict:
    box = ",".join(map(str, bounds))
    keys = "natural|landuse|building|leisure|water|surface|amenity"
    query = (
        f"[out:json][timeout:90];(way({box})"
        f'(if:count_tags()>0);relation[~"^({keys})$"~"."]({box}););out tags geom;'
    )
    answer = requests.post(OVERPASS, data={"data": query}, headers=AGENT, timeout=120)
    answer.raise_for_status()
    count = len(answer.json()["elements"])
    path.write_bytes(answer.content)
    return {"url": OVERPASS, "query": query, "elements": count}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("circuit", help="Its key in the registry")
    args = parser.parse_args()
    circuit = load_circuit(args.circuit)
    folder = circuit.cache
    folder.mkdir(parents=True, exist_ok=True)
    margin = RELIEF_MARGIN_DEG
    south, west, north, east = circuit.bounds
    # Keep the horizon square in metres.
    wide = margin / math.cos(math.radians(south))
    jobs = {
        "dtm.tif": lambda path: elevation(circuit.bounds, DETAIL_ZOOM, path),
        "relief.tif": lambda path: elevation(
            (south - margin, west - wide, north + margin, east + wide),
            RELIEF_ZOOM,
            path,
        ),
        "osm_landcover.json": lambda path: land_cover(circuit.bounds, path),
    }
    record = folder / "acquisition.json"
    manifest = json.loads(record.read_text(encoding="utf-8")) if record.exists() else {}
    for name, job in jobs.items():
        path = folder / name
        if path.exists():
            print(f"Keeping {path}")
            continue
        details = job(path)
        manifest[name] = {
            **details,
            "bounds": circuit.bounds,
            "retrieved_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "source": "© OpenStreetMap contributors, ODbL 1.0"
            if name.startswith("osm")
            else f"{circuit.elevation}, through Mapterhorn",
        }
        record.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(path, details)


if __name__ == "__main__":
    main()
