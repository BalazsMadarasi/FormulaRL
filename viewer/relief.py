"""Prepare the distant SPW terrain backdrop. Run from the checkout with python -m viewer.relief."""

import json
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling

from scripts.acquire_spa_dtm import ARCHIVE_ETAG, MEMBER_INDEX, COGMember


def main() -> None:
    index = json.loads(MEMBER_INDEX.read_text())
    if index["archive_etag"] != ARCHIVE_ETAG:
        raise ValueError("Unexpected SPW archive revision")
    tiles = []
    with (
        requests.Session() as session,
        rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"),
    ):
        for name, member in index["member_offsets"].items():
            filename = Path(name).name

            def open_tile(file, mode="rb", tile=filename, entry=member):
                if Path(file).name not in {tile, "test"} or not mode.startswith("r"):
                    raise FileNotFoundError(file)
                return COGMember(session, entry["byte_offset"], entry["size"])

            with rasterio.open(filename, opener=open_tile) as src:
                if (
                    src.crs.to_epsg() != 3812
                    or src.shape != (8192, 8192)
                    or src.res != (0.5, 0.5)
                ):
                    raise ValueError(f"Unexpected DTM grid in {filename}")
                heights = src.read(
                    1, out_shape=(256, 256), masked=True, resampling=Resampling.average
                )
                if np.ma.is_masked(heights) or not np.isfinite(heights).all():
                    raise ValueError(f"Incomplete DTM in {filename}")
                tiles.append((src.bounds.left, src.bounds.top, heights))
    west = min(x for x, _, _ in tiles)
    north = max(y for _, y, _ in tiles)
    grid = np.full((512, 512), np.nan)
    for x, y, tile in tiles:
        i, j = round((north - y) / 16), round((x - west) / 16)
        grid[i : i + 256, j : j + 256] = tile
    if not np.isfinite(grid).all():
        raise ValueError("Missing or overlapping DTM tiles")
    # First two uint32s are the outer NW corner in EPSG:3812. Heights are
    # decimetres above the DNG datum, at cell centres on a 16 m grid.
    path = Path(__file__).with_name("spa-relief.bin")
    path.write_bytes(
        np.array([west, north], dtype="<u4").tobytes()
        + np.rint(grid * 10).astype("<u2").tobytes()
    )
    print(path, west, north, grid.min(), grid.max())


if __name__ == "__main__":
    main()
