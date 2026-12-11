"""Clip SPW's historical DTM from the public Mapterhorn source COG archive."""

import argparse
import json
import tarfile
from io import SEEK_CUR, SEEK_END, SEEK_SET, RawIOBase
from pathlib import Path

import rasterio
import requests
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

from scripts.acquire_spa_spw import (
    AOI,
    CATALOGUE,
    CC_BY,
    CRS,
    DTM_ID,
    source_is_cached,
    store_source,
    write_json,
)

ARCHIVE = "https://data.source.coop/mapterhorn/mapterhorn/sources/bewallonie.tar"
ARCHIVE_BYTES = 72_838_912_000
ARCHIVE_ETAG = '"7f1e2f2dcdf60c67967fabbfd9ab75f7-8684"'
UPSTREAM = (
    "https://github.com/mapterhorn/mapterhorn/tree/main/source-catalog/bewallonie"
)
PROCESSING = (
    "https://github.com/mapterhorn/mapterhorn/blob/main/pipelines/source_to_cog.py"
)
MEMBER_INDEX = Path("configs/spa_dtm_archive_members.json")


class COGMember(RawIOBase):
    """Expose one checked TAR member as a seekable raster without fetching the archive."""

    def __init__(self, session: requests.Session, offset: int, size: int) -> None:
        super().__init__()
        self.session = session
        self.offset = offset
        self.size = size
        self.position = 0
        self.cache_start = 0
        self.cache = b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = SEEK_SET) -> int:
        self.position = {SEEK_SET: 0, SEEK_CUR: self.position, SEEK_END: self.size}[
            whence
        ] + offset
        if self.position < 0:
            raise ValueError("Cannot seek before the start of the TIFF member")
        return self.position

    def read(self, size: int = -1) -> bytes:
        start = self.position
        end = self.size if size < 0 else min(start + size, self.size)
        if end <= start:
            return b""
        if not self.cache_start <= start <= end <= self.cache_start + len(self.cache):
            block_end = min(max(end, start + 262_144), self.size)
            a, b = self.offset + start, self.offset + block_end - 1
            with self.session.get(
                ARCHIVE,
                headers={"Range": f"bytes={a}-{b}", "If-Match": ARCHIVE_ETAG},
                timeout=30,
                stream=True,
            ) as response:
                if (
                    response.status_code != 206
                    or response.headers.get("Content-Range")
                    != f"bytes {a}-{b}/{ARCHIVE_BYTES}"
                    or response.headers.get("ETag") != ARCHIVE_ETAG
                ):
                    raise RuntimeError(
                        f"DTM archive member range failed: HTTP {response.status_code}"
                    )
                block = response.raw.read(b - a + 1)
            if len(block) != b - a + 1:
                raise RuntimeError("DTM archive member range ended prematurely")
            self.cache, self.cache_start = block, start
        self.position = end
        return self.cache[start - self.cache_start : end - self.cache_start]

    def readinto(self, buffer: bytearray) -> int:
        block = self.read(len(buffer))
        buffer[: len(block)] = block
        return len(block)


def clip_member(
    session: requests.Session, name: str, member: dict, output: Path, manifest: dict
) -> None:
    path = output / f"spw_dtm_{Path(name).stem.rsplit('_tile_', 1)[1]}.tif"
    if source_is_cached(path, manifest):
        return
    header_offset = member["byte_offset"] - tarfile.BLOCKSIZE
    with COGMember(session, header_offset, tarfile.BLOCKSIZE) as stream:
        header = tarfile.TarInfo.frombuf(
            stream.read(), encoding="utf-8", errors="strict"
        )
    if header.name != name or header.size != member["size"] or not header.isfile():
        raise ValueError(f"DTM archive member does not match the pinned index: {name}")

    def open_member(file: str, mode: str = "rb") -> COGMember:
        if not mode.startswith("r"):
            raise ValueError(f"DTM archive member is read-only: {mode}")
        if Path(file).name not in {Path(name).name, "test"}:
            raise FileNotFoundError(file)
        return COGMember(session, member["byte_offset"], member["size"])

    with (
        rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"),
        rasterio.open(Path(name).name, opener=open_member) as source,
    ):
        if source.count != 1 or source.res != (0.5, 0.5) or source.crs.to_epsg() != CRS:
            raise ValueError(
                f"Unexpected DTM projection, band count or spacing: {source.profile}"
            )
        aoi = transform_bounds("EPSG:4326", source.crs, *AOI)
        window = (
            from_bounds(*aoi, transform=source.transform)
            .round_offsets()
            .round_lengths()
        )
        window = window.intersection(
            rasterio.windows.Window(0, 0, source.width, source.height)
        )
        values = source.read(1, window=window)
        profile = {
            **source.profile,
            "driver": "GTiff",
            "width": int(window.width),
            "height": int(window.height),
            "transform": source.window_transform(window),
            "compress": "deflate",
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
        }
        bounds = rasterio.windows.bounds(window, source.transform)
    temporary = path.with_suffix(".tif.part")
    with rasterio.open(temporary, "w", **profile) as raster:
        raster.write(values, 1)
        raster.update_tags(
            source_url=ARCHIVE,
            archive_member=name,
            vertical_epsg=5710,
            attribution=CC_BY,
        )
    temporary.replace(path)
    store_source(
        path,
        {
            "source_url": ARCHIVE,
            "source_archive_etag": ARCHIVE_ETAG,
            "source_archive_member": name,
            "source_archive_member_bytes": member,
            "catalogue": f"{CATALOGUE}/{DTM_ID}.html",
            "redistribution_recipe": UPSTREAM,
            "cog_encoding_recipe": PROCESSING,
            "license": CC_BY,
            "horizontal_epsg": CRS,
            "vertical_epsg": 5710,
            "resolution_m": 0.5,
            "bounds": bounds,
            "local_lidar_tile_flight_dates": ["2022-02-28", "2022-03-03"],
            "limitation": "Clipped Mapterhorn re-encoding of bare-earth SPW DTM. COG compression recipe sets maximum Z error to 1 mm. Verify relevant historic road deck separately.",
        },
        manifest,
    )
    write_json(output / "spw_dtm_manifest.json", manifest)
    print(f"{path.name}: {path.stat().st_size} bytes, bounds {bounds}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("cache/independent/spa"))
    arguments = parser.parse_args()
    output = arguments.output
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "spw_dtm_manifest.json"
    manifest = (
        json.loads(manifest_path.read_bytes())
        if manifest_path.exists()
        else {"files": {}}
    )
    index = json.loads(MEMBER_INDEX.read_bytes())
    if (index["archive"], index["archive_etag"], index["archive_bytes"]) != (
        ARCHIVE,
        ARCHIVE_ETAG,
        ARCHIVE_BYTES,
    ):
        raise ValueError("The pinned Spa index belongs to a different DTM archive")
    with requests.Session() as session:
        members = index["member_offsets"]
        for name, member in members.items():
            clip_member(session, name, member, output, manifest)


if __name__ == "__main__":
    main()
