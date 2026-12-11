"""Download bounded Spa extracts from the public SPW and FIA services."""

import argparse
import json
from datetime import UTC, datetime
from hashlib import file_digest
from itertools import pairwise
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from warnings import catch_warnings, simplefilter
from zoneinfo import ZoneInfo

import requests

ARCGIS = "https://geoservices.wallonie.be/arcgis/rest/services"
CATALOGUE = "https://geoportail.wallonie.be/catalogue"
FIA = "https://www.fia.com/sites/default/files/decision-document"
AOI = (5.958, 50.426, 5.979, 50.448)
CRS = 3812
CC_BY = "CC BY 4.0, Service public de Wallonie (SPW); cite source and modifications"
ORTHO_INDEX = "IMAGERIE/ORTHO_MAILLAGE_TUILAGE_2024/MapServer"
PICC = "TOPOGRAPHIE/PICC_VDIFF/MapServer"
ORTHO_ID = "a12b5915-e56e-4827-8e4c-1f774934a2b1"
LIDAR_ID = "ab14b035-c9b0-4c79-a2b6-36811fca96a1"
DTM_ID = "a004e570-99d6-4fe5-b83d-49b774409278"
DSM_ID = "5a4c28fe-d30c-493e-861e-a80ebc703b64"
ORTHO_CRS = 31370
ORTHO_X = (262900, 263650, 264400)
ORTHO_Y = (125175, 125950, 126725, 127500)
ORTHO_PIXEL_M = 0.25


def write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def collect_features(
    session: requests.Session, layer: str, aoi: tuple[float, float, float, float]
) -> tuple[dict, list[str]]:
    """Use ordered bounded pages and keep native Esri feature attributes and Z."""
    url = f"{ARCGIS}/{layer}/query"
    parameters = {
        "f": "json",
        "where": "1=1",
        "outFields": "*",
        "orderByFields": "OBJECTID ASC",
        "geometry": ",".join(map(str, aoi)),
        "geometryType": "esriGeometryEnvelope",
        "inSR": 4326,
        "outSR": CRS,
        "returnZ": "true",
        "resultRecordCount": 100,
    }
    features = []
    urls = []
    while True:
        response = session.get(
            url, params={**parameters, "resultOffset": len(features)}, timeout=40
        )
        response.raise_for_status()
        document = response.json()
        if "error" in document:
            raise RuntimeError(f"{layer}: {document['error']}")
        urls.append(response.url)
        batch = document["features"]
        features.extend(batch)
        if not document.get("exceededTransferLimit", False):
            break
        if not batch:
            raise RuntimeError(f"{layer}: empty page marked as incomplete")
    feature_ids = [feature["attributes"]["OBJECTID"] for feature in features]
    if feature_ids != sorted(set(feature_ids)):
        raise RuntimeError(f"{layer}: feature IDs are duplicated or unordered")
    document["features"] = features
    document.pop("exceededTransferLimit", None)
    return document, urls


def download(session: requests.Session, url: str, path: Path, signature: bytes) -> str:
    """Validate file type and bound streamed downloads before replacing a file."""
    limit = 100_000_000
    with session.get(url, timeout=60, stream=True) as response:
        response.raise_for_status()
        if int(response.headers.get("Content-Length", 0)) > limit:
            raise RuntimeError(f"Download exceeds the {limit:,} byte per-file limit")
        chunks = response.iter_content(chunk_size=65536)
        first_chunk = next(chunks, b"")
        if not first_chunk.startswith(signature):
            raise RuntimeError(f"Unexpected file signature from {response.url}")
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                handle.write(first_chunk)
                for chunk in chunks:
                    if handle.tell() + len(chunk) > limit:
                        raise RuntimeError(f"Download exceeded {limit:,} bytes")
                    handle.write(chunk)
                handle.close()
                temporary.replace(path)
            finally:
                handle.close()
                temporary.unlink(missing_ok=True)
        return response.url


def store_source(path: Path, details: dict, manifest: dict) -> None:
    with path.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    manifest["files"][path.name] = {
        "access_time": datetime.now(ZoneInfo("Europe/Brussels")).isoformat(),
        "bytes": path.stat().st_size,
        "sha256": digest,
        **details,
    }


def source_is_cached(path: Path, manifest: dict) -> bool:
    record = manifest["files"].get(path.name)
    if record is None or not path.is_file() or path.stat().st_size != record["bytes"]:
        return False
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest() == record["sha256"]


def dates_from_milliseconds(values: list[int]) -> list[str]:
    return [
        datetime.fromtimestamp(value / 1000, UTC).date().isoformat() for value in values
    ]


def feature_metadata(name: str, features: list[dict]) -> dict:
    attributes = [feature["attributes"] for feature in features]
    if name == "lidar_tile_index":
        return {
            "tile_ids": [item["LAS_NAME"] for item in attributes],
            "measurement_interval": dates_from_milliseconds(
                [
                    min(item["DATE_FIRST"] for item in attributes),
                    max(item["DATE_LAST"] for item in attributes),
                ]
            ),
            "parent_dataset": f"{CATALOGUE}/{LIDAR_ID}.html",
            "tile_native_vertical_epsg": 5710,
            "tile_size_m": 500,
            "limitation": "Tile metadata without LiDAR returns",
        }
    if name == "orthophoto_2024_grid":
        return {
            "tile_ids": [item["IMAGE_NAME"] for item in attributes],
            "measurement_interval": dates_from_milliseconds(
                [
                    min(item["DATE_FIRST"] for item in attributes),
                    max(item["DATE_LAST"] for item in attributes),
                ]
            ),
            "tile_reported_planimetric_accuracy_m": sorted(
                {item["ACCURACYXY"] for item in attributes}
            ),
            "parent_dataset": f"{CATALOGUE}/{ORTHO_ID}.html",
            "tile_size_m": 2000,
            "limitation": "Catalogue tile accuracy field without an independently established confidence level",
        }
    if name == "orthophoto_2024_footprints":
        return {
            "image_ids": [item["IMGLV3NAME"] for item in attributes],
            "measurement_interval": dates_from_milliseconds(
                [
                    min(item["ACQ_TIME"] for item in attributes),
                    max(item["ACQ_TIME"] for item in attributes),
                ]
            ),
            "parent_dataset": f"{CATALOGUE}/{ORTHO_ID}.html",
            "limitation": "Exposure footprints and acquisition metadata",
        }
    return {
        "measurement_dates": "Per-feature DATE_LEVE when populated; other dates are database dates",
        "vertical_epsg": None,
        "limitation": "Continuous update, feature-specific accuracy and origin, vertical datum unverified",
    }


def acquire_metadata(session: requests.Session, output: Path, manifest: dict) -> None:
    orthophoto_catalogue = f"{CATALOGUE}/a10fa3b2-4122-42ae-a6ff-0745a082615f.html"
    picc_catalogue = f"{CATALOGUE}/b795de68-726c-4bdf-a62a-a42686aa5b6f.html"
    layers = {
        "orthophoto_2024_footprints": (f"{ORTHO_INDEX}/0", orthophoto_catalogue),
        "orthophoto_2024_grid": (f"{ORTHO_INDEX}/1", orthophoto_catalogue),
        "lidar_tile_index": (
            "RELIEF/LIDAR_MAILLES/MapServer/0",
            f"{CATALOGUE}/218f0248-a265-4cac-878c-43029d6ada8a.html",
        ),
        "picc_road_lines": (f"{PICC}/20", picc_catalogue),
        "picc_road_surfaces": (f"{PICC}/24", picc_catalogue),
    }
    for name, (layer, catalogue) in layers.items():
        path = output / f"{name}.json"
        if source_is_cached(path, manifest):
            continue
        document, urls = collect_features(session, layer, AOI)
        write_json(path, document)
        feature_ids = [
            feature["attributes"]["OBJECTID"] for feature in document["features"]
        ]
        store_source(
            path,
            {
                "source_urls": urls,
                "catalogue": catalogue,
                "license": CC_BY,
                "horizontal_epsg": CRS,
                "source_spatial_reference": document.get("spatialReference"),
                "feature_count": len(feature_ids),
                "aoi_wgs84_lon_lat": AOI,
                **feature_metadata(name, document["features"]),
            },
            manifest,
        )
        write_json(output / "spw_fia_manifest.json", manifest)
        print(f"{path.name}: {len(feature_ids)} features", flush=True)


def acquire_fia(session: requests.Session, output: Path, manifest: dict) -> None:
    filenames = {
        "fia_2024_race_director_notes.pdf": "Race%20Director%27s%20Event%20Notes.pdf",
        "fia_2024_circuit_map_v2.pdf": (
            "Event%20Notes%20-%20Circuit%20Map%2C%20Pit%20Lane%20Drawing%20and%20Red%20Zones%20V2.pdf"
        ),
    }
    for name, suffix in filenames.items():
        path = output / name
        if source_is_cached(path, manifest):
            continue
        url = f"{FIA}/2024%20Belgian%20Grand%20Prix%20-%20{suffix}"
        final_url = download(session, url, path, b"%PDF-")
        store_source(
            path,
            {
                "source_url": url,
                "final_url": final_url,
                "event_dates": ["2024-07-26", "2024-07-28"],
                "license": "Public to read; no open redistribution licence identified",
                "limitation": "Event diagram and regulations without geodetic controls or CRS",
            },
            manifest,
        )
        write_json(output / "spw_fia_manifest.json", manifest)
        print(f"{path.name}: {path.stat().st_size} bytes", flush=True)


def acquire_ortho(session: requests.Session, output: Path, manifest: dict) -> None:
    import rasterio
    from rasterio.errors import NotGeoreferencedWarning
    from rasterio.transform import from_bounds

    service = "https://geoservices.wallonie.be/arcgis/services/IMAGERIE/ORTHO_2024/MapServer/WMSServer"
    for xmin, xmax in pairwise(ORTHO_X):
        for ymin, ymax in pairwise(ORTHO_Y):
            path = output / f"orthophoto_2024_map_{xmin}_{ymin}.tif"
            if source_is_cached(path, manifest):
                continue
            width = round((xmax - xmin) / ORTHO_PIXEL_M)
            height = round((ymax - ymin) / ORTHO_PIXEL_M)
            bounds = (xmin, ymin, xmax, ymax)
            query = {
                "service": "WMS",
                "request": "GetMap",
                "version": "1.1.1",
                "format": "image/png24",
                "layers": "0",
                "styles": "",
                "srs": f"EPSG:{ORTHO_CRS}",
                "bbox": ",".join(map(str, bounds)),
                "width": width,
                "height": height,
            }
            url = f"{service}?{urlencode(query)}"
            temporary_tiff = path.with_suffix(".tif.part")
            png = path.with_suffix(".png.part")
            try:
                download(session, url, png, b"\x89PNG\r\n\x1a\n")
                with png.open("rb") as handle:
                    png_sha256 = file_digest(handle, "sha256").hexdigest()
                # WMS PNG has no embedded geotransform. Use the WMS 1.1.1 XY BBOX.
                with rasterio.Env(GDAL_PAM_ENABLED="NO"), catch_warnings():
                    simplefilter("ignore", NotGeoreferencedWarning)
                    with rasterio.open(png) as source:
                        if (source.width, source.height, source.count) != (
                            width,
                            height,
                            3,
                        ):
                            raise RuntimeError(
                                f"Unexpected RGB export shape from {url}"
                            )
                        rgb = source.read()
                    with rasterio.open(
                        temporary_tiff,
                        "w",
                        driver="GTiff",
                        width=width,
                        height=height,
                        count=3,
                        dtype="uint8",
                        crs=f"EPSG:{ORTHO_CRS}",
                        transform=from_bounds(*bounds, width, height),
                        compress="deflate",
                        photometric="RGB",
                        tiled=True,
                    ) as raster:
                        raster.write(rgb)
                        raster.update_tags(
                            source_url=url,
                            source_image_sha256=png_sha256,
                            attribution=CC_BY,
                            acquisition_date="2024-09-01",
                            product="SPW WMS rendered RGB, rewrapped as GeoTIFF",
                        )
                temporary_tiff.replace(path)
            finally:
                png.unlink(missing_ok=True)
                temporary_tiff.unlink(missing_ok=True)
            store_source(
                path,
                {
                    "source_url": url,
                    "source_image_sha256": png_sha256,
                    "catalogue": f"{CATALOGUE}/{ORTHO_ID}.html",
                    "license": CC_BY,
                    "horizontal_epsg": ORTHO_CRS,
                    "bounds": bounds,
                    "resolution_m": ORTHO_PIXEL_M,
                    "acquired": "2024-09-01",
                    "native_tile_planimetric_accuracy_m": 0.252,
                    "native_tile_index": "orthophoto_2024_grid.json",
                    "limitation": "Rendered RGB map export. Original spectral bands and producing GeoTIFF are separate downloads.",
                },
                manifest,
            )
            write_json(output / "spw_fia_manifest.json", manifest)
            print(f"{path.name}: {path.stat().st_size} bytes", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("cache/independent/spa"))
    parser.add_argument("--only", choices=("metadata", "fia", "ortho"))
    parser.add_argument(
        "--verify", action="store_true", help="Verify cached source hashes offline"
    )
    arguments = parser.parse_args()
    output = arguments.output
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "spw_fia_manifest.json"
    manifest = (
        json.loads(manifest_path.read_bytes())
        if manifest_path.exists()
        else {"files": {}}
    )
    if arguments.verify:
        if not manifest["files"]:
            raise RuntimeError(f"No source records in {manifest_path}")
        invalid = [
            name
            for name in manifest["files"]
            if not source_is_cached(output / name, manifest)
        ]
        if invalid:
            raise RuntimeError(f"Missing or invalid sources: {', '.join(invalid)}")
        print(f"Verified {len(manifest['files'])} SPW and FIA source hashes")
        return
    with requests.Session() as session:
        if arguments.only in (None, "metadata"):
            acquire_metadata(session, output, manifest)
        if arguments.only in (None, "fia"):
            acquire_fia(session, output, manifest)
        if arguments.only in (None, "ortho"):
            acquire_ortho(session, output, manifest)


if __name__ == "__main__":
    main()
