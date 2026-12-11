"""Acquire the small current and July 2024 OSM extracts and the Belgian datum grid."""

import argparse
import json
from datetime import date
from pathlib import Path
from urllib.parse import quote, urlencode
from xml.etree import ElementTree

import requests

from scripts.acquire_spa_spw import download, source_is_cached, store_source, write_json

CACHE = Path("cache/independent/spa")
MANIFEST = "osm_proj_manifest.json"
RELATION_ID = "284560"
OSM_CURRENT = f"https://api.openstreetmap.org/api/0.6/relation/{RELATION_ID}/full"
OSM_SNAPSHOT = "2024-07-29T00:00:00Z"
OVERPASS_QUERY = (
    f'[out:xml][timeout:35][date:"{OSM_SNAPSHOT}"];'
    f"relation({RELATION_ID});(._;>>;);out meta;"
)
OSM_ARCHIVE = "https://overpass-api.de/api/interpreter?" + urlencode(
    {"data": OVERPASS_QUERY + "\r\n"}, quote_via=quote
)
GRID_NAME = "be_ign_bd72lb72_etrs89lb08.tif"
GRID_URL = f"https://cdn.proj.org/{GRID_NAME}"
SOURCES = {
    "osm_relation_284560.osm": {
        "source_url": OSM_CURRENT,
        "snapshot_as_of_utc": None,
    },
    "osm_relation_284560_2024-07-29.osm": {
        "source_url": OSM_ARCHIVE,
        "snapshot_as_of_utc": OSM_SNAPSHOT,
        "overpass_query": OVERPASS_QUERY,
    },
    GRID_NAME: {
        "source_url": GRID_URL,
        "license": "CC BY 4.0, National Geographic Institute of Belgium (IGN/NGI)",
        "license_url": "https://github.com/OSGeo/PROJ-data/blob/master/be_ign/be_ign_README.txt",
        "coverage": "Belgium, for horizontal BD72/ETRS89 transformation",
        "grid_identifier": GRID_NAME,
    },
}


def acquire(output: Path, record_existing: date | None) -> None:
    output.mkdir(parents=True, exist_ok=True)
    index = output / MANIFEST
    manifest = json.loads(index.read_bytes()) if index.exists() else {"files": {}}
    with requests.Session() as session:
        session.headers["User-Agent"] = "FormulaRL Spa geospatial research"
        for name, source in SOURCES.items():
            path = output / name
            if source_is_cached(path, manifest):
                continue
            imported = path.is_file() and record_existing is not None
            signature = b"II*\x00" if name == GRID_NAME else b"<?xml"
            if imported:
                with path.open("rb") as file:
                    if file.read(len(signature)) != signature:
                        raise ValueError(f"Unexpected file signature in {path}.")
            else:
                download(session, source["source_url"], path, signature)
            details = source.copy()
            if name != GRID_NAME:
                root = ElementTree.parse(path).getroot()
                relation = root.find(f"relation[@id='{RELATION_ID}']")
                if (
                    root.tag != "osm"
                    or relation is None
                    or root.find("remark") is not None
                ):
                    raise ValueError(
                        f"Expected a complete OSM relation response in {path}."
                    )
                details.update(
                    {
                        "relation_id": RELATION_ID,
                        "relation_version": relation.attrib["version"],
                        "relation_edit_time_utc": relation.attrib["timestamp"],
                        "horizontal_crs": "EPSG:4326, longitude and latitude",
                        "vertical_datum": None,
                        "measurement_date": "Unknown. Edit times are database history.",
                        "license": "© OpenStreetMap contributors, ODbL 1.0",
                        "license_url": "https://www.openstreetmap.org/copyright",
                    }
                )
            store_source(path, details, manifest)
            record = manifest["files"][name]
            if imported:
                record.pop("access_time")
                record["access_date"] = record_existing.isoformat()
            else:
                record["access_date"] = record["access_time"][:10]
            write_json(index, manifest)
            print(f"{path} {record['sha256']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CACHE)
    parser.add_argument(
        "--record-existing",
        type=date.fromisoformat,
        help="Record the known access date of these files if already downloaded.",
    )
    args = parser.parse_args()
    acquire(args.output, args.record_existing)


if __name__ == "__main__":
    main()
