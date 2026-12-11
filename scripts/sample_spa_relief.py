"""Collect sparse historical SPW terrain and surface values at registered Spa positions."""

import argparse
import csv
import json
from hashlib import file_digest
from pathlib import Path
from time import sleep

import numpy as np
import requests

from scripts.acquire_spa_spw import (
    ARCGIS,
    CATALOGUE,
    CC_BY,
    CRS,
    DSM_ID,
    DTM_ID,
    store_source,
    write_json,
)

PRODUCTS = {
    "dtm": ("WALLONIE_MNT_2021_2022", DTM_ID),
    "dsm": ("WALLONIE_MNS_2021_2022", DSM_ID),
}
SECTIONS = {
    "lap": (tuple(range(0, 6957, 400)), (0.0,)),
    "eau_rouge": ((980, 1000, 1020, 1031, 1040, 1060, 1080, 1100), (0.0,)),
    "raidillon_kemmel": ((1220, 1290, 1360), (-3.0, 0.0, 3.0)),
    "pouhon": ((3750, 3850, 3950), (-3.0, 0.0, 3.0)),
}


def station_locations(reference: Path) -> list[dict]:
    names = (
        "arc_3d_m",
        "easting_m",
        "northing_m",
        "unit_tangent_east",
        "unit_tangent_north",
    )
    points = np.genfromtxt(reference, delimiter=",", names=True)[list(names)]
    arc = points["arc_3d_m"]
    if not np.all(np.diff(arc) > 0) or not np.isfinite(arc).all():
        raise ValueError("Registered chainage must be finite and strictly increasing")
    locations = []
    for section, (stations, offsets) in SECTIONS.items():
        for station in stations:
            if not arc[0] <= station <= arc[-1]:
                raise ValueError(f"Station {station} is outside the registered path")
            x, y, tx, ty = [
                float(np.interp(station, arc, points[name])) for name in names[1:]
            ]
            tangent_length = float(np.hypot(tx, ty))
            if not np.isfinite([x, y, tangent_length]).all() or tangent_length < 0.5:
                raise ValueError(f"Invalid registered geometry at station {station}")
            for offset in offsets:
                locations.append(
                    {
                        "section": section,
                        "arc_3d_m": station,
                        "offset_left_m": offset,
                        "easting_m": round(x - offset * ty / tangent_length, 5),
                        "northing_m": round(y + offset * tx / tangent_length, 5),
                    }
                )
    return locations


def identify(session: requests.Session, layer: str, x: float, y: float) -> dict:
    url = f"{ARCGIS}/RELIEF/{layer}/MapServer/identify"
    response = session.get(
        url,
        params={
            "f": "json",
            "geometry": f"{x},{y}",
            "geometryType": "esriGeometryPoint",
            "sr": CRS,
            "mapExtent": f"{x - 100},{y - 100},{x + 100},{y + 100}",
            "imageDisplay": "400,400,96",
            "tolerance": 0,
            "layers": "all:0",
            "returnGeometry": "false",
        },
        timeout=30,
    )
    response.raise_for_status()
    document = response.json()
    if "error" in document:
        raise RuntimeError(f"SPW identify {layer}: {document['error']}")
    raw = [item["attributes"]["Stretch.Pixel Value"] for item in document["results"]]
    if len(raw) > 1:
        raise RuntimeError(f"More than one pixel value for {response.url}")
    elevation = None if not raw or raw[0] == "NoData" else float(raw[0])
    if elevation is not None and not np.isfinite(elevation):
        raise ValueError(f"Non-finite elevation from {response.url}")
    return {
        "source_url": response.url,
        "raw_response": document,
        "elevation_m": elevation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("outputs/independent/spa/registration/registered_reference.csv"),
    )
    parser.add_argument("--output", type=Path, default=Path("cache/independent/spa"))
    arguments = parser.parse_args()
    output = arguments.output
    output.mkdir(parents=True, exist_ok=True)
    raw_path = output / "spw_relief_identify.json"
    csv_path = output / "spw_relief_points.csv"
    with arguments.reference.open("rb") as handle:
        reference_sha256 = file_digest(handle, "sha256").hexdigest()
    cache = {"registered_reference_sha256": reference_sha256, "samples": {}}
    if raw_path.exists():
        cache = json.loads(raw_path.read_bytes())
    if cache["registered_reference_sha256"] != reference_sha256:
        raise ValueError(
            "Use a separate output directory for a different registered reference"
        )
    samples = cache["samples"]
    rows = station_locations(arguments.reference)
    with requests.Session() as session:
        for row in rows:
            for name, (layer, _) in PRODUCTS.items():
                x, y = row["easting_m"], row["northing_m"]
                key = f"{name}:{x},{y}"
                if key not in samples:
                    samples[key] = identify(session, layer, x, y)
                    write_json(raw_path, cache)
                    sleep(0.5)
                row[f"{name}_elevation_m_dng"] = samples[key]["elevation_m"]
    temporary_csv = csv_path.with_suffix(".csv.part")
    with temporary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary_csv.replace(csv_path)
    manifest = {"files": {}}
    common = {
        "license": CC_BY,
        "horizontal_epsg": CRS,
        "vertical_epsg": 5710,
        "registered_reference_sha256": reference_sha256,
        "catalogues": [f"{CATALOGUE}/{uuid}.html" for _, uuid in PRODUCTS.values()],
        "native_resolution_m": 0.5,
        "catalogue_absolute_xy_and_z_accuracy_m": [0.5, 0.12],
        "local_lidar_tile_flight_dates": ["2022-02-28", "2022-03-03"],
        "limitation": "Sparse sampled DTM/DSM service pixel values. Road deck and surface validity require review.",
    }
    store_source(raw_path, {**common, "requests": len(samples)}, manifest)
    store_source(csv_path, {**common, "stations_and_offsets": len(rows)}, manifest)
    write_json(output / "spw_relief_manifest.json", manifest)
    print(f"{len(samples)} pixel requests, {len(rows)} station and offset rows")


if __name__ == "__main__":
    main()
