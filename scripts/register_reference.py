"""Compare a frozen reference with a contemporary OSM route in Lambert 2008."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from pyproj import Geod, Transformer, datadir
from pyproj.transformer import TransformerGroup
from scipy.interpolate import PPoly

from formularl.geometry import FloatArray, arc_lengths
from formularl.geospatial_registration import (
    HorizontalTransform,
    fit_route,
    reproject_xy,
)
from formularl.reference_path import ReferencePath
from formularl.spline import arc_map
from scripts.acquire_spa_osm import GRID_NAME, MANIFEST

PROJECTED_CRS = "EPSG:3812"
GEOGRAPHIC_CRS = "EPSG:4326"


def load_osm_route(path: Path, relation_id: str) -> tuple[FloatArray, dict]:
    """Walk main circuit ways by shared node IDs and orient Spa clockwise."""
    root = ElementTree.parse(path).getroot()
    relation = root.find(f"relation[@id='{relation_id}']")
    if relation is None:
        raise ValueError(f"Missing OSM relation {relation_id}.")
    start_members = relation.findall("member[@type='node'][@role='start']")
    if len(start_members) != 1:
        raise ValueError("Expected one start node in the circuit relation.")
    start = start_members[0].attrib["ref"]
    ways = {way.attrib["id"]: way for way in root.findall("way")}
    nodes = {node.attrib["id"]: node for node in root.findall("node")}
    endpoint_ways: dict[str, list[str]] = {}
    circuit: dict[str, list[str]] = {}
    for member in relation.findall("member[@type='way']"):
        role = member.attrib["role"]
        if role == "pit_lane":
            continue
        if role != "":
            raise ValueError(f"Unrecognized circuit way role {role!r}.")
        way_id = member.attrib["ref"]
        if way_id in circuit:
            raise ValueError(f"Repeated OSM circuit way {way_id}.")
        chain = [nd.attrib["ref"] for nd in ways[way_id].findall("nd")]
        if len(chain) < 2:
            raise ValueError(f"Short OSM circuit way {way_id}.")
        circuit[way_id] = chain
        for endpoint in (chain[0], chain[-1]):
            endpoint_ways.setdefault(endpoint, []).append(way_id)
    if not circuit or any(len(ids) != 2 for ids in endpoint_ways.values()):
        raise ValueError("The main OSM circuit ways do not form an unbranched loop.")
    section = next(iter(circuit.values()))
    walk = section.copy()
    seen = {next(iter(circuit))}
    while walk[-1] != walk[0]:
        available = set(endpoint_ways[walk[-1]]) - seen
        if len(available) != 1:
            raise ValueError("The OSM circuit walk did not close uniquely.")
        way_id = available.pop()
        chain = circuit[way_id]
        if chain[-1] == walk[-1]:
            chain = chain[::-1]
        walk.extend(chain[1:])
        seen.add(way_id)
    walk.pop()  # The numerical API omits the duplicate seam node.
    if len(seen) != len(circuit) or len(set(walk)) != len(walk) or start not in walk:
        raise ValueError("Expected one simple OSM loop containing the start node.")
    lon_lat = np.array(
        [[nodes[node].attrib[axis] for axis in ("lon", "lat")] for node in walk],
        dtype=float,
    )
    planar = lon_lat - lon_lat.mean(axis=0)
    following = np.roll(planar, -1, axis=0)
    signed_area = np.sum(
        planar[:, 0] * following[:, 1] - planar[:, 1] * following[:, 0]
    )
    if signed_area == 0:
        raise ValueError("The OSM circuit has no signed area for direction checking.")
    if signed_area > 0:
        walk.reverse()
        lon_lat = lon_lat[::-1]

    def element_version(element: ElementTree.Element) -> dict:
        return {key: element.attrib[key] for key in ("id", "version", "timestamp")}

    pivot = walk.index(start)
    checksum = sha256(path.read_bytes()).hexdigest()
    acquired = _acquisition_record(path, checksum)
    return np.roll(lon_lat, -pivot, axis=0), {
        "relation": element_version(relation),
        "main_ways": [element_version(ways[way_id]) for way_id in circuit],
        "main_nodes": [
            element_version(nodes[node]) for node in walk[pivot:] + walk[:pivot]
        ],
        "excluded_pit_ways": [
            element_version(ways[m.attrib["ref"]])
            for m in relation.findall("member[@type='way'][@role='pit_lane']")
        ],
        "start_node": start,
        "direction": "clockwise (verified by signed area of the Spa loop)",
        "attribution": "© OpenStreetMap contributors, ODbL 1.0",
        "licence_url": "https://www.openstreetmap.org/copyright",
        "canonical_relation_url": f"https://www.openstreetmap.org/relation/{relation_id}",
        "file": path.name,
        "file_sha256": checksum,
        "coordinate_reference_system": GEOGRAPHIC_CRS,
        "measurement_dates": "Unknown, XML timestamps are edits rather than surveys.",
        "acquisition": acquired,
    }


def _closed(xy: FloatArray) -> FloatArray:
    return np.vstack((xy, xy[0]))


def _summary(distance: FloatArray, lateral: FloatArray) -> dict[str, float]:
    return {
        "rmse_m": float(np.sqrt(np.mean(distance**2))),
        "median_m": float(np.median(distance)),
        "p95_m": float(np.quantile(distance, 0.95)),
        "max_m": float(distance.max()),
        "mean_signed_lateral_m": float(lateral.mean()),
    }


def _write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _reference_xy(table: dict) -> FloatArray:
    return np.column_stack((table["x_m"], table["y_m"]))


def _acquisition_record(path: Path, checksum: str) -> dict | None:
    file = path.parent / MANIFEST
    if not file.exists():
        return None
    record = json.loads(file.read_bytes())["files"].get(path.name)
    if record is not None and record["sha256"] != checksum:
        raise ValueError(f"Acquisition manifest checksum differs for {path.name}.")
    return record


def _ortho_projection_sensitivity(grid: Path, points_xy: FloatArray) -> dict | None:
    if not grid.exists():
        return None
    datadir.append_data_dir(str(grid.parent.resolve()))
    group = TransformerGroup(
        PROJECTED_CRS, "EPSG:31370", always_xy=True, allow_ballpark=False
    )
    uses_grid = [
        any(
            grid_info.short_name == GRID_NAME
            for operation in transformer.operations
            for grid_info in operation.grids
        )
        for transformer in group.transformers
    ]
    if not any(uses_grid) or all(uses_grid):
        return None
    national = group.transformers[uses_grid.index(True)]
    fallback = group.transformers[uses_grid.index(False)]
    national_xy = np.column_stack(national.transform(*points_xy.T, errcheck=True))
    fallback_xy = np.column_stack(fallback.transform(*points_xy.T, errcheck=True))
    distance = np.linalg.norm(national_xy - fallback_xy, axis=1)
    checksum = sha256(grid.read_bytes()).hexdigest()
    return {
        "grid_file": grid.name,
        "grid_sha256": checksum,
        "grid_acquisition": _acquisition_record(grid, checksum),
        "national_operation": national.description,
        "national_operation_stated_accuracy_m": national.accuracy,
        "fallback_operation": fallback.description,
        "fallback_operation_stated_accuracy_m": fallback.accuracy,
        "spa_reference_grid_displacement_min_m": float(distance.min()),
        "spa_reference_grid_displacement_median_m": float(np.median(distance)),
        "spa_reference_grid_displacement_max_m": float(distance.max()),
    }


def run(
    reference_file: Path,
    osm_file: Path,
    output: Path,
    *,
    relation_id: str,
    fit_spacing_m: float,
    groups: int,
    search_half_window_m: float,
    robust_scale_m: float,
) -> dict:
    if groups < 3:
        raise ValueError(
            "Use at least three geographically contiguous validation blocks."
        )
    if output.resolve().is_relative_to(Path("outputs/reconstruction/final").resolve()):
        raise ValueError(
            "Use an output directory outside the frozen artifact directory."
        )
    reference = ReferencePath.load(reference_file)
    sample = reference.sample(fit_spacing_m)
    arc = sample["arc_3d_m"]
    if len(arc) < 2 * groups:
        raise ValueError("The diagnostic sample cannot populate all validation blocks.")
    local = _reference_xy(sample)
    group = (groups * arc / reference.length_m).astype(int)
    osm_lon_lat, route_metadata = load_osm_route(osm_file, relation_id)
    route = reproject_xy(osm_lon_lat, GEOGRAPHIC_CRS, PROJECTED_CRS)
    models = {}
    full_transforms: dict[str, HorizontalTransform] = {}
    residual_rows = []
    for reflected in (False, True):
        for similarity in (False, True):
            name = ("reflected_" if reflected else "proper_") + (
                "similarity" if similarity else "rigid"
            )
            options = {
                "reflected": reflected,
                "similarity": similarity,
                "search_half_window_m": search_half_window_m,
                "robust_scale_m": robust_scale_m,
            }
            full = fit_route(local, route, **options)
            full_transforms[name] = full.transform
            blocks = []
            test_lateral = np.full(len(local), np.nan)
            test_distance = np.full(len(local), np.nan)
            test_arc = np.full(len(local), np.nan)
            test_edge = np.zeros(len(local), dtype=bool)
            for block in range(groups):
                hold = group == block
                fold = fit_route(local, route, fit_mask=~hold, **options)
                test_lateral[hold] = fold.lateral_m[hold]
                test_distance[hold] = fold.distance_m[hold]
                test_arc[hold] = fold.route_arc_m[hold]
                test_edge[hold] = fold.near_search_limit[hold]
                delta_xy = fold.transform.apply(local) - full.transform.apply(local)
                rotation_delta = (
                    fold.transform.rotation_rad - full.transform.rotation_rad
                )
                blocks.append(
                    {
                        "block": block,
                        "start_arc_3d_m": reference.length_m * block / groups,
                        "end_arc_3d_m": reference.length_m * (block + 1) / groups,
                        "count": int(hold.sum()),
                        "validation": _summary(
                            fold.distance_m[hold], fold.lateral_m[hold]
                        ),
                        "converged": fold.converged,
                        "transform": asdict(fold.transform),
                        "rotation_change_deg": float(
                            np.degrees(
                                np.arctan2(
                                    np.sin(rotation_delta), np.cos(rotation_delta)
                                )
                            )
                        ),
                        "shift_at_reference_centroid_m": float(
                            np.linalg.norm(delta_xy.mean(axis=0))
                        ),
                        "max_transform_displacement_m": float(
                            np.linalg.norm(delta_xy, axis=1).max()
                        ),
                    }
                )
            models[name] = {
                "transform": asdict(full.transform),
                "phase_m": full.phase_m,
                "converged": full.converged,
                "full_fit": _summary(full.distance_m, full.lateral_m),
                "blocked_validation": _summary(test_distance, test_lateral),
                "blocked_validation_at_or_beyond_search_window": int(test_edge.sum()),
                "validation_blocks": blocks,
            }
            residual_rows.append(
                pd.DataFrame(
                    {
                        "hypothesis": name,
                        "arc_3d_m": arc,
                        "validation_block": group,
                        "full_route_arc_m": full.route_arc_m,
                        "full_route_distance_m": full.distance_m,
                        "full_lateral_positive_left_m": full.lateral_m,
                        "full_at_or_beyond_search_window": full.near_search_limit,
                        "validation_route_arc_m": test_arc,
                        "validation_distance_m": test_distance,
                        "validation_lateral_positive_left_m": test_lateral,
                        "validation_at_or_beyond_search_window": test_edge,
                    }
                )
            )

    diagnostic_name = min(
        (name for name in models if name.endswith("rigid")),
        key=lambda name: models[name]["blocked_validation"]["rmse_m"],
    )
    transform = full_transforms[diagnostic_name]
    fine = reference.sample(1.0)
    fitted_grid = transform.apply(_reference_xy(fine))
    tangent = transform.vectors(
        np.column_stack((fine["unit_tangent_x"], fine["unit_tangent_y"]))
    )
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    fitted_lon_lat = reproject_xy(fitted_grid, PROJECTED_CRS, GEOGRAPHIC_CRS)
    planar_curve = PPoly(reference.curve.c[..., :2], reference.curve.x)
    planar_arc = arc_map(planar_curve)
    reference_horizontal = planar_arc.length_m
    geod = Geod(ellps="WGS84")
    route_geodesic = float(geod.line_length(*_closed(osm_lon_lat).T))
    route_length = float(arc_lengths(_closed(route)).cumulative_horizontal[-1])
    sample_arc = arc_lengths(_closed(_reference_xy(fine))).cumulative_horizontal[-1]
    residuals = pd.concat(residual_rows, ignore_index=True)
    selected_route_arc = residuals.loc[
        residuals["hypothesis"] == diagnostic_name, "full_route_arc_m"
    ].to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(group)) + 1]
    block_xy = planar_arc.at_parameter(sample["reference_q_m"][starts])
    block_ref_length = np.diff(np.r_[block_xy, reference_horizontal])
    block_osm_length = (
        np.diff(np.r_[selected_route_arc[starts], selected_route_arc[0]]) % route_length
    )
    length_blocks = pd.DataFrame(
        {
            "block": group[starts],
            "reference_start_arc_3d_m": arc[starts],
            "reference_end_arc_3d_m": np.r_[arc[starts[1:]], reference.length_m],
            "osm_route_start_arc_m": selected_route_arc[starts],
            "osm_route_end_arc_m": np.r_[
                selected_route_arc[starts[1:]], selected_route_arc[0]
            ],
            "reference_xy_m": block_ref_length,
            "osm_grid_m": block_osm_length,
            "osm_grid_minus_reference_xy_m": block_osm_length - block_ref_length,
        }
    )
    osm_transformer = Transformer.from_crs(
        GEOGRAPHIC_CRS, PROJECTED_CRS, always_xy=True, allow_ballpark=False
    )
    osm_transformer.transform(*osm_lon_lat.T, errcheck=True)
    osm_operation = osm_transformer.get_last_used_operation()
    report = {
        "status": "provisional route-shape fit, no surveyed control-point validation",
        "horizontal_crs": PROJECTED_CRS,
        "telemetry_z": "original local metres, no vertical datum assigned",
        "geometry_model": "metric nearest-segment fit with soft L1 Euclidean distance",
        "coordinate_convention": "column vectors: grid = scale * R_CCW * F * local + translation, F reverses local Y only if reflected",
        "reference_sha256": sha256(reference_file.read_bytes()).hexdigest(),
        "route_source": route_metadata,
        "osm_horizontal_reprojection": {
            "operation": osm_operation.description,
            "operation_stated_accuracy_m": osm_operation.accuracy,
        },
        "orthophoto_horizontal_reprojection_sensitivity": _ortho_projection_sensitivity(
            osm_file.parent / GRID_NAME, fitted_grid
        ),
        "fit_spacing_m": reference.length_m / len(arc),
        "robust_scale_m": robust_scale_m,
        "search_half_window_m": search_half_window_m,
        "diagnostic_hypothesis": diagnostic_name,
        "diagnostic_transform": asdict(transform),
        "hypotheses": models,
        "limitations": [
            "Closest-point distances include different lateral paths, map representation and timing of layout changes.",
            "Blocks omit reference positions from the fit and initialization objectives. The full frozen reference provides arc coordinates for progress gating, and validation uses the same OSM source.",
            "Block changes measure sensitivity; they are not absolute uncertainty bounds or intervals for telemetry scale.",
            "No transformation was fitted to the official circuit length or to telemetry Z.",
        ],
        "lengths_m": {
            "official_circuit": 7004.0,
            "frozen_reference_3d": reference.length_m,
            "frozen_reference_xy": reference_horizontal,
            "frozen_reference_xy_chord_sample_1m": float(sample_arc),
            "osm_route_lambert_2008_grid": route_length,
            "osm_route_wgs84_ellipsoid_geodesic": route_geodesic,
            "osm_route_grid_minus_ellipsoid": route_length - route_geodesic,
            "frozen_reference_3d_minus_xy": reference.length_m - reference_horizontal,
            "official_minus_frozen_reference_3d": 7004.0 - reference.length_m,
            "osm_grid_minus_frozen_reference_xy": route_length - reference_horizontal,
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    residuals.to_csv(output / "route_residuals.csv", index=False)
    length_blocks.to_csv(output / "route_length_blocks.csv", index=False)
    pd.DataFrame(
        {
            "arc_3d_m": fine["arc_3d_m"],
            "easting_m": fitted_grid[:, 0],
            "northing_m": fitted_grid[:, 1],
            "z_m": fine["z_m"],
            "unit_tangent_east": tangent[:, 0],
            "unit_tangent_north": tangent[:, 1],
            "longitude_deg": fitted_lon_lat[:, 0],
            "latitude_deg": fitted_lon_lat[:, 1],
        }
    ).to_csv(output / "registered_reference.csv", index=False)
    pd.DataFrame(
        {
            "easting_m": route[:, 0],
            "northing_m": route[:, 1],
            "longitude_deg": osm_lon_lat[:, 0],
            "latitude_deg": osm_lon_lat[:, 1],
        }
    ).to_csv(output / "osm_route_vertices.csv", index=False)
    _write_json(
        output / "registered_overlay.geojson",
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": _closed(xy).tolist(),
                    },
                    "properties": {
                        "name": label,
                        "attribution": route_metadata["attribution"],
                    },
                }
                for label, xy in [
                    (
                        "Frozen reference, provisional rigid registration",
                        fitted_lon_lat,
                    ),
                    ("OSM circuit route, pit lane excluded", osm_lon_lat),
                ]
            ],
        },
    )
    _write_json(output / "registration.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("outputs/reconstruction/final/reference_path.json"),
    )
    parser.add_argument(
        "--osm",
        type=Path,
        default=Path("cache/independent/spa/osm_relation_284560.osm"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/independent/spa/registration")
    )
    parser.add_argument("--relation-id", default="284560")
    parser.add_argument("--fit-spacing-m", type=float, default=10.0)
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--search-half-window-m", type=float, default=100.0)
    parser.add_argument("--robust-scale-m", type=float, default=3.0)
    args = parser.parse_args()
    report = run(
        args.reference,
        args.osm,
        args.output,
        relation_id=args.relation_id,
        fit_spacing_m=args.fit_spacing_m,
        groups=args.groups,
        search_half_window_m=args.search_half_window_m,
        robust_scale_m=args.robust_scale_m,
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "diagnostic_transform": report["diagnostic_transform"],
                "lengths_m": report["lengths_m"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
