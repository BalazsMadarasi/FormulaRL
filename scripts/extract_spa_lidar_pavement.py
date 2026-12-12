"""Extract measurement candidates inside the reviewed April 2022 racing strip."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from shapely import contains_xy, make_valid, symmetric_difference, union_all
from shapely.geometry import Polygon

from scripts.compare_spa_elevation import describe, fingerprint, sample_grids
from scripts.inspect_spa_ortho import CACHE, ROOT, sample_rgb, section_frame

OUTPUT = ROOT / "lidar"
STRIPS = Path("configs/spa_lidar_pavement_strips.json")
EXISTING_WINDOWS = Path("configs/spa_historical_pavement_windows.json")
DTM_GUARD_M = 0.60
GROUND = 2
UNCLASSIFIED = 0
BRIDGE = 10
GPS_DAYS = (15394, 15397)  # UTC days from the GPS epoch for 2022-02-28 and 2022-03-03.


def project_strip(
    points: NDArray, xy: NDArray, station: NDArray
) -> tuple[NDArray, NDArray]:
    """Project onto a single reviewed branch, testing segments beside nearby vertices."""
    _, nearest = cKDTree(xy).query(points, k=3)
    segments = np.clip(np.c_[nearest - 1, nearest], 0, len(station) - 2)
    delta = (xy[1:] - xy[:-1])[segments]
    displacement = points[:, None] - xy[segments]
    length = np.linalg.norm(delta, axis=2)
    fraction = np.clip((displacement * delta).sum(axis=2) / length**2, 0, 1)
    residual = displacement - fraction[:, :, None] * delta
    col = np.argmin((residual**2).sum(axis=2), axis=1)
    row = np.arange(len(points))
    start = segments[row, col]
    direction = delta[row, col]
    lateral = (
        direction[:, 0] * residual[row, col, 1]
        - direction[:, 1] * residual[row, col, 0]
    ) / length[row, col]
    return station[start] + fraction[row, col] * np.diff(station)[start], lateral


def read_pavement(config: dict, registered: pd.DataFrame, images: list[Path]) -> list:
    reviewed = []
    for section in config["sections"]:
        anchors = np.asarray(section["anchors"], dtype=float)
        station = np.unique(
            np.r_[np.arange(anchors[0, 0], anchors[-1, 0], 0.5), anchors[:, 0]]
        )
        xy, normal = section_frame(registered, station)
        left, right = [
            np.interp(station, anchors[:, 0], anchors[:, col]) for col in (1, 2)
        ]
        left_xy = xy + left[:, None] * normal
        right_xy = xy + right[:, None] * normal
        # Check image coverage at both limits and at the middle of the strip.
        rgb = sample_rgb(images, np.r_[left_xy, right_xy, (left_xy + right_xy) / 2])
        polygon = Polygon(np.r_[left_xy, right_xy[::-1]])
        if (
            (left <= right).any()
            or not np.isfinite(rgb).all()
            or not polygon.is_valid
            or any(polygon.intersects(entry[-1]) for entry in reviewed)
        ):
            raise ValueError(
                f"Invalid or overlapping reviewed strip {section['name']}."
            )
        reviewed.append((section, anchors, station, xy, polygon))
    return reviewed


def picc_road_area(path: Path):
    source = json.loads(path.read_bytes())
    if source["spatialReference"]["latestWkid"] != 3812:
        raise ValueError("Expected PICC road surfaces in Lambert 2008.")
    areas = []
    for feature in source["features"]:
        if feature["attributes"]["NATUR_CODE"] not in ("TRC", "CFR"):
            continue
        rings = [
            make_valid(Polygon(np.asarray(r)[:, :2]))
            for r in feature["geometry"]["rings"]
        ]
        area = rings[0]
        for ring in rings[1:]:
            area = symmetric_difference(area, ring)
        areas.append(area)
    return union_all(areas)


def station_table(
    registered: pd.DataFrame, reviewed: list, prior: dict
) -> pd.DataFrame:
    arc = registered["arc_3d_m"].to_numpy()
    period = len(arc) * np.diff(arc).mean()
    table = registered[["arc_3d_m", "easting_m", "northing_m"]].copy()
    table["pavement_id"] = 0
    table["section"] = ""
    table["identity_status"] = "no_reviewed_historical_pavement"
    table["source_epoch"] = ""
    table["boundary_feature_type"] = ""
    for section, anchors, *_ in reviewed:
        station = np.where(arc < anchors[0, 0], arc + period, arc)
        use = (station >= anchors[0, 0]) & (station <= anchors[-1, 0])
        table.loc[use, "pavement_id"] = section["id"]
        table.loc[use, "section"] = section["name"]
        table.loc[use, "identity_status"] = "april_2022_racing_pavement_candidate"
        table.loc[use, "boundary_feature_type"] = "april_imagery_interior_sample_limit"
        for col, field in enumerate(("left_pavement_m", "right_pavement_m"), 1):
            table.loc[use, field] = np.interp(
                station[use], anchors[:, 0], anchors[:, col]
            )
    edge = np.asarray(prior["boundary_check_visible_asphalt_edge_offsets"])
    use = (arc >= edge[0, 0]) & (arc <= edge[-1, 0])
    for col, field in enumerate(
        ("april_left_asphalt_edge_m", "april_right_asphalt_edge_m"), 1
    ):
        table.loc[use, field] = np.interp(arc[use], edge[:, 0], edge[:, col])
    return table


def extract(
    tiles: list[Path], reviewed: list, stations: pd.DataFrame, dtm: list[Path], picc
) -> tuple[dict[str, NDArray], pd.DataFrame]:
    arc = stations["arc_3d_m"].to_numpy()
    step = np.diff(arc).mean()
    period = len(arc) * step
    route_tree = cKDTree(stations[["easting_m", "northing_m"]].to_numpy())
    fields = (
        "classification",
        "point_source_id",
        "gps_time",
        "intensity",
        "return_number",
        "number_of_returns",
        "withheld",
    )
    collected = []
    for tile_id, tile in enumerate(tiles):
        with np.load(tile) as data:
            xy = data["xy"]
            tile_z = data["z"]
            for section, anchors, station, reference_xy, polygon in reviewed:
                use = np.flatnonzero(contains_xy(polygon, xy[:, 0], xy[:, 1]))
                if not len(use):
                    continue
                points = xy[use]
                projected, lateral = project_strip(points, reference_xy, station)
                wrapped = projected % period
                nearest_d, nearest_i = route_tree.query(points, k=32)
                separation = np.abs(arc[nearest_i] - wrapped[:, None])
                disjoint = np.minimum(separation, period - separation) > 35
                branch = np.any(
                    disjoint & (nearest_d <= np.abs(lateral[:, None]) + 3), axis=1
                )
                left = np.interp(projected, anchors[:, 0], anchors[:, 1])
                right = np.interp(projected, anchors[:, 0], anchors[:, 2])
                interior = (lateral < left) & (lateral > right)
                subset = {field: data[field][use] for field in fields}
                subset.update(
                    easting_m=points[:, 0],
                    northing_m=points[:, 1],
                    elevation_m=tile_z[use],
                    arc_3d_m=wrapped,
                    lateral_m=lateral,
                    branch_ambiguous=branch,
                    interior=interior,
                    pavement_id=np.full(len(use), section["id"], dtype=np.int16),
                    tile_id=np.full(len(use), tile_id, dtype=np.int16),
                )
                collected.append(subset)
    if not collected:
        raise ValueError("No cached LiDAR points intersect the reviewed April strips.")
    points = {
        field: np.concatenate([a[field] for a in collected]) for field in collected[0]
    }
    station_index = np.rint(points["arc_3d_m"] / step).astype(int) % len(arc)
    measured_xy = np.c_[points["easting_m"], points["northing_m"]]
    points["dtm_residual_m"] = points["elevation_m"] - sample_grids(dtm, measured_xy)
    points["inside_picc_road_area"] = contains_xy(picc, *measured_xy.T)
    days = np.floor((points["gps_time"] + 1e9 - 18) / 86400)
    points["epoch_id"] = np.select(
        (days == GPS_DAYS[0], days == GPS_DAYS[1]), (1, 2), 0
    ).astype(np.int8)
    # SPW's 30xxx and 40xxx sources have paired flight times and dual-scanner
    # provenance. Collapse pairs for conservative acquisition-group checks.
    points["strip_id"] = points["point_source_id"].astype(np.int32) % 10000
    bridge = points["classification"] == BRIDGE
    bridge_counts = np.bincount(station_index[bridge], minlength=len(arc))
    bridge_neighbor = np.logical_or.reduce(
        [np.roll(bridge_counts >= 3, offset) for offset in range(-2, 3)]
    )
    # Screen for correspondence with the terrain layer and exclude ambiguous
    # overlapping branches and locally coherent bridge-class observations.
    near_terrain = np.abs(points["dtm_residual_m"]) <= DTM_GUARD_M
    plausible_class = np.isin(points["classification"], [GROUND, UNCLASSIFIED])
    points["candidate"] = (
        near_terrain
        & plausible_class
        & points["interior"]
        & ~points["branch_ambiguous"]
        & ~bridge_neighbor[station_index]
        & ~points["withheld"].astype(bool)
    )
    main = points["candidate"] & (points["classification"] == GROUND)
    for name, mask in (
        ("all_returns_in_reviewed_strip", np.ones(len(main), dtype=bool)),
        ("candidate_ground_returns", main),
        ("bridge_returns", bridge),
        ("unrelated_branch_conflict_returns", points["branch_ambiguous"]),
        ("far_from_dtm_returns", ~near_terrain),
        ("candidate_ground_feb28_returns", main & (points["epoch_id"] == 1)),
        ("candidate_ground_mar03_returns", main & (points["epoch_id"] == 2)),
    ):
        stations[name] = np.bincount(station_index[mask], minlength=len(arc))
    reviewed_station = stations["pavement_id"] > 0
    stations.loc[reviewed_station & bridge_neighbor, "identity_status"] = (
        "bridge_deck_unresolved"
    )
    stations.loc[
        reviewed_station
        & ~bridge_neighbor
        & (stations["candidate_ground_returns"] == 0),
        "identity_status",
    ] = "reviewed_pavement_without_usable_ground_returns"
    stations.loc[reviewed_station, "source_epoch"] = "2022-02-28/2022-03-03"
    for field in ("left_pavement_m", "right_pavement_m"):
        stations.loc[bridge_neighbor, field] = np.nan
    return points, stations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registered",
        type=Path,
        default=ROOT / "registration/registered_reference.csv",
    )
    parser.add_argument("--strips", type=Path, default=STRIPS)
    parser.add_argument("--prior-windows", type=Path, default=EXISTING_WINDOWS)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--corridor", type=Path)
    parser.add_argument("--inventory", type=Path, default=OUTPUT / "inventory.json")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    tiles = sorted(
        (args.corridor or args.cache / "lidar/corridor").glob(
            "LIDAR_*N[0-9][0-9][0-9][0-9]E[0-9][0-9][0-9][0-9].npz"
        )
    )
    dtm = sorted(args.cache.glob("spw_dtm_*.tif"))
    images = sorted(args.cache.glob("orthophoto_2022_map_*.tif"))
    if not all((tiles, dtm, images)):
        parser.error(
            "Provide the corridor cache, historical imagery and historical DTM."
        )
    if args.output.resolve().is_relative_to(
        Path("outputs/reconstruction/final").resolve()
    ):
        parser.error("Choose an output outside the frozen artifact directory.")

    inventory = json.loads(args.inventory.read_bytes())
    registered_digest = fingerprint(args.registered)
    cache_digests = [fingerprint(path) for path in tiles]
    expected_cache = {
        f"{name}.npz": tile["corridor_sha256"]
        for name, tile in inventory["tiles"].items()
        if tile["corridor_sha256"] is not None
    }
    if {
        record["file"]: record["sha256"] for record in cache_digests
    } != expected_cache or registered_digest["sha256"] != inventory["reference_sha256"]:
        raise ValueError(
            "Corridor cache or reference differs from the checked LiDAR inventory."
        )

    registered = pd.read_csv(args.registered)
    config = json.loads(args.strips.read_bytes())
    prior = json.loads(args.prior_windows.read_bytes())
    reviewed = read_pavement(config, registered, images)
    table = station_table(registered, reviewed, prior)
    picc_path = args.cache / "picc_road_surfaces.json"
    points, table = extract(tiles, reviewed, table, dtm, picc_road_area(picc_path))
    candidate = points["candidate"]
    args.output.mkdir(exist_ok=True, parents=True)
    table.to_csv(args.output / "pavement_stations.csv", index=False)
    np.savez_compressed(
        args.output / "candidates.npz",
        **{
            name: values[candidate]
            for name, values in points.items()
            if name not in ("branch_ambiguous", "interior", "withheld")
        },
    )
    np.savez_compressed(args.output / "reviewed_returns.npz", **points)
    statuses = table["identity_status"].value_counts()
    arc_step = float(np.diff(table["arc_3d_m"]).mean())
    classes, class_counts = np.unique(points["classification"], return_counts=True)
    primary = candidate & (points["classification"] == GROUND)
    legacy_support = np.zeros(len(table), dtype=bool)
    station = table["arc_3d_m"].to_numpy()
    for window in prior["surface_coverage"]:
        for center in window["stations_m"]:
            legacy_support |= np.abs(station - center) <= 5.0
    results = {
        "historical_imagery_epoch": config["image_epoch"],
        "historical_lidar_epoch": config["surface_epoch"],
        "dtm_guard_m": DTM_GUARD_M,
        "status_station_counts": {name: int(n) for name, n in statuses.items()},
        "status_arc_m": {name: float(n * arc_step) for name, n in statuses.items()},
        "prior_raster_windows_station_union_arc_m": float(
            legacy_support.sum() * arc_step
        ),
        "new_reviewed_station_arc_outside_prior_raster_windows_m": float(
            ((table["pavement_id"] > 0) & ~legacy_support).sum() * arc_step
        ),
        "reviewed_returns": len(candidate),
        "reviewed_class_histogram": dict(
            zip(map(str, classes), map(int, class_counts), strict=True)
        ),
        "candidate_returns": int(candidate.sum()),
        "candidate_ground_returns": int(primary.sum()),
        "candidate_ground_dtm_residual_m": describe(points["dtm_residual_m"][primary]),
        "candidate_ground_inside_picc_road_area_fraction": float(
            points["inside_picc_road_area"][primary].mean()
        )
        if primary.any()
        else None,
        "by_section": [
            {
                "id": section["id"],
                "name": section["name"],
                "reviewed_polygon_area_m2": polygon.area,
                "reviewed_arc_m": float(
                    table["pavement_id"].eq(section["id"]).sum() * arc_step
                ),
                "candidate_ground_returns": int(
                    (primary & (points["pavement_id"] == section["id"])).sum()
                ),
            }
            for section, _, _, _, polygon in reviewed
        ],
        "source_tiles_by_id": [tile.stem for tile in tiles],
        "inputs": {
            "registered": registered_digest,
            "inventory": fingerprint(args.inventory),
            "april_strips": fingerprint(args.strips),
            "prior_windows": fingerprint(args.prior_windows),
            "picc_road_surfaces": fingerprint(picc_path),
            "imagery": [fingerprint(p) for p in images],
            "dtm": [fingerprint(p) for p in dtm],
            "corridor_tiles": cache_digests,
        },
        "artifacts": [
            fingerprint(args.output / name)
            for name in (
                "candidates.npz",
                "reviewed_returns.npz",
                "pavement_stations.csv",
            )
        ],
        "interpretation": [
            "Interior sampling mask based on April racing-strip interpretation. Imagery postdates the flight and cannot identify the exact flight-date pavement finish.",
            "SPW class 2 is ground; class 0 is retained for sensitivity. Other classes are visible in reviewed_returns.npz and excluded from the primary fit.",
            "PICC road polygons provide context. Neither their feature date nor deck identity establishes the 2022 racing surface.",
            "The terrain agreement screen is a correspondence and layer check. The SPW DTM may share measurements with these LAZ points.",
        ],
    }
    (args.output / "pavement_summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(args.output / "pavement_summary.json")


if __name__ == "__main__":
    main()
