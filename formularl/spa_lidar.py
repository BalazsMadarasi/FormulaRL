"""Chunked ingestion of the SPW 2021–2022 Spa LiDAR subset."""

from datetime import UTC, datetime, timedelta
from hashlib import file_digest
from pathlib import Path

import laspy
import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

SPW_CLASSES = {
    0: "Debris / unclassified",
    1: "Elevated features, including buildings and roofs",
    2: "Ground, including embankments",
    4: "High vegetation",
    9: "Water",
    10: "Bridge",
    15: "High-voltage line",
}
GPS_ORIGIN = datetime(1980, 1, 6, tzinfo=UTC)
GRID_CELL_M = 5
TILE_SIDE_M = 500
CORRIDOR_M = 50
CHUNK_POINTS = 500_000
LAZ_BACKEND = laspy.LazBackend.LazrsParallel


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def utc_from_adjusted_gps(value: float) -> str:
    """Convert the LAS standard adjusted GPS time of a 2022 acquisition."""
    return (GPS_ORIGIN + timedelta(seconds=value + 1e9 - 18)).isoformat()


def _histogram(counts: NDArray, *, start: int = 0) -> dict[int, int]:
    return {int(i) + start: int(counts[i]) for i in np.flatnonzero(counts)}


def scan_tile(
    path: Path,
    origin: NDArray,
    local_stations: NDArray,
    corridor_file: Path | None,
) -> tuple[dict, NDArray]:
    """Read one tile in bounded chunks and keep only circuit-adjacent returns.

    The source is gridded in half-open 500 m squares at 1 cm precision.
    Quantized XYZ collisions are counted over every return in this tile.
    Source-ID multiplicity is assessed in measured 5 m grid cells.
    """
    grid_side = TILE_SIDE_M // GRID_CELL_M
    tree = cKDTree(local_stations) if corridor_file is not None else None
    bounds = None
    if tree is not None:
        bounds = (
            local_stations.min(axis=0) - CORRIDOR_M,
            local_stations.max(axis=0) + CORRIDOR_M,
        )
    arrays: dict[str, list[NDArray]] = {
        name: []
        for name in (
            "xy",
            "z",
            "classification",
            "point_source_id",
            "gps_time",
            "intensity",
            "return_number",
            "number_of_returns",
            "withheld",
            "overlap",
        )
    }
    counts = {
        name: np.zeros(n, dtype=np.int64)
        for name, n in (
            ("classification", 32),
            ("return_number", 8),
            ("number_of_returns", 8),
        )
    }
    flags = {name: 0 for name in ("withheld", "synthetic", "key_point")}
    source_times: dict[int, tuple[int, float, float]] = {}
    source_cells: dict[int, NDArray] = {}
    raw_min = np.full(3, np.iinfo(np.int32).max, dtype=np.int64)
    raw_max = np.full(3, np.iinfo(np.int32).min, dtype=np.int64)
    intensity_range = [65535, 0]
    invalid_return_number = 0
    out_of_tile = 0
    total = 0
    density = np.zeros(grid_side**2, dtype=np.int64)
    ground_density = np.zeros_like(density)
    with laspy.open(path, laz_backend=LAZ_BACKEND) as reader:
        header = reader.header
        if (
            not np.all(header.scales == 0.01)
            or not np.all(header.offsets == 0)
            or header.point_format.id != 1
            or header.global_encoding.gps_time_type != laspy.header.GpsTimeType.STANDARD
        ):
            raise ValueError(f"{path.name} has an unexpected point format or encoding.")
        projection = header.parse_crs()
        if projection is None or projection.to_epsg() != 3812:
            raise ValueError(f"{path.name} lacks the expected Lambert 2008 metadata.")
        geo_keys = [
            {
                "id": key.id,
                "location": key.tiff_tag_location,
                "count": key.count,
                "offset": key.value_offset,
            }
            for record in header.vlrs
            if record.record_id == 34735
            for key in record.geo_keys
        ]
        xyz_keys = np.empty(header.point_count, dtype=np.uint64)
        origin_cm = np.rint(origin * 100).astype(np.int32)
        for points in reader.chunk_iterator(CHUNK_POINTS):
            n = len(points)
            for i, coord in enumerate(("X", "Y", "Z")):
                raw = points[coord]
                raw_min[i] = min(raw_min[i], raw.min())
                raw_max[i] = max(raw_max[i], raw.max())
            x_cm = points.X - origin_cm[0]
            y_cm = points.Y - origin_cm[1]
            inside = np.logical_and(
                (x_cm >= 0) & (x_cm < TILE_SIDE_M * 100),
                (y_cm >= 0) & (y_cm < TILE_SIDE_M * 100),
            )
            out_of_tile += n - int(np.count_nonzero(inside))
            if not np.all(inside):
                raise ValueError(f"{path.name} has returns outside the indexed tile.")
            if (points.Z.max() - float(header.mins[2]) * 100) >= 65535:
                raise ValueError(f"{path.name} has an unsupported quantized Z range.")
            z_cm = points.Z.astype(np.int64) - round(header.mins[2] * 100)
            if np.any(z_cm < 0):
                raise ValueError(
                    f"{path.name} contains points below the header Z minimum."
                )
            xyz_keys[total : total + n] = (
                (x_cm.astype(np.uint64) << 32)
                | (y_cm.astype(np.uint64) << 16)
                | z_cm.astype(np.uint64)
            )
            total += n
            classification = np.asarray(points.classification)
            return_number = np.asarray(points.return_number)
            number_of_returns = np.asarray(points.number_of_returns)
            for name, values in (
                ("classification", classification),
                ("return_number", return_number),
                ("number_of_returns", number_of_returns),
            ):
                counts[name] += np.bincount(values, minlength=len(counts[name]))
            for flag in flags:
                flags[flag] += int(np.count_nonzero(points[flag]))
            invalid_return_number += int(
                np.count_nonzero(
                    (return_number == 0)
                    | (number_of_returns == 0)
                    | (return_number > number_of_returns)
                )
            )
            intensity_range[0] = min(intensity_range[0], int(points.intensity.min()))
            intensity_range[1] = max(intensity_range[1], int(points.intensity.max()))
            x_bin = x_cm // (GRID_CELL_M * 100)
            y_bin = y_cm // (GRID_CELL_M * 100)
            cell = y_bin * grid_side + x_bin
            density += np.bincount(cell, minlength=len(density))
            ground_density += np.bincount(
                cell[classification == 2], minlength=len(density)
            )
            for source in np.unique(points.point_source_id):
                key = int(source)
                in_source = points.point_source_id == source
                gps = points.gps_time[in_source]
                prev_n, prev_min, prev_max = source_times.get(key, (0, np.inf, -np.inf))
                source_times[key] = (
                    prev_n + len(gps),
                    min(prev_min, float(gps.min())),
                    max(prev_max, float(gps.max())),
                )
                if key not in source_cells:
                    source_cells[key] = np.zeros(len(density), dtype=bool)
                source_cells[key][cell[in_source]] = True
            if tree is None or bounds is None:
                continue
            xy = np.column_stack((points.x, points.y))
            low, high = bounds
            within_rectangle = np.flatnonzero(
                np.all((xy >= low) & (xy <= high), axis=1)
            )
            distances, _ = tree.query(
                xy[within_rectangle], distance_upper_bound=CORRIDOR_M
            )
            keep = within_rectangle[np.isfinite(distances)]
            if keep.size:
                arrays["xy"].append(xy[keep])
                arrays["z"].append(np.asarray(points.z)[keep])
                for name in arrays.keys() - {"xy", "z", "overlap", "withheld"}:
                    arrays[name].append(np.asarray(points[name])[keep])
                arrays["withheld"].append(np.asarray(points.withheld, dtype=bool)[keep])
                arrays["overlap"].append(np.zeros(len(keep), dtype=bool))

        if total != header.point_count:
            raise ValueError(
                f"{path.name} has {total} decoded returns, expected {header.point_count}."
            )
        actual_min = raw_min * header.scales + header.offsets
        actual_max = raw_max * header.scales + header.offsets
        xyz_keys.sort()
        coincident_xyz = int(np.count_nonzero(xyz_keys[1:] == xyz_keys[:-1]))
        spatial_counts = np.stack(
            (
                density,
                ground_density,
                np.count_nonzero(list(source_cells.values()), axis=0),
            )
        ).reshape(3, grid_side, grid_side)
        corridor_points = 0
        corridor_sha256 = None
        coincident_corridor_measurements = 0
        if corridor_file is not None:
            if not arrays["xy"]:
                raise ValueError(f"Expected corridor returns in {path.name}.")
            corridor = {name: np.concatenate(parts) for name, parts in arrays.items()}
            corridor_points = len(corridor["z"])
            order = np.lexsort(
                (
                    corridor["z"],
                    corridor["xy"][:, 1],
                    corridor["xy"][:, 0],
                    corridor["return_number"],
                    corridor["gps_time"],
                    corridor["point_source_id"],
                )
            )
            left, right = order[:-1], order[1:]
            same_firing = (
                (corridor["gps_time"][left] == corridor["gps_time"][right])
                & (
                    corridor["point_source_id"][left]
                    == corridor["point_source_id"][right]
                )
                & (corridor["return_number"][left] == corridor["return_number"][right])
            )
            # A firing key does not identify a point unambiguously across multi-channel sensors.
            left, right = left[same_firing], right[same_firing]
            coincident_corridor_measurements = int(
                np.count_nonzero(
                    np.all(corridor["xy"][left] == corridor["xy"][right], axis=1)
                    & (corridor["z"][left] == corridor["z"][right])
                )
            )
            temporary = corridor_file.with_suffix(".npz.partial")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **corridor)
            temporary.replace(corridor_file)
            corridor_sha256 = sha256_file(corridor_file)
        result = {
            "version": str(header.version),
            "point_format": header.point_format.id,
            "point_count": total,
            "scale": header.scales.tolist(),
            "offset": header.offsets.tolist(),
            "global_encoding": header.global_encoding.value,
            "source_header_id": header.file_source_id,
            "system_identifier": header.system_identifier,
            "generating_software": header.generating_software,
            "creation_date": str(header.creation_date),
            "header_min": header.mins.tolist(),
            "header_max": header.maxs.tolist(),
            "actual_min": actual_min.tolist(),
            "actual_max": actual_max.tolist(),
            "header_bounds_match": bool(
                np.allclose(actual_min, header.mins, rtol=0, atol=1e-8)
                and np.allclose(actual_max, header.maxs, rtol=0, atol=1e-8)
            ),
            "header_return_number_histogram": _histogram(
                header.number_of_points_by_return, start=1
            ),
            "horizontal_epsg": projection.to_epsg(),
            "vertical_epsg_from_header": next(
                (item["offset"] for item in geo_keys if item["id"] == 4096), None
            ),
            "geo_keys": geo_keys,
            "vlrs": [
                {
                    "user_id": record.user_id,
                    "record_id": record.record_id,
                    "description": record.description,
                }
                for record in header.vlrs
            ],
            "class_histogram": _histogram(counts["classification"]),
            "return_number_histogram": _histogram(counts["return_number"]),
            "number_of_returns_histogram": _histogram(counts["number_of_returns"]),
            "invalid_return_number_count": invalid_return_number,
            "flags": flags,
            "overlap_flag_available": False,
            "intensity_min_max": intensity_range,
            "point_sources": {
                key: {
                    "point_count": n,
                    "gps_time_min_max": [start, end],
                    "utc_min_max": [
                        utc_from_adjusted_gps(start),
                        utc_from_adjusted_gps(end),
                    ],
                }
                for key, (n, start, end) in sorted(source_times.items())
            },
            "nominal_footprint_density_pts_m2": total / TILE_SIDE_M**2,
            "out_of_tile_count": out_of_tile,
            "extra_coincident_quantized_xyz_count": coincident_xyz,
            "coincident_corridor_firing_xyz_count": coincident_corridor_measurements,
            "corridor_points": corridor_points,
            "corridor_sha256": corridor_sha256,
        }
    return result, spatial_counts
