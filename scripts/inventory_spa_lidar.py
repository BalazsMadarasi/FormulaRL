"""Verify and inventory the official local SPW point-cloud subset for Spa."""

import argparse
import json
import platform
from collections import Counter
from datetime import UTC, datetime
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import matplotlib
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from shapely.geometry import LineString, box

from formularl import spa_lidar
from formularl.spa_lidar import (
    CHUNK_POINTS,
    CORRIDOR_M,
    GRID_CELL_M,
    LAZ_BACKEND,
    SPW_CLASSES,
    TILE_SIDE_M,
    scan_tile,
    sha256_file,
)

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache/independent/spa"
OUTPUT = ROOT / "outputs/independent/spa"
ARCHIVE = "LIDAR_2021_2022_LAZ_1797007088490.zip"
AOI = (762868, 625126, 764414, 627606)
SUPPORT_OFFSETS_M = np.arange(-25, 26, 1)
SUPPORT_RADIUS_M = 1.0
SUPPORT_COUNT = 3


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _inventory_sources(archive: Path, extracted: Path) -> dict[str, dict]:
    sources = {}
    with ZipFile(archive) as source:
        for info in source.infolist():
            if info.is_dir():
                continue
            with source.open(info) as member:
                member_hash = file_digest(member, "sha256").hexdigest()
            local = extracted / info.filename
            if sha256_file(local) != member_hash:
                raise ValueError(f"{local} differs from the original archive.")
            if info.filename in sources:
                raise ValueError(f"Duplicate archive entry {info.filename}.")
            sources[info.filename] = {
                "sha256": member_hash,
                "crc32": f"{info.CRC:08x}",
                "bytes": info.file_size,
            }
    return sources


def _tile_spatial_summary(
    results: dict[str, dict], spatial: dict[str, NDArray], origin: NDArray
) -> NDArray:
    """Assemble a small regional count grid from disjoint tile measurements."""
    side = TILE_SIDE_M // GRID_CELL_M
    corners = np.array([tile["origin"] for tile in results.values()])
    nx, ny = ((corners.max(axis=0) - origin) / GRID_CELL_M).astype(int) + side
    grid = np.full((3, ny, nx), np.nan)
    for name, result in results.items():
        ix, iy = ((np.asarray(result["origin"]) - origin) / GRID_CELL_M).astype(int)
        grid[:, iy : iy + side, ix : ix + side] = spatial[name]
    return grid


def _utc_ms(value: int) -> str:
    return datetime.fromtimestamp(value / 1000, tz=UTC).isoformat()


def _decode(
    lidar: Path,
    sources: dict[str, dict],
    index: dict[str, dict],
    ref: pd.DataFrame,
    reference_hash: str,
    refresh: bool,
) -> tuple[dict[str, dict], dict[str, NDArray]]:
    points = ref[["easting_m", "northing_m"]].to_numpy()
    line = LineString(np.r_[points, points[:1]]).buffer(CORRIDOR_M)
    members = {Path(name).stem: name for name in sources if name.endswith(".laz")}
    if members.keys() != index.keys():
        raise ValueError(
            f"SPW archive/index mismatch. Missing {index.keys() - members.keys()}, "
            f"extra {members.keys() - index.keys()}."
        )
    listed_tiles = set((lidar / "extracted").rglob("*.laz"))
    if listed_tiles != {lidar / "extracted" / name for name in members.values()}:
        raise ValueError(
            "The extracted LAZ file list differs from the original archive."
        )
    origins = {
        name: (row["LOW_LEFT_X"], row["LOW_LEFT_Y"]) for name, row in index.items()
    }
    x0, y0, x1, y1 = AOI
    expected_origins = {
        (x, y)
        for x in range(x0 // TILE_SIDE_M * TILE_SIDE_M, x1, TILE_SIDE_M)
        for y in range(y0 // TILE_SIDE_M * TILE_SIDE_M, y1, TILE_SIDE_M)
    }
    if set(origins.values()) != expected_origins or len(origins) != len(
        expected_origins
    ):
        raise ValueError(
            "The tile footprints do not exactly cover the cells intersecting the request."
        )
    bins = {
        name: box(x, y, x + TILE_SIDE_M, y + TILE_SIDE_M)
        for name, (x, y) in origins.items()
    }
    corridor_names = {name for name, rect in bins.items() if rect.intersects(line)}
    if len(corridor_names) != 15:
        raise ValueError(f"Expected 15 buffered tiles, found {len(corridor_names)}.")
    corridor_dir = lidar / "corridor"
    checkpoint_dir = lidar / "inventory_checkpoints"
    corridor_dir.mkdir(exist_ok=True)
    checkpoint_dir.mkdir(exist_ok=True)
    core_hash = sha256_file(Path(spa_lidar.__file__))
    results = {}
    spatial = {}
    for name in sorted(index, key=lambda tile: (tile not in corridor_names, tile)):
        started = perf_counter()
        row = index[name]
        origin = np.asarray(origins[name])
        local = np.all(
            (points >= origin - CORRIDOR_M)
            & (points < origin + TILE_SIDE_M + CORRIDOR_M),
            axis=1,
        )
        member = members[name]
        corridor_file = corridor_dir / f"{name}.npz" if name in corridor_names else None
        checkpoint = checkpoint_dir / f"{name}.json"
        count_file = checkpoint_dir / f"{name}.npy"
        fingerprint = {
            "core_sha256": core_hash,
            "reference_sha256": reference_hash,
            "source_sha256": sources[member]["sha256"],
            "origin": origin.tolist(),
            "versions": [version("laspy"), version("lazrs"), np.__version__],
        }
        saved = (
            json.loads(checkpoint.read_text(encoding="utf-8"))
            if checkpoint.exists()
            else {}
        )
        reusable = (
            not refresh
            and saved.get("fingerprint") == fingerprint
            and count_file.is_file()
            and sha256_file(count_file) == saved.get("count_grid_sha256")
            and (
                corridor_file is None
                or (
                    corridor_file.is_file()
                    and sha256_file(corridor_file) == saved["scan"]["corridor_sha256"]
                )
            )
        )
        if reusable:
            result = saved["scan"]
            tile_spatial = np.load(count_file, allow_pickle=False)
        else:
            result, tile_spatial = scan_tile(
                lidar / "extracted" / member, origin, points[local], corridor_file
            )
            temporary = count_file.with_suffix(".partial.npy")
            np.save(temporary, tile_spatial, allow_pickle=False)
            temporary.replace(count_file)
            _write_json(
                checkpoint,
                {
                    "fingerprint": fingerprint,
                    "count_grid_sha256": sha256_file(count_file),
                    "scan": result,
                },
            )
        if (
            not result["header_bounds_match"]
            or result["point_count"] != row["NBR_POINTS"]
            or result["horizontal_epsg"] != row["EPSG"]
            or (result["vertical_epsg_from_header"] not in (None, row["VERT_CS_EPSG"]))
            or abs(result["actual_min"][2] - row["Z_MIN"]) > 0.00001
            or abs(result["actual_max"][2] - row["Z_MAX"]) > 0.00001
        ):
            raise ValueError(
                f"Decoded returns, LAS header and SPW index disagree for {name}."
            )
        # Normalize numeric keys across fresh and cached scans for stable exports.
        result = json.loads(json.dumps(result))
        results[name] = {
            **result,
            "file": member,
            "origin": origin.tolist(),
            "vertical_epsg_from_index": row["VERT_CS_EPSG"],
            "flight_utc_min_max_from_index": [
                _utc_ms(row[date]) for date in ("DATE_FIRST", "DATE_LAST")
            ],
            "classes_from_index": sorted(map(int, row["CLASSES"].split(","))),
            "classes_match_index": set(map(int, result["class_histogram"]))
            == set(map(int, row["CLASSES"].split(","))),
            "buffer_intersecting": name in corridor_names,
            "source_sha256": sources[member]["sha256"],
        }
        spatial[name] = tile_spatial
        method = "verified checkpoint" if reusable else "decoded"
        print(
            f"{name} {method}, {result['point_count']:,} returns ({perf_counter() - started:.2f} s)",
            flush=True,
        )
    return results, spatial


def _neighborhood_support(
    path: Path, results: dict[str, dict], ref: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    xy = ref[["easting_m", "northing_m"]].to_numpy()
    left = ref[["unit_tangent_north", "unit_tangent_east"]].to_numpy() * [-1, 1]
    anchors = xy[:, None, :] + SUPPORT_OFFSETS_M[None, :, None] * left[:, None, :]
    coords = anchors.reshape(-1, 2)
    returns = np.zeros(len(coords), dtype=int)
    ground = np.zeros_like(returns)
    for name, tile in results.items():
        if not tile["buffer_intersecting"]:
            continue
        origin = np.asarray(tile["origin"])
        relevant = np.all(
            (coords >= origin - SUPPORT_RADIUS_M)
            & (coords <= origin + TILE_SIDE_M + SUPPORT_RADIUS_M),
            axis=1,
        )
        with np.load(path / f"{name}.npz", allow_pickle=False) as archive:
            tile_xy = archive["xy"]
            ground_mask = archive["classification"] == 2
        returns[relevant] += cKDTree(tile_xy).query_ball_point(
            coords[relevant], SUPPORT_RADIUS_M, return_length=True
        )
        ground[relevant] += cKDTree(tile_xy[ground_mask]).query_ball_point(
            coords[relevant], SUPPORT_RADIUS_M, return_length=True
        )
    output = pd.DataFrame(
        {
            "arc_3d_m": np.repeat(ref["arc_3d_m"].to_numpy(), len(SUPPORT_OFFSETS_M)),
            "left_grid_m": np.tile(SUPPORT_OFFSETS_M, len(ref)),
            "return_count": returns,
            "ground_class_count": ground,
        }
    )
    summary = {}
    for half_width in (0, 5, 10, 15, 25):
        area = output["left_grid_m"].abs() <= half_width
        values = output.loc[area]
        summary[str(half_width)] = {
            "tested_anchors": len(values),
            **{
                field: {
                    "anchors_with_at_least_one": int((values[field] > 0).sum()),
                    "anchors_with_at_least_three": int(
                        (values[field] >= SUPPORT_COUNT).sum()
                    ),
                    "stations_with_all_anchors_at_least_three": int(
                        (values.groupby("arc_3d_m")[field].min() >= SUPPORT_COUNT).sum()
                    ),
                    "point_count_quantiles_0_05_50_95_100": np.percentile(
                        values[field], [0, 5, 50, 95, 100]
                    ).tolist(),
                }
                for field in ("return_count", "ground_class_count")
            },
        }
    return output, summary


def _make_coverage_figures(
    output: Path,
    grid: NDArray,
    origin: NDArray,
    results: dict[str, dict],
    ref: pd.DataFrame,
    support: pd.DataFrame,
) -> None:
    names = (
        ("All LiDAR returns", "Returns per m²", "viridis"),
        ("SPW class 2 ground", "Ground returns per m²", "viridis"),
        ("Source-ID overlap", "Distinct point source IDs per 5 m cell", "magma"),
    )
    xy = ref[["easting_m", "northing_m"]].to_numpy()
    extent = (
        *[origin[0], origin[0] + grid.shape[-1] * GRID_CELL_M],
        *[origin[1], origin[1] + grid.shape[-2] * GRID_CELL_M],
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 8), layout="constrained")
    for i, (axis, (title, units, cmap)) in enumerate(zip(axes, names, strict=True)):
        values = grid[i] / GRID_CELL_M**2 if i < 2 else grid[i]
        image = axis.imshow(
            values,
            origin="lower",
            extent=extent,
            cmap=cmap,
            vmax=np.nanpercentile(values, 98),
        )
        for tile in results.values():
            axis.add_patch(
                Rectangle(
                    tile["origin"],
                    TILE_SIDE_M,
                    TILE_SIDE_M,
                    edgecolor="white",
                    facecolor="none",
                    lw=0.6,
                    alpha=0.55,
                )
            )
        axis.plot(*np.r_[xy, xy[:1]].T, color="white", lw=1.0)
        axis.set(title=title, xlabel="Lambert 2008 easting (m)")
        axis.ticklabel_format(useOffset=False, style="plain")
        fig.colorbar(image, ax=axis, label=units, shrink=0.7)
    axes[0].set_ylabel("Lambert 2008 northing (m)")
    fig.suptitle("Spa-Francorchamps · February–March 2022 point-cloud coverage")
    fig.supxlabel(
        "Source: Service public de Wallonie (SPW), Nuage de points LIDAR 2021–2022, CC BY 4.0. "
        "White curve: provisionally registered telemetry reference.",
        fontsize=9,
    )
    fig.savefig(output / "lidar_coverage.png", dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True, layout="constrained")
    for axis, field, title in zip(
        axes,
        ("return_count", "ground_class_count"),
        ("All returns", "SPW class 2 ground"),
        strict=True,
    ):
        matrix = support[field].to_numpy().reshape(len(ref), len(SUPPORT_OFFSETS_M)).T
        image = axis.imshow(
            matrix,
            origin="lower",
            extent=(
                0,
                float(ref["arc_3d_m"].iloc[-1]),
                SUPPORT_OFFSETS_M[0] - 0.5,
                SUPPORT_OFFSETS_M[-1] + 0.5,
            ),
            aspect="auto",
            interpolation="nearest",
            cmap="viridis",
            vmax=np.percentile(matrix, 97),
        )
        axis.axhline(0, color="white", linewidth=0.55, alpha=0.8)
        axis.set(title=title, ylabel="Left offset (m)")
        fig.colorbar(image, ax=axis, label="Returns within 1 m")
    axes[-1].set_xlabel("Frozen telemetry station (m)")
    fig.suptitle("Measured neighborhood support across the provisional reference")
    fig.supxlabel(
        "Source: Service public de Wallonie (SPW), Nuage de points LIDAR 2021–2022, CC BY 4.0.",
        fontsize=9,
    )
    fig.savefig(output / "lidar_cross_track_support.png", dpi=165)
    plt.close(fig)


def run(
    lidar: Path, index_file: Path, reference: Path, output: Path, refresh: bool
) -> None:
    started = perf_counter()
    archive = lidar / ARCHIVE
    print(
        f"Verifying archive SHA-256 and every extracted member of {archive.name}",
        flush=True,
    )
    archive_sha256 = sha256_file(archive)
    sources = _inventory_sources(archive, lidar / "extracted")
    index = {
        row["attributes"]["LAS_NAME"]: row["attributes"]
        for row in json.loads(index_file.read_bytes())["features"]
    }
    ref = pd.read_csv(reference)
    reference_hash = sha256_file(reference)
    results, spatial = _decode(lidar, sources, index, ref, reference_hash, refresh)
    origin = np.min([tile["origin"] for tile in results.values()], axis=0)
    grid = _tile_spatial_summary(results, spatial, origin)
    support, counts = _neighborhood_support(lidar / "corridor", results, ref)
    occupied = np.isfinite(grid[0]) & (grid[0] > 0)
    all_cells = np.isfinite(grid[0])
    class_histogram: Counter[str] = Counter()
    return_number_histogram: Counter[str] = Counter()
    number_of_returns_histogram: Counter[str] = Counter()
    source_summary = {}
    for tile in results.values():
        class_histogram.update(tile["class_histogram"])
        return_number_histogram.update(tile["return_number_histogram"])
        number_of_returns_histogram.update(tile["number_of_returns_histogram"])
        for key, source in tile["point_sources"].items():
            start, end = source["gps_time_min_max"]
            source_row = source_summary.setdefault(
                key,
                {"point_count": 0, "tiles": 0, "gps_time_min_max": [start, end]},
            )
            source_row["point_count"] += source["point_count"]
            source_row["tiles"] += 1
            source_row["gps_time_min_max"][0] = min(
                source_row["gps_time_min_max"][0], start
            )
            source_row["gps_time_min_max"][1] = max(
                source_row["gps_time_min_max"][1], end
            )
    date_counts: Counter[str] = Counter()
    pass_candidates: dict[int, list[str]] = {}
    for source_id, source_row in source_summary.items():
        source_row["utc_min_max"] = list(
            map(spa_lidar.utc_from_adjusted_gps, source_row["gps_time_min_max"])
        )
        start, end = [time[:10] for time in source_row["utc_min_max"]]
        date_counts[start if start == end else "multiple_dates"] += source_row[
            "point_count"
        ]
        pass_candidates.setdefault(int(source_id) % 10000, []).append(source_id)
    summary = {
        "catalogue": "https://geoportail.wallonie.be/catalogue/ab14b035-c9b0-4c79-a2b6-36811fca96a1.html",
        "index_catalogue": "https://geoportail.wallonie.be/catalogue/218f0248-a265-4cac-878c-43029d6ada8a.html",
        "attribution": "Service public de Wallonie (SPW) - Nuage de points LIDAR 2021-2022 (2023-03-01). "
        "https://geodata.wallonie.be/id/ab14b035-c9b0-4c79-a2b6-36811fca96a1",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "archive": {
            "name": archive.name,
            "sha256": archive_sha256,
            "bytes": archive.stat().st_size,
            "download": "https://geoservices.wallonie.be/geotraitement/spwdatadownload/results/"
            + ARCHIVE,
            "delivered_extracted_member_checksums_match": True,
        },
        "request_number": 1797007088490,
        "request_bbox_epsg_3812": AOI,
        "index_sha256": sha256_file(index_file),
        "reference_sha256": reference_hash,
        "files": sources,
        "tiles": results,
        "tile_count": len(results),
        "corridor_tile_count": sum(
            tile["buffer_intersecting"] for tile in results.values()
        ),
        "buffer_m": CORRIDOR_M,
        "buffer_method": "Retain returns within 50 m of the nearest 1 m registered reference sample.",
        "tile_layout": "Disjoint, half-open 500 m squares; no decoded returns outside their square.",
        "all_points": sum(tile["point_count"] for tile in results.values()),
        "corridor_points": sum(tile["corridor_points"] for tile in results.values()),
        "spw_class_labels": SPW_CLASSES,
        "class_histogram": dict(class_histogram),
        "return_number_histogram": dict(return_number_histogram),
        "number_of_returns_histogram": dict(number_of_returns_histogram),
        "invalid_return_number_count": sum(
            tile["invalid_return_number_count"] for tile in results.values()
        ),
        "tiles_with_class_mismatch": [
            name for name, tile in results.items() if not tile["classes_match_index"]
        ],
        "point_sources": source_summary,
        "possible_pass_group_to_source_ids": {
            group: sorted(ids) for group, ids in sorted(pass_candidates.items())
        },
        "pass_group_method": "Group observed 301xx and 401xx source IDs with matching suffixes as "
        "possible shared passes. Their time windows align after a roughly five-second "
        "shift. Supplied metadata describes dual laser equipment but "
        "does not define source-ID semantics.",
        "dates_and_points": dict(date_counts),
        "gps_time_method": "LAS adjusted standard GPS seconds plus 1e9 seconds since "
        "1980-01-06, minus the 18 s GPS−UTC offset in 2022.",
        "overlap_method": "Distinct point source IDs per occupied 5 m cell. LAS format 1 "
        "provides no overlap flag; false values in the cache are placeholders.",
        "covered_grid_cells": int(np.count_nonzero(occupied)),
        "total_grid_cells": int(np.count_nonzero(all_cells)),
        "covered_grid_cells_with_multiple_point_sources": int(
            np.count_nonzero(grid[2] > 1)
        ),
        "regional_mean_density_pts_m2": float(np.nansum(grid[0]))
        / (int(all_cells.sum()) * GRID_CELL_M**2),
        "grid_density_quantiles_0_05_50_95_100": {
            name: np.percentile(
                grid[i][all_cells] / GRID_CELL_M**2, [0, 5, 50, 95, 100]
            ).tolist()
            for i, name in enumerate(("all_returns", "ground_class"))
        },
        "grid_cell_size_m": GRID_CELL_M,
        "returned_neighborhood_radius_m": SUPPORT_RADIUS_M,
        "station_support_by_half_width_m": counts,
        "coincident_xyz_count": sum(
            tile["extra_coincident_quantized_xyz_count"] for tile in results.values()
        ),
        "coincident_corridor_measurements_count": sum(
            tile["coincident_corridor_firing_xyz_count"] for tile in results.values()
        ),
        "coincident_measurement_method": "Same quantized XYZ, adjusted GPS time, return "
        "number and raw point source ID in a corridor tile.",
        "versions": {
            "python": platform.python_version(),
            **{
                package: version(package)
                for package in (
                    "laspy",
                    "lazrs",
                    "numpy",
                    "pandas",
                    "scipy",
                    "shapely",
                    "pyproj",
                    "matplotlib",
                )
            },
        },
        "laz_backend": LAZ_BACKEND.name,
        "chunk_points": CHUNK_POINTS,
    }
    output.mkdir(exist_ok=True, parents=True)
    coverage = output / "lidar_station_support.csv"
    support.to_csv(coverage, index=False, lineterminator="\n", float_format="%.8f")
    _make_coverage_figures(output, grid, origin, results, ref, support)
    summary["coverage_artifacts_sha256"] = {
        file.name: sha256_file(file)
        for file in (
            coverage,
            output / "lidar_coverage.png",
            output / "lidar_cross_track_support.png",
        )
    }
    _write_json(output / "inventory.json", summary)
    print(
        f"Verified {summary['all_points']:,} regional returns; retained "
        f"{summary['corridor_points']:,} corridor returns in {perf_counter() - started:.2f} s."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lidar", type=Path, default=CACHE / "lidar")
    parser.add_argument(
        "--tile-index", type=Path, default=CACHE / "lidar_tile_index.json"
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=OUTPUT / "registration/registered_reference.csv",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT / "lidar")
    parser.add_argument(
        "--refresh", action="store_true", help="Decode every tile again."
    )
    args = parser.parse_args()
    run(args.lidar, args.tile_index, args.reference, args.output, args.refresh)


if __name__ == "__main__":
    main()
