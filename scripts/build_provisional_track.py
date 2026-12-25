"""Build a provisional track file for another circuit from its public telemetry.

Reported positions repeat one stored path per circuit, so laps can be pooled into
a smooth closed centreline. Without other data the road edges are assumed at a fixed
distance from it, and lap times say nothing about how wide the real road is.

``--edges`` reads centreline and widths in the format of the TUM racetrack database.
Its Spa edges lie a median 0.4 to 0.7 m from the traced ones, 1.6 m at the 90th
percentile, and its road is 0.85 m narrower. ``--dtm`` takes height and crossfall from
an elevation raster, placed by matching the path to OpenStreetMap raceway lines.
"""

import argparse
import json
from functools import partial
from hashlib import sha256
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from formularl.spa_track import BANK_SOURCES, BOUNDARY_SOURCES, GEOMETRY_VERSION
from scripts.build_spa_simulation import (
    _cartesian_polynomials,
    _periodic_spline,
    _validate_corridor,
)
from scripts.measure_spa_surface import WORKERS, fit_plane

STEP_M = 0.5
SMOOTHING_XY_M = 3.0
SMOOTHING_Z_M = 8.0
NODE_SPACING_M = 4.0
OUTLIER_M = 12.0
MAX_PASSES = 40
EDGE_SMOOTHING_M = 6.0
# The published centreline has kinks between its 5 m points. Offsets are measured
# from a smooth curve instead, which leaves the edges where they were published.
# A narrow chicane can put that curve off the road, so smaller scales are tried then.
REFERENCE_SMOOTHING_M = (15.0, 10.0, 7.0, 5.0)
SURFACE_SMOOTHING_M = 4.0
OTHER_SPORTS = ("karting", "motor;motocross", "motocross")


def closed_path(points: np.ndarray) -> np.ndarray:
    """Resample a closed polyline evenly, without repeating its first point."""
    ring = np.vstack((points, points[:1]))
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring[:, :2], axis=0), axis=1))]
    keep = np.r_[True, np.diff(arc) > 1e-6]
    count = round(arc[-1] / STEP_M)
    return CubicSpline(arc[keep], ring[keep], bc_type="periodic")(
        np.arange(count) * arc[-1] / count
    )


def local_mean(place: np.ndarray, values: np.ndarray, count: int, scale_m: float):
    """Gaussian-weighted mean of scattered values at every step of a closed path."""
    total, weight = (
        gaussian_filter1d(
            np.bincount(place, weights=w, minlength=count),
            scale_m / STEP_M,
            mode="wrap",
        )
        for w in (values, np.ones(len(values)))
    )
    return total / np.maximum(weight, 1e-9)


def pooled_path(laps: list[np.ndarray]) -> tuple[np.ndarray, float]:
    """Smooth path through every lap and the lateral RMS distance of samples to it."""
    base, points = closed_path(max(laps, key=len)), np.concatenate(laps)
    previous = None
    for _ in range(MAX_PASSES):
        tangent = np.roll(base, -1, 0)[:, :2] - np.roll(base, 1, 0)[:, :2]
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        normal = tangent[:, ::-1] * [-1, 1]
        nearest = cKDTree(base[:, :2]).query(points[:, :2])[1]
        lateral = np.sum((points - base[nearest])[:, :2] * normal[nearest], axis=1)
        height = points[:, 2] - base[nearest, 2]
        near = np.abs(lateral) < OUTLIER_M
        place, count = nearest[near], len(base)
        shift = local_mean(place, lateral[near], count, SMOOTHING_XY_M)
        base = base + np.column_stack(
            (
                normal * shift[:, None],
                local_mean(place, height[near], count, SMOOTHING_Z_M),
            )
        )
        base = np.column_stack(
            [
                gaussian_filter1d(values, scale / STEP_M, mode="wrap")
                for values, scale in zip(
                    base.T, (SMOOTHING_XY_M, SMOOTHING_XY_M, SMOOTHING_Z_M)
                )
            ]
        )
        base = closed_path(base)
        # The smoothing above moves the path by a constant few centimetres each pass.
        if previous is not None and np.abs(shift).max() > 0.98 * previous:
            return base, float(np.sqrt(np.mean(lateral[near] ** 2)))
        previous = np.abs(shift).max()
    raise ValueError("The pooled path did not settle; check the laps")


def register(source: np.ndarray, target: np.ndarray, rigid: bool = False):
    """Similarity that lays one plan-view polyline on another, by trimmed ICP.

    A dense network of lines needs ``rigid``, or the source shrinks into it.
    """
    middle, tree = source.mean(axis=0), cKDTree(target)
    best = np.inf, None, None
    for turn in np.arange(0, 2 * np.pi, np.pi / 18):
        c, s = np.cos(turn), np.sin(turn)
        linear, shift = np.array([[c, s], [-s, c]]), target.mean(axis=0)
        for _ in range(60):
            distance, nearest = tree.query((source - middle) @ linear + shift)
            use = distance <= np.quantile(distance, 0.95)
            a, b = source[use] - middle, target[nearest[use]]
            a0, b0 = a.mean(axis=0), b.mean(axis=0)
            u, sizes, vt = np.linalg.svd((a - a0).T @ (b - b0))
            flip = np.array([1, np.sign(np.linalg.det(u @ vt))])
            scale = 1.0 if rigid else (sizes * flip).sum() / ((a - a0) ** 2).sum()
            before = linear
            linear = scale * (u * flip) @ vt
            shift = b0 - a0 @ linear
            if np.allclose(before, linear, atol=1e-10):
                break
        error = float(np.sqrt(np.mean(np.minimum(distance, 30) ** 2)))
        if error < best[0]:
            best = error, linear, shift
    error, linear, shift = best
    report = {"rms_m": error, "scale": float(np.sqrt(np.linalg.det(linear)))}
    return partial(
        lambda points, m, k, t: (points - m) @ k + t, m=middle, k=linear, t=shift
    ), report


def normals(path: np.ndarray) -> np.ndarray:
    tangent = np.roll(path, -1, 0)[:, :2] - np.roll(path, 1, 0)[:, :2]
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    return tangent[:, ::-1] * [-1, 1]


def published_road(path: np.ndarray, table: np.ndarray):
    """Published centreline placed on the pooled path, with left and right limits.

    The pooled path only sets the position. It may cut across a published edge, by up
    to a few metres, because it is a stored line and both sources have errors.
    """
    centre = closed_path(np.column_stack((table, np.zeros(len(table)))))
    move, report = register(centre[::4, :2], path[:, :2])
    placed = move(centre[:, :2])
    height = path[cKDTree(path[:, :2]).query(placed)[1], 2]
    road = closed_path(np.column_stack((placed, height)))
    at = np.arange(len(road)) * len(centre) / len(road)
    left, right = (
        np.interp(at, np.arange(len(centre)), centre[:, i], period=len(centre))
        for i in (3, 2)
    )
    lines = [road[:, :2] + normals(road) * w[:, None] for w in (left, -right)]
    for scale in REFERENCE_SMOOTHING_M:
        smooth = closed_path(
            gaussian_filter1d(road, scale / STEP_M, axis=0, mode="wrap")
        )
        tree, normal, sides = cKDTree(smooth[:, :2]), normals(smooth), []
        for line in lines:
            # Several edge points can share one place on the inside of a bend.
            nearest = tree.query(line)[1]
            lateral = np.sum((line - smooth[nearest, :2]) * normal[nearest], axis=1)
            sides.append(local_mean(nearest, lateral, len(smooth), EDGE_SMOOTHING_M))
        if sides[0].min() > 0 > sides[1].max():
            break
    return smooth, np.column_stack(sides), report


def osm_lines(path: Path, crs: str) -> np.ndarray:
    """Points every metre along all raceway ways of an Overpass JSON answer."""
    from pyproj import Transformer

    move = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    points = []
    for way in json.loads(path.read_text(encoding="utf-8"))["elements"]:
        tags = way.get("tags", {})
        if tags.get("highway") != "raceway" or tags.get("sport") in OTHER_SPORTS:
            continue
        nodes = np.array([(node["lon"], node["lat"]) for node in way["geometry"]])
        line = np.column_stack(move.transform(*nodes.T))
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        at = np.arange(0, arc[-1], 1.0)
        points.append(np.column_stack([np.interp(at, arc, v) for v in line.T]))
    if not points:
        raise ValueError(f"{path} holds no way tagged highway=raceway")
    return np.concatenate(points)


def place_on_map(path: np.ndarray, osm: Path, crs: str):
    """Mapping from track to map coordinates, and its record for the manifest."""
    move, report = register(path[::4, :2], osm_lines(osm, crs), rigid=True)
    linear, shift = move.keywords["k"], move.keywords["t"]
    matrix = linear.T.copy()
    reflected = bool(np.linalg.det(matrix) < 0)
    if reflected:
        matrix[:, 1] *= -1
    report["geographic_transform"] = {
        "rotation_rad": float(np.arctan2(matrix[1, 0], matrix[0, 0])),
        "scale": report["scale"],
        "reflected": reflected,
        "translation_m": (shift - move.keywords["m"] @ linear).tolist(),
    }
    return move, report


def _surface_rows(job) -> list:
    points, stations = job
    return [
        fit_plane(points[slice(*np.searchsorted(points[:, 0], (s - 4, s + 4)))], s)[:3]
        for s in stations
    ]


def raster_surface(path, edges, dtm: list[Path], move, crs: str):
    """Height, crossfall and scatter of planes fitted to raster cells on the road."""
    from rasterio import open as open_raster
    from rasterio.enums import Resampling
    from rasterio.merge import merge
    from rasterio.vrt import WarpedVRT

    grids = [
        WarpedVRT(open_raster(p), crs=crs, resampling=Resampling.bilinear, nodata=-9999)
        for p in dtm
    ]
    cells, affine = merge(grids)
    for grid in grids:
        grid.close()
    rows, columns = np.indices(cells[0].shape)
    x, y = affine @ (columns.ravel() + 0.5, rows.ravel() + 0.5)
    height = cells[0].ravel().astype(float)
    placed = move(path[:, :2])
    distance, nearest = cKDTree(placed).query(
        np.column_stack((x, y)), distance_upper_bound=25
    )
    use = np.isfinite(distance) & (height > -100)
    nearest = nearest[use]
    away = np.column_stack((x, y))[use] - placed[nearest]
    # The map grid may be scaled against ground metres, by less than one in a thousand.
    lateral = np.sum(away * normals(placed)[nearest], axis=1)
    arc = nearest * STEP_M
    points = np.column_stack(
        (arc, lateral, edges[nearest, 1], edges[nearest, 0], height[use])
    )
    points = points[np.argsort(points[:, 0])]
    length = len(path) * STEP_M
    points = np.concatenate(
        [points + np.eye(5)[0] * turn for turn in (-length, 0, length)]
    )
    stations = np.arange(0, length, 2.0)
    jobs = []
    for part in np.array_split(stations, WORKERS):
        a, b = np.searchsorted(points[:, 0], (part[0] - 8, part[-1] + 8))
        jobs.append((points[a:b], part))
    with Pool(WORKERS) as pool:
        fits = np.concatenate([np.array(r) for r in pool.map(_surface_rows, jobs)])
    known = np.isfinite(fits[:, 0])
    if known.mean() < 0.98:
        raise ValueError("The elevation raster does not cover the circuit")
    at = np.arange(len(path)) * STEP_M
    z, crossfall = (
        gaussian_filter1d(
            np.interp(at, stations[known], fits[known, i], period=length),
            SURFACE_SMOOTHING_M / STEP_M,
            mode="wrap",
        )
        for i in (0, 1)
    )
    report = {
        "scatter_m_median": float(np.nanmedian(fits[:, 2])),
        "height_minus_telemetry_std_m": float(np.std(z - path[:, 2])),
    }
    return z - np.median(z - path[:, 2]), crossfall, report


def drs_zones(path: np.ndarray, laps: list[np.ndarray], wings: list[np.ndarray]):
    """Stretches where most laps had the wing open, as stations along the path."""
    tree, period = cKDTree(path[:, :2]), len(path)
    open_share = np.zeros(period)
    for lap, wing in zip(laps, wings, strict=True):
        place = np.unwrap(tree.query(lap[:, :2])[1], period=period)
        order = np.argsort(place, kind="stable")
        open_share += (
            np.interp(np.arange(period), place[order], wing[order], period=period) > 0.5
        )
    wide = open_share > len(laps) / 2
    starts = np.flatnonzero(wide & ~np.roll(wide, 1))
    stops = np.flatnonzero(wide & ~np.roll(wide, -1)) + 1
    if len(starts) and stops[0] <= starts[0]:
        stops = np.roll(stops, -1)
    return [
        [float(a * STEP_M), float(b * STEP_M)]
        for a, b in zip(starts, stops)
        if (b - a) % period * STEP_M > 100
    ]


def build(
    laps: list[np.ndarray] | None,
    half_width_m: float,
    output: Path,
    source: str,
    *,
    edges: Path | None = None,
    dtm: list[Path] | None = None,
    osm: Path | None = None,
    crs: str = "EPSG:27700",
    wings: list[np.ndarray] | None = None,
):
    if output.exists():
        raise FileExistsError(output)
    if laps is None:
        # Published centreline alone: a flat circuit in its own coordinates.
        table = np.loadtxt(edges, delimiter=",")
        path, spread = closed_path(np.c_[table[:, :2], np.zeros(len(table))]), None
    else:
        path, spread = pooled_path(laps)
    sides = np.tile((half_width_m, -half_width_m), (len(path), 1))
    evidence = {}
    if edges is not None:
        path, sides, evidence["edges"] = published_road(
            path, np.loadtxt(edges, delimiter=",")
        )
        evidence["edges"]["file"] = edges.name
    crossfall = np.zeros(len(path))
    placement = {}
    if osm:
        move, report = place_on_map(path, osm, crs)
        placement = {
            "geographic_crs": crs,
            "geographic_transform": report.pop("geographic_transform"),
            "map_registration": report,
        }
    if dtm:
        path[:, 2], crossfall, evidence["surface"] = raster_surface(
            path, sides, dtm, move, crs
        )
        evidence["surface"]["files"] = [p.name for p in dtm]
    count = round(len(path) * STEP_M / NODE_SPACING_M)
    dense = np.vstack((path, path[:1]))
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense[:, :2], axis=0), axis=1))]
    length = float(arc[-1])
    station = np.linspace(0, length, count + 1)
    nodes = CubicSpline(arc, dense, bc_type="periodic")(station)
    nodes[-1] = nodes[0]
    spline = _periodic_spline(station, nodes, 5)
    values = np.column_stack((sides, crossfall))
    values = CubicSpline(arc, np.vstack((values, values[:1])), bc_type="periodic")(
        station
    )
    values[-1] = values[0]
    profiles = CubicSpline(station, values, bc_type="periodic")
    checks = _validate_corridor(spline, profiles, length)
    arrays = {
        "xyz_coefficients": _cartesian_polynomials(spline, station),
        "profile_coefficients": profiles.c.transpose(1, 2, 0),
        "reference_station_m": station,
        "evidence_reference_station_m": np.array([0.0]),
        "evidence_codes": np.array(
            [
                (
                    BOUNDARY_SOURCES.index("interpolation" if edges else "nominal"),
                    0,
                    BANK_SOURCES.index("lidar_2022" if dtm else "zero_assumption"),
                )
            ],
            dtype=np.uint8,
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **arrays)
    manifest = {
        "schema_version": GEOMETRY_VERSION,
        "status": "provisional path with "
        + ("published widths" if edges else "assumed edges")
        + "; not a surveyed circuit",
        "source": source,
        "geometry_sha256": sha256(output.read_bytes()).hexdigest(),
        "simulation_horizontal_length_m": length,
        "reference_3d_length_m": length,
        "assumed_half_width_m": None if edges else half_width_m,
        **({"measured_surface": evidence["surface"]} if dtm else {}),
        **({"edge_registration": evidence["edges"]} if edges else {}),
        **placement,
        "drs_zones_m": drs_zones(path, laps, wings) if wings else [],
        "sample_lateral_rms_m": spread,
        **checks,
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--positions",
        type=Path,
        help="CSV with lap, x, y, z in metres and optionally drs (1 while open)",
    )
    parser.add_argument("--source", required=True, help="Session the laps come from")
    parser.add_argument("--half-width", type=float, default=6.0)
    parser.add_argument("--edges", type=Path, help="TUM racetrack database CSV")
    parser.add_argument("--dtm", type=Path, nargs="+", help="Elevation GeoTIFFs")
    parser.add_argument(
        "--osm", type=Path, help="Overpass JSON, places the track on the map"
    )
    parser.add_argument("--crs", default="EPSG:27700", help="Metric map projection")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    laps = wings = None
    if args.positions:
        groups = [lap for _, lap in pd.read_csv(args.positions).groupby("lap")]
        laps = [lap[["x", "y", "z"]].to_numpy() for lap in groups]
        if "drs" in groups[0]:
            wings = [lap["drs"].to_numpy(float) for lap in groups]
    elif not args.edges:
        parser.error("Give --positions, --edges or both")
    if args.dtm and not args.osm:
        parser.error("--dtm needs --osm to place the path on the map")
    manifest = build(
        laps,
        args.half_width,
        args.output,
        args.source,
        edges=args.edges,
        dtm=args.dtm,
        osm=args.osm,
        crs=args.crs,
        wings=wings,
    )
    print(f"{args.output}: {manifest['simulation_horizontal_length_m']:.1f} m")


if __name__ == "__main__":
    main()
