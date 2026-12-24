"""Measure road height, crossfall and kerb profiles along Spa from the 2022 LiDAR.

Every return is placed on the traced track by the registration in its manifest. A
plane that may bend along the road is fitted to the returns between the white lines
of each station. Kerb height is the median residual to that plane beyond the line,
over the whole length of a kerb, so single-point noise of about 3 cm averages out.
"""

import argparse
import json
import os
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from formularl.spa_track import SpaTrack
from scripts.compare_spa_elevation import fingerprint

TILES = Path("cache/independent/spa/lidar/extracted")
OUTPUT = Path("outputs/independent/spa/lidar/track_surface")
STATION_STEP_M = 2.0
WINDOW_M = 4.0  # half length of a fit along the road
BEYOND_M = 3.0  # returns kept outside the white lines
EDGE_GUARD_M = 0.3
MIN_RETURNS = 60
GROUND_CLASSES = (0, 2)
KERB_OFFSETS_M = np.arange(0.0, 2.01, 0.25)
KERB_END_GUARD_M = 3.0
WORKERS = min(8, os.cpu_count() or 1)


def road_points(geometry: Path, tile: Path) -> np.ndarray:
    """Station, lateral offset, right and left limit, height and flight strip."""
    import laspy

    track = SpaTrack.load(geometry)
    station = np.arange(0, track.length_m, 0.5)
    frames = [track.frame(float(s)) for s in station]
    x, y, tx, ty, right, left = np.array(
        [
            (f.x_m, f.y_m, f.tangent_x, f.tangent_y, f.right_limit_m, f.left_limit_m)
            for f in frames
        ]
    ).T
    tree = cKDTree(np.c_[x, y])
    transform = track.manifest["geographic_transform"]
    c, s = np.cos(transform["rotation_rad"]), np.sin(transform["rotation_rad"])
    rotation = np.array([[c, -s], [s, c]])
    reach = float(np.maximum(left, -right).max()) + BEYOND_M + 1
    parts = [np.empty((0, 6))]
    with laspy.open(tile) as reader:
        for points in reader.chunk_iterator(2_000_000):
            keep = np.isin(np.asarray(points.classification), GROUND_CLASSES)
            keep &= np.asarray(points.number_of_returns) == 1
            xy = np.c_[points.x, points.y][keep] - transform["translation_m"]
            xy = xy @ rotation
            distance, i = tree.query(xy, distance_upper_bound=reach)
            near = np.isfinite(distance)
            i, xy = i[near], xy[near]
            dx, dy = xy[:, 0] - x[i], xy[:, 1] - y[i]
            along, lateral = dx * tx[i] + dy * ty[i], dy * tx[i] - dx * ty[i]
            use = (
                (lateral > right[i] - BEYOND_M)
                & (lateral < left[i] + BEYOND_M)
                & (np.abs(along) < 0.6)
            )
            parts.append(
                np.column_stack(
                    (
                        station[i] + along,
                        lateral,
                        right[i],
                        left[i],
                        np.asarray(points.z)[keep][near],
                        np.asarray(points.point_source_id)[keep][near],
                    )
                )[use]
            )
    return np.concatenate(parts)


def fit_plane(points: np.ndarray, station: float) -> tuple[float, float, float, int]:
    """Robust height at the reference path, crossfall, noise and returns used."""
    inside = (points[:, 1] > points[:, 2] + EDGE_GUARD_M) & (
        points[:, 1] < points[:, 3] - EDGE_GUARD_M
    )
    q = points[inside]
    if len(q) < MIN_RETURNS:
        return np.nan, np.nan, np.nan, len(q)
    along, lateral = q[:, 0] - station, q[:, 1]
    middle = np.median(q[:, 4])
    height = q[:, 4] - middle
    design = np.column_stack(
        (np.ones(len(q)), lateral, along, along**2, along * lateral)
    )
    weight = (np.abs(height) < 1.2).astype(float)
    for _ in range(12):
        weighted = design * weight[:, None]
        solution = np.linalg.solve(design.T @ weighted, weighted.T @ height)
        residual = height - design @ solution
        noise = max(1.48 * float(np.median(np.abs(residual))), 0.01)
        weight = np.where(
            np.abs(residual) < 4 * noise, 1 / np.sqrt(1 + (residual / noise) ** 2), 0
        )
    return solution[0] + middle, solution[1], noise, int((weight > 0).sum())


def fit_stations(points, stations) -> list:
    """Fit all returns, then each of two disjoint sets of flight strips."""
    strips = np.unique(points[:, 5] % 1000)
    half = np.isin(points[:, 5] % 1000, strips[::2])
    rows = []
    for s in stations:
        a, b = np.searchsorted(points[:, 0], (s - WINDOW_M, s + WINDOW_M))
        near, group = points[a:b], half[a:b]
        rows.append(
            (
                *fit_plane(near, s),
                fit_plane(near[group], s)[1],
                fit_plane(near[~group], s)[1],
            )
        )
    return rows


def kerb_profiles(track: SpaTrack, points: np.ndarray, table: pd.DataFrame) -> list:
    """Height above the extended road plane at distances beyond the white line."""
    fitted = table["simulation_station_m"].to_numpy()
    period = track.length_m
    height = np.interp(points[:, 0], fitted, table["height_m"], period=period)
    slope = np.interp(points[:, 0], fitted, table["crossfall"], period=period)
    residual = points[:, 4] - height - slope * points[:, 1]
    reference = np.interp(points[:, 0], track._stations, track._reference_stations)
    profiles = []
    for kerb in track.kerbs:
        side = kerb["side"] == "left"
        beyond = points[:, 1] - points[:, 3] if side else points[:, 2] - points[:, 1]
        along = (reference >= kerb["start_m"] + KERB_END_GUARD_M) & (
            reference <= kerb["stop_m"] - KERB_END_GUARD_M
        )
        # The road just inside the line sets the zero, not the whole cross section.
        inner = residual[along & (beyond > -1.0) & (beyond < -0.4)]
        zero = float(np.median(inner[np.abs(inner) < 0.5]))
        rise, count = [], []
        for offset in KERB_OFFSETS_M:
            values = residual[along & (np.abs(beyond - offset) < 0.15)]
            values = values[np.abs(values) < 0.5]
            count.append(len(values))
            rise.append(round(float(np.median(values)) - zero, 4))
        profiles.append(
            {
                "side": kerb["side"],
                "start_m": kerb["start_m"],
                "stop_m": kerb["stop_m"],
                "rise_m": rise,
                "returns": count,
            }
        )
    return profiles


def measure(geometry: Path, tiles: Path, output: Path) -> dict:
    track = SpaTrack.load(geometry)
    files = sorted(tiles.rglob("*.laz"))
    if not files:
        raise FileNotFoundError(f"No LiDAR tiles below {tiles}")
    count = int(np.ceil(track.length_m / STATION_STEP_M))
    station = np.linspace(0, track.length_m, count, endpoint=False)
    with Pool(WORKERS) as pool:
        points = np.concatenate(
            pool.map(partial(road_points, geometry), files, chunksize=1)
        )
        points = points[np.argsort(points[:, 0], kind="stable")]
        points[:, 0] %= track.length_m
        points = points[np.argsort(points[:, 0], kind="stable")]
        # Continue the lap past the seam so that every window is full.
        margin = 2 * WINDOW_M
        before = points[points[:, 0] > track.length_m - margin].copy()
        after = points[points[:, 0] < margin].copy()
        before[:, 0] -= track.length_m
        after[:, 0] += track.length_m
        closed = np.concatenate((before, points, after))
        jobs = []
        for part in np.array_split(station, WORKERS):
            a, b = np.searchsorted(closed[:, 0], (part[0] - margin, part[-1] + margin))
            jobs.append((closed[a:b], part))
        rows = np.concatenate([np.array(r) for r in pool.starmap(fit_stations, jobs)])
    table = pd.DataFrame(
        rows,
        columns=(
            "height_m",
            "crossfall",
            "noise_m",
            "returns",
            "crossfall_strips_a",
            "crossfall_strips_b",
        ),
    )
    table.insert(0, "simulation_station_m", station)
    table.insert(
        0, "reference_station_m", [track.reference_station(float(s)) for s in station]
    )
    if table[["height_m", "crossfall"]].isna().any().any():
        raise ValueError("Some stations have too few returns for a surface fit")
    split = (table["crossfall_strips_a"] - table["crossfall_strips_b"]).abs()
    curvature = np.array([track.frame(float(s)).curvature_inv_m for s in station])
    corner = np.abs(curvature) > 1 / 150
    report = {
        "geometry_sha256": track.geometry_sha256,
        "epoch": "2022-02-28/2022-03-03",
        "stations": count,
        "returns_per_fit_median": float(table["returns"].median()),
        "noise_m_median": float(table["noise_m"].median()),
        "crossfall_between_flight_strips_median_p95": [
            float(split.median()),
            float(split.quantile(0.95)),
        ],
        "corner_stations_banked_inward_share": float(
            (table["crossfall"][corner] * curvature[corner] < 0).mean()
        ),
        "kerb_offsets_m": KERB_OFFSETS_M.tolist(),
        "kerbs": kerb_profiles(track, points, table),
        "tiles_sha256": {path.name: fingerprint(path)["sha256"] for path in files},
    }
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "stations.csv", index=False)
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--geometry", type=Path, default=Path("outputs/spa_simulation/spa_v3.npz")
    )
    parser.add_argument("--tiles", type=Path, default=TILES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = measure(args.geometry, args.tiles, args.output)
    print({k: v for k, v in report.items() if k not in ("kerbs", "tiles_sha256")})


if __name__ == "__main__":
    main()
