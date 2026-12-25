"""Export the road, terrain, scenery and laps of circuits for the browser viewer.

Every circuit of ``configs/circuits.toml`` gets a folder with the same files. Spa uses
the Walloon survey, other circuits use OpenStreetMap and elevation tiles.
"""

import argparse
import csv
import itertools
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from formularl.circuits import (
    ROOT,
    Circuit,
    load_circuit,
    load_circuits,
    load_drivers,
)
from formularl.spa_track import BOUNDARY_SOURCES, DEFAULT_SPA_GEOMETRY, SpaTrack

OUTPUT = Path("viewer/public/data")
SCENE_SOURCES = Path("cache/independent/spa")
GEOMETRY = Path("outputs/spa_simulation/spa_v4.npz")
FINISH_LINE_STATION_M = 6922.4  # Painted line, 26 m before station 0.
DTM = SCENE_SOURCES
HISTORICAL = Path("outputs/independent/spa/lidar/surface/geometry.csv")
DTM_OFFSET_M = 0.954  # Historical DNG minus telemetry-local comparison fit.
DTM_STEP_M = 5.0
TILE_CELLS = 64
MEASURED_LAPS = Path("outputs/calibration/dataset")
# spa_v1 to spa_v4. Their edges differ, and their lengths by less than 3 m.
SPA_GEOMETRY_SHA256 = (
    "10f78e990aa75228e463247f1d725f0ed3f9d4a8847b06a45c13a8fedd31ac16",
    "8f52210ac05350f0c408006f1874f1c1a671564be895f90651c58f7901e2b241",
    "c0eeb372d6ff29bf553bc416f12c045475f5da0dc264dda6bacaab12978252e9",
    "b015014eb47feb8a76d166e0b5cd9f1e5a4bda984167d6120adfc38340711089",
)
# Illustrative strips selected at visible kerbs in the September imagery.
KERB_STATIONS = (
    (345, 374, "right"),  # La Source inner apex
    (1090, 1152, "left"),  # Eau Rouge / Raidillon
    (1236, 1330, "right"),  # Raidillon climb
    (2430, 2460, "left"),  # Les Combes
)
REPLAY_COLUMNS = [
    "time_s",
    "elapsed_s",
    "station_m",
    "progress_m",
    "x_m",
    "y_m",
    "z_m",
    "heading_rad",
    "body_forward_x",
    "body_forward_y",
    "body_forward_z",
    "surface_normal_x",
    "surface_normal_y",
    "surface_normal_z",
    "normal_x",
    "normal_y",
    "normal_z",
    "speed_mps",
    "speed_xyz_mps",
    "steering_rad",
    "throttle",
    "brake",
    "front_utilization",
    "rear_utilization",
    "front_normal_n",
    "rear_normal_n",
    "min_front_normal_n",
    "min_rear_normal_n",
    "left_clearance_m",
    "right_clearance_m",
    "outcome",
    "terminated",
    "truncated",
    "physics_status",
    "projection_status",
    "projection_valid",
]


def viewer_axes(xyz: np.ndarray) -> np.ndarray:
    """Proper rotation from simulator XYZ to Three.js (X, Z-up, -Y)."""
    return xyz[..., [0, 2, 1]] * (1, 1, -1)


def rotation(track: SpaTrack) -> tuple[np.ndarray, np.ndarray]:
    transform = track.manifest["geographic_transform"]
    angle = transform["rotation_rad"]
    cos, sin = np.cos(angle), np.sin(angle)
    matrix = transform["scale"] * np.array([[cos, -sin], [sin, cos]])
    if transform["reflected"]:
        matrix[:, 1] *= -1
    return matrix, np.array(transform["translation_m"])


def stations_for_road(geometry: Path, track: SpaTrack) -> np.ndarray:
    if track.geometry_sha256 in SPA_GEOMETRY_SHA256[1:]:
        # The viewer places kerbs and scenery by row, so keep the rows of spa_v1.
        first = SpaTrack.load(DEFAULT_SPA_GEOMETRY)
        rows = stations_for_road(DEFAULT_SPA_GEOMETRY, first)
        places = [first.reference_station(s) for s in rows[:-1]]
        return np.r_[[track.simulation_station(s) for s in places], track.length_m]
    if track.geometry_sha256 not in SPA_GEOMETRY_SHA256:
        return np.linspace(0, track.length_m, int(np.ceil(track.length_m / 1.5)) + 1)
    with geometry.with_suffix(".stations.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))
    xy = np.array([[float(row[k]) for k in ("x_m", "y_m")] for row in rows])
    grid = np.array(
        [[float(row[k]) for k in ("easting_m", "northing_m")] for row in rows]
    )
    matrix, translation = rotation(track)
    np.testing.assert_allclose(xy @ matrix.T + translation, grid, atol=1e-6, rtol=0)
    boundaries = [0.0]
    for before, after in itertools.pairwise(rows):
        fields = (
            "boundary_source",
            "registration_conflict",
            "historical_crossfall_source",
        )
        if any(before[field] != after[field] for field in fields):
            boundaries.append(float(after["simulation_station_m"]))
    if HISTORICAL.is_file():
        with HISTORICAL.open(newline="", encoding="utf-8") as file:
            history = np.array([float(row["arc_3d_m"]) for row in csv.DictReader(file)])
        for before, after in itertools.pairwise(history):
            if after - before > 1.1:
                boundaries.extend(track.simulation_station(s) for s in (before, after))
        if len(history):
            boundaries.extend(
                track.simulation_station(s) for s in (history[0], history[-1])
            )
    regular = np.linspace(0, track.length_m, int(np.ceil(track.length_m / 1.5)) + 1)
    stations = np.unique(np.r_[regular, boundaries])
    stations = stations[stations < track.length_m - 0.001]
    stations = np.r_[stations[np.r_[True, np.diff(stations) > 0.001]], track.length_m]
    return stations


def road_assets(
    output: Path, geometry: Path, tracks: tuple[SpaTrack, SpaTrack], origin: np.ndarray
):
    flat, banked = tracks
    stations = stations_for_road(geometry, banked)
    center = np.array([flat.surface(s).position for s in stations])
    history = np.array([])
    if HISTORICAL.is_file() and banked.geometry_sha256 in SPA_GEOMETRY_SHA256:
        with HISTORICAL.open(newline="", encoding="utf-8") as file:
            history = np.array([float(row["arc_3d_m"]) for row in csv.DictReader(file)])
    records = []
    for s0, s1 in itertools.pairwise(stations):
        station = (s0 + s1) / 2
        evidence = banked.evidence(station)
        ref = banked.reference_station(station)
        i = np.searchsorted(history, ref)
        supported = 0 < i < len(history) and history[i] - history[i - 1] <= 1.1
        records.append(
            (
                BOUNDARY_SOURCES.index(evidence.boundary_source),
                evidence.boundary_conflict,
                supported,
            )
        )
    np.asarray(records, dtype="u1").tofile(output / "evidence.bin")

    for track, name in zip(tracks, ("road.bin", "road-banked.bin")):
        rows = []
        for station in stations:
            frame = track.frame(station)
            left, right = frame.left_limit_m, frame.right_limit_m
            offsets = (
                left,
                left - 0.08,
                left - 0.24,
                0,
                right + 0.24,
                right + 0.08,
                right,
            )
            row = []
            for offset in offsets:
                surface = track.surface(station, offset)
                row.append(
                    np.r_[
                        viewer_axes(np.array(surface.position) - origin),
                        viewer_axes(np.array(surface.normal)),
                    ]
                )
            rows.append(row)
        data = np.asarray(rows, dtype="<f4")
        np.testing.assert_array_equal(data[0], data[-1])
        segment = data[1:, 0, :3] - data[:-1, 0, :3]
        across = data[:-1, 1, :3] - data[:-1, 0, :3]
        if np.any(np.cross(across, segment)[:, 1] <= 0) or np.any(data[..., 4] <= 0):
            raise ValueError("Road segment winding or upward normal is invalid.")
        data.tofile(output / name)
    return stations, center


def terrain_assets(
    output: Path,
    track: SpaTrack,
    center: np.ndarray,
    stations: np.ndarray,
    origin: np.ndarray,
    dtm_dir: Path,
    scenery_dir: Path | None,
    circuit: Circuit | None = None,
) -> dict:
    """Terrain tiles and scenery. A ``circuit`` with a map crs uses the open sources."""
    from affine import Affine
    from rasterio import band
    from rasterio import open as open_raster
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

    open_data = circuit is not None and circuit.crs is not None
    files = [circuit.cache / "dtm.tif"] if open_data else []
    files = files or sorted(dtm_dir.glob("spw_dtm_*.tif"))
    if not files or not files[0].is_file():
        return {"tiles": [], "status": "No local terrain model found.", "files": []}
    crs = track.manifest["geographic_crs"]
    matrix, translation = rotation(track)
    grid_center = center[:, :2] @ matrix.T + translation
    step = DTM_STEP_M
    low = np.floor((grid_center.min(axis=0) - 280) / step) * step
    high = np.ceil((grid_center.max(axis=0) + 280) / step) * step
    east, north = np.meshgrid(
        np.arange(low[0], high[0] + step, step),
        np.arange(high[1], low[1] - step, -step),
    )
    heights = np.full(east.shape, np.nan, dtype="float32")
    transform = Affine(step, 0, low[0] - step / 2, 0, -step, high[1] + step / 2)
    for path in files:
        with open_raster(path) as src:
            if not open_data and (src.crs.to_epsg() != 3812 or crs != "EPSG:3812"):
                raise ValueError(f"Expected EPSG:3812 for {path} and circuit.")
            sampled = np.full_like(heights, np.nan)
            reproject(
                band(src, 1),
                sampled,
                dst_transform=transform,
                dst_crs=crs,
                dst_nodata=np.nan,
                resampling=Resampling.average,
            )
            valid = np.isfinite(sampled)
            heights[valid] = sampled[valid]

    xy = (np.stack((east, north), axis=-1) - translation) @ np.linalg.inv(matrix).T
    z = heights.astype("float64")
    datum = DTM_OFFSET_M
    if open_data:
        from scripts.export_spa_scenery import terrain_height

        ground = terrain_height(grid_center, low, high, step, z)
        datum = float(np.nanmedian(ground - center[:, 2]))
        if np.ptp(center[:, 2]) == 0:
            # A track without heights lies on a plain until some way beyond its edges.
            away = cKDTree(center[:, :2]).query(xy.reshape(-1, 2))[0].reshape(z.shape)
            level = datum + center[0, 2] - 0.05
            z = level + (z - level) * np.clip((away - 120) / 150, 0, 1)
    z -= datum
    valid = np.isfinite(z)
    # Apply the visual clearance against both banking configurations. Nearby
    # sections are considered independently, including hairpins or branches.
    points = xy[valid]
    distances, neighbors = cKDTree(center[:, :2]).query(
        points, k=24, distance_upper_bound=30
    )
    banked = track
    edge_floor = []
    for station in stations:
        surface = banked.surface(station)
        frame = surface.frame
        bank = surface.crossfall_slope
        edge_floor.append(
            surface.position[2]
            + min(0, bank * frame.left_limit_m, bank * frame.right_limit_m)
        )
    edge_floor = np.r_[edge_floor, np.inf]
    width = max(
        max(s.frame.left_limit_m, -s.frame.right_limit_m)
        for s in (track.surface(station) for station in stations)
    )
    buffer = width + np.sqrt(2) * step
    blend = np.clip((buffer + 8 - distances) / 8, 0, 1)
    lowering = (
        z[valid, None] - np.minimum(z[valid, None], edge_floor[neighbors] - 0.55)
    ) * blend
    max_lowering = np.max(lowering, axis=1, initial=0)
    z[valid] -= max_lowering
    del distances, neighbors, blend, lowering

    xyz = np.dstack((xy, z)) - origin
    positions = viewer_axes(xyz)
    # Compute once on the grid so adjacent tiles share exactly the same normals.
    gradients = []
    for axis in (0, 1):
        prior = np.roll(z, 1, axis=axis)
        following = np.roll(z, -1, axis=axis)
        if axis == 0:
            prior[0] = following[-1] = np.nan
        else:
            prior[:, 0] = following[:, -1] = np.nan
        span = np.isfinite(prior).astype(int) + np.isfinite(following)
        gradients.append(
            (
                np.where(np.isfinite(following), following, z)
                - np.where(np.isfinite(prior), prior, z)
            )
            / (step * np.maximum(span, 1))
        )
    local_gradient = np.stack((gradients[1], -gradients[0]), axis=-1) @ matrix
    normal = viewer_axes(np.dstack((-local_gradient, np.ones_like(z))))
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    vertices = np.dstack((positions, normal))

    tiles, triangles = [], 0
    with (output / "terrain.bin").open("wb") as stream:
        for j in range(0, z.shape[0] - 1, TILE_CELLS):
            for i in range(0, z.shape[1] - 1, TILE_CELLS):
                tile = vertices[j : j + TILE_CELLS + 1, i : i + TILE_CELLS + 1].reshape(
                    -1, 6
                )
                mask = valid[j : j + TILE_CELLS + 1, i : i + TILE_CELLS + 1]
                index = np.arange(mask.size).reshape(mask.shape)
                a, b, c, d = (
                    part.ravel()
                    for part in (
                        index[:-1, :-1],
                        index[:-1, 1:],
                        index[1:, :-1],
                        index[1:, 1:],
                    )
                )
                faces = np.vstack(
                    (np.column_stack((a, c, b)), np.column_stack((b, c, d)))
                )
                faces = faces[mask.ravel()[faces].all(axis=1)]
                if not len(faces):
                    continue
                used, mapped = np.unique(faces.ravel(), return_inverse=True)
                tiles.append(
                    {
                        "offset": stream.tell(),
                        "vertices": len(used),
                        "indices": mapped.size,
                    }
                )
                tile[used].astype("<f4").tofile(stream)
                mapped.astype("<u4").tofile(stream)
                triangles += len(faces)
    scenery = {}
    if open_data and scenery_dir is not None and tiles:
        from scripts.export_map_scenery import export_scenery, relief_asset

        scenery = export_scenery(
            output,
            circuit,
            track,
            stations,
            matrix,
            translation,
            origin,
            center,
            low,
            high,
            step,
            z,
        )
        scenery["relief"] = {
            **relief_asset(output, circuit, low, high, origin[2] + datum),
            "inner": [*low.tolist(), *(np.array(z.shape[::-1]) - 1) * step],
        }
    elif scenery_dir is not None and tiles:
        from scripts.export_spa_scenery import export_scenery

        scenery = export_scenery(
            output,
            scenery_dir,
            matrix,
            translation,
            origin,
            center,
            low,
            high,
            step,
            heights,
            z,
            width,
        )
    return {
        "tiles": tiles,
        "triangles": triangles,
        "files": [p.name for p in files],
        "grid_coverage": float(valid.mean()),
        "step_m": step,
        "datum_offset_m": datum,
        "max_visual_lowering_m": float(max_lowering.max(initial=0)),
        **scenery,
        "status": "Approximate alignment" if tiles else "No DTM coverage near circuit.",
    }


def wing_states(replay: Path, rows: list[dict], track: SpaTrack) -> list[int] | None:
    """Wing state while driving up to each row, or None for a lap without DRS."""
    evaluation = replay.with_name("evaluation.json")
    if not evaluation.is_file():
        return None
    provenance = json.loads(evaluation.read_text(encoding="utf-8"))["provenance"]
    plan = provenance.get("racing_plan")
    manifest = plan and Path(plan).with_suffix(".manifest.json")
    if not manifest or not manifest.is_file():
        return None
    context = json.loads(manifest.read_text(encoding="utf-8"))["context"]
    zones = context.get("drs_zones_m")
    if not zones:
        return None
    track.drs_zones = tuple(map(tuple, zones))
    # The simulator sets the wing for a whole step from where the step starts.
    starts = [rows[0], *rows[:-1]]
    return [
        int(
            float(row["brake"] or 0) == 0
            and bool(track.in_drs_zone(float(start["station_m"])))
        )
        for start, row in zip(starts, rows, strict=True)
    ]


def measured_columns(rows: list[dict], track: SpaTrack, data: Path) -> dict:
    """Median speed of measured qualifying laps at each row, and time lost to them."""
    from scripts.compare_telemetry import PARTITIONS, measured_median

    grid, reference, *_ = measured_median(track, data, PARTITIONS)
    period = track.reference_length_m
    grid = np.r_[grid, grid + period, 2 * period]
    speed = np.r_[reference["speed"], reference["speed"], reference["speed"][0]]
    pace = 1 / speed
    clock = np.r_[0, np.cumsum(np.diff(grid) * (pace[1:] + pace[:-1]) / 2)]
    station = np.unwrap(
        [track.reference_station(float(row["station_m"])) for row in rows],
        period=period,
    )
    elapsed = np.array([float(row.get("elapsed_s") or row["time_s"]) for row in rows])
    real = np.interp(station, grid, clock)
    return {
        "measured_speed_mps": np.interp(station, grid, speed),
        "measured_delta_s": elapsed - elapsed[0] - (real - real[0]),
    }


def replay_asset(
    replay: Path,
    output: Path,
    track: SpaTrack,
    measured: Path | None = None,
    file: str = "replay.csv",
    start_m: float = FINISH_LINE_STATION_M,
) -> dict:
    summary_file = replay.with_name("validation_summary.json")
    details = {"name": replay.stem, "lapTime": None, "banked": None}
    if summary_file.is_file():
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        digest = sha256(replay.read_bytes()).hexdigest()
        for episode in summary.get("episodes", []):
            if episode.get("trajectory_sha256") == digest:
                if summary.get("geometry_sha256") != track.geometry_sha256:
                    raise ValueError(
                        "Replay summary lists a different geometry checksum."
                    )
                details.update(
                    lapTime=episode.get("lap_time_s"),
                    banked=summary["historical_bank_sensitivity"],
                )
                break
    with replay.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = [name for name in REPLAY_COLUMNS if name in (reader.fieldnames or [])]
        if not {"x_m", "y_m", "z_m"} <= set(fields) or not {
            "elapsed_s",
            "time_s",
        } & set(fields):
            raise ValueError("Expected a trajectory CSV with time and XYZ fields.")
        rows = list(reader)
        start = float(rows[0]["station_m"])
        if abs(start - start_m) > 1:
            raise ValueError(
                f"The replay starts at station {start:.0f} m, not at the finish line "
                f"({start_m} m). Record it with scripts.record_laps."
            )
        wing = wing_states(replay, rows, track)
        if wing is not None:
            fields.append("drs")
            for row, opened in zip(rows, wing, strict=True):
                row["drs"] = opened
        if measured is not None and measured.is_dir():
            for name, values in measured_columns(rows, track, measured).items():
                fields.append(name)
                for row, value in zip(rows, values, strict=True):
                    row[name] = f"{value:.3f}"
        with (output / file).open("w", encoding="utf-8", newline="") as destination:
            writer = csv.DictWriter(
                destination, fields, extrasaction="ignore", lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
    return details


def laps_of(circuit: Circuit) -> list[dict]:
    """Existing laps of the drivers in the registry, then the listed ones."""
    laps = [
        {"driver": driver.name, "replay": circuit.recorded / driver.id / "lap.csv"}
        for driver in load_drivers().values()
        if driver.drives(circuit)
    ] + [
        {"driver": lap["driver"], "replay": ROOT / lap["replay"]}
        for lap in circuit.laps
    ]
    return [lap for lap in laps if lap["replay"].is_file()]


def lap_assets(circuit: Circuit, output: Path, track, laps, measured) -> list[dict]:
    """Copy laps next to the road. All of them must belong to its geometry."""
    result = []
    for number, lap in enumerate(laps, 1):
        file = f"lap-{number}.csv"
        details = replay_asset(
            lap["replay"], output, track, measured, file, circuit.start_m
        )
        with (output / file).open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
        ends = [float(row.get("elapsed_s") or row["time_s"]) for row in rows]
        row = rows[len(rows) // 2]
        off = min(float(row["left_clearance_m"]), float(row["right_clearance_m"]))
        point = [float(row["x_m"]), float(row["y_m"])]
        position = track.surface(float(row["station_m"])).position
        width = track.frame(float(row["station_m"]))
        reach = max(width.left_limit_m, -width.right_limit_m) + 0.5
        if off < 0 or np.hypot(*(np.array(point) - position[:2])) > reach:
            raise ValueError(f"{lap['replay']} was not driven on this geometry.")
        result.append(
            {
                "id": str(number),
                "file": file,
                "driver": lap["driver"],
                "banked": details["banked"],
                # Laps end at the interpolated crossing of the finish line.
                "lapTime": details["lapTime"] or lap_time(lap["replay"]) or ends[-1],
            }
        )
    return result


def lap_time(replay: Path) -> float | None:
    evaluation = replay.with_name("evaluation.json")
    if not evaluation.is_file():
        return None
    episodes = json.loads(evaluation.read_text(encoding="utf-8"))["episodes"]
    return next(
        (e["lap_time_s"] for e in episodes if e.get("trajectory_csv") == replay.name),
        None,
    )


def write_index(output: Path) -> None:
    """List the exported circuits in the order of the registry."""
    circuits = []
    for circuit in load_circuits().values():
        manifest = output / circuit.id / "manifest.json"
        if manifest.is_file():
            circuits.append({"id": circuit.id, "name": circuit.name})
    (output / "circuits.json").write_text(
        json.dumps(circuits, indent=2) + "\n", encoding="utf-8"
    )


def export_circuit(circuit: Circuit, args) -> None:
    output = args.output / circuit.id
    output.mkdir(parents=True, exist_ok=True)
    geometry = args.geometry or circuit.geometry
    laps = laps_of(circuit)
    if args.replay:
        laps.insert(0, {"driver": args.replay.parent.name, "replay": args.replay})
    if not laps:
        raise FileNotFoundError(
            f"No laps on {circuit.name}. Run python -m scripts.record_laps {circuit.id}."
        )
    flat = SpaTrack.load(geometry)
    banked = SpaTrack.load(geometry, historical_bank=True)
    spa = flat.geometry_sha256 in SPA_GEOMETRY_SHA256
    origin = np.round(flat.surface(0).position, -2)
    stations, center = road_assets(output, geometry, (flat, banked), origin)
    terrain = {"tiles": [], "status": "Terrain export disabled.", "files": []}
    if not args.no_terrain:
        terrain = terrain_assets(
            output,
            banked,
            center,
            stations,
            origin,
            args.dtm_dir,
            None if args.no_scenery else args.scenery_dir,
            circuit,
        )
    if flat.kerbs:
        places = np.array([flat.reference_station(s) for s in stations[:-1]])
        terrain["kerbs"] = [
            {
                "first": int(np.searchsorted(places, kerb["start_m"])),
                "last": int(np.searchsorted(places, kerb["stop_m"]) - 1),
                "side": kerb["side"],
                "width": kerb["width_m"],
                "rise": kerb.get("rise_m"),
            }
            for kerb in flat.kerbs
        ]
    elif spa and terrain.get("imagery"):
        terrain["kerbs"] = [
            {
                "first": int(np.searchsorted(stations, start)),
                "last": int(np.searchsorted(stations, stop) - 1),
                "side": side,
            }
            for start, stop, side in KERB_STATIONS
        ]
    elif not spa:
        from formularl.spa_racing_plan import RacingPlan
        from scripts.export_map_scenery import kerbs_from_plan

        terrain["kerbs"] = kerbs_from_plan(
            flat, RacingPlan.load(circuit.plan), stations
        )
    manifest = {
        "version": 2,
        "id": circuit.id,
        "name": circuit.name,
        "origin": origin.tolist(),
        "length": flat.length_m,
        "startRow": int(np.searchsorted(stations, circuit.start_m) % len(center)),
        "geometrySha256": flat.geometry_sha256,
        "roadRows": len(stations),
        "historicalEvidence": spa and HISTORICAL.is_file(),
        "elevationSource": circuit.elevation,
        "geometrySource": circuit.geometry_credit,
        "terrain": terrain,
        "laps": lap_assets(
            circuit, output, flat, laps, args.measured_laps if spa else None
        ),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Exported {circuit.name}: {len(stations):,} road rows, "
        f"{terrain.get('triangles', 0):,} terrain faces and {len(laps)} laps to {output}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "circuits", nargs="*", default=["spa"], help="Registry keys, Spa by default"
    )
    parser.add_argument("--geometry", type=Path, help="Another track file")
    parser.add_argument("--replay", type=Path, help="Show this lap before the others")
    parser.add_argument(
        "--measured-laps",
        type=Path,
        default=MEASURED_LAPS,
        help="Qualifying laps to compare the laps at Spa with, if present",
    )
    parser.add_argument("--dtm-dir", type=Path, default=DTM)
    parser.add_argument("--scenery-dir", type=Path, default=SCENE_SOURCES)
    parser.add_argument("--no-scenery", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--no-terrain", action="store_true")
    args = parser.parse_args()
    if len(args.circuits) > 1 and (args.geometry or args.replay):
        parser.error("--geometry and --replay belong to a single circuit")
    for name in args.circuits:
        export_circuit(load_circuit(name), args)
    write_index(args.output)


if __name__ == "__main__":
    main()
