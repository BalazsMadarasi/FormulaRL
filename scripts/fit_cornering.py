"""Compare vehicle profiles with measured Spa cornering, and scan the fit.

The longitudinal calibration left tyre and downforce values at their priors. This
solves the fastest quasi-steady lap on a fixed racing line and compares its speed
with telemetry wherever DRS is closed.
"""

import argparse
import json
from dataclasses import replace
from functools import partial
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from formularl.driving_env import FormulaDrivingEnv
from formularl.spa_minimum_time import envelope_limits
from formularl.spa_racing_line import Footprint, StationGrid, station_count
from formularl.spa_racing_plan import PlannerSettings
from formularl.spa_speed_profile import SlipDragEnvelope, solve_profile
from formularl.spa_track import DEFAULT_SPA_GEOMETRY, SpaTrack
from formularl.vehicle_forces import VehicleParameters

BASE = Path("configs/formula_vehicle_calibrated_spa.toml")
HUBER_KMH = 15.0


def measured(track, root: Path, partition: str, delay_s: float = 0.0):
    """Station, speed and wing state at each car sample, one tuple per lap.

    ``delay_s`` is how late the speed channel runs behind the positions.
    """
    station = np.arange(0, track.length_m, 2.0)
    centers = np.array([track.surface(float(s)).position[:2] for s in station])
    tree, laps = cKDTree(centers), []
    for path in sorted((root / partition).glob("*/position.csv")):
        position, car = pd.read_csv(path), pd.read_csv(path.with_name("car.csv"))
        position = position[~position["flag_invalid_coordinates"].astype(bool)]
        _, nearest = tree.query(position[["x_m", "y_m"]].to_numpy())
        along = np.unwrap(station[nearest], period=track.length_m)
        at = np.interp(
            car["lap_time_s"],
            position["lap_time_s"] + delay_s,
            np.maximum.accumulate(along),
            left=np.nan,
            right=np.nan,
        )
        keep = np.isfinite(at)
        laps.append(
            (
                at[keep] % track.length_m,
                car["speed_mps"].to_numpy()[keep],
                car["drs"].to_numpy()[keep] >= 10,
            )
        )
    return laps


def candidate(base, downforce, friction, stiffness):
    """Keep the calibrated straight-line resistance when downforce changes."""

    def aero(value, scale):
        area = scale * value.downforce_area_m2
        rolling = base.rolling_resistance_coefficient * (area - value.downforce_area_m2)
        return replace(
            value, downforce_area_m2=area, drag_area_m2=value.drag_area_m2 - rolling
        )

    def tyre(value):
        return replace(
            value,
            friction_coefficient=friction,
            cornering_stiffness_n_per_rad=stiffness
            * value.cornering_stiffness_n_per_rad,
        )

    scale = downforce / base.aero_closed.downforce_area_m2
    return replace(
        base,
        aero_closed=aero(base.aero_closed, scale),
        aero_open=aero(base.aero_open, scale),
        front_tyre=tyre(base.front_tyre),
        rear_tyre=tyre(base.rear_tyre),
    )


def compare(line, road, length, laps, parameters):
    try:
        profile = solve_profile(
            line,
            parameters,
            road,
            envelope_limits(1.0),
            None,
            1.0,
            local=True,
            envelope_type=SlipDragEnvelope,
            slowing=True,
        )
    except ValueError:
        return None
    nodes = np.r_[line.station[::2], length]
    speed = np.r_[profile.speed, profile.speed[0]]
    result = {"ideal_lap_s": profile.time_s}
    for name, partition in laps.items():
        error = np.concatenate(
            [3.6 * (np.interp(s, nodes, speed) - v)[~drs] for s, v, drs in partition]
        )
        huber = 2 * HUBER_KMH**2 * (np.sqrt(1 + (error / HUBER_KMH) ** 2) - 1)
        result[name] = {
            "rmse_kmh": float(np.sqrt(np.mean(error**2))),
            "bias_kmh": float(error.mean()),
            "robust_loss": float(huber.mean()),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vehicle", type=Path, nargs="*", default=[BASE])
    parser.add_argument(
        "--data", type=Path, default=Path("outputs/calibration/dataset")
    )
    parser.add_argument(
        "--line", type=Path, default=Path("outputs/limit/plan/tyre-95/plan.npz")
    )
    parser.add_argument("--geometry", type=Path, default=DEFAULT_SPA_GEOMETRY)
    parser.add_argument(
        "--spacing",
        type=float,
        default=8.0,
        help="Speed grid in metres; coarse grids underestimate cornering speed",
    )
    parser.add_argument(
        "--speed-delay",
        type=float,
        default=0.0,
        help="Seconds the speed channel runs late, 0.1 for the Spa laps",
    )
    parser.add_argument("--scan", action="store_true", help="Scan the prior ranges.")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    track = SpaTrack.load(args.geometry)
    with np.load(args.line, allow_pickle=False) as plan:
        coefficients = plan["offset_coefficients_m"]
    knots = station_count(track.length_m, PlannerSettings().knot_spacing_m)
    count = 2 * station_count(track.length_m, args.spacing)
    line = StationGrid(track, count, knots, Footprint()).line(coefficients)
    partitions = ["calibration", "development"] + ["holdout"] * args.holdout
    laps = {
        name: measured(track, args.data, name, args.speed_delay) for name in partitions
    }
    evaluate = partial(
        compare, line, FormulaDrivingEnv(track).road, track.length_m, laps
    )
    rows = [
        {"vehicle": str(path), **evaluate(VehicleParameters.load(path))}
        for path in args.vehicle
    ]
    if args.scan:
        grid = list(product((4.5, 5, 5.5, 6, 6.5, 7, 8), (1.7, 1.8, 1.87, 1.95, 2.05)))
        grid = [(*point, k) for point in grid for k in (1, 2, 3)]
        base = VehicleParameters.load(BASE)
        with Pool(args.workers) as pool:
            results = pool.map(evaluate, [candidate(base, *p) for p in grid], 1)
        names = ("downforce_area_m2", "friction", "stiffness_scale")
        scan = [
            {**dict(zip(names, p, strict=True)), **r}
            for p, r in zip(grid, results, strict=True)
            if r
        ]
        rows += sorted(scan, key=lambda row: row["calibration"]["robust_loss"])
    for row in rows[:16]:
        print(json.dumps(row))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
