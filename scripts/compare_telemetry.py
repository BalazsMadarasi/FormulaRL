"""Compare simulated laps and plans with measured qualifying laps, corner by corner.

Every lap is placed on the frozen reference station, so laps driven on different
geometry versions can be compared. Measured station is the integral of reported
speed, tied to the position stream over several seconds, because single position
timestamps jitter by several metres of travel. The speed channel also runs late
against the positions, which is corrected first. Positions are used for nothing else:
the live feed snaps every car to one stored path, so it does not show driven lines.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from formularl.spa_racing_plan import RacingPlan
from formularl.spa_track import SpaTrack

matplotlib.use("Agg")
from matplotlib import pyplot as plt

STEP_M = 5.0
SMOOTHING_S = 3.0
# Delay of the speed channel behind the position stream. Matching the integral of
# speed to the positions gives a median of 0.08 to 0.12 s over twelve Spa laps,
# without using any simulated lap.
SPEED_DELAY_S = 0.10
FULL_THROTTLE = 0.98
MEASURED_LAPS = Path("outputs/calibration/dataset")
PARTITIONS = ("calibration", "development")
# Reference stations at which each section starts, on straights where possible.
SECTIONS = (
    ("Start and finish", 6900),
    ("La Source", 200),
    ("Raidillon", 800),
    ("Kemmel", 1500),
    ("Les Combes", 2220),
    ("Malmedy", 2540),
    ("Bruxelles", 2820),
    ("Speakers corner", 3150),
    ("Pouhon", 3600),
    ("Fagnes", 4300),
    ("Campus", 4760),
    ("Paul Frere", 5080),
    ("Blanchimont", 5700),
    ("Bus Stop", 6500),
)


class Projector:
    """Nearest reference station of telemetry positions."""

    def __init__(self, track: SpaTrack):
        station = np.arange(0, track.length_m, 0.5)
        surface = [track.surface(float(s)) for s in station]
        self.period = track.reference_length_m
        self.station = np.array([track.reference_station(float(s)) for s in station])
        self.tree = cKDTree([v.position[:2] for v in surface])

    def __call__(self, xy):
        return self.station[self.tree.query(xy)[1]]


def lap_trace(station, elapsed, period, grid, **channels):
    """Resample one lap onto the periodic grid, with time as pace per metre."""
    order = np.argsort(station % period, kind="stable")
    result = {
        name: np.interp(grid, (station % period)[order], value[order], period=period)
        for name, value in channels.items()
    }
    result["time"] = float(elapsed[-1] - elapsed[0])
    return result


def measured_lap(folder: Path, project: Projector, grid) -> dict:
    position = pd.read_csv(folder / "position.csv")
    car = pd.read_csv(folder / "car.csv")
    position = position[~position["flag_invalid_coordinates"].astype(bool)]
    station = project(position[["x_m", "y_m"]].to_numpy())
    clock = position["lap_time_s"].to_numpy() + SPEED_DELAY_S
    time, speed = car["lap_time_s"].to_numpy(), car["speed_mps"].to_numpy()
    travelled = np.r_[0, np.cumsum(np.diff(time) * (speed[1:] + speed[:-1]) / 2)]
    keep = (clock >= time[0]) & (clock <= time[-1])
    station, clock = station[keep], clock[keep]
    drift = np.unwrap(station, period=project.period) - np.interp(
        clock, time, travelled
    )
    fine = np.arange(clock[0], clock[-1], 0.1)
    smooth = gaussian_filter1d(
        np.interp(fine, clock, drift), SMOOTHING_S / 0.1, mode="nearest"
    )
    along = travelled + np.interp(time, fine, smooth)
    inside = (time >= 0) & (time <= clock[-1])
    lap = lap_trace(
        along[inside],
        time[inside],
        project.period,
        grid,
        speed=speed[inside],
        throttle=np.clip(car["throttle_pct"].to_numpy()[inside] / 100, 0, 1),
        brake=car["brake"].to_numpy()[inside].astype(float),
    )
    lap["jitter_m"] = float(np.std(drift - np.interp(clock, fine, smooth)))
    return lap


def measured_median(track: SpaTrack, data: Path, partitions):
    """Grid, median traces, laps and folders of measured laps in the partitions."""
    grid = np.arange(0, track.reference_length_m, STEP_M)
    project = Projector(track)
    folders = [
        folder
        for name in partitions
        for folder in sorted((data / name).iterdir())
        if folder.is_dir()
    ]
    measured = [measured_lap(folder, project, grid) for folder in folders]
    speed = np.array([lap["speed"] for lap in measured])
    reference = {
        "speed": np.median(speed, axis=0),
        "speed_low": np.quantile(speed, 0.1, axis=0),
        "speed_high": np.quantile(speed, 0.9, axis=0),
        "throttle": np.median([lap["throttle"] for lap in measured], axis=0),
        "brake": np.median([lap["brake"] for lap in measured], axis=0),
    }
    return grid, reference, measured, folders


def simulated_lap(path: Path, track: SpaTrack, grid) -> dict:
    rows = pd.read_csv(path)
    station = np.array([track.reference_station(float(s)) for s in rows["station_m"]])
    pedal = rows["longitudinal_action"].bfill().to_numpy()
    return lap_trace(
        station,
        rows["elapsed_s"].to_numpy(),
        track.reference_length_m,
        grid,
        speed=rows["speed_mps"].to_numpy(),
        throttle=np.clip(pedal, 0, 1),
        brake=(pedal < 0).astype(float),
        lateral=rows["lateral_m"].to_numpy(),
        front=rows["front_utilization"].bfill().to_numpy(),
        rear=rows["rear_utilization"].bfill().to_numpy(),
    )


def planned_lap(path: Path, track: SpaTrack, grid) -> dict:
    plan = RacingPlan.load(path)
    station = np.array([track.reference_station(float(s)) for s in plan.station[:-1]])
    return lap_trace(
        station,
        plan.cumulative_time,
        track.reference_length_m,
        grid,
        speed=np.sqrt(plan.speed_squared[:-1]),
        lateral=plan.offset[:-1],
    )


def section_rows(grid, reference, laps):
    """Section times and corner landmarks of each lap against the measured median."""
    starts = np.array([s for _, s in SECTIONS])
    owner = (np.searchsorted(np.sort(starts), grid, side="right") - 1) % len(starts)
    names = [SECTIONS[i][0] for i in np.argsort(starts)]
    spacing = np.gradient(grid)
    rows = []
    for index in [names.index(name) for name, _ in SECTIONS]:
        part = np.flatnonzero(owner == index)
        if grid[part[0]] == 0 and grid[part[-1]] > grid[-1] - 2 * STEP_M:
            part = np.roll(part, -np.flatnonzero(np.diff(part) > 1)[0] - 1)
        row = {"section": names[index]}
        for label, lap in {"measured": reference, **laps}.items():
            speed = lap["speed"][part]
            slowest = int(np.argmin(speed))
            entry = {
                "time_s": float((spacing[part] / speed).sum()),
                "entry_kmh": float(3.6 * speed[0]),
                "minimum_kmh": float(3.6 * speed.min()),
                "minimum_station_m": float(grid[part[slowest]]),
                "exit_kmh": float(3.6 * speed[-1]),
            }
            if "brake" in lap:
                braking = np.flatnonzero(lap["brake"][part] > 0.5)
                power = np.flatnonzero(lap["throttle"][part][slowest:] >= FULL_THROTTLE)
                entry["braking_station_m"] = (
                    float(grid[part[braking[0]]]) if len(braking) else None
                )
                entry["full_throttle_station_m"] = (
                    float(grid[part[slowest + power[0]]]) if len(power) else None
                )
            if label != "measured":
                entry["delta_s"] = entry["time_s"] - row["measured"]["time_s"]
            row[label] = entry
        rows.append(row)
    return rows


def figure(grid, reference, laps, output: Path):
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(15, 9),
        sharex=True,
        layout="constrained",
        height_ratios=(3, 1, 2),
    )
    axes[0].fill_between(
        grid,
        3.6 * reference["speed_low"],
        3.6 * reference["speed_high"],
        color="0.8",
        label="Measured, 10th to 90th percentile",
    )
    axes[0].plot(grid, 3.6 * reference["speed"], "k", lw=1, label="Measured median")
    axes[1].plot(grid, reference["throttle"], "k", lw=1)
    spacing = np.gradient(grid)
    for label, lap in laps.items():
        (line,) = axes[0].plot(grid, 3.6 * lap["speed"], lw=1, label=label)
        if "throttle" in lap:
            axes[1].plot(grid, lap["throttle"], color=line.get_color(), lw=0.8)
        delta = np.cumsum(spacing * (1 / lap["speed"] - 1 / reference["speed"]))
        axes[2].plot(grid, delta, color=line.get_color(), label=label)
    for axis, label in zip(
        axes, ("Speed (km/h)", "Throttle", "Time lost to measured (s)"), strict=True
    ):
        axis.set_ylabel(label)
        axis.grid(alpha=0.3)
        for _, start in SECTIONS:
            axis.axvline(start, color="0.5", lw=0.5, ls=":")
    for name, start in SECTIONS[1:]:
        axes[2].text(start + 10, axes[2].get_ylim()[1], name, fontsize=7, va="top")
    axes[2].axhline(0, color="k", lw=0.6)
    axes[2].set_xlabel("Frozen reference station (m)")
    axes[0].legend(fontsize=8, ncols=4)
    fig.savefig(output, dpi=110)
    plt.close(fig)


def named_path(value: str) -> tuple[str, Path]:
    label, _, path = value.partition("=")
    if not path:
        raise argparse.ArgumentTypeError("Use LABEL=PATH.")
    return label, Path(path)


def geometry_of(path: Path) -> Path:
    """Track file a plan was made for, by its hash."""
    data = json.loads(path.with_suffix(".manifest.json").read_text("utf-8"))
    digest = data["context"]["geometry_sha256"]
    for manifest in sorted(Path("outputs/spa_simulation").glob("spa_v*.manifest.json")):
        found = json.loads(manifest.read_text("utf-8"))["geometry_sha256"]
        if found == digest:
            return manifest.with_name(manifest.name.replace(".manifest.json", ".npz"))
    raise ValueError(f"No track file matches {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lap",
        type=named_path,
        nargs="+",
        default=[],
        help="LABEL=trajectory.csv from an evaluation, driven on --geometry",
    )
    parser.add_argument(
        "--plan", type=named_path, nargs="+", default=[], help="LABEL=plan.npz"
    )
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=MEASURED_LAPS)
    parser.add_argument("--partitions", nargs="+", default=PARTITIONS)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / ".gitignore").write_text("*\n", encoding="utf-8")
    track = SpaTrack.load(args.geometry)
    grid, reference, measured, folders = measured_median(
        track, args.data, args.partitions
    )
    laps = {label: simulated_lap(path, track, grid) for label, path in args.lap}
    for label, path in args.plan:
        laps[label] = planned_lap(path, SpaTrack.load(geometry_of(path)), grid)
    rows = section_rows(grid, reference, laps)
    report = {
        "geometry_sha256": track.geometry_sha256,
        "measured_laps": [folder.name for folder in folders],
        "measured_position_jitter_m": float(
            np.median([lap["jitter_m"] for lap in measured])
        ),
        "sections": rows,
        "total_delta_s": {
            label: sum(row[label]["delta_s"] for row in rows) for label in laps
        },
    }
    (args.output_dir / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    table = {"reference_station_m": grid}
    table |= {f"measured_{k}": v for k, v in reference.items()}
    for label, lap in laps.items():
        table |= {f"{label}_{k}": v for k, v in lap.items() if np.ndim(v) == 1}
    pd.DataFrame(table).to_csv(args.output_dir / "traces.csv", index=False)
    figure(grid, reference, laps, args.output_dir / "comparison.png")
    print(
        f"{len(measured)} measured laps, position jitter "
        f"{report['measured_position_jitter_m']:.1f} m"
    )
    print(f"{'Section':18}{'measured':>16}" + "".join(f"{k:>24}" for k in laps))
    for row in rows:
        text = f"{row['section']:18}"
        text += (
            f"{row['measured']['time_s']:8.2f}s{row['measured']['minimum_kmh']:6.0f} "
        )
        for label in laps:
            entry = row[label]
            text += f"{entry['delta_s']:+12.3f}s{entry['minimum_kmh']:6.0f} km/h"
        print(text)
    print(
        f"{'Total':34}"
        + "".join(f"{v:+12.3f}s{'':11}" for v in report["total_delta_s"].values())
    )
    print(args.output_dir / "comparison.json")


if __name__ == "__main__":
    main()
