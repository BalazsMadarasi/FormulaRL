"""Compare Spa evaluations using matched episodes and exported replay samples."""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SPEED_THRESHOLDS_KPH = (60, 90, 120, 150, 180, 200, 220, 250)
REGIONS = {
    "La Source": (220.0, 500.0),
    "Eau Rouge/Raidillon": (872.0, 1270.0),
    "Kemmel": (1270.0, 2150.0),
    "Kemmel braking and Les Combes": (2150.0, 2500.0),
    "Boundary transition": (2770.0, 2940.0),
    "Earlier failure at 6244 m": (6150.0, 6290.0),
    "Final chicane": (6500.0, 6890.0),
}
TRAINING_TAGS = {
    "train/learning_rate": "Learning rate",
    "train/approx_kl": "Approximate KL",
    "train/clip_fraction": "PPO clip fraction",
    "train/value_loss": "Value loss",
    "train/explained_variance": "Explained variance",
    "train/std": "Gaussian action std",
    "train/entropy_loss": "Negative entropy",
    "formularl/outcome_section_complete_rate": "Training section completion rate",
}
IMITATION_TAGS = {
    "validation/weighted_mse": "Validation weighted MSE",
    "validation/steering_mae": "Validation steering MAE",
    "validation/pedal_mae": "Validation pedal MAE",
    "validation/braking_pedal_mae": "Validation braking pedal MAE",
}


def read_evaluation(directory: Path) -> dict:
    return json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))


def quantiles(values: pd.Series | np.ndarray) -> dict[str, float]:
    valid = np.asarray(values, dtype=float)
    valid = valid[np.isfinite(valid)]
    if not valid.size:
        return {}
    return dict(
        zip(
            ("min", "p05", "median", "p95", "max"),
            np.percentile(valid, [0, 5, 50, 95, 100]).tolist(),
            strict=True,
        )
    )


def time_above(speed: np.ndarray, dt: np.ndarray, threshold: float) -> float:
    low = np.minimum(speed[:-1], speed[1:])
    high = np.maximum(speed[:-1], speed[1:])
    fraction = (low > threshold).astype(float)
    crossing = (high > threshold) & (low <= threshold)
    fraction[crossing] = (high[crossing] - threshold) / (high[crossing] - low[crossing])
    return float(dt @ fraction)


def longest_run(mask: np.ndarray, dt: np.ndarray) -> float:
    switches = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    times = np.r_[0.0, np.cumsum(dt)]
    durations = times[switches[1::2]] - times[switches[::2]]
    return float(durations.max(initial=0.0))


def trajectory_metrics(rows: pd.DataFrame, elapsed: float) -> dict:
    # Successful episodes can finish between two exported samples.
    time = rows.elapsed_s.to_numpy()
    dt = np.diff(np.minimum(time, elapsed))
    speed = rows.speed_mps.to_numpy() * 3.6
    partial = (dt > 0) & (dt < np.diff(time))
    index = np.flatnonzero(partial)
    speed[index + 1] = (
        speed[index]
        + (speed[index + 1] - speed[index]) * dt[index] / np.diff(time)[index]
    )
    decisions = rows.iloc[1:]
    durations = {
        threshold: time_above(speed, dt, threshold)
        for threshold in SPEED_THRESHOLDS_KPH
    }
    result: dict[str, Any] = {
        "time_above_speed_kph_s": durations,
        "time_at_or_below_120_kph_s": float(dt.sum()) - durations[120],
        "action_pedals": {
            key: quantiles(decisions[key])
            for key in ("throttle", "brake", "longitudinal_action")
        },
        "throttle_s": float(dt @ (decisions.throttle > 0)),
        "brake_s": float(dt @ (decisions.brake > 0)),
        "forward_speed_kph_samples": quantiles(speed),
        "road_grade_percent_along_heading_samples": quantiles(
            100 * rows.body_forward_z / np.sqrt(1 - rows.body_forward_z**2)
        ),
        "abs_curvature_inv_m_samples": quantiles(rows.curvature_inv_m.abs()),
        "abs_steering_request_deg_samples": quantiles(
            np.degrees(decisions.steering_request_rad.abs())
        ),
        "box_edge_decisions": {
            name: int((decisions[name].abs() >= 0.999).sum())
            for name in ("steering_action", "longitudinal_action")
        },
        "axles": {},
    }
    for axle in ("front", "rear"):
        peaks = decisions[f"{axle}_utilization"].to_numpy()
        result["axles"][axle] = {
            "interval_peak_samples": quantiles(peaks),
            "at_least_one_substep_peak_s": {
                threshold: float(dt @ (peaks >= threshold))
                for threshold in (0.8, 0.9, 0.95, 0.999)
            },
            "longest_run_of_interval_peaks_ge_0.95_s": longest_run(
                (peaks >= 0.95) & (dt > 0), dt
            ),
        }
    return result


def window_metrics(rows: pd.DataFrame) -> dict:
    result = {}
    station = rows.station_m.to_numpy()
    speed_kph = rows.speed_mps.to_numpy() * 3.6
    dt = rows.elapsed_s.diff()
    acceleration = rows.speed_mps.diff() / dt
    grade = 100 * rows.body_forward_z / np.sqrt(1 - rows.body_forward_z**2)
    for name, (entry, exit_) in REGIONS.items():
        window = (station >= entry) & (station <= exit_)
        if not window.any():
            continue
        result[name] = {
            "start_m": entry,
            "end_m": exit_,
            "entry_kph": float(np.interp(entry, station, speed_kph)),
            "exit_kph": float(np.interp(exit_, station, speed_kph)),
            "minimum_kph": float(speed_kph[window].min()),
            "maximum_kph": float(speed_kph[window].max()),
            "time_s": float(
                np.diff(np.interp([entry, exit_], station, rows.elapsed_s))[0]
            ),
            "mean_forward_acceleration_mps2": float(acceleration[window].mean()),
            "forward_acceleration_mps2": quantiles(acceleration[window]),
            "max_abs_curvature_inv_m": float(rows.curvature_inv_m[window].abs().max()),
            "road_grade_percent_along_heading": quantiles(grade[window]),
            "minimum_decision_endpoint_cg_clearance_m": float(
                rows[["left_clearance_m", "right_clearance_m"]][window].min().min()
            ),
        }
    return result


def failure_tail_metrics(rows: pd.DataFrame) -> dict:
    time = rows.elapsed_s.to_numpy()
    start = max(float(time[0]), float(time[-1]) - 1.0)
    dt = np.diff(np.maximum(time, start))
    actions = rows.iloc[1:]
    end = rows.iloc[-1]
    result = {
        "station_m": float(end.station_m),
        "last_logged_forward_mps": float(end.speed_mps),
        "last_logged_lateral_mps": float(end.lateral_speed_mps),
        "last_logged_heading_error_rad": float(end.heading_error_rad),
        "last_logged_yaw_rate_rad_s": float(end.yaw_rate_rad_s),
        "last_logged_cg_clearance_m": float(
            min(end.left_clearance_m, end.right_clearance_m)
        ),
        "last_logged_pedal": float(end.longitudinal_action),
        "last_logged_steer": float(end.steering_action),
    }
    if elapsed := float(dt.sum()):
        active = actions[dt > 0]
        result["final_second"] = {
            "accepted_duration_s": elapsed,
            "initial_forward_mps": float(np.interp(start, time, rows.speed_mps)),
            "braking_duration_s": float(dt @ (actions.brake > 0)),
            "mean_brake": float(dt @ actions.brake / elapsed),
            "mean_throttle": float(dt @ actions.throttle / elapsed),
            "peak_abs_heading_error_rad": float(active.heading_error_rad.abs().max()),
            "peak_abs_lateral_mps": float(active.lateral_speed_mps.abs().max()),
            "peak_abs_yaw_rad_s": float(active.yaw_rate_rad_s.abs().max()),
            "peak_front_utilization": float(active.front_utilization.max()),
            "peak_rear_utilization": float(active.rear_utilization.max()),
        }
    return result


def completed_lap_metrics(episodes: dict) -> dict | None:
    laps = [episode for episode in episodes.values() if episode["completed"]]
    if not laps:
        return None
    result = {
        "count": len(laps),
        "default_start_lap_s": episodes.get("default", {}).get("lap_time_s"),
        "randomized_station_times_s": {
            lap["scenario"]: lap["lap_time_s"]
            for lap in laps
            if lap["reset_options"].get("randomize_station", False)
        },
        "min_substep_cg_clearance_m": min(
            lap["min_boundary_clearance_m"] for lap in laps
        ),
        "fastest_lap_s": min(lap["lap_time_s"] for lap in laps),
    }
    for metric in (
        "average_speed_mps",
        "max_speed_mps",
        "rms_lateral_m",
        "rms_heading_error_rad",
        "mean_throttle",
        "mean_brake",
        "max_front_utilization",
        "max_rear_utilization",
    ):
        result[f"mean_lap_{metric}"] = float(np.mean([lap[metric] for lap in laps]))
    traces = [lap["trace_metrics"] for lap in laps if "trace_metrics" in lap]
    if traces:
        result["trace_count"] = len(traces)
        result["mean_time_above_speed_kph_s"] = {
            speed: float(
                np.mean([trace["time_above_speed_kph_s"][speed] for trace in traces])
            )
            for speed in SPEED_THRESHOLDS_KPH
        }
        result["mean_near_saturation_interval_s"] = {
            axle: {
                threshold: float(
                    np.mean(
                        [
                            trace["axles"][axle]["at_least_one_substep_peak_s"][
                                threshold
                            ]
                            for trace in traces
                        ]
                    )
                )
                for threshold in (0.9, 0.95, 0.999)
            }
            for axle in ("front", "rear")
        }
    return result


def collect(
    directory: Path, evaluation: dict, plot_scenario: str
) -> tuple[dict, pd.DataFrame | None]:
    episodes = {}
    plot_rows = None
    for episode in evaluation["episodes"]:
        name = episode["scenario"]
        entry = dict(episode)
        episodes[name] = entry
        if episode["trajectory_csv"] is None:
            continue
        rows = pd.read_csv(directory / episode["trajectory_csv"])
        duration = (
            episode["lap_time_s"] or episode["section_time_s"] or episode["elapsed_s"]
        )
        entry["trace_metrics"] = trajectory_metrics(rows, duration)
        if episode["outcome"] not in ("lap_complete", "section_complete"):
            entry["failure_tail_metrics"] = failure_tail_metrics(rows)
        if name == plot_scenario:
            end = rows.progress_m.to_numpy().argmax()
            if end > 0 and episode["start_station_m"] == 0 and episode["completed"]:
                # The last CSV row is after the seam. Use its unwrapped station.
                increasing = rows.unwrapped_station_m.iloc[
                    : end + 1
                ].is_monotonic_increasing
                if increasing:
                    with_station = rows.assign(station_m=rows.unwrapped_station_m)
                    entry["default_start_windows"] = window_metrics(with_station)
            plot_rows = rows
    return {
        "directory": str(directory),
        "action_source": evaluation["action_source"],
        "geometry_sha256": evaluation["geometry_sha256"],
        "provenance": evaluation.get("provenance"),
        "summary": evaluation["summary"],
        "section_summary": evaluation["section_summary"],
        "completed_lap_metrics": completed_lap_metrics(episodes),
        "outcomes_by_episode_kind": {
            kind: dict(
                Counter(
                    ep["outcome"]
                    for ep in episodes.values()
                    if ep["episode_kind"] == kind
                )
            )
            for kind in ("full_lap", "section")
        },
        "episodes": episodes,
    }, plot_rows


def paired_laps(reference: dict, comparison: dict) -> dict:
    shared = reference.keys() & comparison.keys()
    pairs = {}
    match_keys = (
        "seed",
        "reset_options",
        "start_station_m",
        "initial_speed_mps",
        "initial_lateral_m",
        "initial_heading_error_rad",
    )
    for name, left in reference.items():
        if name not in shared:
            continue
        right = comparison[name]
        if any(left[key] != right[key] for key in match_keys):
            raise ValueError(
                f"Trajectory comparison requires matching starts for {name}."
            )
        if left["completed"] and right["completed"]:
            pairs[name] = right["lap_time_s"] - left["lap_time_s"]
    return pairs


def trajectory_plot(
    traces: dict,
    evaluations: dict,
    scenario: str,
    length: float,
    output: Path,
    station_window: tuple[float, float] | None,
) -> None:
    if not traces:
        return
    fig, axes = plt.subplots(6, 1, figsize=(13, 14), sharex=True, layout="constrained")
    reference = next(iter(traces.values()))
    distances = np.linspace(0, length, 2500)
    reference_time = distance_time(reference, distances)
    for label, rows in traces.items():
        station = rows.station_m.to_numpy().copy()
        station[np.abs(np.diff(station, prepend=station[0])) > length / 2] = np.nan
        (line,) = axes[0].plot(station, rows.speed_mps * 3.6, label=label)
        color = line.get_color()
        delta = distance_time(rows, distances) - reference_time
        start = evaluations[label]["episodes"][scenario]["start_station_m"]
        x = (distances + start) % length
        x[np.abs(np.diff(x, prepend=x[0])) > length / 2] = np.nan
        axes[1].plot(x, delta, color=color)
        axes[2].plot(station, rows.throttle, color=color)
        axes[2].plot(station, -rows.brake, color=color, linestyle="--")
        axes[3].plot(station, np.degrees(rows.steering_rad), color=color)
        axes[4].plot(station, rows.front_utilization, color=color)
        axes[4].plot(station, rows.rear_utilization, color=color, linestyle="--")
        axes[5].plot(
            station,
            rows[["left_clearance_m", "right_clearance_m"]].min(axis=1),
            color=color,
        )
    axes[0].set_title(f"Spa driving comparison · {scenario}")
    axes[0].legend(loc="best", fontsize="small", ncols=2)
    axes[1].axhline(0, color="0.55", linewidth=0.8)
    axes[4].axhline(0.95, color="0.55", linewidth=0.8)
    for ax, name in zip(
        axes,
        (
            "Forward speed (km/h)",
            "Cumulative time delta (s)",
            "Throttle / negative brake",
            "Steering angle (deg)",
            "Tyre interval peak\nFront solid, rear dashed",
            "CG clearance (m)",
        ),
        strict=True,
    ):
        ax.set_ylabel(name)
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Horizontal station (m)")
    if station_window is not None:
        axes[-1].set_xlim(*station_window)
    fig.savefig(output / "driving_comparison.png", dpi=140)
    plt.close(fig)


def distance_time(rows: pd.DataFrame, distances: np.ndarray) -> np.ndarray:
    # Find the first segment to reach each distance, then interpolate using
    # its actual endpoints so a retreat before that crossing counts in time.
    progress = rows.unwrapped_station_m.to_numpy() - rows.unwrapped_station_m.iloc[0]
    ends = np.searchsorted(np.maximum.accumulate(progress), distances)
    reached = ends < len(progress)
    right = ends[reached]
    left = np.maximum(0, right - 1)
    width = progress[right] - progress[left]
    fraction = np.divide(
        distances[reached] - progress[left],
        width,
        where=width > 0,
        out=np.zeros(len(right)),
    )
    time = rows.elapsed_s.to_numpy()
    result = np.full(distances.shape, np.nan)
    result[reached] = time[left] + fraction * (time[right] - time[left])
    return result


def lap_plot(pairs: dict, output: Path) -> None:
    scenarios = list(dict.fromkeys(name for run in pairs.values() for name in run))
    if not scenarios:
        return
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    positions = np.arange(len(scenarios))
    spacing = 0.8 / len(pairs)
    for index, (label, deltas) in enumerate(pairs.items()):
        ax.bar(
            positions + (index - (len(pairs) - 1) / 2) * spacing,
            [deltas.get(name, np.nan) for name in scenarios],
            width=spacing,
            label=label,
        )
    ax.set_xticks(positions, scenarios, rotation=28, ha="right")
    ax.set_ylabel("Paired lap-time delta (s)")
    ax.axhline(0, color="0.55", linewidth=0.8)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="best", fontsize="small")
    fig.savefig(output / "paired_lap_times.png", dpi=140)
    plt.close(fig)


def training_curves(runs: dict[str, Path], output: Path) -> dict:
    if not runs:
        return {}
    summaries = {}
    series = {tag: [] for tag in (*TRAINING_TAGS, *IMITATION_TAGS)}
    for label, directory in runs.items():
        paths = sorted(directory.rglob("events.out.tfevents.*"))
        if not paths:
            raise ValueError(f"No TensorBoard event files found at {directory}.")
        summaries[label] = {"paths": [str(path) for path in paths], "scalars": {}}
        for path in paths:
            events = EventAccumulator(str(path), size_guidance={"scalars": 0}).Reload()
            tags = events.Tags()["scalars"]
            for tag, curves in series.items():
                if tag not in tags:
                    continue
                history = events.Scalars(tag)
                values = np.asarray([sample.value for sample in history])
                curves.append((label, [sample.step for sample in history], values))
                summaries[label]["scalars"][f"{path.name}/{tag}"] = {
                    "first_step": history[0].step,
                    "first": history[0].value,
                    "latest_step": history[-1].step,
                    "latest": history[-1].value,
                    "last_10": quantiles(values[-10:]),
                }
    for tags, xlabel, filename in (
        (TRAINING_TAGS, "Environment interactions", "training_curves.png"),
        (IMITATION_TAGS, "Epoch", "imitation_curves.png"),
    ):
        if not any(series[tag] for tag in tags):
            continue
        nrows = len(tags) // 2
        fig, axes = plt.subplots(
            nrows, 2, figsize=(12, nrows * 3), layout="constrained"
        )
        for (tag, title), ax in zip(tags.items(), axes.flat, strict=True):
            for label, steps, values in series[tag]:
                ax.plot(steps, values, label=label)
            if ax.lines:
                ax.legend(loc="best", fontsize="small")
            ax.set_title(title)
            ax.set_xlabel(xlabel)
            ax.grid(alpha=0.2)
        fig.savefig(output / filename, dpi=140)
        plt.close(fig)
    return summaries


def labeled_path(value: str) -> tuple[str, Path]:
    label, separator, path = value.partition("=")
    if not separator or not label or not path:
        raise argparse.ArgumentTypeError("Provide a name and a directory as NAME=DIR.")
    return label, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluation",
        action="append",
        type=labeled_path,
        required=True,
        help="NAME=DIR with an evaluation.json and CSVs. The first is the paired reference.",
    )
    parser.add_argument(
        "--training",
        action="append",
        type=labeled_path,
        default=[],
        help="NAME=DIR with TensorBoard event files.",
    )
    parser.add_argument(
        "--scenario", default="default", help="Scenario shown in the trajectory plot."
    )
    parser.add_argument(
        "--station-window",
        nargs=2,
        type=float,
        metavar=("START", "END"),
        help="Zoom the trajectory plot to this horizontal station interval in metres.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluations, traces, settings = {}, {}, set()
    for label, directory in args.evaluation:
        if label in evaluations:
            parser.error(
                f"Evaluation names must be distinct. Duplicate name {label!r}."
            )
        evaluation = read_evaluation(directory)
        settings.add(
            tuple(
                evaluation[field]
                for field in (
                    "geometry_sha256",
                    "circuit_length_m",
                    "vehicle_profile",
                    "time_limit_s",
                )
            )
        )
        evaluations[label], rows = collect(directory, evaluation, args.scenario)
        if rows is not None:
            traces[label] = rows
    if len(settings) != 1:
        parser.error(
            "Compared evaluations must share Spa geometry, vehicle profile and time limit."
        )
    _, length, _, _ = settings.pop()
    if (
        args.station_window is not None
        and not 0 <= args.station_window[0] < args.station_window[1] <= length
    ):
        parser.error(
            "The station window must be increasing and within the circuit length."
        )
    reference_name, reference = next(iter(evaluations.items()))
    pairs = {
        label: paired_laps(reference["episodes"], run["episodes"])
        for label, run in evaluations.items()
        if label != reference_name
    }
    args.output.mkdir(parents=True, exist_ok=True)
    trajectory_plot(
        traces, evaluations, args.scenario, length, args.output, args.station_window
    )
    lap_plot(pairs, args.output)
    training = training_curves(dict(args.training), args.output)
    data = {
        "reference": reference_name,
        "paired_lap_deltas_s": pairs,
        "evaluations": evaluations,
        "training": training,
    }
    (args.output / "comparison.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
