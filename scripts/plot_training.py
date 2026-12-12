"""Plot measured training evaluations, independent trajectories, and RL throughput."""

import argparse
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd
from matplotlib import pyplot as plt

matplotlib.use("Agg")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def learning_curves(runs: list[tuple[str, Path]], output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    metrics = {
        "completion_rate": "Valid lap fraction",
        "median_progress_fraction": "Median lap progress",
        "mean_return": "Mean raw episode return",
        "median_lap_time_s": "Median valid lap time (s)",
    }
    csv_rows = []
    for label, directory in runs:
        entries = load_json(directory / "evaluation.json")
        for entry in entries:
            csv_rows.append(
                {
                    "run": label,
                    "timesteps": entry["timesteps"],
                    "optimization_updates": entry["optimization_updates"],
                    **{metric: entry["summary"][metric] for metric in metrics},
                }
            )
        series = pd.DataFrame(entries)
        for axis, (metric, ylabel) in zip(axes.flat, metrics.items(), strict=True):
            axis.plot(
                series["timesteps"],
                [entry["summary"][metric] for entry in entries],
                marker="o",
                markersize=3,
                label=label,
            )
            axis.set(xlabel="Training timesteps", ylabel=ylabel)
            axis.grid(alpha=0.25)
    axes[0, 0].set(ylim=(-0.05, 1.05))
    axes[0, 0].legend()
    lap_axis = axes[1, 1]
    if any(row["median_lap_time_s"] is not None for row in csv_rows):
        lap_axis.set_xlim(axes[0, 0].get_xlim())
    else:
        lap_axis.set_axis_off()
        lap_axis.text(
            0.5, 0.5, "No valid laps", transform=lap_axis.transAxes, ha="center"
        )
    fig.suptitle("Deterministic policy evaluation on development seeds")
    fig.savefig(output / "learning_curves.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(csv_rows).to_csv(output / "learning_curves.csv", index=False)


def training_scalars(runs: list[tuple[str, Path]], output: Path) -> None:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    rows = []
    for label, directory in runs:
        files = sorted(directory.rglob("events.out.tfevents.*"))
        if not files:
            print(f"No TensorBoard event files found for {label}.")
        for event_file in files:
            events = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
            events.Reload()
            for tag in events.Tags()["scalars"]:
                rows.extend(
                    {
                        "run": label,
                        "tag": tag,
                        "timesteps": scalar.step,
                        "value": scalar.value,
                        "finite": isfinite(scalar.value),
                    }
                    for scalar in events.Scalars(tag)
                )
    if not rows:
        return
    scalars = pd.DataFrame(rows)
    scalars.to_csv(output / "training_scalars.csv", index=False)
    (
        scalars.groupby(["run", "tag"])["finite"]
        .agg(events="size", finite_events="sum")
        .to_csv(output / "training_scalar_counts.csv")
    )
    diagnostics = {
        "formularl/outcome_lap_complete_rate": "Valid lap fraction",
        "formularl/outcome_off_track_rate": "Off-track fraction",
        "formularl/low_speed_exit": "Low-speed exit fraction",
        "formularl/episode_return": "Mean raw episode return",
    }
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for axis, (tag, ylabel) in zip(axes.flat, diagnostics.items(), strict=True):
        selected = scalars.loc[scalars["tag"].eq(tag)].sort_values("timesteps")
        for label, _ in runs:
            series = selected.loc[selected["run"].eq(label)]
            if not series.empty:
                axis.plot(series["timesteps"], series["value"], label=label)
        axis.set(xlabel="Training timesteps", ylabel=ylabel)
        if tag != "formularl/episode_return":
            axis.set(ylim=(-0.05, 1.05))
        axis.grid(alpha=0.25)
        if not selected.empty:
            axis.legend()
    fig.suptitle("Rolling metrics from exploratory training episodes")
    fig.savefig(output / "training_diagnostics.png", dpi=160)
    plt.close(fig)


def median_episode(episodes: list[dict], metric: str) -> dict:
    return sorted(episodes, key=lambda row: row[metric])[(len(episodes) - 1) // 2]


def trajectories(evaluations: list[tuple[str, Path]], output: Path) -> None:
    tracks = defaultdict(list)
    for label, directory in evaluations:
        report = load_json(directory / "evaluation.json")
        tracks[report["circuit"]].append((label, directory, report))

    for circuit, cases in tracks.items():
        fig, axes = plt.subplots(
            len(cases), 2, figsize=(11, 3 * len(cases)), layout="constrained"
        )
        track = pd.read_csv(cases[0][1] / "track.csv")
        for (position, speed), (label, directory, report) in zip(
            axes.reshape(-1, 2), cases, strict=True
        ):
            position.plot(track.x_m, track.y_m, ":", color="0.55", lw=1)
            for boundary in ("left", "right"):
                position.plot(
                    track[f"{boundary}_x_m"],
                    track[f"{boundary}_y_m"],
                    color="0.3",
                    lw=1,
                )
            successes = [row for row in report["episodes"] if row["completed"]]
            failures = [row for row in report["episodes"] if not row["completed"]]
            selected = []
            if successes:
                selected.append(("#11795e", median_episode(successes, "lap_time_s")))
            if failures:
                selected.append(
                    ("#bc493c", median_episode(failures, "progress_fraction"))
                )
            for color, episode in selected:
                trace = pd.read_csv(directory / episode["trajectory_csv"])
                caption = (
                    f"Seed {episode['seed']}, {episode['outcome'].replace('_', ' ')}"
                )
                position.plot(trace.x_m, trace.y_m, color=color, lw=2)
                position.scatter(
                    trace.x_m.iloc[-1], trace.y_m.iloc[-1], color=color, s=22
                )
                speed.plot(
                    trace.elapsed_s, 3.6 * trace.speed_mps, color=color, label=caption
                )
            position.set(xlabel="X (m)", ylabel="Y (m)", aspect="equal", title=label)
            speed.set(xlabel="Episode time (s)", ylabel="Speed (km/h)")
            speed.grid(alpha=0.25)
            speed.legend(loc="best")
        fig.suptitle(
            f"Independent evaluation on the {circuit.replace('_', ' ')} circuit"
        )
        fig.savefig(output / f"trajectories_{circuit}.png", dpi=160)
        plt.close(fig)


def throughput(benchmark: Path, output: Path) -> None:
    rows = pd.DataFrame(load_json(benchmark)["runs"])
    rows = rows[rows["status"].eq("ok")].copy()
    rows.to_csv(output / "benchmark_comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    plotted = rows.set_index("case")[
        ["bare_environment_steps_per_s", "training_timesteps_per_s"]
    ]
    plotted.columns = ["Vector environment", "Full SB3 learning"]
    plotted.plot.bar(ax=ax, rot=25, color=["#4d7999", "#11795e"])
    ax.set(xlabel="", ylabel="Control transitions per second")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(output / "benchmark_comparison.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", nargs=2, metavar=("LABEL", "DIRECTORY"), action="append"
    )
    parser.add_argument(
        "--evaluation", nargs=2, metavar=("LABEL", "DIRECTORY"), action="append"
    )
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/training/plots")
    )
    args = parser.parse_args()
    if not (args.run or args.evaluation or args.benchmark):
        parser.error("Supply --run, --evaluation, or --benchmark.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.run:
        runs = [(label, Path(path)) for label, path in args.run]
        learning_curves(runs, args.output_dir)
        training_scalars(runs, args.output_dir)
    if args.evaluation:
        trajectories(
            [(label, Path(path)) for label, path in args.evaluation], args.output_dir
        )
    if args.benchmark:
        throughput(args.benchmark, args.output_dir)


if __name__ == "__main__":
    main()
