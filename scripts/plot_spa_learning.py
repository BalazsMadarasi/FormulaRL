"""Export Spa learning comparisons and trajectory diagnostics from saved runs."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from scripts.plot_training import learning_curves, load_json, median_episode

matplotlib.use("Agg")

Evaluation = tuple[str, Path, dict]
OUTCOME_STYLE = {
    "lap_complete": ("#11795e", "o", "Lap complete"),
    "section_complete": ("#11795e", "P", "Section complete"),
    "off_track": ("#bc493c", "X", "Off track"),
    "physics_domain": ("#74469b", "^", "Physics domain"),
    "invalid_geometry": ("#c17514", "s", "Invalid geometry"),
    "time_limit": ("#4d7999", "D", "Time limit"),
}
TELEMETRY = (
    (("speed_mps", 3.6), "Forward speed (km/h)"),
    (("steering_action", 1), "Steering command"),
    (("throttle", 1), "Throttle"),
    (("brake", 1), "Brake"),
    (("lateral_m", 1), "Lateral offset (m)"),
    (("heading_error_rad", 180 / np.pi), "Heading error (°)"),
    (("front_utilization", 1), "Front tyre utilization"),
    (("rear_utilization", 1), "Rear tyre utilization"),
)


def _trace(directory: Path, episode: dict) -> pd.DataFrame:
    return pd.read_csv(directory / episode["trajectory_csv"])


def comparison(cases: list[Evaluation], output: Path) -> None:
    lap_rows = []
    episode_rows = []
    for label, _, report in cases:
        horizon = report["time_limit_s"]
        if (summary := report["summary"]) is not None:
            lap_rows.append({"policy": label, "time_limit_s": horizon, **summary})
        for episode in report["episodes"]:
            episode_rows.append({"policy": label, "time_limit_s": horizon, **episode})
    pd.DataFrame(lap_rows).to_csv(output / "lap_summary.csv", index=False)
    episodes = pd.DataFrame(episode_rows)
    episodes.to_csv(output / "episodes.csv", index=False)
    if not lap_rows:
        return
    fig, axis = plt.subplots(
        figsize=(10, max(3, 0.6 * len(lap_rows) + 1.5)), layout="constrained"
    )
    labels = []
    used = set()
    for index, row in enumerate(lap_rows):
        label = row["policy"]
        horizon = row["time_limit_s"]
        records = episodes.loc[episodes["policy"].eq(label)]
        if "episode_kind" in records:
            records = records.loc[records["episode_kind"].ne("section")]
        labels.append(
            f"{label} · {horizon:g} s · {row['completions']}/{row['episodes']} laps"
        )
        axis.barh(index, row["median_progress_fraction"], height=0.56, color="#e4ebf1")
        offsets = np.linspace(-0.15, 0.15, len(records)) if len(records) > 1 else [0]
        for offset, (_, episode) in zip(offsets, records.iterrows(), strict=True):
            outcome = episode["outcome"]
            color, marker, caption = OUTCOME_STYLE[outcome]
            axis.scatter(
                episode["progress_fraction"],
                index + offset,
                color=color,
                marker=marker,
                s=30,
                label=caption if outcome not in used else None,
                zorder=3,
            )
            used.add(outcome)
    axis.set(
        yticks=range(len(labels)),
        yticklabels=labels,
        xlim=(-0.025, 1.04),
        xlabel="Full-lap progress · bar indicates median",
    )
    axis.xaxis.set_major_formatter(PercentFormatter(1))
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=0.25)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=3, frameon=False)
    fig.savefig(output / "lap_progress.png", dpi=160)
    plt.close(fig)


def _representatives(episodes: list[dict]) -> list[dict]:
    laps = [episode for episode in episodes if episode.get("episode_kind") != "section"]
    successes = [episode for episode in laps if episode["completed"]]
    failures = [episode for episode in laps if not episode["completed"]]
    selected = []
    if successes:
        selected.append(median_episode(successes, "lap_time_s"))
    if failures:
        selected.append(median_episode(failures, "progress_fraction"))
    default = next((episode for episode in laps if episode["seed"] == 1171), None)
    if default is not None and default not in selected:
        selected.append(default)
    return selected


def trajectory_diagnostics(cases: list[Evaluation], output: Path) -> None:
    controller_traces = {
        episode["seed"]: directory / episode["trajectory_csv"]
        for _, directory, report in cases
        if report["policy"] == "controller"
        for episode in report["episodes"]
    }
    for index, (label, directory, report) in enumerate(cases, start=1):
        length = report["circuit_length_m"]
        fig, axes = plt.subplots(
            4, 2, figsize=(13, 9), sharex=True, layout="constrained"
        )
        entries = []
        for sample, episode in enumerate(_representatives(report["episodes"])):
            color = ("#007a69", "#bc493c", "#395b9a")[sample]
            _, _, outcome = OUTCOME_STYLE[episode["outcome"]]
            seed = episode["seed"]
            reference = controller_traces.get(seed)
            if reference is not None and report["policy"] != "controller":
                entries.append(
                    (pd.read_csv(reference), f"Controller · {seed}", color, ":")
                )
            entries.append(
                (_trace(directory, episode), f"{seed} · {outcome}", color, "-")
            )
        if not entries:
            plt.close(fig)
            continue
        for trace, caption, color, linestyle in entries:
            station = trace.station_m.mask(trace.station_m.diff().abs().gt(length / 2))
            for axis, ((field, scale), ylabel) in zip(
                axes.flat, TELEMETRY, strict=True
            ):
                axis.plot(
                    station,
                    trace[field] * scale,
                    color=color,
                    linestyle=linestyle,
                    alpha=0.78,
                    lw=1.2,
                    label=caption,
                )
                axis.set(ylabel=ylabel, xlim=(0, length))
                axis.grid(alpha=0.22)
        handles, captions = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, captions, loc="outside lower center", ncol=3, frameon=False)
        for axis in axes[-1]:
            axis.set_xlabel("Spa horizontal station (m)")
        fig.suptitle(f"{label} · representative full-lap attempts")
        fig.savefig(output / f"telemetry_{index:02}.png", dpi=160)
        plt.close(fig)


def failure_locations(cases: list[Evaluation], output: Path) -> None:
    track = pd.read_csv(cases[0][1] / "track.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    map_axis, station_axis = axes
    map_axis.plot(track.x_m, track.y_m, lw=1, color="#8998a7")
    labels = []
    used = set()
    for index, (label, directory, report) in enumerate(cases):
        labels.append(label)
        for episode in report["episodes"]:
            outcome = episode["outcome"]
            if outcome not in {"off_track", "physics_domain", "invalid_geometry"}:
                continue
            trace = _trace(directory, episode)
            end = trace.iloc[-1]
            color, marker, caption = OUTCOME_STYLE[outcome]
            map_axis.scatter(
                end.x_m,
                end.y_m,
                color=color,
                marker=marker,
                alpha=0.7,
                s=26,
                label=caption if outcome not in used else None,
            )
            station_axis.scatter(end.station_m, index, color=color, marker=marker, s=22)
            used.add(outcome)
    map_axis.set(xlabel="X (m)", ylabel="Y (m)", aspect="equal")
    if used:
        map_axis.legend(frameon=False)
    station_axis.set(
        xlabel="Failure station (m)",
        yticks=range(len(labels)),
        yticklabels=labels,
        xlim=(0, track.station_m.max()),
    )
    station_axis.invert_yaxis()
    station_axis.grid(axis="x", alpha=0.25)
    fig.suptitle("Physical and track-limit exits across all exported cases")
    fig.savefig(output / "failure_locations.png", dpi=160)
    plt.close(fig)


def cloning_curves(runs: list[tuple[str, Path]], output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    metrics = {
        "weighted_mse": "Weighted action MSE",
        "steering_mae": "Steering MAE",
        "pedal_mae": "Signed-pedal MAE",
        "braking_pedal_mae": "Braking-pedal MAE",
    }
    rows = []
    for index, (label, directory) in enumerate(runs):
        records = load_json(directory / "learning_curves.json")
        for split, style in (("train", "-"), ("validation", "--")):
            epochs = [entry["epoch"] for entry in records]
            rows.extend(
                {"run": label, "split": split, "epoch": entry["epoch"], **entry[split]}
                for entry in records
            )
            for axis, (metric, ylabel) in zip(axes.flat, metrics.items(), strict=True):
                axis.plot(
                    epochs,
                    [entry[split][metric] for entry in records],
                    color=f"C{index % 10}",
                    linestyle=style,
                    label=f"{label} · {split}",
                )
                axis.set(xlabel="Epoch", ylabel=ylabel, yscale="log")
                axis.grid(alpha=0.25)
    handles, captions = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, captions, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Supervised action errors")
    fig.savefig(output / "cloning_curves.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(output / "cloning_curves.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("evaluation", "cloning", "ppo"):
        parser.add_argument(
            f"--{option}", nargs=2, metavar=("LABEL", "DIRECTORY"), action="append"
        )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not (args.evaluation or args.cloning or args.ppo):
        parser.error("Provide at least one evaluation, cloning or PPO run.")
    if args.evaluation and len({label for label, _ in args.evaluation}) != len(
        args.evaluation
    ):
        parser.error("Evaluation labels must be unique.")
    args.output_dir.mkdir(parents=True)
    if args.evaluation:
        cases = [
            (label, Path(path), load_json(Path(path) / "evaluation.json"))
            for label, path in args.evaluation
        ]
        if any(report["circuit"] != "spa" for _, _, report in cases):
            parser.error("All evaluation reports must describe Spa.")
        comparison(cases, args.output_dir)
        trajectory_diagnostics(cases, args.output_dir)
        failure_locations(cases, args.output_dir)
    if args.cloning:
        cloning_curves(
            [(label, Path(path)) for label, path in args.cloning], args.output_dir
        )
    if args.ppo:
        learning_curves(
            [(label, Path(path)) for label, path in args.ppo], args.output_dir
        )


if __name__ == "__main__":
    main()
