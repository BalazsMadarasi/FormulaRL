"""Plot the recorded synthetic circuits, traces, and reward ledger."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUTPUT = Path("outputs/environment")
TEAL = "#107b87"
INK = "#263548"
ORANGE = "#c96137"
PURPLE = "#6e5497"


def save(fig: plt.Figure, output: Path, name: str) -> None:
    fig.savefig(output / f"{name}.png", dpi=150, facecolor="white")
    plt.close(fig)


def layouts(source: Path, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, stem, title in zip(
        axes,
        ("circle", "analytical_circuit"),
        ("Circular fixture", "Representative circuit"),
        strict=True,
    ):
        course = pd.read_csv(source / f"{stem}_geometry.csv")
        drive = pd.read_csv(source / f"{stem}_default.csv")
        ax.plot(
            course["left_x_m"],
            course["left_y_m"],
            color=INK,
            lw=0.9,
            label="Track boundaries",
        )
        ax.plot(course["right_x_m"], course["right_y_m"], color=INK, lw=0.9)
        ax.plot(
            course["x_m"],
            course["y_m"],
            color="#afb6bf",
            lw=1.1,
            ls="--",
            label="Centreline",
        )
        ax.plot(drive["x_m"], drive["y_m"], color=TEAL, lw=1.7, label="Driven path")
        start = course.iloc[0]
        ax.plot(
            [start.left_x_m, start.right_x_m],
            [start.left_y_m, start.right_y_m],
            color=ORANGE,
            lw=2,
            label="Start / finish",
        )
        ax.set(title=title, xlabel="X (m)", ylabel="Y (m)", aspect="equal")
        ax.grid(alpha=0.18)
    axes[1].legend(fontsize=8, loc="best")
    save(fig, output, "circuits_and_trajectories")


def signals(trace: pd.DataFrame, output: Path) -> None:
    station = trace["progress_m"]
    fig, (speed, control, errors, utilisation) = plt.subplots(
        4, 1, figsize=(11, 9.5), sharex=True, layout="constrained"
    )
    speed.plot(station, trace["speed_mps"] * 3.6, color=TEAL, label="Actual")
    speed.plot(
        station, trace["target_speed_mps"] * 3.6, color=INK, ls="--", label="Target"
    )
    speed.set(ylabel="Speed (km/h)")
    speed.legend(loc="upper right", ncol=2)

    control.plot(station, trace["throttle"], color=TEAL, label="Throttle")
    control.plot(station, -trace["brake"], color=ORANGE, label="Brake")
    control.set(ylabel="Signed pedal command")
    control.legend(loc="lower left", ncol=2)
    steering = control.twinx()
    steering.plot(
        station,
        np.rad2deg(trace["steering_rad"]),
        color=PURPLE,
        label="Applied steering",
    )
    steering.plot(
        station,
        np.rad2deg(trace["steering_request_rad"]),
        color=PURPLE,
        ls="--",
        alpha=0.5,
    )
    steering.set(ylabel="Steering (deg)")
    steering.legend(loc="upper right", fontsize=8)

    errors.plot(station, trace["lateral_m"], color=TEAL, label="Lateral error")
    errors.set(ylabel="Lateral error (m)")
    heading = errors.twinx()
    heading.plot(
        station,
        np.rad2deg(trace["heading_error_rad"]),
        color=PURPLE,
        label="Heading error",
    )
    heading.set(ylabel="Heading error (deg)")
    heading.tick_params(axis="y", colors=PURPLE)
    errors.tick_params(axis="y", colors=TEAL)

    utilisation.plot(station, trace["front_utilization"], color=TEAL, label="Front")
    utilisation.plot(station, trace["rear_utilization"], color=PURPLE, label="Rear")
    utilisation.axhline(1, color=INK, ls=":", lw=0.9, label="Axle force limit")
    utilisation.set(
        ylabel="Axle utilization", xlabel="Net station progress (m)", ylim=(0, 1.08)
    )
    utilisation.legend(loc="upper right", ncol=3, fontsize=8)
    for ax in (speed, control, errors, utilisation):
        ax.grid(alpha=0.18)
    save(fig, output, "representative_lap_signals")


def progress(trace: pd.DataFrame, output: Path) -> None:
    time = trace["elapsed_s"]
    fig, (distance, reward) = plt.subplots(
        2, 1, figsize=(9, 5.5), sharex=True, layout="constrained"
    )
    distance.plot(time, trace["progress_m"], color=TEAL)
    distance.axhline(trace["progress_m"].iloc[-1], color=INK, ls=":", label="One lap")
    distance.set(ylabel="Net station progress (m)")
    distance.legend(loc="lower right")
    for name, color in zip(
        ("progress", "time", "failure"), (TEAL, ORANGE, PURPLE), strict=True
    ):
        reward.plot(
            time, trace[f"reward_{name}"].cumsum(), color=color, label=name.title()
        )
    reward.plot(
        time,
        trace[["reward_progress", "reward_time", "reward_failure"]]
        .sum(axis=1)
        .cumsum(),
        color=INK,
        ls="--",
        label="Return",
    )
    reward.set(xlabel="Elapsed simulation time (s)", ylabel="Cumulative reward")
    reward.legend(loc="upper left", ncol=4, fontsize=8)
    for ax in (distance, reward):
        ax.grid(alpha=0.18)
    save(fig, output, "progress_and_reward")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT / "figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    layouts(args.input, args.output)
    trace = pd.read_csv(args.input / "analytical_circuit_default.csv")
    signals(trace, args.output)
    progress(trace, args.output)
    print(f"Rendered three figures under {args.output}")


if __name__ == "__main__":
    main()
