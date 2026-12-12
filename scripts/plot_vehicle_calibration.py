"""Render calibration diagnostics from the frozen fit and holdout tables."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from formularl.calibration_data import MAX_GAP_S
from formularl.vehicle_forces import STANDARD_GRAVITY_M_S2 as G

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT = Path("outputs/calibration/experiment")
SPLITS = ("calibration", "development", "holdout")
SPLIT_LABELS = ("Calibration", "Development", "Final holdout")
SPLIT_COLORS = ("#007e87", "#7d5bb1", "#d96720")
MODEL_COLORS = {"nominal": "#59677a", "selected": "#007d8f"}
REGIME_COLORS = {
    "braking": "#cb472f",
    "gear_change": "#7367a8",
    "full_throttle_open": "#007d8f",
    "full_throttle_closed": "#329663",
    "partial_throttle": "#a7adb3",
    "full_throttle_drs_unknown": "#cd913b",
}


def save(fig: plt.Figure, output: Path, name: str) -> None:
    for ax in fig.axes:
        if ax.get_label() not in ("<colorbar>", "<matrix>"):
            ax.grid(alpha=0.16, zorder=0)
    fig.savefig(output / f"{name}.png", dpi=150, facecolor="white")
    plt.close(fig)


def lap_overview(samples: dict[str, pd.DataFrame], output: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
    for ax, split, label in zip(axes, SPLITS, SPLIT_LABELS, strict=True):
        frame = samples[split]
        for _, lap in frame.groupby("lap"):
            runs = lap["lap_time_s"].diff().gt(MAX_GAP_S).cumsum()
            for _, run in lap.groupby(runs):
                ax.plot(
                    run["lap_time_s"], 3.6 * run["speed_mps"], color="#b1bac1", lw=0.7
                )
        for regime, rows in frame.groupby("regime"):
            ax.scatter(
                rows["lap_time_s"],
                3.6 * rows["speed_mps"],
                s=4,
                alpha=0.52,
                color=REGIME_COLORS[regime],
                label=regime.replace("_", " "),
            )
        ax.set(
            title=f"{label} · {frame['lap'].nunique()} laps", ylabel="Car speed (km/h)"
        )
    axes[0].legend(ncol=3, loc="lower center", fontsize=8)
    axes[-1].set(xlabel="Time since lap start (s)")
    save(fig, output, "selected_laps_and_regimes")


def air_mode_comparison(
    samples: dict[str, pd.DataFrame], baseline: dict[str, pd.DataFrame], output: Path
) -> None:
    fig, axes = plt.subplots(
        2, 3, figsize=(12, 6), sharex=True, sharey=True, layout="constrained"
    )
    for column, (split, label) in enumerate(zip(SPLITS, SPLIT_LABELS, strict=True)):
        for mode, name in enumerate(("Closed", "Open")):
            ax = axes[mode, column]
            rows = samples[split].query("fit_eligible and drs_open == @mode")
            base = baseline[split].loc[rows.index]
            x = 3.6 * rows["speed_mps"]
            ax.scatter(
                x,
                rows["acceleration_mps2"],
                label="Observed",
                color="#1a2433",
                s=9,
                alpha=0.65,
            )
            ax.scatter(
                x,
                base["model_drive_acceleration_mps2"],
                label="Nominal",
                color=MODEL_COLORS["nominal"],
                s=8,
                alpha=0.55,
            )
            ax.scatter(
                x,
                rows["model_drive_acceleration_mps2"],
                label="Selected",
                color=MODEL_COLORS["selected"],
                s=8,
                alpha=0.55,
            )
            if rows.empty:
                ax.text(
                    0.5,
                    0.5,
                    "No eligible acceleration windows",
                    transform=ax.transAxes,
                    ha="center",
                )
            ax.set(title=f"{label} · {name} DRS · n={len(rows)}", xlim=(210, 340))
        axes[1, column].set(xlabel="Car speed (km/h)")
    for ax in axes[:, 0]:
        ax.set(ylabel="Longitudinal acceleration (m/s²)")
    axes[0, 0].legend(fontsize=8)
    save(fig, output, "acceleration_by_drs")


def speed_traces(experiment: Path, selected: str, output: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), layout="constrained")
    for row, (split, label) in enumerate(zip(SPLITS, SPLIT_LABELS, strict=True)):
        chosen = pd.read_csv(experiment / split / selected / "speed_traces.csv")
        nominal = pd.read_csv(experiment / split / "nominal" / "speed_traces.csv")
        for mode, name in enumerate(("Closed", "Open")):
            ax = axes[row, mode]
            modes = chosen.loc[chosen["drs_open"] == mode]
            if not modes.empty:
                identity = ["lap", "trace_event"]
                duration = modes.groupby(identity)["elapsed_s"].max()
                lap, event = duration.idxmax()
                chosen_trace = modes.loc[
                    modes["lap"].eq(lap) & modes["trace_event"].eq(event)
                ]
                nominal_trace = nominal.loc[
                    nominal["lap"].eq(lap) & nominal["trace_event"].eq(event)
                ]
                ax.plot(
                    chosen_trace["elapsed_s"],
                    chosen_trace["observed_speed_kmh"],
                    "o-",
                    color="#1a2433",
                    ms=3,
                    label="Observed",
                )
                ax.plot(
                    nominal_trace["elapsed_s"],
                    nominal_trace["model_speed_kmh"],
                    color=MODEL_COLORS["nominal"],
                    ls="--",
                    label="Nominal",
                )
                ax.plot(
                    chosen_trace["elapsed_s"],
                    chosen_trace["model_speed_kmh"],
                    color=MODEL_COLORS["selected"],
                    label="Selected",
                )
                ax.text(
                    0.02, 0.96, str(lap), transform=ax.transAxes, va="top", fontsize=8
                )
            else:
                ax.text(0.5, 0.5, "Unsupported", transform=ax.transAxes, ha="center")
            ax.set(title=f"{label} · {name} DRS", ylabel="Speed (km/h)")
            if row == 2:
                ax.set(xlabel="Time from measured segment entry (s)")
    for ax in axes[0]:
        if ax.lines:
            ax.legend(loc="lower right", fontsize=8)
            break
    save(fig, output, "powered_speed_traces")


def braking(samples: dict[str, pd.DataFrame], output: Path) -> None:
    fig, axes = plt.subplots(
        1, 3, figsize=(11, 3.5), sharex=True, sharey=True, layout="constrained"
    )
    for ax, split, label, color in zip(
        axes, SPLITS, SPLIT_LABELS, SPLIT_COLORS, strict=True
    ):
        rows = samples[split].dropna(subset=["model_brake_acceleration_mps2"])
        observed = rows.loc[rows["stable_brake"] & rows["window_supported"]]
        ax.scatter(
            3.6 * rows["speed_mps"],
            -rows["model_brake_acceleration_mps2"] / G,
            s=9,
            color="#586078",
            alpha=0.45,
            label="Straight model limit",
        )
        ax.scatter(
            3.6 * observed["speed_mps"],
            -observed["acceleration_mps2"] / G,
            s=8,
            color=color,
            alpha=0.65,
            label="Brake-on samples",
        )
        ax.set(title=label, xlabel="Car speed (km/h)")
    axes[0].set(ylabel="Deceleration (g)")
    axes[0].legend(fontsize=8)
    save(fig, output, "braking_envelope")


def lateral(experiment: Path, selected: str, output: Path) -> None:
    fig, (curve_ax, force_ax, util_ax) = plt.subplots(
        3, 1, figsize=(11, 10), layout="constrained"
    )
    for split, label, color in zip(SPLITS, SPLIT_LABELS, SPLIT_COLORS, strict=True):
        geometry_files = sorted((experiment / split).glob("*_geometry.csv"))
        for index, file in enumerate(geometry_files):
            geometry = pd.read_csv(file)
            forces = pd.read_csv(
                experiment
                / split
                / selected
                / file.name.replace("_geometry", "_lateral")
            )
            good = geometry["eligible"] & forces["contact_valid"]
            corner = good & geometry["lateral_regime"].isin(
                ["steady_corner", "combined_braking"]
            )
            if index == 0:
                curve_ax.scatter(
                    geometry["reference_station_m"],
                    geometry["curvature_inv_m"],
                    color=color,
                    s=5,
                    alpha=0.48,
                    label=label,
                )
                if split == "calibration":
                    curve_ax.scatter(
                        geometry["reference_station_m"],
                        geometry["reference_curvature_inv_m"],
                        color="#161f2b",
                        s=3,
                        alpha=0.3,
                        label="Windowed 2024 reference",
                    )
            style = {
                "color": color,
                "s": 10,
                "alpha": 0.45,
                "label": label if index == 0 else None,
            }
            force_ax.scatter(
                forces.loc[corner, "combined_lateral_capacity_n"] / 1000,
                abs(forces.loc[corner, "lateral_demand_n"]) / 1000,
                **style,
            )
            util_ax.scatter(
                3.6 * geometry.loc[corner, "speed_mps"],
                forces.loc[corner, "optimistic_combined_utilization"],
                **style,
            )
    low, high = force_ax.get_xlim()
    force_ax.plot([max(0, low), high], [max(0, low), high], color="black", ls=":", lw=1)
    util_ax.axhline(1, color="black", ls=":", lw=1)
    curve_ax.set(
        xlabel="2024 reference station (m)", ylabel="Windowed XY curvature (1/m)"
    )
    force_ax.set(
        xlabel="Lateral capacity at inferred longitudinal demand (kN)",
        ylabel="Lateral demand (kN)",
    )
    util_ax.set(
        xlabel="Observed corner speed (km/h)", ylabel="Optimistic combined utilization"
    )
    curve_ax.legend(loc="best", ncol=2, fontsize=8)
    util_ax.legend(loc="best", ncol=3, fontsize=8)
    save(fig, output, "geometry_and_combined_force")


def sensitivity(experiment: Path, output: Path) -> None:
    fit = json.loads((experiment / "optimization.json").read_bytes())
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    fit_profile, covariance, convergence, resample = axes.flat
    profiles = pd.DataFrame(fit["drag_profiles"])
    fit_profile.plot(
        profiles["drag_scale"], profiles["power_w"] / 1000, "o-", color="#007d8f"
    )
    fit_profile.set(
        xlabel="Fixed common drag scale", ylabel="Profiled wheel power (kW)"
    )
    twin = fit_profile.twinx()
    twin.plot(profiles["drag_scale"], profiles["score_mps2"], ".--", color="#d96720")
    twin.set(ylabel="Calibration envelope score (m/s²)")
    local = fit["sensitivity"]
    labels = [
        key.removesuffix("_ratio").replace("_", " ") for key in local["parameters"]
    ]
    image = covariance.imshow(
        local["weighted_unit_column_cosines"], cmap="RdBu_r", vmin=-1, vmax=1
    )
    ticks = range(len(labels))
    covariance.set_xticks(ticks, labels, rotation=40, ha="right", fontsize=8)
    covariance.set_yticks(ticks, labels, fontsize=8)
    covariance.set(title="Local sensitivity-column cosines")
    covariance.set_label("<matrix>")
    fig.colorbar(image, ax=covariance, shrink=0.75)
    for name, result in fit["fits"].items():
        history = pd.DataFrame(result["history"])
        convergence.plot(
            history.index, history["score_mps2"], ".-", label=name.replace("_", " ")
        )
    convergence.set(
        xlabel="Objective evaluation", ylabel="Calibration envelope score (m/s²)"
    )
    convergence.legend(fontsize=8)
    draws = fit["blocked_refits"]["fits"]
    for name in fit["fits"]:
        resample.scatter(
            [draw[name]["drag_scale"] for draw in draws],
            [draw[name]["power_w"] / 1000 for draw in draws],
            s=16,
            alpha=0.6,
            label=name.replace("_", " "),
        )
    resample.set(xlabel="Common drag scale", ylabel="Blocked-refit wheel power (kW)")
    resample.legend(fontsize=8)
    save(fig, output, "identifiability_and_optimization")


def lateral_sensitivity(experiment: Path, output: Path) -> None:
    source = json.loads(
        (experiment / "development_lateral_sensitivity.json").read_bytes()
    )
    scenarios = pd.DataFrame(
        {"lap": lap, **row} for lap, results in source.items() for row in results
    )
    scenarios["supported"] = scenarios["fixed_split_utilization"].map(
        lambda value: value["samples"]
    )
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained", sharey=True)
    for ax, axis, name in zip(
        axes,
        ("closed_downforce_area_m2", "hypothetical_bank_deg", "curvature_window_m"),
        (
            "Closed DRS downforce area (m²)",
            "Hypothetical bank (deg)",
            "Curvature window (m)",
        ),
        strict=True,
    ):
        active = scenarios.dropna(subset=[axis])
        keys = [axis] + (
            ["friction_coefficient"] if axis == "closed_downforce_area_m2" else []
        )
        totals = (
            active.groupby(keys)[["fixed_split_exceeded", "supported"]]
            .sum()
            .reset_index()
        )
        totals["fraction"] = totals["fixed_split_exceeded"] / totals["supported"]
        if len(keys) == 2:
            for grip, group in totals.groupby("friction_coefficient"):
                ax.plot(
                    group[axis], 100 * group["fraction"], "o-", label=f"μ = {grip:.1f}"
                )
            ax.legend(fontsize=8)
        else:
            ax.plot(totals[axis], 100 * totals["fraction"], "o-", color="#007d8f")
        ax.set(xlabel=name)
    axes[0].set(ylabel="Supported corner samples above capacity (%)")
    save(fig, output, "development_lateral_sensitivity")


def residuals(
    samples: dict[str, pd.DataFrame], baseline: dict[str, pd.DataFrame], output: Path
) -> None:
    fig, axes = plt.subplots(
        2, 2, figsize=(9, 6), sharex=True, sharey=True, layout="constrained"
    )
    for row, split in enumerate(("development", "holdout")):
        for mode, label in enumerate(("DRS closed", "DRS open")):
            ax = axes[row, mode]
            count = 0
            for label_model, frame in (
                ("nominal", baseline[split]),
                ("selected", samples[split]),
            ):
                errors = frame.query("fit_eligible and drs_open == @mode")[
                    "drive_residual_mps2"
                ].dropna()
                if not errors.empty:
                    x = np.sort(errors.to_numpy())
                    count = len(x)
                    ax.step(
                        np.r_[x[0], x],
                        np.arange(len(x) + 1) / len(x),
                        where="post",
                        label=label_model.title(),
                        color=MODEL_COLORS[label_model],
                    )
            ax.axvline(0, ls=":", lw=1, color="#2a2a2a")
            if count == 0:
                ax.text(
                    0.5,
                    0.5,
                    "No eligible acceleration windows",
                    transform=ax.transAxes,
                    ha="center",
                )
            ax.set(
                title=f"{split.title()} · {label} · n={count}",
                ylabel="Cumulative fraction",
            )
            if row == 1:
                ax.set(xlabel="Model minus observed acceleration (m/s²)")
    axes[0, 0].legend(fontsize=8)
    save(fig, output, "development_and_holdout_residuals")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT.parent / "figures")
    args = parser.parse_args()
    freeze = json.loads((args.experiment / "freeze.json").read_bytes())
    selected = freeze["selected"]
    args.output.mkdir(parents=True, exist_ok=True)
    samples = {
        split: pd.read_csv(args.experiment / split / selected / "longitudinal.csv")
        for split in SPLITS
    }
    baseline = {
        split: pd.read_csv(args.experiment / split / "nominal" / "longitudinal.csv")
        for split in SPLITS
    }
    lap_overview(samples, args.output)
    air_mode_comparison(samples, baseline, args.output)
    speed_traces(args.experiment, selected, args.output)
    braking(samples, args.output)
    lateral(args.experiment, selected, args.output)
    sensitivity(args.experiment, args.output)
    lateral_sensitivity(args.experiment, args.output)
    residuals(samples, baseline, args.output)
    print(f"Rendered calibration figures under {args.output}")


if __name__ == "__main__":
    main()
