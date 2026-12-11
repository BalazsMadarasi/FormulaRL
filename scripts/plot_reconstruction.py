"""Plot the frozen Spa reconstruction, cross-validation, and held-out evaluation."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from formularl.geometry import FloatArray
from formularl.periodic import wrap_arc
from formularl.reference_path import ReferencePath
from formularl.spline import differential_geometry

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / "outputs" / "reconstruction"
METRICS = (
    ("z_m", "Elevation (m)"),
    ("gradient_pct", "Grade (%)"),
    ("horizontal_curvature_inv_m", "Horizontal κ (m⁻¹)"),
    ("vertical_curvature_inv_m", "Vertical κ (m⁻¹)"),
)
REGION_LABELS = {
    "seam": "Periodic seam",
    "largest_gap": "Largest training gap",
    "known_anomaly": "Prior telemetry anomaly",
}
BASELINE_STYLES = {
    "native": ("Native VER spline", "#ba5725"),
    "mean_20": ("20 m driver average", "#249077"),
}
SELECTED_COLOR = "#174a89"


def _save(figure: plt.Figure, output: Path, filename: str) -> None:
    figure.savefig(output / filename, dpi=170)
    plt.close(figure)


def _plot_map(
    output: Path,
    reference: ReferencePath,
    table: pd.DataFrame,
    regions: dict[str, list[float]],
) -> None:
    figure = plt.figure(figsize=(11, 5), layout="constrained")
    map_ax = figure.add_subplot(1, 2, 1)
    spatial_ax = figure.add_subplot(1, 2, 2, projection="3d")
    x, y, z = np.vstack(
        (table[["x_m", "y_m", "z_m"]], table[["x_m", "y_m", "z_m"]].iloc[0])
    ).T
    map_ax.plot(x, y, lw=1.6, c=SELECTED_COLOR)
    map_ax.set(
        xlabel="Telemetry X (m)",
        ylabel="Telemetry Y (m)",
        title="Horizontal projection",
    )
    map_ax.set_aspect("equal", adjustable="box")
    markers = ("^", "s", "o")
    for (name, (center, _)), marker in zip(regions.items(), markers, strict=False):
        mx, my, _ = reference.curve(center)
        map_ax.scatter(
            mx, my, s=35, marker=marker, label=REGION_LABELS.get(name, name), zorder=3
        )
    if regions:
        map_ax.legend(loc="best", fontsize=8)
    spatial_ax.plot(x, y, z, lw=1.8, c=SELECTED_COLOR)
    bounds = [np.array([axis.min(), axis.max()]) for axis in (x, y, z)]
    for setter, (low, high) in zip(
        (spatial_ax.set_xlim, spatial_ax.set_ylim, spatial_ax.set_zlim),
        bounds,
        strict=True,
    ):
        padding = max((high - low) * 0.06, 1.0)
        setter(low - padding, high + padding)
    spatial_ax.set_box_aspect(
        [
            np.diff(limits)[0]
            for limits in (
                spatial_ax.get_xlim(),
                spatial_ax.get_ylim(),
                spatial_ax.get_zlim(),
            )
        ]
    )
    spatial_ax.set(
        xlabel="X (m)",
        ylabel="Y (m)",
        zlabel="Z (m)",
        title="3D path at equal physical scale",
    )
    spatial_ax.xaxis.set_major_locator(MaxNLocator(5))
    spatial_ax.yaxis.set_major_locator(MaxNLocator(6))
    spatial_ax.zaxis.set_major_locator(MaxNLocator(2, prune="both"))
    spatial_ax.tick_params(axis="z", labelsize=8, pad=2)
    spatial_ax.view_init(elev=27, azim=-55)
    figure.suptitle("Spa-Francorchamps telemetry reference")
    _save(figure, output, "reference_geometry.png")


def _geometry_at(reference: ReferencePath, q: FloatArray) -> dict[str, FloatArray]:
    curve = reference.curve
    q = wrap_arc(q, float(curve.x[-1]))
    return {"z_m": curve(q)[:, 2], **differential_geometry(curve(q, 1), curve(q, 2))}


def _plot_derivatives(
    output: Path,
    reference: ReferencePath,
    comparison: dict[str, ReferencePath],
    diagnostic_q: list[float],
) -> None:
    figure, axes = plt.subplots(
        4, 1, figsize=(11, 9), sharex=True, layout="constrained"
    )
    period = float(reference.curve.x[-1])
    # Include knots and analytically refined extrema in the dense mesh.
    q = np.unique(
        np.r_[
            np.linspace(0, period, int(np.ceil(period / 0.25)) + 1),
            reference.curve.x,
            *[path.curve.x for path in comparison.values()],
            diagnostic_q,
        ]
    )
    x = reference.arc.at_parameter(q) / 1000
    for name, baseline in comparison.items():
        label, color = BASELINE_STYLES[name]
        fields = _geometry_at(baseline, q)
        for ax, (field, _) in zip(axes, METRICS, strict=True):
            ax.plot(x, fields[field], color=color, label=label, lw=0.6, alpha=0.65)
    geometry = _geometry_at(reference, q)
    for ax, (field, label) in zip(axes, METRICS, strict=True):
        ax.plot(
            x, geometry[field], color=SELECTED_COLOR, label="Selected reference", lw=1.2
        )
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axes[0].legend(loc="best", ncols=len(comparison) + 1, fontsize=8)
    axes[-1].set_xlabel(
        "Selected fitted 3D arc length (km), curves aligned by reference parameter"
    )
    figure.suptitle("Elevation, grade and curvature across the lap")
    _save(figure, output, "derivative_comparison.png")


def _plot_regions(
    output: Path,
    reference: ReferencePath,
    comparison: dict[str, ReferencePath],
    regions: dict[str, list[float]],
) -> None:
    if not regions:
        return
    figure, axes = plt.subplots(
        3,
        len(regions),
        figsize=(4.0 * len(regions), 7),
        squeeze=False,
        sharex="col",
        layout="constrained",
    )
    for column, (name, (center, radius)) in enumerate(regions.items()):
        x = np.linspace(-radius, radius, max(41, int(np.ceil(2 * radius / 0.1)) + 1))
        axes[0, column].set_title(REGION_LABELS.get(name, name))
        for key, path in {**comparison, "selected": reference}.items():
            label, color = BASELINE_STYLES.get(
                key, ("Selected reference", SELECTED_COLOR)
            )
            values = _geometry_at(path, center + x)
            for row, (field, ylabel) in enumerate(METRICS[1:]):
                ax = axes[row, column]
                ax.plot(
                    x,
                    values[field],
                    color=color,
                    label=label,
                    lw=1.4 if key == "selected" else 0.9,
                )
                if column == 0:
                    ax.set_ylabel(ylabel)
                ax.grid(alpha=0.2)
        axes[-1, column].set_xlabel("Reference metres from region centre")
    axes[0, 0].legend(loc="best", fontsize=7)
    figure.suptitle(
        "Derivative behavior near the seam and sparse or flagged observations"
    )
    _save(figure, output, "regional_diagnostics.png")


def _plot_cross_validation(ax: plt.Axes, cv: pd.DataFrame, selected: str) -> None:
    x = "spatial_m_rmse"
    y = "vertical_curvature_inv_m_abs_max"
    families = {
        "native": "#ba5725",
        "mean": "#249077",
        "fixed": "#66717e",
        "iterative": "#7552a2",
    }
    usable = cv.loc[(cv[x] > 0) & (cv[y] > 0)]
    for family, rows in usable.groupby("family", sort=False):
        ax.scatter(
            rows[x],
            rows[y],
            color=families.get(family, "#66717e"),
            s=24,
            alpha=0.7,
            label=family.capitalize(),
        )
    pareto = usable.loc[usable["pareto"]]
    ax.scatter(
        pareto[x],
        pareto[y],
        facecolors="none",
        edgecolors="#35373a",
        s=48,
        linewidths=0.7,
        label="Three-metric Pareto front",
    )
    chosen = usable.loc[usable["candidate"].eq(selected)]
    ax.scatter(
        chosen[x],
        chosen[y],
        c=SELECTED_COLOR,
        marker="*",
        s=140,
        edgecolors="white",
        linewidths=0.45,
        label="Selected",
        zorder=5,
    )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Pooled omitted-driver 3D RMSE (m)",
        ylabel="Worst fold peak |vertical κ| (m⁻¹)",
        title="Reconstruction cross-validation",
    )
    ax.legend(loc="best", ncols=2, fontsize=7)


def _plot_validation(
    output: Path,
    reference: ReferencePath,
    cv: pd.DataFrame,
    residuals: pd.DataFrame,
    selected: str,
    regions: dict[str, list[float]],
) -> None:
    figure, axs = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    cv_ax, cdf_ax, along_ax, p95_ax = axs.flat
    _plot_cross_validation(cv_ax, cv, selected)
    styles = {**BASELINE_STYLES, selected: ("Selected reference", SELECTED_COLOR)}
    for name, (label, color) in styles.items():
        scores = (
            residuals.loc[residuals["candidate"].eq(name), "spatial_m"]
            .dropna()
            .sort_values()
            .to_numpy()
        )
        if scores.size:
            cdf_ax.step(
                scores,
                np.arange(1, len(scores) + 1) / len(scores),
                where="post",
                color=color,
                label=label,
            )
    cdf_ax.set(
        xlabel="3D positional residual (m)",
        ylabel="Fraction of matched observations",
        title="Held-out residual distribution",
    )
    cdf_ax.legend(loc="lower right", fontsize=8)

    chosen = residuals.loc[residuals["candidate"].eq(selected)].dropna(
        subset=["projected_q_m"]
    )
    if chosen.empty:
        raise ValueError(
            f"No successful held-out projections for selected candidate {selected}."
        )
    p95_fields = ["horizontal_m", "absolute_vertical_m", "spatial_m"]
    p95 = chosen.groupby("driver", sort=False)[p95_fields].quantile(0.95)
    period = float(reference.curve.x[-1])
    for center, radius in regions.values():
        bounds = wrap_arc([center - radius, center + radius], period)
        low, high = reference.arc.at_parameter(bounds) / 1000
        spans = (
            [(low, high)]
            if low < high
            else [(0, high), (low, reference.length_m / 1000)]
        )
        for start, end in spans:
            along_ax.axvspan(start, end, color="#7b838c", alpha=0.15)
    for i, ((driver, rows), color) in enumerate(
        zip(
            chosen.groupby("driver", sort=False),
            ("#305c9e", "#bf682c", "#705497"),
            strict=False,
        )
    ):
        x = reference.arc.at_parameter(rows["projected_q_m"].to_numpy()) / 1000
        along_ax.scatter(
            x, rows["spatial_m"], s=9, color=color, alpha=0.55, label=driver
        )
        p95_ax.bar(
            np.arange(3) + (i - (len(p95) - 1) / 2) * 0.22,
            p95.loc[driver],
            0.22,
            label=driver,
            color=color,
        )
    along_ax.set(
        xlabel="Selected fitted 3D arc length (km)",
        ylabel="3D positional residual (m)",
        title="Held-out discrepancies along the lap",
    )
    along_ax.legend(loc="best", ncols=3, fontsize=8)
    p95_ax.set(
        xticks=np.arange(3),
        xticklabels=["Horizontal", "Absolute vertical", "3D"],
        ylabel="95th percentile (m)",
        title="Held-out residuals by driver",
    )
    p95_ax.legend(loc="best", fontsize=8)
    for ax in axs.flat:
        ax.grid(alpha=0.2, axis="y")
    _save(figure, output, "validation_comparison.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", type=Path, default=ROOT / "final")
    parser.add_argument(
        "--cross-validation",
        type=Path,
        default=ROOT / "experiments" / "cross_validation.csv",
    )
    parser.add_argument("--output", type=Path, help="Figures default to FINAL/figures.")
    args = parser.parse_args()
    final = args.final
    output = args.output or final / "figures"
    manifest = json.loads((final / "manifest.json").read_bytes())
    selected = manifest["candidate"]["name"]
    reference = ReferencePath.load(final / "reference_path.json")
    comparison = {
        name: ReferencePath.load(final / "baselines" / f"{name}.json")
        for name in BASELINE_STYLES
        if name != selected
    }
    diagnostics = pd.read_csv(final / "geometry_diagnostics.csv")
    if "candidate" in diagnostics.columns:
        diagnostics = diagnostics.loc[
            diagnostics["candidate"].isin([selected, *comparison])
        ]
    extrema = [col for col in diagnostics if col.endswith("_abs_max_q_m")]
    diagnostic_q = diagnostics[extrema].stack().to_list()
    regions = manifest["regions_q_m"]
    output.mkdir(parents=True, exist_ok=True)
    _plot_map(output, reference, pd.read_csv(final / "geometry_1m.csv"), regions)
    _plot_derivatives(output, reference, comparison, diagnostic_q)
    _plot_regions(output, reference, comparison, regions)
    _plot_validation(
        output,
        reference,
        pd.read_csv(args.cross_validation),
        pd.read_csv(final / "held_out_residuals.csv"),
        selected,
        regions,
    )


if __name__ == "__main__":
    main()
