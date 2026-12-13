"""Plot the provisional Spa geometry and the evidence it uses."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from formularl.spa_track import DEFAULT_SPA_GEOMETRY, SpaTrack
from scripts.build_spa_simulation import FROZEN, INDEPENDENT

SOURCES = {
    "paint": ("September 2024 paint", "#176989"),
    "interpolation": ("Interpolated gap", "#5b9c84"),
    "nominal_transition": ("Transition to nominal width", "#d49740"),
    "nominal": ("12 m nominal width", "#a9a7a3"),
}
CONFLICT_COLOR = "#a43751"


def _save(figure, path: Path) -> None:
    figure.savefig(path, dpi=175, facecolor="white", bbox_inches="tight")
    plt.close(figure)


def _station_panels(track: SpaTrack, axes) -> None:
    interval = track.manifest["boundary_conflict"]["simulation_interval_m"]
    for ax in axes:
        ax.axvspan(
            interval[0] / 1000, interval[1] / 1000, color=CONFLICT_COLOR, alpha=0.13
        )
        ax.set_xlim(0, track.length_m / 1000)
        ax.grid(axis="y", alpha=0.2)


def _ribbon(
    track: SpaTrack,
    table: pd.DataFrame,
    left: np.ndarray,
    right: np.ndarray,
    output: Path,
) -> None:
    figure, (ax, width) = plt.subplots(
        2,
        1,
        figsize=(10, 8),
        gridspec_kw={"height_ratios": [4, 1]},
        layout="constrained",
    )
    center = table[["x_m", "y_m"]].to_numpy()
    offset = center[0]
    center, left, right = center - offset, left - offset, right - offset
    for edges in (left, right):
        ax.add_collection(
            LineCollection(
                np.stack((edges, np.roll(edges, -1, axis=0)), axis=1),
                colors=[SOURCES[value][1] for value in table.boundary_source],
                linewidths=1.6,
            )
        )
    ax.plot(*np.vstack((center, center[:1])).T, color="#303748", lw=0.5, alpha=0.6)
    ax.scatter(*center[0], s=22, color="#303748", zorder=3)
    ax.annotate(
        "Simulation seam", center[0], xytext=(12, 14), textcoords="offset points"
    )
    disputed = center[table.registration_conflict]
    ax.plot(*disputed.T, color=CONFLICT_COLOR, lw=3, zorder=3)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set(xlabel="Local X from seam (m)", ylabel="Local Y from seam (m)")
    ax.set_title("Provisional Spa road corridor", loc="left")
    ax.legend(
        handles=[
            Line2D([], [], color=color, lw=2, label=label)
            for label, color in (
                *SOURCES.values(),
                ("Unresolved registration", CONFLICT_COLOR),
            )
        ],
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        fontsize=8,
    )
    station = table.simulation_station_m.to_numpy() / 1000
    road_width = table.width_m.to_numpy()
    for source, (_, color) in SOURCES.items():
        width.plot(
            station,
            np.where(table.boundary_source.eq(source), road_width, np.nan),
            color=color,
        )
    width.set(xlabel="Simulation horizontal station (km)", ylabel="Width (m)")
    width.axhline(12, ls=":", lw=0.8, color="#7b7f82")
    _station_panels(track, (width,))
    _save(figure, output)


def _surface(track: SpaTrack, bank: SpaTrack, output: Path) -> None:
    stations = np.linspace(0, track.length_m, 5001)
    samples = [track.surface(float(s)) for s in stations]
    station_km = stations / 1000
    figure, axes = plt.subplots(
        5, 1, figsize=(11, 9.2), sharex=True, layout="constrained"
    )
    axes[0].plot(
        station_km, [sample.position[2] for sample in samples], color="#24364a"
    )
    axes[0].set(ylabel="Elevation (m)")
    axes[0].set_title("Spa surface in the telemetry-local datum", loc="left")
    axes[1].plot(
        station_km,
        100 * np.tan([sample.grade_rad for sample in samples]),
        color="#176989",
    )
    axes[1].set(ylabel="Grade (%)")
    axes[2].plot(
        station_km,
        [sample.frame.curvature_inv_m for sample in samples],
        color="#273f59",
    )
    axes[2].set(ylabel="Horizontal\ncurvature (1/m)")
    axes[3].plot(
        station_km,
        [
            sample.normal_curvature(sample.frame.tangent_x, sample.frame.tangent_y)
            for sample in samples
        ],
        color="#176989",
    )
    axes[3].set(ylabel="Vertical\ncurvature (1/m)")
    anomaly = track.simulation_station(1031.135) / 1000
    for ax in axes[1:4]:
        ax.axvline(anomaly, ls=":", color="#555555", lw=1)
    axes[2].annotate(
        "Telemetry acceleration investigation",
        (anomaly, 0.012),
        xytext=(7, 17),
        textcoords="offset points",
        fontsize=8,
    )
    angles = np.rad2deg([bank.surface(float(s)).bank_rad for s in stations])
    axes[4].plot(
        station_km, angles, color="#176989", label="Historical-informed sensitivity"
    )
    axes[4].axhline(0, color="#a6631f", lw=0.85, ls="--", label="Default zero bank")
    axes[4].set(ylabel="Bank (deg)", xlabel="Simulation horizontal station (km)")
    axes[4].legend(loc="upper center", ncols=2, fontsize=8)
    _station_panels(track, axes)
    _save(figure, output)


def _conflict(
    track: SpaTrack,
    table: pd.DataFrame,
    left: np.ndarray,
    right: np.ndarray,
    output: Path,
) -> None:
    frozen = pd.read_csv(FROZEN / "geometry_1m.csv")
    tangent = frozen[["unit_tangent_x", "unit_tangent_y"]].to_numpy()
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]
    frozen_xy = frozen[["x_m", "y_m"]].to_numpy()
    center = table[["x_m", "y_m"]].to_numpy()
    station = frozen.arc_3d_m.to_numpy()
    limits = track.manifest["boundary_conflict"]["frozen_reference_interval_m"]
    region = (station >= limits[0] - 50) & (station <= limits[1] + 35)
    cross = pd.read_csv(INDEPENDENT / "boundary_conflict/source_comparison.csv")
    historical = pd.read_csv(INDEPENDENT / "lidar/surface/geometry.csv")
    figure, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    along = station[region]
    model_left = np.sum((left - frozen_xy) * normal, axis=1)[region]
    model_right = np.sum((right - frozen_xy) * normal, axis=1)[region]
    lidar_supported = historical.surface_status.eq(
        "historical_local_surface"
    ).to_numpy()[region]
    ax.fill_between(
        along,
        historical.right_surface_support_m.to_numpy()[region],
        historical.left_surface_support_m.to_numpy()[region],
        where=lidar_supported,
        color="#6fa190",
        alpha=0.20,
        label="Historical LiDAR lateral support",
    )
    ax.fill_between(along, model_right, model_left, color="#176989", alpha=0.09)
    ax.plot(
        along, model_left, color="#176989", lw=1.0, label="Provisional corridor limits"
    )
    ax.plot(along, model_right, color="#176989", lw=1.0)
    ax.plot(
        along,
        np.sum((center - frozen_xy) * normal, axis=1)[region],
        color="#303748",
        lw=2.2,
        label="Provisional reference",
    )
    ax.plot(
        along,
        table.left_paint_offset_on_frozen_m.to_numpy()[region],
        color="#186b7c",
        marker=".",
        markevery=4,
        lw=0.0,
        label="September paint",
    )
    ax.plot(
        along,
        table.right_paint_offset_on_frozen_m.to_numpy()[region],
        color="#186b7c",
        marker=".",
        markevery=4,
        lw=0.0,
    )
    p = cross[cross.feature_id.str.endswith("/left")]
    ax.scatter(
        p.arc_3d_m,
        p.april_2022_asphalt_edge_offset_grid_m,
        marker="^",
        s=32,
        color="#ad6b29",
        label="April asphalt pick",
    )
    ax.scatter(
        p.arc_3d_m,
        p.visual_left_offset_m + p.picc_vob_minus_sept_lateral_m,
        marker="x",
        s=30,
        color="#526f37",
        label="PICC road edge",
    )
    ax.axhline(0, color="#555555", lw=0.9, ls="--", label="Frozen reference")
    ax.axvspan(
        *limits,
        color=CONFLICT_COLOR,
        alpha=0.12,
        label="Unresolved registration interval",
    )
    ax.set(
        xlabel="Frozen reference 3D station (m)",
        ylabel="Offset along frozen left normal (m)",
        xlim=(along[0], along[-1]),
    )
    ax.set_title("Corridor near the disputed late-middle-sector edge", loc="left")
    ax.legend(loc="lower left", fontsize=8, ncols=2)
    ax.grid(axis="y", alpha=0.16)
    _save(figure, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=DEFAULT_SPA_GEOMETRY)
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_SPA_GEOMETRY.parent / "figures"
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.switch_backend("Agg")
    track = SpaTrack.load(args.geometry)
    bank = SpaTrack.load(args.geometry, historical_bank=True)
    table = pd.read_csv(args.geometry.with_suffix(".stations.csv"))
    frames = [track.frame(s) for s in table.simulation_station_m]
    left = np.array([frame.left_boundary_xy for frame in frames])
    right = np.array([frame.right_boundary_xy for frame in frames])
    _ribbon(track, table, left, right, args.output_dir / "spa_geometry.png")
    _surface(track, bank, args.output_dir / "spa_surface.png")
    _conflict(
        track, table, left, right, args.output_dir / "spa_registration_conflict.png"
    )
    print(f"Saved three Spa geometry figures in {args.output_dir}.")


if __name__ == "__main__":
    main()
