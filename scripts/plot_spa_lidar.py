"""Render scientific diagnostics from the local Spa LiDAR reconstruction."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from scripts.inspect_spa_ortho import CACHE, ROOT, sample_rgb, section_frame

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

LIDAR = ROOT / "lidar"
STRIPS = Path("configs/spa_lidar_pavement_strips.json")
BLUE = "#126782"
ORANGE = "#be5427"
PURPLE = "#77539c"
GREY = "#787f84"


def save(fig, destination: Path) -> None:
    fig.savefig(destination, dpi=160, facecolor="white")
    plt.close(fig)


def draw_image(axis, registered, tiles, start, stop, cross_low, cross_high) -> None:
    station = np.arange(start, stop + 0.125, 0.25)
    cross = np.arange(cross_low, cross_high + 0.125, 0.25)
    xy, left = section_frame(registered, station)
    pixels = sample_rgb(tiles, xy[None] + cross[:, None, None] * left[None])
    axis.imshow(
        np.nan_to_num(pixels).astype(np.uint8),
        origin="lower",
        aspect="auto",
        extent=(start - 0.125, stop + 0.125, cross_low - 0.125, cross_high + 0.125),
    )
    axis.axhline(0, color="white", lw=0.8, ls="--", alpha=0.8)
    axis.set(xlim=(start, stop), ylim=(cross_low, cross_high))


def review_panels(registered, strips, points, april_tiles, output: Path) -> None:
    fig, axes = plt.subplots(
        len(strips), 2, figsize=(15, 11), layout="constrained", sharey=True
    )
    fig.suptitle("April 2022 racing-strip review and February–March LiDAR returns")
    arc = registered["arc_3d_m"].to_numpy()
    period = len(arc) * np.diff(arc).mean()
    classes = (
        (0, "SPW 0 · debris / unclassified", "#835caf"),
        (1, "SPW 1 · elevated objects", "#c83469"),
        (2, "SPW 2 · ground", "#949c9e"),
        (4, "SPW 4 · high vegetation", "#53812c"),
        (9, "SPW 9 · water", "#344ab0"),
        (10, "SPW 10 · bridge", ORANGE),
        (15, "SPW 15 · power line", "#b16418"),
    )
    for (image_axis, point_axis), section in zip(axes, strips, strict=True):
        anchors = np.asarray(section["anchors"], dtype=float)
        start, stop = anchors[[0, -1], 0].astype(int)
        draw_image(image_axis, registered, april_tiles, start, stop, -14, 14)
        sub = points["pavement_id"] == section["id"]
        s = points["arc_3d_m"][sub]
        s = np.where(s < start - 1, s + period, s)
        u = points["lateral_m"][sub]
        eligible = points["candidate"][sub]
        cls = points["classification"][sub]
        for value, label, color in classes:
            mask = (cls == value) & ~(eligible & (cls == 2))
            point_axis.scatter(s[mask], u[mask], s=3, c=color, alpha=0.7, label=label)
        fit = eligible & (cls == 2)
        point_axis.scatter(
            s[fit], u[fit], s=1.5, c=BLUE, alpha=0.4, label="Ground candidates"
        )
        for axis in (image_axis, point_axis):
            axis.plot(anchors[:, 0], anchors[:, 1:], c="#ffc94e", lw=1.2)
            axis.set(xlim=(start, stop), ylim=(-14, 14))
        image_axis.set_title(section["name"], loc="left")
        image_axis.set_ylabel("Left offset (m)")
        point_axis.axhline(0, ls="--", lw=0.7, c=GREY)
        point_axis.grid(alpha=0.18)
    axes[-1, 0].set_xlabel("Frozen reference station (m)")
    axes[-1, 1].set_xlabel("Frozen reference station (m)")
    handles, labels = axes[-1, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    save(fig, output / "pavement_evidence.png")


def profiles_plot(geometry, dtm, output: Path) -> None:
    s = geometry["arc_3d_m"]
    fig, axes = plt.subplots(4, 1, figsize=(13, 9.5), sharex=True, layout="constrained")
    fig.suptitle("Historical Spa road-surface measurements")
    axes[0].plot(
        s,
        dtm["historical_dtm_dng_m"],
        c="#a0a6a8",
        label="Historical DTM at reference XY",
    )
    axes[0].plot(
        s,
        geometry["elevation_m"],
        c=BLUE,
        label="LiDAR fit at supported lateral position",
    )
    axes[0].set_ylabel("Elevation (m DNG)")
    axes[0].legend(loc="upper right", frameon=False)
    axes[1].plot(
        s, dtm["dtm_grade_20m_pct"], c="#a0a6a8", label="DTM 20 m secant at reference"
    )
    axes[1].fill_between(
        s,
        geometry["grade_min_variants_pct"],
        geometry["grade_max_variants_pct"],
        color=BLUE,
        alpha=0.18,
    )
    axes[1].plot(s, geometry["grade_pct"], c=BLUE, label="LiDAR local grade")
    axes[1].set_ylabel("Grade (%)")
    axes[1].legend(loc="upper right", frameon=False)
    stable = geometry["crossfall_sign_stable"].astype(bool)
    axes[2].fill_between(
        s,
        geometry["crossfall_min_variants_pct"],
        geometry["crossfall_max_variants_pct"],
        color=BLUE,
        alpha=0.2,
        label="Scenario range",
    )
    axes[2].plot(s, geometry["crossfall_pct"], c=BLUE, label="LiDAR local crossfall")
    axes[2].scatter(
        s[stable],
        geometry.loc[stable, "crossfall_pct"],
        s=4,
        c="#296729",
        label="Sign stable in tested scenarios",
    )
    axes[2].set_ylabel("Left-positive crossfall (%)")
    axes[2].legend(loc="upper right", ncols=3, frameon=False)
    axes[3].plot(s, geometry["bank_deg"], c=PURPLE)
    axes[3].scatter(
        s[geometry["registration_sensitive"]],
        geometry.loc[geometry["registration_sensitive"], "bank_deg"],
        s=5,
        c=ORANGE,
        label="Registration-sensitive fit",
    )
    axes[3].legend(loc="upper right", frameon=False)
    axes[3].set(
        ylabel="Bank about tangent (°)",
        xlabel="Frozen reference station (m)",
        xlim=(0, len(s) * np.diff(s).mean()),
    )
    for axis in axes:
        axis.grid(alpha=0.22)
    save(fig, output / "historical_profiles.png")


def cross_sections(geometry, profiles, output: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    fig.suptitle(
        "Supported historical cross-sections · elevation relative to each local fit"
    )
    available = geometry.loc[geometry["elevation_m"].notna()].set_index("arc_3d_m")
    choices = ((1031, 1), (1350, 2), (3775, 3), (3935, 3), (4995, 4), (6930, 5))
    for axis, (target, pavement_id) in zip(axes.flat, choices, strict=True):
        pool = available.loc[available["pavement_id"] == pavement_id]
        if pool.empty:
            axis.set_title(f"{target:,} m neighborhood · no supported fit")
            continue
        at = pool.index[np.argmin(np.abs(pool.index - target))]
        row = pool.loc[at]
        section = profiles.loc[profiles["arc_3d_m"] == at]
        origin = row["elevation_m"]
        axis.plot(
            section["lateral_m"],
            section["elevation_m"] - origin,
            color=BLUE,
            lw=2,
            label="Local fit",
        )
        axis.errorbar(
            section["lateral_m"],
            section["along_adjusted_point_median_m"] - origin,
            yerr=section["along_adjusted_point_mad_m"],
            c=ORANGE,
            fmt=".",
            ms=5,
            lw=1,
            label="LiDAR median ± MAD",
        )
        axis.axvline(0, c=GREY, ls=":", lw=0.9, label="Reference offset")
        axis.set(
            xlabel="Left offset (m)",
            ylabel="Elevation difference (m)",
            title=f"{row['section']} · {at:,.0f} m",
        )
        axis.grid(alpha=0.22)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    save(fig, output / "historical_cross_sections.png")


def boundary_figures(registered, geometry, paint, cache: Path, output: Path) -> None:
    e, n = registered[["easting_m", "northing_m"]].to_numpy().T
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    for axis, label in zip(
        axes,
        ("Historical LiDAR surface", "September 2024 white-marking edges"),
        strict=True,
    ):
        axis.plot(e, n, c="#b9bec2", lw=1.1, label="Provisional telemetry reference")
        axis.set(
            title=label,
            xlabel="Lambert 2008 easting (m)",
            ylabel="Northing (m)",
            aspect="equal",
        )
        axis.ticklabel_format(useOffset=False, style="plain")
        axis.grid(alpha=0.17)
    axes[0].plot(
        geometry["easting_m"],
        geometry["northing_m"],
        c=BLUE,
        lw=2.2,
        label="Supported local fits",
    )
    for field, color, label in (
        ("left_offset_m", ORANGE, "Left marking"),
        ("right_offset_m", PURPLE, "Right marking"),
    ):
        xy, normal = section_frame(registered, paint["arc_3d_m"].to_numpy())
        border = xy + paint[field].to_numpy()[:, None] * normal
        axes[1].plot(*border.T, c=color, lw=1.8, label=label)
    for axis in axes:
        axis.legend(frameon=False, loc="upper right")
    save(fig, output / "surface_boundary_coverage.png")

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, layout="constrained")
    fig.suptitle("Disputed corridor · provisional alignment near 4,970–5,018 m")
    s = geometry["arc_3d_m"]
    for axis, year, paths in zip(
        axes[:2],
        ("18 April 2022", "1 September 2024"),
        (
            sorted(cache.glob("orthophoto_2022_map_*.tif")),
            sorted(cache.glob("orthophoto_2024_map_*.tif")),
        ),
        strict=True,
    ):
        draw_image(axis, registered, paths, 4940, 5030, -15, 7)
        axis.set(title=year, ylabel="Left offset (m)")
    for field in ("april_left_asphalt_edge_m", "april_right_asphalt_edge_m"):
        axes[0].plot(s, geometry[field], c="#ffc94e", lw=1.3)
    for field in ("left_offset_m", "right_offset_m"):
        axes[1].plot(paint["arc_3d_m"], paint[field], c="#ffc94e", lw=1.3)
    axes[2].fill_between(
        s,
        geometry["right_surface_support_m"],
        geometry["left_surface_support_m"],
        color=BLUE,
        alpha=0.3,
        label="Historical LiDAR lateral support",
    )
    axes[2].plot(s, geometry["fit_lateral_m"], c=BLUE, label="Local fit position")
    axes[2].axhline(0, ls="--", c=GREY, label="Provisional telemetry reference")
    axes[2].legend(frameon=False, ncols=3)
    axes[2].set(
        xlabel="Frozen reference station (m)",
        ylabel="Left offset (m)",
        xlim=(4940, 5030),
        ylim=(-15, 7),
    )
    save(fig, output / "disputed_corridor.png")


def anomaly_plot(data: pd.DataFrame, output: Path) -> None:
    s = data["arc_3d_m"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout="constrained")
    fig.suptitle("Eau Rouge · historical surface near the telemetry curvature peak")
    axes[0].plot(
        s,
        data["lidar_minus_dtm_at_reference_m"],
        color=BLUE,
        label="LiDAR minus historical DTM",
    )
    axes[0].plot(
        s,
        data["lidar_minus_shifted_telemetry_m"],
        color=ORANGE,
        label="LiDAR minus telemetry with prior offset",
    )
    axes[0].set_ylabel("Elevation difference (m)")
    for source, label, color in (
        ("lidar", "LiDAR", BLUE),
        ("dtm", "DTM", GREY),
        ("telemetry", "Telemetry", ORANGE),
    ):
        axes[1].plot(s, data[f"{source}_grade_20m_pct"], color=color, label=label)
        axes[2].plot(
            s, 1e3 * data[f"{source}_inclination_change_20m_rad_per_m"], color=color
        )
    axes[1].set_ylabel("20 m secant grade (%)")
    axes[2].set(
        ylabel="Inclination change (mrad/m)",
        xlabel="Frozen reference station (m)",
    )
    for axis in axes:
        axis.axvline(1031.135399, color=PURPLE, lw=0.8, ls="--")
        axis.grid(alpha=0.2)
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False, ncols=3)
    save(fig, output / "eau_rouge_comparison.png")


def surface_3d(geometry, profiles, output: Path) -> None:
    grouped = {s: values for s, values in profiles.groupby("arc_3d_m", sort=False)}
    e0, n0 = geometry[["reference_easting_m", "reference_northing_m"]].min().to_numpy()
    cells = []
    for a, b in pairwise(geometry.itertuples(index=False)):
        if (
            a.pavement_id != b.pavement_id
            or a.arc_3d_m not in grouped
            or b.arc_3d_m not in grouped
        ):
            continue
        pa, pb = grouped[a.arc_3d_m], grouped[b.arc_3d_m]
        low = max(pa["lateral_m"].min(), pb["lateral_m"].min())
        high = min(pa["lateral_m"].max(), pb["lateral_m"].max())
        if high <= low:
            continue
        u = np.linspace(low, high, 7)
        edges = []
        for row, profile in ((a, pa), (b, pb)):
            norm = np.hypot(row.unit_tangent_east, row.unit_tangent_north)
            edges.append(
                np.column_stack(
                    (
                        row.reference_easting_m
                        - e0
                        - u * row.unit_tangent_north / norm,
                        row.reference_northing_m
                        - n0
                        + u * row.unit_tangent_east / norm,
                        np.interp(u, profile["lateral_m"], profile["elevation_m"]),
                    )
                )
            )
        for i in range(len(u) - 1):
            cells.append([edges[0][i], edges[0][i + 1], edges[1][i + 1], edges[1][i]])
    if not cells:
        raise ValueError("No adjacent supported cross-sections for the 3D overview.")
    xyz = np.asarray(cells)
    fig, axis = plt.subplots(
        figsize=(11, 8), layout="constrained", subplot_kw={"projection": "3d"}
    )
    heights = xyz[:, :, 2].mean(axis=1)
    scale = Normalize(heights.min(), heights.max())
    colors = plt.get_cmap("viridis")
    collection = Poly3DCollection(xyz, facecolors=colors(scale(heights)), linewidths=0)
    axis.add_collection3d(collection)
    axis.auto_scale_xyz(*xyz.reshape(-1, 3).T)
    axis.set_box_aspect((1.0, 1.4, 0.40))
    axis.view_init(elev=38, azim=-67)
    axis.set(
        title="Historical LiDAR surface · adjacent supported cross-sections only\nDisplay uses vertical exaggeration",
        xlabel=f"Easting + {e0:,.0f} m",
        ylabel=f"Northing + {n0:,.0f} m",
        zlabel="Height (m DNG)",
    )
    fig.colorbar(
        plt.cm.ScalarMappable(scale, colors),
        ax=axis,
        shrink=0.62,
        label="Elevation (m DNG)",
    )
    save(fig, output / "historical_surface_3d.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lidar", type=Path, default=LIDAR)
    parser.add_argument(
        "--reference", type=Path, default=ROOT / "registration/registered_reference.csv"
    )
    parser.add_argument(
        "--dtm-profile", type=Path, default=ROOT / "elevation/profile.csv"
    )
    parser.add_argument("--strips", type=Path, default=STRIPS)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    registered = pd.read_csv(args.reference)
    strips = json.loads(args.strips.read_bytes())["sections"]
    geometry = pd.read_csv(args.lidar / "surface/geometry.csv")
    profiles = pd.read_csv(args.lidar / "surface/profiles.csv")
    paint = pd.read_csv(args.lidar / "september_boundaries/cross_sections.csv")
    dtm = pd.read_csv(args.dtm_profile)
    output = args.output or args.lidar / "figures"
    output.mkdir(exist_ok=True, parents=True)
    with np.load(args.lidar / "reviewed_returns.npz") as points:
        review_panels(
            registered,
            strips,
            {
                key: points[key]
                for key in (
                    "arc_3d_m",
                    "lateral_m",
                    "pavement_id",
                    "candidate",
                    "classification",
                )
            },
            sorted(args.cache.glob("orthophoto_2022_map_*.tif")),
            output,
        )
    profiles_plot(geometry, dtm, output)
    cross_sections(geometry, profiles, output)
    boundary_figures(registered, geometry, paint, args.cache, output)
    anomaly_plot(
        pd.read_csv(args.lidar / "validation/anomaly_historical_surface.csv"), output
    )
    surface_3d(geometry, profiles, output)
    print(output)


if __name__ == "__main__":
    main()
