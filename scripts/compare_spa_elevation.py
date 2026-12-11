"""Compare provisional Spa alignment against historical SPW terrain and surface."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from formularl.spa_surface import (
    affine_coordinates,
    periodic_secant_grade,
    sample_elevation_grid,
)

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path("outputs/independent/spa")


def describe(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    if not len(finite):
        return {"count": 0}
    return {
        "count": len(finite),
        "median": float(np.median(finite)),
        "rmse": float(np.sqrt(np.mean(finite**2))),
        "p95_absolute": float(np.quantile(np.abs(finite), 0.95)),
        "min": float(finite.min()),
        "max": float(finite.max()),
    }


def periodic_ranges(arc: np.ndarray, mask: np.ndarray, step: float) -> list:
    changes = np.diff(np.r_[False, mask, False].astype(int))
    return [
        [float(arc[start]), float(arc[finish - 1] + step)]
        for start, finish in zip(
            np.flatnonzero(changes == 1), np.flatnonzero(changes == -1), strict=True
        )
    ]


def fingerprint(path: Path) -> dict:
    with path.open("rb") as file:
        return {"file": path.name, "sha256": file_digest(file, "sha256").hexdigest()}


def sample_grids(
    paths: list[Path], xy: np.ndarray, *, nearest: bool = False
) -> np.ndarray:
    heights = np.full(xy.shape[:-1], np.nan)
    for path in paths:
        missing = ~np.isfinite(heights)
        if missing.any():
            heights[missing] = sample_elevation_grid(path, xy[missing], nearest=nearest)
    if nearest or len(paths) < 2 or np.isfinite(heights).all():
        return heights
    # A bilinear footprint can straddle contiguous tiles. Only combine true
    # neighbouring native centres on grids with identical pixel alignment.
    import rasterio

    transforms = []
    for path in paths:
        with rasterio.open(path) as source:
            transforms.append(source.transform)
    first = transforms[0]
    for transform in transforms[1:]:
        shift = np.asarray(affine_coordinates(~first, transform.c, transform.f))
        if not (
            np.allclose(shift, np.round(shift), atol=1e-7, rtol=0)
            and (transform.a, transform.b, transform.d, transform.e)
            == (first.a, first.b, first.d, first.e)
        ):
            return heights
    missing = ~np.isfinite(heights)
    points = xy[missing]
    col, row = affine_coordinates(~first, points[:, 0], points[:, 1])
    col, row = col - 0.5, row - 0.5
    c, r = np.floor(col), np.floor(row)
    dc, dr = col - c, row - r
    columns = c[:, None] + [0.5, 1.5, 0.5, 1.5]
    rows = r[:, None] + [0.5, 0.5, 1.5, 1.5]
    east, north = affine_coordinates(first, columns, rows)
    values = sample_grids(paths, np.stack((east, north), axis=-1), nearest=True)
    weights = np.c_[(1 - dc) * (1 - dr), dc * (1 - dr), (1 - dc) * dr, dc * dr]
    heights[missing] = np.sum(values * weights, axis=1)
    return heights


def compare(
    registered: Path,
    dtm: list[Path],
    dsm: list[Path],
    search_m: float,
    deck_gap_m: float,
) -> tuple[pd.DataFrame, dict]:
    path = pd.read_csv(registered)
    xy = path[["easting_m", "northing_m"]].to_numpy(float)
    arc = path["arc_3d_m"].to_numpy(float)
    z = path["z_m"].to_numpy(float)
    if len(arc) < 120 or not np.isfinite(np.c_[xy, arc, z]).all():
        raise ValueError("Expected finite registered dense samples of a closed lap.")
    step = float(np.diff(arc).mean())
    if not np.allclose(np.diff(arc), step, rtol=0, atol=1e-5) or not 0 < step <= 2:
        raise ValueError("Expected uniformly spaced registered arc stations up to 2 m.")

    segments = np.roll(xy, -1, axis=0) - xy
    heading = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
    unit = heading / np.linalg.norm(heading, axis=1)[:, None]
    left = np.column_stack((-unit[:, 1], unit[:, 0]))
    offsets = np.array([0, -search_m / 2, search_m / 2, -search_m, search_m])
    swath = xy[:, None, :] + offsets[None, :, None] * left[:, None, :]
    terrain = sample_grids(dtm, swath)
    surface = sample_grids(dsm, swath)
    available = np.isfinite(terrain[:, 0])
    gap = surface[:, 0] - terrain[:, 0]
    agreement = available & (np.abs(gap) <= deck_gap_m)
    swath_agrees = np.all(np.abs(surface - terrain) <= deck_gap_m, axis=1)
    support = agreement if dsm else available
    swath_support = swath_agrees if dsm else np.isfinite(terrain).all(axis=1)
    z_window_relief = np.where(swath_support, np.ptp(terrain, axis=1), np.nan)

    difference = terrain[:, 0] - z
    # Estimate the offset on the first half, then report transfer to the second.
    fit_half = arc < (arc[-1] + step) / 2
    fit = difference[support & fit_half]
    offset = float(np.median(fit)) if len(fit) else np.nan
    residual = np.where(support, difference - offset, np.nan)
    table = path[["arc_3d_m", "easting_m", "northing_m", "z_m"]].copy()
    table["historical_dtm_dng_m"] = terrain[:, 0]
    table["historical_dsm_dng_m"] = surface[:, 0]
    table["dsm_minus_dtm_m"] = gap
    table["dem_available"] = available
    table["comparison_support"] = support
    if dsm:
        table["dtm_dsm_agreement"] = agreement
        table["swath_dtm_dsm_agreement"] = swath_agrees
    table["swath_dtm_relief_m"] = z_window_relief
    table["offset_estimation_half"] = fit_half
    table["demeaned_dtm_minus_telemetry_m"] = residual

    horizontal_run = np.linalg.norm(segments, axis=1)
    scale_results = {}
    for window in (20, 50, 100):
        half = round(window / (2 * step))
        terrain_grade = periodic_secant_grade(
            terrain[:, 0], horizontal_run, support, half
        )
        reference_grade = periodic_secant_grade(z, horizontal_run, support, half)
        table[f"dtm_grade_{window}m_pct"] = terrain_grade
        table[f"reference_grade_{window}m_pct"] = reference_grade
        grade_error = terrain_grade - reference_grade
        # Compare widely supported inclination changes. This is a finite
        # contrast at the stated scale, not a local second derivative.
        contrast = {}
        for key, grade in (("dtm", terrain_grade), ("reference", reference_grade)):
            angle = np.arctan(grade / 100)
            contrast[key] = (np.roll(angle, -half) - np.roll(angle, half)) / (
                2 * half * step
            )
            table[f"{key}_inclination_contrast_{window}m_rad_per_sta_m"] = contrast[key]
        scale_results[str(window)] = {
            "grade_residual_pct_points": describe(grade_error),
            "inclination_contrast_residual_rad_per_sta_m": describe(
                contrast["dtm"] - contrast["reference"]
            ),
        }

    reference_on_support = z[support]
    terrain_on_support = terrain[support, 0]
    summary = {
        "status": "historical raster comparison under provisional horizontal alignment",
        "horizontal_crs": "EPSG:3812",
        "spw_elevation": "published DNG/Ostend, EPSG:5710; 2021–2022 campaign",
        "telemetry_elevation": "original local metres, datum and measurement point unknown",
        "inputs": {
            "registration": fingerprint(registered),
            "dtm": [fingerprint(path) for path in dtm],
            "dsm": [fingerprint(path) for path in dsm],
        },
        "station_spacing_m": step,
        "absolute_dem_agreement_threshold_m": deck_gap_m if dsm else None,
        "cross_track_sensitivity_offsets_grid_m": offsets.tolist(),
        "station_count": len(arc),
        "dem_available_count": int(available.sum()),
        "dem_agreement_count": int(agreement.sum()) if dsm else None,
        "swath_supported_count": int(swath_support.sum()),
        "comparison_mask": "DTM/DSM gap screen"
        if dsm
        else "DTM coverage, deck unresolved",
        "unavailable_or_disagreeing_station_ranges_m": periodic_ranges(
            arc, ~support, step
        ),
        "offset_dtm_minus_telemetry_fit_first_half_m": offset if len(fit) else None,
        "offset_split_arc_m": (arc[-1] + step) / 2,
        "first_half_difference_m": describe(fit),
        "residual_m": describe(residual),
        "second_half_residual_m": describe(residual[~fit_half]),
        "horizontal_sensitivity_swath_relief_m": describe(z_window_relief),
        "reference_full_range_m": float(np.ptp(z)),
        "reference_range_on_support_m": (
            float(np.ptp(reference_on_support)) if support.any() else None
        ),
        "dtm_range_on_support_m": (
            float(np.ptp(terrain_on_support)) if support.any() else None
        ),
        "window_comparison": scale_results,
        "limitations": [
            "DTM and DSM share the same LiDAR campaign. Agreement screens obvious obstructions.",
            "Agreement alone does not establish road deck identity or absolute accuracy.",
            "Swath relief measures cross-track sensitivity rather than a probabilistic uncertainty.",
            "Scales describe smoothed grade and inclination change, not point curvature.",
        ],
    }
    return table, summary


def plot_profile(
    table: pd.DataFrame,
    summary: dict,
    output: Path,
    *,
    grade_table: pd.DataFrame | None = None,
) -> None:
    s = table["arc_3d_m"] / 1000
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True, layout="constrained")
    style = {"marker": ".", "linestyle": "none"} if grade_table is not None else {}
    axes[0].plot(
        s, table["historical_dtm_dng_m"], label="SPW historical DTM", lw=1.2, **style
    )
    offset = summary["offset_dtm_minus_telemetry_fit_first_half_m"]
    if offset is not None:
        axes[0].plot(
            s,
            table["z_m"] + offset,
            label="Telemetry + first-half offset",
            lw=0.8,
            **style,
        )
    axes[0].set_ylabel("Elevation (m)")
    axes[0].legend()
    axes[1].plot(s, table["demeaned_dtm_minus_telemetry_m"], lw=0.8, **style)
    axes[1].axhline(0, color="0.5", lw=0.5)
    axes[1].set_ylabel("Residual (m)")
    if grade_table is None:
        axes[2].plot(s, table["dtm_grade_50m_pct"], label="SPW DTM", lw=1.2)
        axes[2].plot(s, table["reference_grade_50m_pct"], label="Telemetry", lw=0.8)
        axes[2].set_ylabel("50 m grade (%)")
    else:
        centres = grade_table["centre_arc_m"] / 1000
        axes[2].plot(centres, grade_table["dtm_secant_grade_pct"], ".", label="SPW DTM")
        axes[2].plot(
            centres, grade_table["telemetry_secant_grade_pct"], "x", label="Telemetry"
        )
        axes[2].set_ylabel("400 m secant grade (%)")
    axes[2].set_xlabel("Frozen telemetry station (km)")
    axes[2].legend()
    for ax in axes:
        ax.axvline(summary.get("offset_split_arc_m", 3500) / 1000, color="0.7", ls="--")
        ax.grid(alpha=0.2)
    fig.savefig(output, dpi=135)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registered",
        type=Path,
        default=ROOT / "registration/registered_reference.csv",
    )
    parser.add_argument("--dtm", type=Path, nargs="+", required=True)
    parser.add_argument("--dsm", type=Path, nargs="+", default=[])
    parser.add_argument("--output", type=Path, default=ROOT / "elevation")
    parser.add_argument("--search-m", type=float, default=4.0)
    parser.add_argument("--deck-gap-m", type=float, default=0.5)
    args = parser.parse_args()
    if (
        not np.isfinite([args.search_m, args.deck_gap_m]).all()
        or min(args.search_m, args.deck_gap_m) <= 0
    ):
        parser.error("Cross-track search and deck gap must be finite and positive.")
    output = args.output.resolve()
    if output.is_relative_to(Path("outputs/reconstruction/final").resolve()):
        parser.error("Use an output directory outside the frozen artifact directory.")
    table, summary = compare(
        args.registered, args.dtm, args.dsm, args.search_m, args.deck_gap_m
    )
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "profile.csv", index=False)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    plot_profile(table, summary, output / "profile.png")
    print(output / "summary.json")


if __name__ == "__main__":
    main()
