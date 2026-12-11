"""Fit historical DTM pavement patches within visually supported interior windows."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from formularl.spa_surface import fit_surface_plane, native_elevation_points
from scripts.compare_spa_elevation import describe, fingerprint, sample_grids
from scripts.inspect_spa_ortho import CACHE, ROOT, sample_rgb, section_frame

WINDOWS = Path("configs/spa_historical_pavement_windows.json")


def raster_verification(dtm: list[Path], points: Path) -> dict:
    official = pd.read_csv(points)
    xy = official[["easting_m", "northing_m"]].to_numpy()
    expected = official["dtm_elevation_m_dng"].to_numpy()
    direct = sample_grids(dtm, xy, nearest=True) - expected
    linear = sample_grids(dtm, xy) - expected
    direct_stats = describe(direct)
    if direct_stats["count"] < 35 or direct_stats["rmse"] > 0.10:
        raise ValueError(
            f"DTM archive does not agree with official service checks: {direct_stats}"
        )
    return {
        "official_service_checks": len(xy),
        "nearest_pixel_difference_m": direct_stats,
        "bilinear_difference_m": describe(linear),
    }


def calculate(
    registered: pd.DataFrame, config: dict, dtm: list[Path], images: list[Path]
) -> pd.DataFrame:
    rows = []
    shift = float(config["alignment_sensitivity_grid_m"])
    for window in config["surface_coverage"]:
        station = np.asarray(window["stations_m"], dtype=float)
        xy, left_axes = section_frame(registered, station)
        centres = xy + np.asarray(window["left_grid_m"])[:, None] * left_axes
        half = float(window["half_width_grid_m"])
        low, high = centres.min(axis=0) - 12, centres.max(axis=0) + 12
        pixels = native_elevation_points(dtm, (*low, *high))
        for s, centre, left in zip(station, centres, left_axes, strict=True):
            forward = np.array([left[1], -left[0]])
            basis = np.column_stack((forward, left))
            yx = (pixels[:, :2] - centre) @ basis
            test_uv = np.array(
                [[x, y] for x in (-7.5, 7.5) for y in (-half - shift, half + shift)]
            )
            if not np.isfinite(sample_rgb(images, centre + test_uv @ basis.T)).all():
                raise ValueError(
                    f"Historical imagery does not cover the fitting window at {s} m."
                )
            variants = []
            default = None
            for along, moving in ((5, 0), (3.5, 0), (7.5, 0), (5, -shift), (5, shift)):
                local = yx - [0, moving]
                use = (np.abs(local[:, 0]) <= along) & (np.abs(local[:, 1]) <= half)
                estimate = fit_surface_plane(np.c_[local[use], pixels[use, 2]])
                if along == 5 and moving == 0:
                    default = estimate
                if estimate is not None:
                    variants.append(estimate)

            row = {
                "section": window["section"],
                "arc_3d_m": s,
                "easting_m": centre[0],
                "northing_m": centre[1],
                "along_half_support_grid_m": 5.0,
                "cross_track_half_support_grid_m": half,
                "valid_for_simulation_surface": False,
            }
            if default is None or len(variants) != 5:
                row["status"] = "insufficient_DTM_support"
                rows.append(row)
                continue
            grade, crossfall = default.grade, default.crossfall
            normal = np.r_[-grade * forward - crossfall * left, 1]
            normal /= np.linalg.norm(normal)
            results = np.array([model.crossfall for model in variants])
            # Deliberately impose an opposite-sign 0.12 m perturbation on both
            # ends of the full baseline. It is not a DTM error covariance model.
            perturbation = 0.24 / (2 * half)
            floor = max(default.crossfall_block_se * 2, perturbation)
            row.update(
                status="evaluated_historical_raster_patch",
                historical_elevation_m_dng=default.elevation_m,
                along_grade_pct=100 * grade,
                across_grade_pct=100 * crossfall,
                along_grade_range_pct_points=100
                * float(np.ptp([item.grade for item in variants])),
                across_grade_min_variants_pct=100 * float(results.min()),
                across_grade_max_variants_pct=100 * float(results.max()),
                across_grade_two_se_pct_points=200 * default.crossfall_block_se,
                across_grade_endpoint_perturbation_pct_points=100 * perturbation,
                across_grade_sign_survives_sensitivity=(
                    results.min() > floor or results.max() < -floor
                ),
                bank_about_pitched_tangent_deg=np.degrees(
                    np.arctan2(crossfall, np.hypot(1, grade))
                ),
                historical_raster_normal_e=normal[0],
                historical_raster_normal_n=normal[1],
                historical_raster_normal_up=normal[2],
                source_cells=default.cells,
                source_pixel_centres=default.points,
                plane_rmse_m=default.plane_rmse_m,
            )
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registered",
        type=Path,
        default=ROOT / "registration/registered_reference.csv",
    )
    parser.add_argument("--windows", type=Path, default=WINDOWS)
    parser.add_argument(
        "--official-points", type=Path, default=CACHE / "spw_relief_points.csv"
    )
    parser.add_argument("--dtm", type=Path, nargs="+")
    parser.add_argument("--images", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=ROOT / "historical_surface")
    args = parser.parse_args()
    dtm = args.dtm or sorted(CACHE.glob("spw_dtm_*.tif"))
    images = args.images or sorted(CACHE.glob("orthophoto_2022_map_*.tif"))
    if not dtm or not images:
        parser.error("Provide the numeric DTM clips and historical RGB images.")
    if args.output.resolve().is_relative_to(
        Path("outputs/reconstruction/final").resolve()
    ):
        parser.error("Use an output directory outside the frozen artifact directory.")
    config = json.loads(args.windows.read_bytes())
    verification = raster_verification(dtm, args.official_points)
    table = calculate(pd.read_csv(args.registered), config, dtm, images)
    valid = table["status"].eq("evaluated_historical_raster_patch")
    measured = table.loc[valid]
    sign = measured["across_grade_sign_survives_sensitivity"]
    summary = {
        "status": "historical interior bare-earth DTM patches, simulation validity absent",
        "horizontal_crs": "EPSG:3812",
        "vertical_datum": "DNG/Ostend, EPSG:5710",
        "surface_epoch": config["surface_epoch"],
        "pavement_image_epoch": config["image_epoch"],
        "inputs": {
            "registered": fingerprint(args.registered),
            "windows": fingerprint(args.windows),
            "official_dtm_points": fingerprint(args.official_points),
            "dtm_tiles": [fingerprint(path) for path in dtm],
            "images": [fingerprint(path) for path in images],
        },
        "terrain_footprint_check": verification,
        "stations_attempted": len(table),
        "stations_with_historical_fit": int(valid.sum()),
        "stations_with_sign_stable_under_stated_sensitivity": int(sign.sum()),
        "plane_rmse_m": describe(measured["plane_rmse_m"].to_numpy()),
        "along_grade_pct": describe(measured["along_grade_pct"].to_numpy()),
        "crossfall_pct": describe(measured["across_grade_pct"].to_numpy()),
        "bank_about_pitched_tangent_deg": describe(
            measured["bank_about_pitched_tangent_deg"].to_numpy()
        ),
        "simulator_ready_arc_m": 0,
        "spatial_support": "Only the patches in the sample CSV. No extrapolation between stations or to road edges.",
        "limitations": [
            "The pavement image postdates the LiDAR flights. Confirm raw returns, deck and works epochs before physical use.",
            "Cells and plane perturbations describe stability, while the DTM is spatially correlated and smoothed.",
            "No full-strip covariance, independent repeat survey or event-date cross-sectional elevation is available.",
        ],
    }
    args.output.mkdir(exist_ok=True, parents=True)
    table.to_csv(args.output / "patches.csv", index=False)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(args.output / "summary.json")


if __name__ == "__main__":
    main()
