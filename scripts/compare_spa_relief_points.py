"""Verify sparse official SPW terrain and surface profiles in the registered frame."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.compare_spa_elevation import describe, fingerprint, plot_profile
from scripts.inspect_spa_ortho import CACHE, ROOT

DTM = "dtm_elevation_m_dng"
DSM = "dsm_elevation_m_dng"


def grade_intervals(same_line: pd.DataFrame, registered: pd.DataFrame) -> pd.DataFrame:
    xy = registered[["easting_m", "northing_m"]].to_numpy()
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    result = []
    for (name, offset), group in same_line.groupby(["section", "offset_left_m"]):
        group = group.sort_values("arc_3d_m")
        query = group["arc_3d_m"].to_numpy()
        runs = np.diff(np.interp(query, registered["arc_3d_m"], run))
        for i, length in enumerate(runs):
            previous, following = group.iloc[i], group.iloc[i + 1]
            row = {
                "section": name,
                "offset_left_m": offset,
                "start_arc_m": query[i],
                "end_arc_m": query[i + 1],
                "centre_arc_m": (query[i] + query[i + 1]) / 2,
                "run_grid_m": length,
                "historical_deck_candidate": bool(
                    previous["dtm_dsm_gap_le_0_30_m"]
                    and following["dtm_dsm_gap_le_0_30_m"]
                ),
            }
            for label, column in (("dtm", DTM), ("dsm", DSM), ("telemetry", "z_m")):
                row[f"{label}_secant_grade_pct"] = (
                    100 * (following[column] - previous[column]) / length
                )
            result.append(row)
    return pd.DataFrame(result)


def sample_crossfalls(table: pd.DataFrame, profiles: pd.DataFrame) -> pd.DataFrame:
    report = []
    for (section, station), group in table.groupby(["section", "arc_3d_m"]):
        if len(group) < 3:
            continue
        ordered = group.sort_values("offset_left_m")
        right, left = ordered.iloc[0], ordered.iloc[-1]
        separation = left["offset_left_m"] - right["offset_left_m"]
        supported = profiles.dropna(subset=["left_offset_m", "right_offset_m"])
        # A nearby supported station must have both offsets. Search the full
        # profile first to avoid extrapolating across unmeasured intervals.
        index = (profiles["arc_3d_m"] - station).abs().idxmin()
        paint_confirmed = index in supported.index and (
            ordered["offset_left_m"].min() > profiles.at[index, "right_offset_m"] + 0.6
            and ordered["offset_left_m"].max()
            < profiles.at[index, "left_offset_m"] - 0.6
        )
        report.append(
            {
                "section": section,
                "arc_3d_m": station,
                "baseline_m": separation,
                "dtm_cross_track_rise_m": left[DTM] - right[DTM],
                "dsm_cross_track_rise_m": left[DSM] - right[DSM],
                "dtm_cross_track_secant_pct": 100
                * (left[DTM] - right[DTM])
                / separation,
                "dsm_cross_track_secant_pct": 100
                * (left[DSM] - right[DSM])
                / separation,
                "endpoint_perturbation_sensitivity_pct_points": 100 * 0.24 / separation,
                "all_inside_september_paint_with_0_6m_margin": paint_confirmed,
                "all_dtm_dsm_gap_le_0_30_m": bool(
                    ordered["dtm_dsm_gap_le_0_30_m"].all()
                ),
                "valid_for_simulation_surface": False,
            }
        )
    return pd.DataFrame(report)


def compare(raw: Path, registered: Path, boundaries: Path, output: Path) -> None:
    table = pd.read_csv(raw)
    telemetry = pd.read_csv(registered)
    profiles = pd.read_csv(boundaries)
    table["z_m"] = np.where(
        table["offset_left_m"] == 0,
        np.interp(table["arc_3d_m"], telemetry["arc_3d_m"], telemetry["z_m"]),
        np.nan,
    )
    table["dsm_minus_dtm_m"] = table[DSM] - table[DTM]
    table["dtm_dsm_gap_le_0_30_m"] = table["dsm_minus_dtm_m"].abs() <= 0.3
    table["dtm_minus_telemetry_m"] = table[DTM] - table["z_m"]
    lap = table.loc[table["section"] == "lap"].sort_values("arc_3d_m").copy()
    fit_half = lap["arc_3d_m"] < 3500
    available = lap["dtm_dsm_gap_le_0_30_m"]
    offset = float(lap.loc[fit_half & available, "dtm_minus_telemetry_m"].median())
    if not np.isfinite(offset):
        raise ValueError(
            "No matching historical positions on the offset estimation half."
        )
    table["dtm_minus_shifted_telemetry_m"] = table["dtm_minus_telemetry_m"] - offset
    lap["dtm_minus_shifted_telemetry_m"] = lap["dtm_minus_telemetry_m"] - offset
    grades = grade_intervals(table[table["offset_left_m"].eq(0)], telemetry)
    cross = sample_crossfalls(table, profiles)
    anomalies = table.loc[table["section"].eq("eau_rouge")]
    summary = {
        "status": "sparse matched historical raster values under provisional geographic alignment",
        "horizontal_crs": "EPSG:3812",
        "vertical_datum": "DNG/Ostend EPSG:5710 for SPW only; telemetry datum unresolved",
        "local_lidar_dates": ["2022-02-28", "2022-03-03"],
        "inputs": {
            "registered": fingerprint(registered),
            "relief": fingerprint(raw),
            "boundaries": fingerprint(boundaries),
        },
        "samples": len(table),
        "dtm_dsm_gap_m": describe(table["dsm_minus_dtm_m"].to_numpy()),
        "lap_center_samples": len(lap),
        "sampled_lap_dtm_range_m": float(lap[DTM].max() - lap[DTM].min()),
        "telemetry_range_at_same_sparse_lap_samples_m": float(
            lap["z_m"].max() - lap["z_m"].min()
        ),
        "offset_dtm_minus_telemetry_fit_first_half_m": offset,
        "first_half_before_offset_m": describe(
            lap.loc[fit_half & available, "dtm_minus_telemetry_m"].to_numpy()
        ),
        "remaining_half_after_offset_m": describe(
            lap.loc[~fit_half & available, "dtm_minus_shifted_telemetry_m"].to_numpy()
        ),
        "lap_400_m_grade_error_pct_points": describe(
            (
                grades.loc[grades["section"].eq("lap"), "dtm_secant_grade_pct"]
                - grades.loc[grades["section"].eq("lap"), "telemetry_secant_grade_pct"]
            ).to_numpy()
        ),
        "anomaly_9_to_20_m_secant_grade_error_pct_points": describe(
            (
                grades.loc[grades["section"].eq("eau_rouge"), "dtm_secant_grade_pct"]
                - grades.loc[
                    grades["section"].eq("eau_rouge"), "telemetry_secant_grade_pct"
                ]
            ).to_numpy()
        ),
        "anomaly_dtm_minus_telemetry_m": describe(
            anomalies["dtm_minus_telemetry_m"].to_numpy()
        ),
        "cross_track_diagnostic_stations": len(cross),
        "cross_track_stations_with_both_paint_margin_and_dtm_dsm_agreement": int(
            (
                cross["all_inside_september_paint_with_0_6m_margin"]
                & cross["all_dtm_dsm_gap_le_0_30_m"]
            ).sum()
        ),
        "cross_track_uncertainty": (
            "Endpoint perturbation of 0.12 m each in opposite directions is a sensitivity scenario. "
            "The catalogue's absolute vertical specification is not a local differential uncertainty model. "
            "Kerbs, deck identity and historical alignment still need direct evidence."
        ),
    }

    output.mkdir(exist_ok=True, parents=True)
    table.to_csv(output / "comparison_points.csv", index=False)
    grades.to_csv(output / "secant_grades.csv", index=False)
    cross.to_csv(output / "cross_track_raster_contrasts.csv", index=False)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    # Keep the showpiece diagnostic on the sparse observations. Blank plot
    # intervals are unnecessary here since markers denote sampled positions.
    plot_table = lap.rename(
        columns={
            DTM: "historical_dtm_dng_m",
            "dtm_minus_shifted_telemetry_m": "demeaned_dtm_minus_telemetry_m",
        }
    )
    plot_profile(
        plot_table,
        summary,
        output / "profile.png",
        grade_table=grades[grades["section"].eq("lap")],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relief", type=Path, default=CACHE / "spw_relief_points.csv")
    parser.add_argument(
        "--registered",
        type=Path,
        default=ROOT / "registration/registered_reference.csv",
    )
    parser.add_argument(
        "--boundaries", type=Path, default=ROOT / "boundaries/cross_sections.csv"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "relief_points")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(
        Path("outputs/reconstruction/final").resolve()
    ):
        parser.error("Use an output directory outside the frozen artifact directory.")
    compare(args.relief, args.registered, args.boundaries, args.output)
    print(args.output / "summary.json")


if __name__ == "__main__":
    main()
