"""Audit the measured left edge near 5 km against alignment and source hypotheses."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from scipy.optimize import linprog
from shapely import LineString

from formularl.boundary_geometry import BoundarySection, evaluate_cross_sections
from formularl.geospatial_registration import HorizontalTransform
from formularl.reconstruction_data import load_reconstruction
from scripts.compare_spa_elevation import describe, fingerprint
from scripts.inspect_spa_ortho import CACHE, ROOT, section_frame

CONFLICT = "late_middle_sector_exit"


def timing_line_check(
    reference: pd.DataFrame, transform: HorizontalTransform, dataset: Path
) -> dict:
    """Compare possible stripe identities with native wrapped lap endpoints."""
    # Manually read the two transverse stripes from the September RGB strip
    # at stations 6920–7120 m. The racing direction crosses the earlier stripe first.
    stations = np.array([6931.8, 6932.2, 7053.8, 7054.2])
    origins, left = section_frame(reference, stations)
    points = origins + np.array([-4.4, 10.1, -7.5, 7.3])[:, None] * left
    stripe_tangent = points[1] - points[0]
    forward = np.array([stripe_tangent[1], -stripe_tangent[0]])
    forward /= np.linalg.norm(forward)
    manifest = json.loads((dataset / "manifest.json").read_bytes())
    frames, provenance = load_reconstruction(dataset)
    residuals = []
    for item in manifest["laps"]:
        driver = item["driver"]
        if item["split"] != "reconstruction":
            continue
        prepared = frames[driver].loc[frames[driver]["within_recorded_lap"]]
        first, last = prepared.iloc[0], prepared.iloc[-1]
        after = float(first["lap_time_s"])
        before = float(item["lap_time_s"] - last["lap_time_s"])
        if not (0 <= after <= 0.6 and 0 <= before <= 0.6 and after + before > 0):
            raise ValueError(
                f"{driver} position endpoints do not bracket a short lap seam."
            )
        columns = ["x_m", "y_m"]
        local = (
            after * last[columns].to_numpy(dtype=float)
            + before * first[columns].to_numpy(dtype=float)
        ) / (after + before)
        estimate = transform.apply(local)
        residuals.append(
            {
                "driver": driver,
                "lap": item["lap_number"],
                "first_sample_after_lap_start_s": after,
                "last_sample_before_lap_end_s": before,
                "timing_seam_distance_downstream_from_earlier_stripe_m": float(
                    (estimate - points[0]) @ forward
                ),
            }
        )
    return {
        "status": "stripe pair supports a start/control identification hypothesis; timing discrepancy prevents using it as a fit control",
        "source": "FIA July 2024 circuit map and SPW September 2024 orthophoto",
        "stripe_stations_m_unwrapped": [6932.0, 7054.0],
        "approximate_stripe_distance_along_reference_m": 122.0,
        "official_start_line_offset_from_race_distance_m": 124.0,
        "dataset_manifest_sha256": provenance["dataset_manifest_sha256"],
        "wrapped_timing_estimates": residuals,
        "limitations": "Single straight, approximate stripe identities, native lap endpoint sampling and unknown relation between reported timing and geolocation clocks.",
    }


def audit(
    registration: Path,
    archived: Path,
    boundaries: Path,
    picc: Path,
    historical: Path,
    dataset: Path,
) -> tuple[pd.DataFrame, dict]:
    reference = pd.read_csv(registration / "registered_reference.csv")
    current_fit = json.loads((registration / "registration.json").read_bytes())
    historic_fit = json.loads((archived / "registration.json").read_bytes())
    anchors = pd.read_csv(boundaries / "anchors.csv")
    chosen = anchors.loc[anchors["feature_id"].str.startswith(f"{CONFLICT}/")].copy()
    source = json.loads(picc.read_bytes())
    identities = {
        feature["attributes"]["OBJECTID"]: feature
        for feature in source["features"]
        if feature["attributes"]["NATUR_CODE"] == "VOB"
    }
    active_ids = chosen["picc_VOB_nearest_objectid"].unique()
    lines = {
        number: shapely.union_all(
            [
                LineString(np.asarray(vertices)[:, :2])
                for vertices in identities[number]["geometry"]["paths"]
            ]
        )
        for number in active_ids
    }
    picc_offset = []
    _, left = section_frame(reference, chosen["arc_3d_m"].to_numpy())
    for row, direction in zip(chosen.itertuples(), left, strict=True):
        point = shapely.Point(row.easting_m, row.northing_m)
        edge = shapely.shortest_line(point, lines[row.picc_VOB_nearest_objectid])
        delta = np.diff(np.asarray(edge.coords), axis=0)[0]
        picc_offset.append(float(delta @ direction))
    chosen["picc_vob_minus_sept_lateral_m"] = picc_offset
    historical_picks = json.loads(historical.read_bytes())[
        "boundary_check_visible_asphalt_edge_offsets"
    ]
    historical_picks = {s: [left, right] for s, left, right in historical_picks}
    chosen["april_2022_asphalt_edge_offset_grid_m"] = [
        historical_picks[row.arc_3d_m][row.feature_id.endswith("/right")]
        for row in chosen.itertuples()
    ]
    chosen["april_2022_minus_september_2024_grid_m"] = (
        chosen["april_2022_asphalt_edge_offset_grid_m"] - chosen["visual_left_offset_m"]
    )
    sections = []
    for fid, group in chosen.groupby("feature_id"):
        side = "left" if fid.endswith("/left") else "right"
        sections.append(
            BoundarySection(
                fid,
                side,
                float(group["arc_3d_m"].min()),
                float(group["arc_3d_m"].max()),
                group[["easting_m", "northing_m"]].to_numpy(),
            )
        )

    arc = reference["arc_3d_m"].to_numpy()
    period = float(np.diff(arc).mean() * len(arc))
    subset = (arc >= 4971) & (arc <= 5017)
    map_xy = reference.loc[subset, ["easting_m", "northing_m"]].to_numpy()
    map_tangent = reference.loc[
        subset, ["unit_tangent_east", "unit_tangent_north"]
    ].to_numpy()
    current = HorizontalTransform(**current_fit["diagnostic_transform"])
    local_xy = current.inverse(map_xy)
    local_tangent = map_tangent @ current.matrix / current.scale**2
    tests = {
        "current_proper_rigid": current,
        "july_snapshot_proper_rigid": HorizontalTransform(
            **historic_fit["diagnostic_transform"]
        ),
        "current_proper_similarity": HorizontalTransform(
            **current_fit["hypotheses"]["proper_similarity"]["transform"]
        ),
    }
    tests.update(
        (
            f"current_leave_block_{record['block']}_out",
            HorizontalTransform(**record["transform"]),
        )
        for record in current_fit["hypotheses"]["proper_rigid"]["validation_blocks"]
    )
    by_alignment = {}
    for name, transform in tests.items():
        mapped = transform.apply(local_xy)
        hits = evaluate_cross_sections(
            mapped,
            transform.vectors(local_tangent),
            arc[subset],
            sections,
            period_m=period,
            max_offset_m=20.0,
        )
        clearance = np.array([hit.left.offset_m for hit in hits])
        by_alignment[name] = {
            "left_clearance_m": describe(clearance),
            "outside_by_more_than_0_6m": int(np.sum(clearance < -0.6)),
            "maximum_xy_change_from_current_rigid_m": float(
                np.max(np.linalg.norm(mapped - map_xy, axis=1))
            ),
        }

    measured = pd.read_csv(boundaries / "cross_sections.csv").dropna(
        subset=["left_offset_m", "right_offset_m"]
    )
    _, normal = section_frame(reference, measured["arc_3d_m"].to_numpy())
    # Feasibility in fixed section normals. The L-infinity norm finds a small
    # translation counterfactual only. No correction is applied or exported.
    coefficients = np.r_[normal, -normal]
    bound = np.r_[measured["left_offset_m"], -measured["right_offset_m"]] + 0.6
    fixed_normal_fit = linprog(
        [0, 0, 1],
        A_ub=np.r_[
            np.c_[coefficients, np.zeros(len(coefficients))],
            [[1, 0, -1], [-1, 0, -1], [0, 1, -1], [0, -1, -1]],
        ],
        b_ub=np.r_[bound, np.zeros(4)],
        bounds=[(None, None), (None, None), (0, None)],
        method="highs",
    )
    relevant = chosen.loc[
        chosen["feature_id"].str.endswith("/left") & chosen["arc_3d_m"].ge(4970)
    ]
    summary = {
        "status": "independent corridor check, physical point registration unresolved",
        "horizontal_crs": "EPSG:3812",
        "test_station_m": [4971, 5017],
        "source_epoch": {
            "historical_image": "2022-04-18",
            "latest_image": "2024-09-01",
            "picc_survey_epoch": None,
        },
        "alignment_hypotheses_at_fixed_september_geometry": by_alignment,
        "hypothetical_translation_could_fit_all_picks_with_0_6m_allowance": bool(
            fixed_normal_fit.success
        ),
        "minimum_hypothetical_translation_max_component_grid_m": float(
            fixed_normal_fit.fun
        )
        if fixed_normal_fit.success
        else None,
        "disputed_left_edge": {
            "brightness_peak_minus_manual_m": describe(
                relevant["brightest_neutral_minus_pick_m"].to_numpy()
            ),
            "picc_road_edge_minus_september_white_line_signed_m": describe(
                relevant["picc_vob_minus_sept_lateral_m"].to_numpy()
            ),
            "april_asphalt_edge_minus_september_white_line_signed_m": describe(
                relevant["april_2022_minus_september_2024_grid_m"].to_numpy()
            ),
        },
        "timing_line_hypothesis": timing_line_check(reference, current, dataset),
        "picc_road_edges": [identities[number]["attributes"] for number in active_ids],
        "limitations": [
            "The RGB, PICC and historical checks corroborate the corridor edge location. Their vintages do not independently establish the qualifying-day paint.",
            "Cloud shadow, kerb blending, map datum operation and noncoincident physical features are not captured by a single pixel-size error.",
            "The provisional map alignment and the different lateral paths of each driver remain confounded without surveyed controls or time-matched georeferenced vehicle imagery.",
        ],
        "inputs": {
            "current_registration": fingerprint(registration / "registration.json"),
            "historical_registration": fingerprint(archived / "registration.json"),
            "paint_anchors": fingerprint(boundaries / "anchors.csv"),
            "picc_road_lines": fingerprint(picc),
            "historical_ortho_picks": fingerprint(historical),
        },
    }
    return chosen, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, default=ROOT / "registration")
    parser.add_argument(
        "--archive-registration", type=Path, default=ROOT / "registration_osm_2024"
    )
    parser.add_argument("--boundaries", type=Path, default=ROOT / "boundaries")
    parser.add_argument("--picc", type=Path, default=CACHE / "picc_road_lines.json")
    parser.add_argument(
        "--historical-picks",
        type=Path,
        default=Path("configs/spa_historical_pavement_windows.json"),
    )
    parser.add_argument("--dataset", type=Path, default=Path("outputs/datasets"))
    parser.add_argument("--output", type=Path, default=ROOT / "boundary_conflict")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(
        Path("outputs/reconstruction/final").resolve()
    ):
        parser.error("Use an output directory outside the frozen artifact directory.")
    table, summary = audit(
        args.registration,
        args.archive_registration,
        args.boundaries,
        args.picc,
        args.historical_picks,
        args.dataset,
    )
    args.output.mkdir(exist_ok=True, parents=True)
    table.to_csv(args.output / "source_comparison.csv", index=False)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(args.output / "summary.json")


if __name__ == "__main__":
    main()
