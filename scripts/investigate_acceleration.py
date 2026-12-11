"""Reproduce the frozen peak and assess its sensitivity to telemetry and geometry."""

import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.interpolate import PPoly

from formularl.geometry import FloatArray
from formularl.geospatial_registration import HorizontalTransform
from formularl.periodic import circular_delta, wrap_arc
from formularl.reconstruction_data import IDENTITY, load_reconstruction
from formularl.reconstruction_validation import (
    PROJECTION_RADIUS_M,
    _dataset_manifest,
    _load_asset,
    indicative_acceleration,
    prepare_training,
)
from formularl.reference_path import ReferencePath
from formularl.spline import arc_map, differential_geometry, project_local
from formularl.synchronization import integrate_speed

ACCELERATION = "indicative_spatial_normal_mps2"
HORIZONTAL = "horizontal_curvature_inv_m"
INCLINATION = "vertical_curvature_inv_m"
CAR_FIELDS = {"session_time_s", "speed_mps", "raw_date", "raw_speed_kmh"}
STANDARD_GRAVITY_MPS2 = 9.80665


def normal_geometry(
    reference: ReferencePath, q_m: FloatArray, speed_mps: float | FloatArray
) -> pd.DataFrame:
    """Resolve acceleration into heading and inclination components at curve points."""
    q_m = wrap_arc(q_m, reference.curve.x[-1])
    tangent = reference.curve(q_m, 1)
    second = reference.curve(q_m, 2)
    geometry = differential_geometry(tangent, second)
    cos_inclination = np.cos(np.radians(geometry["inclination_deg"]))
    speed_squared = np.square(speed_mps)
    heading_component = speed_squared * cos_inclination**2 * geometry[HORIZONTAL]
    inclination_component = speed_squared * geometry[INCLINATION]
    spatial_curvature = (
        np.linalg.norm(np.cross(tangent, second), axis=1)
        / geometry["tangent_magnitude"] ** 3
    )
    return pd.DataFrame(
        {
            "q_m": q_m,
            "arc_3d_m": reference.arc.at_parameter(q_m),
            "speed_mps": speed_mps,
            "inclination_deg": geometry["inclination_deg"],
            "gradient_pct": geometry["gradient_pct"],
            HORIZONTAL: geometry[HORIZONTAL],
            INCLINATION: geometry[INCLINATION],
            "spatial_curvature_inv_m": spatial_curvature,
            "heading_normal_mps2": heading_component,
            "inclination_normal_mps2": inclination_component,
            "spatial_normal_mps2": np.hypot(heading_component, inclination_component),
            "cross_product_normal_mps2": speed_squared * spatial_curvature,
        }
    )


def speed_brackets(car: pd.DataFrame, target_s: FloatArray) -> pd.DataFrame:
    """Describe the native samples behind a supported car-speed interpolation."""
    time = car["session_time_s"].to_numpy(float)
    speed = car["speed_mps"].to_numpy(float)
    if len(time) < 2 or not np.isfinite(time).all() or np.any(np.diff(time) < 0):
        raise ValueError("The prepared car data has no usable time axis.")
    right = np.clip(np.searchsorted(time, target_s, side="left"), 1, len(time) - 1)
    left = right - 1
    duplicate = car["session_time_s"].duplicated(keep=False).to_numpy()
    usable = (
        (target_s >= time[0])
        & (target_s <= time[-1])
        & ~duplicate[left]
        & ~duplicate[right]
        & np.isfinite(speed[left])
        & np.isfinite(speed[right])
        & (speed[left] >= 0)
        & (speed[right] >= 0)
    )
    return pd.DataFrame(
        {
            "target_session_time_s": target_s,
            "car_left_sample_index": np.where(usable, left, np.nan),
            "car_right_sample_index": np.where(usable, right, np.nan),
            "car_bracket_gap_s": np.where(usable, time[right] - time[left], np.nan),
            "car_left_speed_mps": np.where(usable, speed[left], np.nan),
            "car_right_speed_mps": np.where(usable, speed[right], np.nan),
            "car_nearest_speed_mps": np.where(
                usable,
                np.where(
                    target_s - time[left] <= time[right] - target_s,
                    speed[left],
                    speed[right],
                ),
                np.nan,
            ),
            "car_linear_speed_mps": np.where(
                usable, np.interp(target_s, time, speed), np.nan
            ),
        }
    )


def verify_asset(root: Path, manifest: dict, name: str) -> Path:
    path = root / name
    if sha256(path.read_bytes()).hexdigest() != manifest["artifacts_sha256"][name]:
        raise ValueError(f"Frozen artifact checksum mismatch for {name}.")
    return path


def chord_heading_change(xy: FloatArray) -> float:
    """Signed heading change between two oriented endpoint chords."""
    chords = xy[[1, 3]] - xy[[0, 2]]
    return float(np.arctan2(np.linalg.det(chords), chords[0] @ chords[1]))


def compare_osm_heading(
    folder: Path, reference: ReferencePath, q_m: float, reference_sha256: str
) -> tuple[pd.DataFrame, dict]:
    """Compare broad turning using the rigid fit that excluded the affected sector."""
    registration_bytes = (folder / "registration.json").read_bytes()
    report = json.loads(registration_bytes)
    if (
        report["reference_sha256"] != reference_sha256
        or report["horizontal_crs"] != "EPSG:3812"
    ):
        raise ValueError(
            "Registration does not identify this frozen reference and grid."
        )
    s_m = float(reference.arc.at_parameter(np.array([q_m]))[0])
    model = report["diagnostic_hypothesis"]
    block = next(
        item
        for item in report["hypotheses"][model]["validation_blocks"]
        if item["start_arc_3d_m"] <= s_m < item["end_arc_3d_m"]
    )
    transform = HorizontalTransform(**block["transform"])
    grid_xy = transform.apply(reference.curve(q_m)[:2])
    residuals = pd.read_csv(folder / "route_residuals.csv")
    sector = residuals.loc[
        residuals["hypothesis"].eq(model)
        & residuals["validation_block"].eq(block["block"])
    ]
    near = sector.loc[sector["arc_3d_m"].sub(s_m).abs().idxmin()]
    if near["validation_at_or_beyond_search_window"]:
        raise ValueError(
            "No local OSM station match inside the registration search window."
        )
    route_path = folder / "osm_route_vertices.csv"
    route = pd.read_csv(route_path)[["easting_m", "northing_m"]].to_numpy(float)
    route = np.vstack((route, route[0]))
    segments = np.diff(route, axis=0)
    length = np.linalg.norm(segments, axis=1)
    arc = np.r_[0.0, np.cumsum(length)]
    local_segments = np.abs(
        circular_delta(arc[:-1] + length / 2 - near["validation_route_arc_m"], arc[-1])
    ) <= (report["search_half_window_m"] + length / 2)
    fraction = np.clip(
        np.sum((grid_xy - route[:-1]) * segments, axis=1) / length**2, 0, 1
    )
    distance = np.linalg.norm(
        route[:-1] + fraction[:, None] * segments - grid_xy, axis=1
    )
    index = int(np.argmin(np.where(local_segments, distance, np.inf)))
    center = arc[index] + fraction[index] * length[index]

    planar = PPoly(
        reference.curve.c[..., :2], reference.curve.x, extrapolate="periodic"
    )
    horizontal = arc_map(planar)
    reference_center = horizontal.at_parameter(np.array([q_m]))[0]
    estimates = []
    for window in (20, 40, 60, 100):
        offsets = np.array(
            [-window / 2 - 5, -window / 2 + 5, window / 2 - 5, window / 2 + 5]
        )
        ref_q = horizontal.at_distance(
            wrap_arc(reference_center + offsets, horizontal.length_m)
        )
        ref_change = chord_heading_change(transform.apply(planar(ref_q)))
        for shift in (-2, 0, 2):
            target = wrap_arc(center + shift + offsets, arc[-1])
            xy = np.column_stack([np.interp(target, arc, axis) for axis in route.T])
            osm_change = chord_heading_change(xy)
            vertex_count = np.count_nonzero(
                np.abs(circular_delta(arc[:-1] - center - shift, arc[-1]))
                <= window / 2 + 5
            )
            estimates.append(
                {
                    "heading_center_separation_m": window,
                    "heading_chord_arc_m": 10,
                    "osm_center_shift_m": shift,
                    "osm_vertices_in_support": vertex_count,
                    "osm_heading_change_deg": np.degrees(osm_change),
                    "telemetry_heading_change_deg": np.degrees(ref_change),
                    "osm_mean_signed_curvature_inv_m": osm_change / window,
                    "telemetry_mean_signed_curvature_inv_m": ref_change / window,
                }
            )
    return pd.DataFrame(estimates), {
        "status": "different paths; finite-window heading comparison only",
        "registration_sha256": sha256(registration_bytes).hexdigest(),
        "osm_vertices_csv_sha256": sha256(route_path.read_bytes()).hexdigest(),
        "osm_source_sha256": report["route_source"]["file_sha256"],
        "osm_relation": report["route_source"]["relation"],
        "held_out_block": block["block"],
        "held_out_fitted_arc_m": [block["start_arc_3d_m"], block["end_arc_3d_m"]],
        "osm_center_arc_m": center,
        "matching_osm_segment_length_m": length[index],
        "reference_to_osm_distance_m": distance[index],
        "reference_easting_northing_m": grid_xy.tolist(),
    }


def compare_spw_relief(
    folder: Path, reference: ReferencePath
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Use sparse historical DEM identification samples for finite secants only."""
    provenance = json.loads((folder / "spw_relief_manifest.json").read_bytes())
    path = folder / "spw_relief_points.csv"
    source = provenance["files"][path.name]
    if sha256(path.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError("SPW relief points differ from the acquisition manifest.")
    samples = pd.read_csv(path).query("section == 'eau_rouge' and offset_left_m == 0")
    samples = samples.set_index("arc_3d_m", verify_integrity=True).sort_index()
    q_m = reference.arc.at_distance(samples.index.to_numpy(float))
    planar = PPoly(reference.curve.c[..., :2], reference.curve.x)
    samples["horizontal_arc_m"] = arc_map(planar).at_parameter(q_m)
    samples["frozen_telemetry_z_m"] = reference.curve(q_m)[:, 2]
    samples["dtm_minus_frozen_z_m"] = (
        samples["dtm_elevation_m_dng"] - samples["frozen_telemetry_z_m"]
    )
    samples["dsm_minus_dtm_m"] = (
        samples["dsm_elevation_m_dng"] - samples["dtm_elevation_m_dng"]
    )
    height_fields = [
        "dtm_elevation_m_dng",
        "dsm_elevation_m_dng",
        "frozen_telemetry_z_m",
    ]
    labels = ["dtm", "dsm", "frozen_telemetry"]
    pairs = (
        (980, 1020),
        (1000, 1020),
        (1020, 1031),
        (1020, 1040),
        (1020, 1060),
        (1031, 1040),
        (1040, 1060),
        (1040, 1080),
        (1060, 1100),
    )
    runs = {
        pair: float(
            samples.loc[pair[1], "horizontal_arc_m"]
            - samples.loc[pair[0], "horizontal_arc_m"]
        )
        for pair in pairs
    }
    grades = {
        (a, b): (
            samples.loc[b, height_fields] - samples.loc[a, height_fields]
        ).to_numpy(float)
        / runs[(a, b)]
        for a, b in pairs
    }
    secants = pd.DataFrame(
        [
            {
                "start_3d_arc_m": a,
                "end_3d_arc_m": b,
                **dict(zip(labels, 100 * grade, strict=True)),
            }
            for (a, b), grade in grades.items()
        ]
    ).rename(columns={label: f"{label}_secant_grade_pct" for label in labels})
    contrasts = []
    for before, after in (
        ((1000, 1020), (1040, 1060)),
        ((1020, 1031), (1031, 1040)),
        ((980, 1020), (1040, 1080)),
    ):
        separation = np.mean(after) - np.mean(before)
        value = (np.arctan(grades[after]) - np.arctan(grades[before])) / separation
        contrasts.append(
            {
                "earlier_start_3d_arc_m": before[0],
                "earlier_end_3d_arc_m": before[1],
                "later_start_3d_arc_m": after[0],
                "later_end_3d_arc_m": after[1],
                "secant_center_separation_3d_arc_m": separation,
                **{
                    f"{name}_inclination_contrast_inv_m": metric
                    for name, metric in zip(labels, value, strict=True)
                },
            }
        )
    # A one-pixel perturbation tests scale without assuming independent DEM errors.
    before, after = (1020, 1031), (1031, 1040)
    perturbation = float(source["catalogue_absolute_xy_and_z_accuracy_m"][1])
    shifts = np.array([-perturbation, perturbation])
    early = np.arctan(grades[before][0] + shifts / runs[before])
    late = np.arctan(grades[after][0] - shifts / runs[after])
    return {
        "spw_relief_local_samples": samples.reset_index(),
        "spw_relief_local_grades": secants,
        "spw_relief_local_inclination": pd.DataFrame(contrasts),
    }, {
        "source": source,
        "status": "sparse historical DTM/DSM secants sampled along provisional alignment",
        "narrow_dtm_central_elevation_perturbation_m": perturbation,
        "narrow_dtm_inclination_contrast_range_inv_m": sorted(
            ((late - early) / (np.mean(after) - np.mean(before))).tolist()
        ),
    }


def investigate(
    dataset: Path,
    frozen: Path,
    output: Path,
    registration: Path | None,
    relief: Path | None,
) -> None:
    manifest_path = frozen / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    reference = ReferencePath.load(
        verify_asset(frozen, manifest, "reference_path.json")
    )
    frames, provenance = load_reconstruction(dataset)
    if manifest["input_provenance"] != provenance:
        raise ValueError(
            "The prepared reconstruction inputs differ from the frozen fit."
        )
    training = prepare_training(frames)
    dataset_digest = provenance["dataset_manifest_sha256"]
    scores = indicative_acceleration(
        reference.curve, training, dataset, dataset_manifest_sha256=dataset_digest
    )
    saved = pd.read_csv(
        verify_asset(frozen, manifest, "indicative_acceleration.csv"),
        float_precision="round_trip",
    )
    pd.testing.assert_frame_equal(
        scores, saved, check_exact=False, rtol=1e-10, atol=1e-10
    )

    peak = scores.loc[scores[ACCELERATION].idxmax()]
    driver = peak["driver"]
    position = frames[driver].iloc[int(peak["sample_index"])]
    q_m = float(peak["projected_q_m"])
    speed = float(peak["reported_speed_mps"])
    geometry = normal_geometry(reference, np.array([q_m]), speed).iloc[0]
    np.testing.assert_allclose(
        [geometry["spatial_normal_mps2"], geometry["cross_product_normal_mps2"]],
        peak[ACCELERATION],
        rtol=1e-12,
    )
    s_m = float(geometry["arc_3d_m"])
    native = training.observations[
        [
            *IDENTITY,
            "raw_date",
            "session_time_s",
            "lap_time_s",
            "x_m",
            "y_m",
            "z_m",
            "interval_s",
            "chord_3d_m",
            "position_speed_mps",
            "matched_car_speed_mps",
            "signed_distance_residual_m",
            "residual_1s_m",
            "residual_2s_m",
            "flag_large_spatial_gap",
            "flag_severe_spatial_gap",
            "flag_position_speed_high",
            "flag_persistent_residual",
        ]
    ]
    nearby = scores.loc[scores["projected_q_m"].between(q_m - 90, q_m + 90)].merge(
        native, on=IDENTITY, validate="one_to_one"
    )
    nearby["arc_3d_m"] = reference.arc.at_parameter(nearby["projected_q_m"].to_numpy())
    nearby["distance_from_peak_m"] = nearby["arc_3d_m"] - s_m
    dataset_manifest = _dataset_manifest(dataset.resolve(), dataset_digest)
    cars = {
        entry["driver"]: _load_asset(
            dataset.resolve(), entry, "car", {*IDENTITY, *CAR_FIELDS}
        )
        for entry in dataset_manifest["laps"]
        if entry["split"] == "reconstruction"
    }
    nearby = pd.concat(
        [
            group.reset_index(drop=True).join(
                speed_brackets(cars[name], group["session_time_s"].to_numpy(float))
            )
            for name, group in nearby.groupby("driver")
        ],
        ignore_index=True,
    ).sort_values("arc_3d_m")
    np.testing.assert_allclose(
        nearby["car_linear_speed_mps"], nearby["reported_speed_mps"]
    )

    car = cars[driver]
    offsets = np.array(
        [-0.5, -0.25, -0.12, -0.08, -0.05, 0, 0.05, 0.08, 0.12, 0.25, 0.5]
    )
    target = float(position["session_time_s"]) + offsets
    speeds = speed_brackets(car, target).assign(car_clock_offset_s=offsets)
    speeds["car_240ms_mean_speed_mps"] = (
        integrate_speed(
            car["session_time_s"].to_numpy(),
            car["speed_mps"].to_numpy(),
            target - 0.12,
            target + 0.12,
        )
        / 0.24
    )
    zero_offset = speeds.loc[speeds["car_clock_offset_s"].eq(0)].iloc[0]
    scale = abs(float(geometry["spatial_curvature_inv_m"]))
    for method in ("linear", "nearest", "left", "right", "240ms_mean"):
        speeds[f"{method}_spatial_normal_mps2"] = (
            speeds[f"car_{method}_speed_mps"] ** 2 * scale
        )
    car_near = car.iloc[
        max(0, int(zero_offset["car_left_sample_index"]) - 2) : int(
            zero_offset["car_right_sample_index"]
        )
        + 3
    ]

    distance_offsets = np.array([-20, -10, -5, -2, -1, 0, 1, 2, 5, 10, 20], dtype=float)
    shifted_s = wrap_arc(s_m + distance_offsets, reference.length_m)
    spatial = normal_geometry(reference, reference.arc.at_distance(shifted_s), speed)
    spatial.insert(0, "arc_shift_m", distance_offsets)
    profile_offsets = np.linspace(-90, 90, 1801)
    profile_s = wrap_arc(s_m + profile_offsets, reference.length_m)
    profile = normal_geometry(reference, reference.arc.at_distance(profile_s), speed)
    profile.insert(0, "distance_from_peak_m", profile_offsets)

    comparison = []
    for name in manifest["frozen_models"].values():
        other = ReferencePath.load(verify_asset(frozen, manifest, name))
        expected = np.array([q_m])
        projection = project_local(
            other.curve, reference.curve(expected), expected, PROJECTION_RADIUS_M
        )
        valid = not (projection.boundary[0] or projection.ambiguous[0]) and np.isfinite(
            projection.q[0]
        )
        query = np.r_[expected, projection.q if valid else expected]
        estimates = normal_geometry(other, query, speed)
        estimates.insert(0, "model", name)
        estimates.insert(1, "correspondence", ["same_provisional_q", "nearest_xy"])
        estimates["xy_offset_m"] = np.linalg.norm(
            other.curve(estimates["q_m"].to_numpy())[:, :2] - reference.curve(q_m)[:2],
            axis=1,
        )
        if not valid:
            estimates.loc[1, estimates.select_dtypes(include="number").columns] = np.nan
        estimates["valid"] = [True, valid]
        comparison.append(estimates)

    window_rows = []
    for width in (10, 20, 40, 60):
        window = profile.loc[profile["distance_from_peak_m"].abs() <= width / 2]
        tangent = reference.curve(window["q_m"].to_numpy(), 1)
        heading = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
        cos_inclination = np.cos(np.radians(window["inclination_deg"]))
        horizontal_length = trapezoid(cos_inclination, x=window["distance_from_peak_m"])
        window_rows.append(
            {
                "window_3d_arc_m": width,
                "heading_change_deg": np.degrees(heading[-1] - heading[0]),
                "mean_heading_curvature_inv_m": (heading[-1] - heading[0])
                / horizontal_length,
                "mean_inclination_curvature_inv_m": np.radians(
                    window["inclination_deg"].iloc[-1]
                    - window["inclination_deg"].iloc[0]
                )
                / width,
            }
        )

    osm_table, osm_summary = (None, None)
    if registration is not None:
        osm_table, osm_summary = compare_osm_heading(
            registration,
            reference,
            q_m,
            manifest["artifacts_sha256"]["reference_path.json"],
        )
    relief_tables, relief_summary = ({}, None)
    if relief is not None:
        relief_tables, relief_summary = compare_spw_relief(relief, reference)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in {
        "nearby_native_samples": nearby,
        "nearby_peak_driver_car_samples": car_near,
        "speed_sensitivity": speeds,
        "spatial_sensitivity": spatial,
        "curvature_baselines": pd.concat(comparison, ignore_index=True),
        "curvature_windows": pd.DataFrame(window_rows),
        "frozen_profile_at_fixed_peak_speed": profile,
        **relief_tables,
    }.items():
        table.to_csv(output / f"{name}.csv", index=False)
    if osm_table is not None:
        osm_table.to_csv(output / "osm_heading_windows.csv", index=False)
    summary = {
        "reproduced_rows": len(scores),
        "frozen_manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
        "dataset_manifest_sha256": dataset_digest,
        "peak": {
            **peak.to_dict(),
            **geometry.to_dict(),
            "raw_position_date": position["raw_date"],
            "session_time_s": float(position["session_time_s"]),
            "lap_time_s": float(position["lap_time_s"]),
            "standard_gravities": float(peak[ACCELERATION]) / STANDARD_GRAVITY_MPS2,
        },
        "per_driver_max_mps2": scores.groupby("driver")[ACCELERATION].max().to_dict(),
        "osm_heading_comparison": osm_summary,
        "spw_relief_comparison": relief_summary,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"Reproduced {len(scores)} rows. Peak {peak[ACCELERATION]:.6f} m/s^2 at {q_m:.6f} reference m."
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("outputs/datasets"))
    parser.add_argument(
        "--frozen", type=Path, default=Path("outputs/reconstruction/final")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/reconstruction/acceleration_anomaly"),
    )
    parser.add_argument("--registration-dir", type=Path)
    parser.add_argument("--relief-dir", type=Path)
    args = parser.parse_args()
    investigate(
        args.dataset, args.frozen, args.output, args.registration_dir, args.relief_dir
    )
