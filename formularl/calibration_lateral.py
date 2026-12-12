"""Window-supported native trajectory and inverse force-envelope diagnostics."""

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO
from math import hypot, sqrt
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from formularl.geometry import ArcLengths, FloatArray, align_to_reference, arc_lengths
from formularl.synchronization import (
    RECOVERY_WINDOWS_S,
    integrate_speed,
    persistent_residual,
    position_window_distance,
)
from formularl.vehicle_dynamics import MIN_DYNAMIC_SPEED_MPS
from formularl.vehicle_forces import (
    STANDARD_GRAVITY_M_S2,
    RoadPlane,
    VehicleParameters,
    aerodynamics,
    drive_force,
    normal_loads,
    tyre_peak_force,
)

if TYPE_CHECKING:
    from formularl.calibration_data import CalibrationLap

GEOMETRY_WINDOWS_M = (70, 100, 140, 180)
MAX_BRACKET_S = 0.60
MAX_POSITION_CHORD_M = 48.0
CLOCK_PERTURBATION_S = 0.12
ANOMALY_STATION_M = 1031.0
ANOMALY_REGION_RADIUS_M = 90.0
MIN_CORNERING_G = 0.7
STEADY_ACCELERATION_MPS2 = 2.0
MAX_CURVATURE_SPREAD_G = 0.9
MAX_RELATIVE_CURVATURE_SPREAD = 0.35


@dataclass(frozen=True)
class ReferenceGeometry:
    xyz: FloatArray
    arc: ArcLengths
    sha256: str


def load_reference_geometry(path: Path) -> ReferenceGeometry:
    """Use the frozen Spa sample only for station and windowed comparisons."""
    if path.is_dir():
        path /= "geometry_1m.csv"
    manifest = json.loads(path.with_name("manifest.json").read_bytes())
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != manifest["artifacts_sha256"][path.name]:
        raise ValueError("Frozen reference geometry checksum mismatch.")
    frame = pd.read_csv(BytesIO(raw), float_precision="round_trip")
    xyz = frame[["x_m", "y_m", "z_m"]].to_numpy(dtype=float)
    # Close the sampled path for the existing progress-controlled projector.
    xyz = np.vstack((xyz, xyz[0]))
    return ReferenceGeometry(xyz, arc_lengths(xyz), digest)


def _bracket(
    time: FloatArray, query: FloatArray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find complete local clock brackets, including exact supported knots."""
    if len(time) < 2 or not np.isfinite(time).all() or (np.diff(time) <= 0).any():
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, empty
    right = np.searchsorted(time, query).clip(0, len(time) - 1)
    left = np.where(time[right] == query, right, np.maximum(0, right - 1))
    rows = np.flatnonzero(
        (query >= time[0])
        & (query <= time[-1])
        & (time[right] - time[left] <= MAX_BRACKET_S)
    )
    return rows, left[rows], right[rows]


def _sample(
    time: FloatArray, values: FloatArray, query: FloatArray, *, discrete: bool = False
) -> FloatArray:
    """Interpolate continuous values or require a discrete channel to agree."""
    rows, left, right = _bracket(time, query)
    result = np.full(len(query), np.nan)
    before, after = values[left], values[right]
    good = np.isfinite(before) & np.isfinite(after)
    if discrete:
        good &= before == after
    rows, left, right = rows[good], left[good], right[good]
    interval = time[right] - time[left]
    fraction = np.divide(
        query[rows] - time[left],
        interval,
        out=np.zeros(len(rows)),
        where=interval > 0,
    )
    result[rows] = values[left] + fraction * (values[right] - values[left])
    return result


def _time_window_supported(
    time: FloatArray, bad_segment: np.ndarray, start: FloatArray, end: FloatArray
) -> np.ndarray:
    """Require both boundaries and all intervening native intervals."""
    supported = np.zeros(len(start), dtype=bool)
    if len(time) < 2 or not np.isfinite(time).all() or (np.diff(time) <= 0).any():
        return supported
    rows = np.flatnonzero((start >= time[0]) & (end <= time[-1]))
    first = np.searchsorted(time, start[rows], side="right") - 1
    last = np.searchsorted(time, end[rows], side="left")
    bad_prefix = np.r_[0, np.cumsum(bad_segment)]
    supported[rows] = bad_prefix[first] == bad_prefix[last]
    return supported


def _recovery_residuals(
    time: FloatArray,
    spatial_segments: FloatArray,
    bad_position_segment: np.ndarray,
    car_time: FloatArray,
    car_speed: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    position_distance = np.r_[0.0, np.cumsum(np.nan_to_num(spatial_segments))]
    car_interval = np.diff(car_time)
    invalid_speed = ~np.isfinite(car_speed) | (car_speed < 0)
    bad_car = (car_interval > MAX_BRACKET_S) | invalid_speed[:-1] | invalid_speed[1:]
    residuals = []
    for width in RECOVERY_WINDOWS_S:
        start, end = time - width / 2.0, time + width / 2.0
        good = _time_window_supported(time, bad_position_segment, start, end)
        good &= _time_window_supported(car_time, bad_car, start, end)
        errors = np.full(len(time), np.nan)
        errors[good] = position_window_distance(
            time, position_distance, start[good], end[good]
        ) - integrate_speed(car_time, car_speed, start[good], end[good])
        residuals.append(errors)
    return residuals[0], residuals[1]


def _fit_geometry(
    progress: FloatArray,
    xyz: FloatArray,
    centers: FloatArray,
    width_m: float,
    bad_segment: np.ndarray,
) -> tuple[FloatArray, FloatArray]:
    """Differentiate a quadratic fit of native XYZ against local XY arc."""
    curvature = np.full(len(centers), np.nan)
    grade = np.full(len(centers), np.nan)
    radius = width_m / 2
    left = np.searchsorted(progress, centers - radius)
    right = np.searchsorted(progress, centers + radius, side="right")
    bad_prefix = np.r_[0, np.cumsum(bad_segment)]
    for i, (start, end) in enumerate(zip(left, right, strict=True)):
        if end - start < 5 or bad_prefix[end - 1] != bad_prefix[start]:
            continue
        u = (progress[start:end] - centers[i]) / radius
        if u[0] > -0.5 or u[-1] < 0.5 or min(sum(u < 0), sum(u > 0)) < 2:
            continue
        coordinates = xyz[start:end] - xyz[(start + end) // 2]
        design = np.column_stack((np.ones(len(u)), u, u**2))
        # Trapezoidal weights give approximately equal support per metre.
        distance = np.diff(u)
        weights = np.sqrt((np.r_[0.0, distance] + np.r_[distance, 0.0]) / 2.0)
        fit, _, rank, _ = np.linalg.lstsq(
            design * weights[:, None], coordinates * weights[:, None], rcond=None
        )
        x, y, z = fit[1]
        dx, dy = 2 * fit[2, :2]
        tangent = hypot(x, y)
        if rank == 3 and tangent > radius / 2:
            curvature[i] = (x * dy - y * dx) / tangent**3
            grade[i] = np.arctan2(z, tangent)
    return curvature, grade


def analyze_lap_geometry(
    lap: "CalibrationLap", reference_geometry: ReferenceGeometry | None
) -> pd.DataFrame:
    """Use measured per-lap position for derivatives and reported speed for demand."""
    position, car = lap.position, lap.car
    time = position["session_time_s"].to_numpy(dtype=float)
    xyz = position[["x_m", "y_m", "z_m"]].to_numpy(dtype=float)
    arc = arc_lengths(xyz)
    raw_status = position.get("raw_status", pd.Series(pd.NA, index=position.index))
    on_track = raw_status.eq("OnTrack").fillna(False).to_numpy(dtype=bool)
    unknown_status = raw_status.isna().to_numpy()
    position_status_allowed = on_track | unknown_status
    elapsed = np.diff(time)
    bad_position_segment = (
        ~np.isfinite(elapsed)
        | (elapsed <= 0.0)
        | (elapsed > MAX_BRACKET_S)
        | ~np.isfinite(arc.horizontal_segments)
        | (arc.horizontal_segments < 0.25)
        | (arc.spatial_segments > MAX_POSITION_CHORD_M)
        | ~position_status_allowed[:-1]
        | ~position_status_allowed[1:]
    )
    # Finite local blocks after an invalid chord keep their own valid support.
    progress = np.r_[0.0, np.cumsum(np.nan_to_num(arc.horizontal_segments))]
    curvature = np.full((len(time), len(GEOMETRY_WINDOWS_M)), np.nan)
    grade = np.full_like(curvature, np.nan)
    ref_curvature = np.full_like(curvature, np.nan)
    ref_grade = np.full_like(curvature, np.nan)
    ref_station = np.full(len(time), np.nan)
    ref_xy_error = np.full(len(time), np.nan)
    ref_z_error = np.full(len(time), np.nan)
    ref_progress = np.full(len(time), np.nan)
    alignment_status = np.full(len(time), "reference unavailable", dtype="U32")
    anomaly = np.zeros(len(time), dtype=bool)
    if reference_geometry is not None:
        reference = reference_geometry
        alignment = align_to_reference(reference.xyz, reference.arc, xyz, arc)
        alignment_status = alignment.status
        ref_station = np.where(alignment.matched, alignment.reference_arc, np.nan)
        ref_xy_error = np.where(alignment.matched, alignment.horizontal_error, np.nan)
        ref_z_error = np.where(alignment.matched, alignment.vertical_error, np.nan)
        ref_progress = np.interp(
            ref_station,
            reference.arc.cumulative_3d,
            reference.arc.cumulative_horizontal,
        )
        # An unmatched row uses lap fraction only to widen the exclusion guard.
        fallback_station = (
            progress / max(progress[-1], 1.0) * reference.arc.cumulative_3d[-1]
        )
        anomaly = np.where(
            alignment.matched,
            np.abs(ref_station - ANOMALY_STATION_M) <= ANOMALY_REGION_RADIUS_M,
            np.abs(fallback_station - ANOMALY_STATION_M)
            <= ANOMALY_REGION_RADIUS_M + 60.0,
        )
    for i, width in enumerate(GEOMETRY_WINDOWS_M):
        curvature[:, i], grade[:, i] = _fit_geometry(
            progress, xyz, progress, width, bad_position_segment
        )
        if reference_geometry is not None:
            reference = reference_geometry
            ref_curvature[:, i], ref_grade[:, i] = _fit_geometry(
                reference.arc.cumulative_horizontal,
                reference.xyz,
                ref_progress,
                width,
                np.zeros(len(reference.xyz) - 1, dtype=bool),
            )

    car_time = car["session_time_s"].to_numpy(dtype=float)
    car_speed = car["speed_mps"].to_numpy(dtype=float)
    speed = _sample(car_time, car_speed, time)
    speed_early = _sample(car_time, car_speed, time - CLOCK_PERTURBATION_S)
    speed_late = _sample(car_time, car_speed, time + CLOCK_PERTURBATION_S)
    acceleration = _sample(
        car_time, car["acceleration_mps2"].to_numpy(dtype=float), time
    )
    drs = _sample(
        car_time,
        car["drs_open"].to_numpy(dtype=float, na_value=np.nan),
        time,
        discrete=True,
    )
    brake = _sample(
        car_time,
        car["brake"].to_numpy(dtype=float, na_value=np.nan),
        time,
        discrete=True,
    )
    distance_error_1s, distance_error_2s = _recovery_residuals(
        time, arc.spatial_segments, bad_position_segment, car_time, car_speed
    )
    sync_residual = persistent_residual(distance_error_1s, distance_error_2s)

    supported_windows = np.isfinite(curvature).sum(axis=1)
    i = np.isfinite(curvature).argmax(axis=1)
    row = np.arange(len(position))
    central_k = curvature[row, i]
    central_grade = grade[row, i]
    lateral = speed**2 * np.cos(central_grade) ** 2 * central_k
    lateral_window = (speed[:, None] * np.cos(grade)) ** 2 * curvature
    lateral_low = np.min(
        lateral_window, axis=1, where=np.isfinite(lateral_window), initial=np.inf
    )
    lateral_high = np.max(
        lateral_window, axis=1, where=np.isfinite(lateral_window), initial=-np.inf
    )
    lateral_spread = np.subtract(
        lateral_high,
        lateral_low,
        out=np.full(len(time), np.nan),
        where=(supported_windows >= 2) & np.isfinite(speed),
    )
    max_abs_curvature = np.max(
        np.abs(curvature), axis=1, where=np.isfinite(curvature), initial=0.0
    )
    # Large spatial-window differences can reflect real transients and are
    # retained in the table outside the stable-corner evidence subset.
    stable = lateral_spread <= np.maximum(
        MAX_CURVATURE_SPREAD_G * STANDARD_GRAVITY_M_S2,
        MAX_RELATIVE_CURVATURE_SPREAD * abs(lateral),
    )
    in_lap = position["within_recorded_lap"].fillna(False).to_numpy(dtype=bool)
    eligible = (
        in_lap
        & position_status_allowed
        & ~anomaly
        & ~sync_residual
        & (speed >= MIN_DYNAMIC_SPEED_MPS)
        & (supported_windows >= 2)
        & stable
        & np.isfinite(acceleration)
        & np.isfinite(drs)
        & np.isfinite(brake)
    )
    cornering = eligible & (abs(lateral) >= MIN_CORNERING_G * STANDARD_GRAVITY_M_S2)
    regime = np.select(
        [
            cornering & (brake == 1) & (acceleration < -STEADY_ACCELERATION_MPS2),
            cornering & (abs(acceleration) <= STEADY_ACCELERATION_MPS2),
            cornering,
            eligible & (brake == 1) & (acceleration < -STEADY_ACCELERATION_MPS2),
            eligible,
        ],
        [
            "combined_braking",
            "steady_corner",
            "transient_corner",
            "straight_braking",
            "straight",
        ],
        default="excluded",
    )
    result = pd.DataFrame(
        {
            "session_time_s": time,
            "lap_time_s": position["lap_time_s"],
            "progress_m": progress,
            "reference_station_m": ref_station,
            "alignment_status": alignment_status,
            "reference_xy_error_m": ref_xy_error,
            "reference_z_error_m": ref_z_error,
            "position_dt_s": np.r_[np.nan, elapsed],
            "bad_position_interval": np.r_[False, bad_position_segment],
            "within_lap": in_lap,
            "on_track": on_track,
            "unknown_position_status": unknown_status,
            "position_status_allowed": position_status_allowed,
            "old_anomaly_region": anomaly,
            "position_minus_car_1s_m": distance_error_1s,
            "position_minus_car_2s_m": distance_error_2s,
            "persistent_sync_residual": sync_residual,
            "geometry_windows": supported_windows,
            "selected_window_m": np.where(
                supported_windows > 0, np.asarray(GEOMETRY_WINDOWS_M)[i], np.nan
            ),
            "curvature_inv_m": central_k,
            "grade_rad": central_grade,
            "reference_curvature_inv_m": ref_curvature[row, i],
            "reference_grade_rad": ref_grade[row, i],
            "max_abs_curvature_inv_m": np.where(
                supported_windows >= 2, max_abs_curvature, np.nan
            ),
            "speed_mps": speed,
            "acceleration_mps2": acceleration,
            "brake": brake,
            "drs_open": drs,
            "lateral_acceleration_mps2": lateral,
            "lateral_window_spread_mps2": lateral_spread,
            "lateral_clock_spread_mps2": abs(speed_late**2 - speed_early**2)
            * abs(central_k)
            * np.cos(central_grade) ** 2,
            "stable_across_windows": stable,
            "eligible": eligible,
            "lateral_regime": regime,
        }
    )
    for i, width in enumerate(GEOMETRY_WINDOWS_M):
        result[f"curvature_{width}m_inv_m"] = curvature[:, i]
        result[f"grade_{width}m_rad"] = grade[:, i]
        result[f"reference_curvature_{width}m_inv_m"] = ref_curvature[:, i]
        result[f"reference_grade_{width}m_rad"] = ref_grade[:, i]
    return result


def lateral_demand_at_car(geometry: pd.DataFrame, car: pd.DataFrame) -> FloatArray:
    """Conservative straight-segment filter in m/s², independent of drive demand."""
    available = (
        geometry["position_status_allowed"]
        & ~geometry["old_anomaly_region"]
        & ~geometry["persistent_sync_residual"]
    )
    curvature = geometry["max_abs_curvature_inv_m"].where(available).to_numpy()
    matched = _sample(
        geometry["session_time_s"].to_numpy(dtype=float),
        curvature,
        car["session_time_s"].to_numpy(dtype=float),
    )
    return matched * car["speed_mps"].to_numpy(dtype=float) ** 2


def _fixed_split_utilization(
    lateral_force: float, peak_f: float, peak_r: float, x_f: float, x_r: float
) -> tuple[float, float]:
    """Solve the minimum grip multiplier at fixed Fx and any lateral split."""
    x_f, x_r = abs(x_f), abs(x_r)

    def capacity(q: float) -> float:
        return peak_f * sqrt(max(0.0, (q - x_f) * (q + x_f))) + peak_r * sqrt(
            max(0.0, (q - x_r) * (q + x_r))
        )

    low = max(x_f, x_r)
    high = hypot(low, lateral_force / (peak_f + peak_r))
    if capacity(low) >= lateral_force:
        high = low
    else:
        for _ in range(32):
            mid = (low + high) / 2.0
            if capacity(mid) >= lateral_force:
                high = mid
            else:
                low = mid
    return high, capacity(1.0) if max(x_f, x_r) <= 1.0 else 0.0


def evaluate_lateral(
    geometry: pd.DataFrame,
    parameters: VehicleParameters,
    *,
    air_density_kg_m3: float = 1.225,
    grade_offset_rad: float = 0.0,
    bank_rad: float = 0.0,
    curvature_window_m: int | None = None,
) -> pd.DataFrame:
    """Compare inverse force demands to pointwise axle capacities on a road plane.

    The optimistic utilization permits arbitrary allocation between axles. The
    fixed-split estimate uses RWD and prior delivered brake balance, with free
    lateral force allocation. The yaw sensitivity uses zero net yaw moment at
    small steer. Each quantity is a common tyre-grip multiplier, conditional on
    the inferred demands and retained normal-load and tyre assumptions.
    """
    p = parameters
    suffix = f"_{curvature_window_m}m" if curvature_window_m is not None else ""
    curvature = geometry[f"curvature{suffix}_inv_m"].to_numpy(dtype=float)
    grade = geometry[f"grade{suffix}_rad"].to_numpy(dtype=float)
    supported = geometry["eligible"].to_numpy() & np.isfinite(curvature + grade)
    columns = (
        "lateral_demand_n",
        "longitudinal_demand_n",
        "front_normal_n",
        "rear_normal_n",
        "pure_lateral_utilization",
        "optimistic_combined_utilization",
        "fixed_split_combined_utilization",
        "steady_yaw_combined_utilization",
        "combined_lateral_capacity_n",
        "actuator_utilization",
        "curvature_capacity_inv_m",
    )
    results = np.full((len(geometry), len(columns)), np.nan)
    contact_valid = np.zeros(len(geometry), dtype=bool)
    measurements = geometry[["speed_mps", "acceleration_mps2", "drs_open"]].to_numpy()
    for i in np.flatnonzero(supported):
        speed, acceleration, drs = measurements[i]
        road = RoadPlane(grade[i] + grade_offset_rad, bank_rad, 1.0, air_density_kg_m3)
        gx, gy, gn = road.gravity()
        aero = aerodynamics(p, road, speed, bool(drs))
        # Evaluation is restricted to speeds >= the bicycle floor, where the
        # rolling resistance speed factor is unity in the production law.
        rolling = p.rolling_resistance_coefficient * (p.mass_kg * gn + aero.downforce_n)
        fx = p.mass_kg * (acceleration - gx) + aero.drag_n + rolling
        cos_grade_sq = np.cos(road.grade_rad) ** 2
        lateral_scale = p.mass_kg * speed**2 * cos_grade_sq * np.cos(bank_rad)
        fy = lateral_scale * curvature[i] - p.mass_kg * gy
        nf, nr = normal_loads(p, aero, gn, fx - rolling)
        results[i, :4] = fy, fx, nf, nr
        if min(nf, nr) <= 0.0:
            continue
        contact_valid[i] = True
        peak_f = tyre_peak_force(p.front_tyre, nf, road.grip)
        peak_r = tyre_peak_force(p.rear_tyre, nr, road.grip)
        if min(peak_f, peak_r) <= 0.0:
            continue
        ratio_f = p.front_tyre.longitudinal_grip_ratio
        ratio_r = p.rear_tyre.longitudinal_grip_ratio
        # The transformed ellipse triangle bound applies even when the axle
        # longitudinal/lateral ratios differ.
        pure = abs(fy) / (peak_f + peak_r)
        optimistic = hypot(fx / max(ratio_f, ratio_r), fy) / (peak_f + peak_r)
        front_fx = min(0.0, fx) * p.front_brake_fraction
        x_f = front_fx / (ratio_f * peak_f)
        x_r = (fx - front_fx) / (ratio_r * peak_r)
        fixed, available = _fixed_split_utilization(abs(fy), peak_f, peak_r, x_f, x_r)
        front_fy = p.static_front_fraction * fy
        steady_yaw = max(
            hypot(x_f, front_fy / peak_f), hypot(x_r, (fy - front_fy) / peak_r)
        )
        actuator_limit = p.max_brake_force_n if fx < 0 else drive_force(p, speed)
        actuator = abs(fx) / actuator_limit if actuator_limit > 0 else np.inf
        # Same-speed curvature bound in the observed turn direction, with the
        # observed longitudinal demand and nominal local load held fixed.
        lateral_sign = -1.0 if curvature[i] < 0 else 1.0
        curvature_capacity = (
            max(0.0, available + lateral_sign * p.mass_kg * gy) / lateral_scale
        )
        results[i, 4:] = (
            pure,
            optimistic,
            fixed,
            steady_yaw,
            available,
            actuator,
            curvature_capacity,
        )
    output = pd.DataFrame(results, index=geometry.index, columns=columns)
    output["evaluated"] = supported
    output["contact_valid"] = contact_valid
    return output


def _distribution(values: pd.Series) -> dict:
    data = values.to_numpy(dtype=float)
    data = data[np.isfinite(data)]
    if not len(data):
        return {"samples": 0, "p05": None, "median": None, "p95": None, "max": None}
    p05, median, p95 = np.quantile(data, [0.05, 0.50, 0.95])
    return {
        "samples": len(data),
        "p05": float(p05),
        "median": float(median),
        "p95": float(p95),
        "max": float(data.max()),
    }


def lateral_summary(geometry: pd.DataFrame, evaluation: pd.DataFrame) -> dict:
    """Summarize measured support and conditional force evidence by regime."""
    evaluated = evaluation["evaluated"]
    in_lap = geometry["within_lap"]
    active = geometry.loc[in_lap]
    regimes = {}
    for regime in (
        "steady_corner",
        "combined_braking",
        "transient_corner",
        "straight_braking",
        "straight",
    ):
        rows = geometry["lateral_regime"].eq(regime) & evaluated
        subset = evaluation.loc[rows]
        regimes[regime] = {
            "samples": len(subset),
            "invalid_contact": int((~subset["contact_valid"]).sum()),
            "bounds_exceeded": {
                key: int(subset[key].gt(1.0).sum())
                for key in (
                    "pure_lateral_utilization",
                    "optimistic_combined_utilization",
                    "fixed_split_combined_utilization",
                    "steady_yaw_combined_utilization",
                    "actuator_utilization",
                )
            },
            "speed_kmh": _distribution(3.6 * geometry.loc[rows, "speed_mps"]),
            "absolute_lateral_g": _distribution(
                geometry.loc[rows, "lateral_acceleration_mps2"].abs()
                / STANDARD_GRAVITY_M_S2
            ),
            "tangential_acceleration_mps2": _distribution(
                geometry.loc[rows, "acceleration_mps2"]
            ),
            "pure_lateral_utilization": _distribution(
                subset["pure_lateral_utilization"]
            ),
            "optimistic_combined_utilization": _distribution(
                subset["optimistic_combined_utilization"]
            ),
            "fixed_split_combined_utilization": _distribution(
                subset["fixed_split_combined_utilization"]
            ),
            "steady_yaw_combined_utilization": _distribution(
                subset["steady_yaw_combined_utilization"]
            ),
        }
    window_comparison = {}
    for width in GEOMETRY_WINDOWS_M:
        native = active[f"curvature_{width}m_inv_m"]
        ref = active[f"reference_curvature_{width}m_inv_m"]
        grade_error = np.rad2deg(
            active[f"grade_{width}m_rad"] - active[f"reference_grade_{width}m_rad"]
        )
        window_comparison[str(width)] = {
            "absolute_curvature_difference_inv_m": _distribution((native - ref).abs()),
            "absolute_grade_angle_difference_deg": _distribution(grade_error.abs()),
        }
    return {
        "alignment": {
            "status_counts": {
                key: int(count)
                for key, count in active["alignment_status"].value_counts().items()
            },
            "horizontal_error_m": _distribution(active["reference_xy_error_m"]),
            "signed_vertical_error_m": _distribution(active["reference_z_error_m"]),
            "reference_vs_native_by_window_m": window_comparison,
        },
        "exclusions": {
            "recorded_lap_position_samples": len(active),
            "position_status_unavailable": int(active["unknown_position_status"].sum()),
            "position_status_rejected": int((~active["position_status_allowed"]).sum()),
            "bad_position_intervals_ending_in_lap": int(
                active["bad_position_interval"].sum()
            ),
            "old_anomaly_region": int(active["old_anomaly_region"].sum()),
            "persistent_sync_residual": int(active["persistent_sync_residual"].sum()),
            "fewer_than_two_windows": int(active["geometry_windows"].lt(2).sum()),
            "unstable_window_estimates": int(
                (
                    ~active["stable_across_windows"]
                    & active["lateral_window_spread_mps2"].notna()
                ).sum()
            ),
            "missing_speed_or_low_speed": int(
                (~active["speed_mps"].ge(MIN_DYNAMIC_SPEED_MPS)).sum()
            ),
            "missing_acceleration_drs_or_brake": int(
                active[["acceleration_mps2", "drs_open", "brake"]]
                .isna()
                .any(axis=1)
                .sum()
            ),
            "any_exclusion": int((~active["eligible"]).sum()),
        },
        "uncertainty": {
            "lateral_window_spread_g": _distribution(
                active["lateral_window_spread_mps2"] / STANDARD_GRAVITY_M_S2
            ),
            "lateral_clock_spread_g": _distribution(
                active["lateral_clock_spread_mps2"] / STANDARD_GRAVITY_M_S2
            ),
        },
        "regimes": regimes,
    }


def lateral_sensitivities(
    geometry: pd.DataFrame,
    parameters: VehicleParameters,
    *,
    air_density_kg_m3: float = 1.225,
) -> list[dict]:
    """Profile prior grip/downforce trade-offs and hypothetical bank perturbations."""
    corner = geometry["lateral_regime"].isin(
        ("steady_corner", "combined_braking", "transient_corner")
    )

    def summarize(evaluation: pd.DataFrame, **scenario: float) -> dict:
        values = evaluation.loc[corner, "optimistic_combined_utilization"].dropna()
        fixed = evaluation.loc[corner, "fixed_split_combined_utilization"].dropna()
        return {
            **scenario,
            "optimistic_utilization": _distribution(values),
            "optimistic_exceeded": int(values.gt(1.0).sum()),
            "fixed_split_utilization": _distribution(fixed),
            "fixed_split_exceeded": int(fixed.gt(1.0).sum()),
        }

    p = parameters
    sensitivities = []
    for closed, opened in ((3.5, 3.0), (4.5, 3.8), (5.5, 4.6)):
        for grip in (1.4, 1.7, 2.0):
            candidate = replace(
                p,
                aero_closed=replace(p.aero_closed, downforce_area_m2=closed),
                aero_open=replace(p.aero_open, downforce_area_m2=opened),
                front_tyre=replace(p.front_tyre, friction_coefficient=grip),
                rear_tyre=replace(p.rear_tyre, friction_coefficient=grip),
            )
            sensitivities.append(
                summarize(
                    evaluate_lateral(
                        geometry, candidate, air_density_kg_m3=air_density_kg_m3
                    ),
                    closed_downforce_area_m2=closed,
                    open_downforce_area_m2=opened,
                    friction_coefficient=grip,
                )
            )
    for bank_deg in (-2.0, 0.0, 2.0):
        sensitivities.append(
            summarize(
                evaluate_lateral(
                    geometry,
                    p,
                    bank_rad=np.deg2rad(bank_deg),
                    air_density_kg_m3=air_density_kg_m3,
                ),
                hypothetical_bank_deg=bank_deg,
            )
        )
    for width in GEOMETRY_WINDOWS_M:
        sensitivities.append(
            summarize(
                evaluate_lateral(
                    geometry,
                    p,
                    curvature_window_m=width,
                    air_density_kg_m3=air_density_kg_m3,
                ),
                curvature_window_m=width,
            )
        )
    return sensitivities
