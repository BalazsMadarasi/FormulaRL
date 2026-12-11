"""Training-only spatial folds and diagnostics for frozen periodic curves."""

import json
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.polynomial import Polynomial
from scipy.interpolate import PPoly
from scipy.spatial import cKDTree

from formularl.dataset import RECURRENCE_ARC_M, SPLITS
from formularl.geometry import GAP_THRESHOLDS_M, FloatArray
from formularl.periodic import (
    ClosedReference,
    ProjectionSettings,
    Weights,
    circular_delta,
    circular_gaps,
    close_reference,
    observation_weights,
    project_ordered,
    wrap_arc,
)
from formularl.reconstruction_data import ARC_COLUMNS, IDENTITY, REQUIRED_COLUMNS, XYZ
from formularl.spline import (
    TANGENT_EPS,
    arc_map,
    coordinate_extrema,
    differential_geometry,
    periodic_linear,
    periodic_spline,
    project_local,
    unique_observations,
)

PROJECTION_RADIUS_M = 50.0
REGION_RADIUS_M = 25.0
GEOMETRY_STEP_M = 0.25
DERIVATIVES = ("gradient_pct", "horizontal_curvature_inv_m", "vertical_curvature_inv_m")
RESIDUALS = ("horizontal_m", "absolute_vertical_m", "spatial_m")


@dataclass(frozen=True)
class Training:
    reference_driver: str
    reference: ClosedReference
    observations: pd.DataFrame
    weights: Weights
    regions: dict[str, tuple[float, float]]


def _anchor(
    reference: ClosedReference, frames: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    groups = []
    for frame in frames.values():
        match = project_ordered(
            reference,
            frame[XYZ].to_numpy(),
            frame["arc_horizontal_m"].to_numpy(),
            ProjectionSettings(),
        )
        groups.append(
            frame.assign(
                reference_q_m=match.arc_m,
                unwrapped_q_m=match.unwrapped_m,
                correspondence_status=match.status,
            )
        )
    if not groups:
        raise ValueError("At least one native position frame is required.")
    return pd.concat(groups, ignore_index=True)


def prepare_training(frames: dict[str, pd.DataFrame]) -> Training:
    """Use the first available driver in the fixed reconstruction split order."""
    names = tuple(driver for driver in SPLITS["reconstruction"] if driver in frames)
    if not names or set(names) != set(frames):
        raise ValueError("Pass only the available reconstruction training drivers.")
    driver = names[0]
    reference = close_reference(frames[driver][XYZ].to_numpy())
    observations = _anchor(reference, {name: frames[name] for name in names})
    represented = observations.loc[observations["correspondence_status"].eq("matched")]
    if set(represented["driver"]) != set(names):
        raise ValueError("At least one training driver has no supported observations.")
    q = observations["reference_q_m"].to_numpy()
    weights = observation_weights(
        q, observations["driver"].to_numpy(str), reference.period
    )
    starts, gaps = circular_gaps(q[np.isfinite(q)], reference.period)
    largest = int(gaps.argmax())
    regions = {
        "seam": (0.0, REGION_RADIUS_M),
        "largest_gap": (
            float(starts[largest] + gaps[largest] / 2),
            float(gaps[largest] / 2),
        ),
    }
    if driver == "VER":
        regions["known_anomaly"] = (RECURRENCE_ARC_M, REGION_RADIUS_M)
    return Training(driver, reference, observations, weights, regions)


def prepare_evaluation(
    training: Training, frames: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Locate omitted-lap observations on the fixed training-only reference."""
    return _anchor(training.reference, frames)


def fit_baseline(
    training: Training, spacing_m: float | None = None
) -> tuple[PPoly, dict]:
    """Build the native spline or the equal-driver spatial averaging baseline."""
    reference = training.reference
    period = reference.period
    if spacing_m is None:
        return periodic_spline(
            reference.arc.cumulative_3d[:-1], reference.vertices[:-1], period
        ), {}
    if not np.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError("Baseline spacing must be finite and positive.")
    grid = np.linspace(0, period, max(3, round(period / spacing_m)), endpoint=False)
    donors, available, spans = [], [], []
    for _, group in training.observations.groupby("driver", sort=False):
        valid = group["reference_q_m"].notna()
        q = group.loc[valid, "reference_q_m"].to_numpy()
        xyz = group.loc[valid, XYZ].to_numpy()
        donors.append(periodic_linear(q, xyz, grid, period, GAP_THRESHOLDS_M[1]))
        knots, _ = unique_observations(q, xyz, period)
        knots = np.r_[knots[-1] - period, knots, knots[0] + period]
        right = np.searchsorted(knots, grid, side="right")
        spans.append(knots[right] - knots[right - 1])
        available.append(periodic_linear(q, xyz, grid, period, np.inf))
    values = np.stack(donors)
    count = np.isfinite(values).all(axis=2).sum(axis=0)
    missing = count == 0
    metadata = {
        "mean_grid_spacing_m": period / len(grid),
        "mean_grid_fallback_nodes": int(missing.sum()),
        "mean_grid_max_fallback_span_m": 0.0,
    }
    if missing.any():
        available = np.stack(available)
        spans = np.stack(spans)[:, missing]
        shortest = spans.min(axis=0)
        winners = spans == shortest
        values[:, missing] = np.where(
            winners[:, :, None], available[:, missing], np.nan
        )
        count[missing] = winners.sum(axis=0)
        metadata["mean_grid_max_fallback_span_m"] = float(shortest.max())
    return periodic_spline(
        grid, np.nansum(values, axis=0) / count[:, None], period
    ), metadata


def _dataset_manifest(root: Path, expected_digest: str) -> dict:
    raw = (root / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if (
        sha256(raw).hexdigest() != expected_digest
        or manifest.get("schema_version") != 2
    ):
        raise ValueError("Prepared dataset manifest differs from the frozen input.")
    assignments = [(lap["split"], lap["driver"]) for lap in manifest["laps"]]
    expected = {
        (split, driver) for split, drivers in SPLITS.items() for driver in drivers
    }
    if len(assignments) != len(expected) or set(assignments) != expected:
        raise ValueError("Prepared dataset manifest split assignments are invalid.")
    if any(
        manifest["selection"][f"{split}_drivers"] != list(drivers)
        for split, drivers in SPLITS.items()
    ):
        raise ValueError("Prepared dataset selection differs from the split contract.")
    return manifest


def _load_asset(
    root: Path, entry: dict, stream: str, required: set[str]
) -> pd.DataFrame:
    split, driver = entry["split"], entry["driver"]
    asset = entry[stream]
    name = f"{split}/{driver}/{stream}.csv"
    path = root / name
    if (
        entry["status"] not in {"prepared", "prepared_with_limits"}
        or asset["csv"] != name
        or path.resolve() != path
    ):
        raise ValueError(f"{name} does not identify a prepared {stream} CSV.")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != asset["sha256"]:
        raise ValueError(f"{name} checksum mismatch.")
    frame = pd.read_csv(BytesIO(raw), float_precision="round_trip")
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} missing columns: {', '.join(sorted(missing))}.")
    if (
        frame.empty
        or len(frame) != asset["prepared_samples"]
        or not frame["split"].eq(split).all()
        or not frame["driver"].eq(driver).all()
        or entry["lap_number"] is None
        or not frame["lap_number"].eq(entry["lap_number"]).all()
        or not np.array_equal(frame["sample_index"], np.arange(len(frame)))
    ):
        raise ValueError(
            f"{name} identity, sample count or native order differs from the manifest."
        )
    return frame


def load_validation(
    root: Path, *, dataset_manifest_sha256: str
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Open only the held-out position streams after verifying the frozen dataset digest."""
    root = root.resolve()
    manifest = _dataset_manifest(root, dataset_manifest_sha256)
    frames, provenance = {}, {}
    entries = {
        lap["driver"]: lap for lap in manifest["laps"] if lap["split"] == "validation"
    }
    for driver in SPLITS["validation"]:
        entry = entries[driver]
        frame = _load_asset(root, entry, "position", REQUIRED_COLUMNS)
        for field in [*XYZ, *ARC_COLUMNS]:
            frame[field] = pd.to_numeric(frame[field], errors="raise").astype(float)
        frames[driver] = frame
        provenance[driver] = {
            "path": entry["position"]["csv"],
            "sha256": entry["position"]["sha256"],
            "lap_number": entry["lap_number"],
            "samples": len(frame),
        }
    return frames, provenance


def evaluate_curve(
    curve: PPoly, evaluation: pd.DataFrame, regions: dict[str, tuple[float, float]]
) -> pd.DataFrame:
    """Score continuous XY minima inside the same training-centered corridor for every model."""
    period = float(curve.x[-1])
    q = evaluation["reference_q_m"].to_numpy()
    xyz = evaluation[XYZ].to_numpy()
    radius = min(PROJECTION_RADIUS_M, 0.49 * period)
    projection = project_local(curve, xyz, q, radius)
    wrapped = wrap_arc(projection.q, period)
    delta = xyz - curve(wrapped)
    status = evaluation["correspondence_status"].to_numpy(dtype="U32", copy=True)
    status[np.isfinite(q) & ~np.isfinite(projection.q)] = "no continuous projection"
    status[projection.boundary] = "corridor boundary"
    status[projection.ambiguous] = "ambiguous continuous projection"
    status[
        (status == "matched")
        & (projection.distance > ProjectionSettings().max_distance_m)
    ] = "too far from curve"
    valid = status == "matched"
    delta[~valid] = np.nan
    output = evaluation[[*IDENTITY, "reference_q_m"]].assign(
        projection_status=status,
        projected_q_m=np.where(valid, wrapped, np.nan),
        horizontal_m=np.linalg.norm(delta[:, :2], axis=1),
        signed_vertical_m=delta[:, 2],
        absolute_vertical_m=np.abs(delta[:, 2]),
        spatial_m=np.linalg.norm(delta, axis=1),
    )
    for name, (center, width) in regions.items():
        output[f"region_{name}"] = np.abs(circular_delta(q - center, period)) <= width
    return output


def residual_summary(residuals: pd.DataFrame) -> dict:
    status = residuals["projection_status"]
    success = int(status.eq("matched").sum())
    counts = {
        "observations": len(status),
        "projected": success,
        "projection_failures": int(
            (
                ~status.isin(
                    (
                        "matched",
                        "ambiguous projection",
                        "ambiguous continuous projection",
                    )
                )
            ).sum()
        ),
        "ambiguous": int(status.str.startswith("ambiguous").sum()),
        "corridor_boundary": int(status.eq("corridor boundary").sum()),
    }
    metrics = {}
    for field in RESIDUALS:
        values = residuals[field].dropna().to_numpy()
        p50, p95 = np.percentile(values, [50, 95]) if values.size else (np.nan, np.nan)
        metrics.update(
            {
                f"{field}_median": float(p50),
                f"{field}_rmse": float(np.sqrt(np.mean(values**2)))
                if values.size
                else np.nan,
                f"{field}_p95": float(p95),
                f"{field}_max": float(values.max()) if values.size else np.nan,
            }
        )
    metrics["signed_vertical_m_bias"] = float(residuals["signed_vertical_m"].mean())
    return counts | metrics


def _regular_q(curve: PPoly) -> FloatArray:
    """Resolve short knot spans as well as a quarter-reference-metre mesh."""
    widths = np.diff(curve.x)
    samples = np.maximum(8, np.ceil(widths / GEOMETRY_STEP_M).astype(int))
    return np.concatenate(
        [
            np.linspace(low, high, n, endpoint=False)
            for low, high, n in zip(curve.x[:-1], curve.x[1:], samples, strict=True)
        ]
    )


def _weighted_quantile(
    values: FloatArray, mass: FloatArray, probability: float
) -> float:
    order = np.argsort(values)
    cells = mass[order]
    cumulative = np.cumsum(cells)
    return float(
        np.interp(probability, (cumulative - cells / 2) / cumulative[-1], values[order])
    )


def _signed_distribution(name: str, values: FloatArray, mass: FloatArray) -> dict:
    valid = np.isfinite(values) & (mass > 0)
    values, mass = values[valid], mass[valid]
    if not values.size:
        return {
            f"{name}_{suffix}": np.nan
            for suffix in ("min", "median", "max", "abs_p95", "abs_max")
        }
    absolute = np.abs(values)
    return {
        f"{name}_min": float(values.min()),
        f"{name}_median": _weighted_quantile(values, mass, 0.5),
        f"{name}_max": float(values.max()),
        f"{name}_abs_p95": _weighted_quantile(absolute, mass, 0.95),
        f"{name}_abs_max": float(absolute.max()),
    }


def _stationary_parameters(
    curve: PPoly,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Find polynomial stationary points of grade, both curvatures, and tangent norms."""
    candidates = [[*curve.x] for _ in range(5)]
    for i, width in enumerate(np.diff(curve.x)):
        scaled = curve.c[::-1, i, :] * width ** np.arange(4)[:, None]
        vx, vy, vz = (Polynomial(axis).deriv() / width for axis in scaled.T)
        ax, ay, az = (p.deriv() / width for p in (vx, vy, vz))
        h2 = vx**2 + vy**2
        v2 = h2 + vz**2
        planar = vx * ay - vy * ax
        vertical = h2 * az - vz * (vx * ax + vy * ay)
        polynomials = (
            vertical,
            2 * h2 * planar.deriv() - 3 * h2.deriv() * planar,
            2 * h2 * v2 * vertical.deriv()
            - (h2.deriv() * v2 + 3 * h2 * v2.deriv()) * vertical,
            v2.deriv(),
            h2.deriv(),
        )
        for parameters, polynomial in zip(candidates, polynomials, strict=True):
            roots = polynomial.roots()
            real = roots.real[
                (np.abs(roots.imag) < 1e-8) & (roots.real > 0) & (roots.real < 1)
            ]
            parameters.extend(curve.x[i] + width * real)
    return tuple(np.asarray(values) for values in candidates)


def _sampled_crossing_z_gaps(xyz: FloatArray) -> FloatArray:
    """Estimate vertical gaps at XY crossings between non-adjacent sampled chords."""
    start = xyz[:, :2]
    end = np.roll(start, -1, axis=0)
    mid = (start + end) / 2
    radius = np.linalg.norm(end - start, axis=1).max()
    pairs = cKDTree(mid).query_pairs(radius, output_type="ndarray")
    i, j = pairs.T
    non_neighbor = (j - i > 1) & (j - i < len(start) - 1)
    i, j = i[non_neighbor], j[non_neighbor]
    a, b = end[i] - start[i], end[j] - start[j]
    offset = start[j] - start[i]

    def cross(u: FloatArray, v: FloatArray) -> FloatArray:
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    denom = cross(a, b)
    u = np.divide(
        cross(offset, b), denom, out=np.full_like(denom, np.nan), where=denom != 0
    )
    v = np.divide(
        cross(offset, a), denom, out=np.full_like(denom, np.nan), where=denom != 0
    )
    hits = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    z = xyz[:, 2]
    dz = np.roll(z, -1) - z
    i, j = i[hits], j[hits]
    return np.abs(z[i] + u[hits] * dz[i] - z[j] - v[hits] * dz[j])


def geometry_diagnostics(
    curve: PPoly, training: Training, *, detailed: bool = False
) -> dict:
    """Summarize distributions on a dense mesh and optionally refine extrema analytically."""
    period = training.reference.period
    q = _regular_q(curve)
    xyz = curve(q)
    segment = np.linalg.norm(np.roll(xyz, -1, axis=0) - xyz, axis=1)
    # A sampled 3D Voronoi arc width keeps short spans from dominating percentiles.
    mass = (segment + np.roll(segment, 1)) / 2
    tangent = curve(q, 1)
    geom = differential_geometry(tangent, curve(q, 2))
    arc = arc_map(curve)
    lower, upper, overshoot = coordinate_extrema(curve)
    horizontal_tangent = np.linalg.norm(tangent[:, :2], axis=1)
    span = np.searchsorted(curve.x, q, side="right") - 1
    chord = (curve(curve.x[span + 1]) - curve(curve.x[span]))[:, :2]
    result = {
        "length_m": arc.length_m,
        "arc_quadrature_order": arc.order,
        "arc_quadrature_last_change_m": arc.differences[-1],
        "elevation_min_m": float(lower[2]),
        "elevation_max_m": float(upper[2]),
        "elevation_range_m": float(upper[2] - lower[2]),
        "geometry_samples": len(q),
        "max_reference_step_m": float(np.diff(np.r_[q, period]).max()),
        "minimum_tangent": float(geom["tangent_magnitude"].min()),
        "minimum_horizontal_tangent": float(horizontal_tangent.min()),
        "near_zero_tangent_samples": int(
            (geom["tangent_magnitude"] <= TANGENT_EPS).sum()
        ),
        "near_zero_horizontal_tangent_samples": int(
            (horizontal_tangent <= TANGENT_EPS).sum()
        ),
        "opposing_knot_chord_samples": int(
            (np.sum(chord * tangent[:, :2], axis=1) < 0).sum()
        ),
        "horizontal_curvature_total_variation_inv_m": float(
            np.abs(np.diff(np.r_[geom[DERIVATIVES[1]], geom[DERIVATIVES[1]][0]])).sum()
        ),
        "vertical_curvature_total_variation_inv_m": float(
            np.abs(np.diff(np.r_[geom[DERIVATIVES[2]], geom[DERIVATIVES[2]][0]])).sum()
        ),
    }
    for axis, value in zip("xyz", overshoot, strict=True):
        result[f"knot_box_overshoot_{axis}_m"] = float(value)
    for derivative in range(3):
        ends = curve([0.0, period], derivative, extrapolate=False)
        result[f"seam_derivative_{derivative}_error"] = float(
            np.linalg.norm(ends[1] - ends[0])
        )
    for field in (*DERIVATIVES, "inclination_deg"):
        result.update(_signed_distribution(field, geom[field], mass))

    extrema = {}
    if detailed:
        stationary = _stationary_parameters(curve)
        for field, parameters in zip(DERIVATIVES, stationary[:3], strict=True):
            values = differential_geometry(curve(parameters, 1), curve(parameters, 2))[
                field
            ]
            extrema[field] = (parameters, values)
            finite = np.isfinite(values)
            if finite.any():
                values, parameters = values[finite], parameters[finite]
                result[f"{field}_min"] = min(
                    result[f"{field}_min"], float(values.min())
                )
                result[f"{field}_max"] = max(
                    result[f"{field}_max"], float(values.max())
                )
                peak = np.argmax(np.abs(values))
                if abs(values[peak]) >= result[f"{field}_abs_max"]:
                    result[f"{field}_abs_max"] = float(abs(values[peak]))
                    result[f"{field}_abs_max_q_m"] = float(parameters[peak])
                else:
                    mesh_peak = np.nanargmax(np.abs(geom[field]))
                    result[f"{field}_abs_max_q_m"] = float(q[mesh_peak])
        tangent_q, horizontal_q = stationary[3:]
        result["minimum_tangent"] = float(
            np.linalg.norm(curve(tangent_q, 1), axis=1).min()
        )
        result["minimum_horizontal_tangent"] = float(
            np.linalg.norm(curve(horizontal_q, 1)[:, :2], axis=1).min()
        )
        z_gaps = _sampled_crossing_z_gaps(xyz)
        result["sampled_xy_chord_crossings"] = len(z_gaps)
        if z_gaps.size:
            result["crossing_min_z_difference_m"] = float(z_gaps.min())
            result["crossing_max_z_difference_m"] = float(z_gaps.max())

    native_q = training.reference.arc.cumulative_3d
    native_xyz = training.reference.vertices
    for name, (center, radius) in training.regions.items():
        local = wrap_arc(
            center
            + np.linspace(
                -radius, radius, max(9, int(np.ceil(2 * radius / GEOMETRY_STEP_M)) + 1)
            ),
            period,
        )
        local_geometry = differential_geometry(curve(local, 1), curve(local, 2))
        chord_xyz = np.column_stack(
            [np.interp(local, native_q, axis) for axis in native_xyz.T]
        )
        result[f"{name}_max_same_q_chord_departure_m"] = float(
            np.linalg.norm(curve(local) - chord_xyz, axis=1).max()
        )
        for field in DERIVATIVES:
            values = local_geometry[field]
            if field in extrema:
                parameters, stationary_values = extrema[field]
                inside = np.abs(circular_delta(parameters - center, period)) <= radius
                values = np.r_[values, stationary_values[inside]]
            finite = values[np.isfinite(values)]
            result[f"{name}_{field}_abs_max"] = (
                float(np.max(np.abs(finite))) if finite.size else np.nan
            )
    return result


def indicative_acceleration(
    curve: PPoly,
    training: Training,
    dataset_root: Path,
    *,
    dataset_manifest_sha256: str,
) -> pd.DataFrame:
    """Apply matched reported training speeds to the frozen curve's geometric curvature."""
    root = dataset_root.resolve()
    manifest = _dataset_manifest(root, dataset_manifest_sha256)
    scores = evaluate_curve(curve, training.observations, training.regions)
    time_field, speed_field = "session_time_s", "speed_mps"
    speeds = np.full(len(scores), np.nan)
    for entry in manifest["laps"]:
        if entry["split"] != "reconstruction":
            continue
        driver = scores["driver"].eq(entry["driver"])
        if not driver.any():
            continue
        car = _load_asset(root, entry, "car", {*IDENTITY, time_field, speed_field})
        time = car[time_field].to_numpy(float)
        values = car[speed_field].to_numpy(float)
        if len(time) < 2 or not np.isfinite(time).all() or np.any(np.diff(time) < 0):
            continue
        target = training.observations.loc[driver, time_field].to_numpy(float)
        interpolated = np.interp(target, time, values, left=np.nan, right=np.nan)
        duplicated = car[time_field].duplicated(keep=False).to_numpy()
        right = np.clip(np.searchsorted(time, target, side="left"), 1, len(time) - 1)
        unsupported = (
            duplicated[right - 1]
            | duplicated[right]
            | (values[right - 1] < 0)
            | (values[right] < 0)
            | ~np.isfinite(values[right - 1])
            | ~np.isfinite(values[right])
        )
        speeds[driver] = np.where(unsupported, np.nan, interpolated)
    q = scores["projected_q_m"].to_numpy()
    geom = differential_geometry(curve(q, 1), curve(q, 2))
    horizontal = (speeds * np.cos(np.radians(geom["inclination_deg"]))) ** 2 * geom[
        DERIVATIVES[1]
    ]
    vertical = speeds**2 * geom[DERIVATIVES[2]]
    return scores.assign(
        reported_speed_mps=speeds,
        indicative_horizontal_normal_mps2=horizontal,
        indicative_inclination_normal_mps2=vertical,
        indicative_spatial_normal_mps2=np.hypot(horizontal, vertical),
    )
