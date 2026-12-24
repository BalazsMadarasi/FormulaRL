"""Build a versioned provisional road from the existing Spa evidence."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, PPoly, make_interp_spline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon

from formularl.boundary_geometry import BoundarySection, Side, evaluate_cross_sections
from formularl.spa_track import (
    BANK_SOURCES,
    BOUNDARY_SOURCES,
    DEFAULT_SPA_GEOMETRY,
    GEOMETRY_VERSION,
    SpaTrack,
)

FROZEN = Path("outputs/reconstruction/final")
INDEPENDENT = Path("outputs/independent/spa")
PAINT_DIR = INDEPENDENT / "lidar/september_boundaries"
FROZEN_MANIFEST_DIGEST = (
    "102964db6864969d8dd88949f1676def4c2727b4d0f80466684952a3d6cd5712"
)
XY_FILTER_M = 2.0
Z_FILTER_M = 6.0
# LiDAR fits already average 8 m of road, so little further smoothing is needed.
SURFACE_FILTER_M = 3.0
SHIFT_FILTER_M = 9.0
REFERENCE_CLEARANCE_M = 2.5
NOMINAL_WIDTH_M = 12.0
SHORT_GAP_M = 110.0
WIDTH_TAPER_M = 40.0
BANK_TAPER_M = 18.0
PAINT_RESOLUTION = (
    "Paint accepted. Telemetry positions from eight drivers in 2024 and 2025 repeat "
    "one path within centimetres, so the feed stores a path and does not measure where "
    "cars drove. Road survey lines agree with the paint here."
)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _verify_frozen() -> dict[str, str]:
    freeze = FROZEN / "manifest.json"
    heldout = FROZEN / "held_out_provenance.json"
    if _digest(freeze) != FROZEN_MANIFEST_DIGEST:
        raise ValueError("Frozen Spa reconstruction manifest hash changed.")
    if _read_json(heldout)["frozen_manifest_sha256"] != FROZEN_MANIFEST_DIGEST:
        raise ValueError("Protected held-out results refer to another reconstruction.")
    protected = {
        freeze.as_posix(): _digest(freeze),
        heldout.as_posix(): _digest(heldout),
    }
    for record in (freeze, heldout):
        for name, digest in _read_json(record)["artifacts_sha256"].items():
            path = FROZEN / name
            if _digest(path) != digest:
                raise ValueError(
                    f"Protected reconstruction artifact hash changed: {path}"
                )
            protected[path.as_posix()] = digest
    for name in ("formula_vehicle.toml", "formula_vehicle_calibrated_spa.toml"):
        path = Path("configs") / name
        protected[path.as_posix()] = _digest(path)
    return protected


def _periodic_spline(station: np.ndarray, values: np.ndarray, degree: int):
    return make_interp_spline(station, values, k=degree, bc_type="periodic")


def _close(values: np.ndarray) -> np.ndarray:
    return np.concatenate((values, values[:1]), axis=0)


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0, 1)
    return t**3 * (10 + t * (-15 + 6 * t))


def _fill_width(measured: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate neighboring edge pairs or blend into an explicit nominal width."""
    good = np.isfinite(measured).all(axis=1)
    supported = np.flatnonzero(good)
    if not len(supported):
        raise ValueError("No paired road evidence was found on the Spa reference.")
    n = len(good)
    source = good.astype(np.uint8)
    nominal = np.array([NOMINAL_WIDTH_M / 2, -NOMINAL_WIDTH_M / 2])
    edges = measured.copy()
    for start, stop in zip(
        supported, np.r_[supported[1:], supported[0] + n], strict=True
    ):
        interior = np.arange(start + 1, stop)
        if not len(interior):
            continue
        gap = (stop - start) * spacing
        end = stop % n
        rel = (interior - start) * spacing
        if gap <= SHORT_GAP_M:
            blend = _smoothstep(rel / gap)
            edges[interior % n] = (1 - blend[:, None]) * measured[start] + blend[
                :, None
            ] * measured[end]
            source[interior % n] = 2
        else:
            weight_start = 1 - _smoothstep(rel / WIDTH_TAPER_M)
            weight_end = 1 - _smoothstep((gap - rel) / WIDTH_TAPER_M)
            edges[interior % n] = (
                nominal
                + weight_start[:, None] * (measured[start] - nominal)
                + weight_end[:, None] * (measured[end] - nominal)
            )
            source[interior % n] = np.where(weight_start + weight_end > 0, 3, 0)
    return edges, source


def _width_hits(
    xyz: np.ndarray,
    derivative: np.ndarray,
    ref_station: np.ndarray,
    fragments: list[BoundarySection],
    period: float,
) -> np.ndarray:
    hits = evaluate_cross_sections(
        xyz[:, :2],
        derivative[:, :2],
        ref_station,
        fragments,
        period_m=period,
        max_offset_m=20.0,
    )
    return np.array([[hit.left.offset_m, hit.right.offset_m] for hit in hits])


def _historical_profile(
    historical: pd.DataFrame,
    original: pd.DataFrame,
    xyz: np.ndarray,
    derivative: np.ndarray,
    spacing: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Transfer local crossfall only where adjacent fits share lateral support."""
    original_xy = original[["x_m", "y_m"]].to_numpy()
    original_tangent = original[["unit_tangent_x", "unit_tangent_y"]].to_numpy()
    original_tangent /= np.linalg.norm(original_tangent, axis=1)[:, None]
    original_left = np.c_[-original_tangent[:, 1], original_tangent[:, 0]]
    left = np.c_[-derivative[:, 1], derivative[:, 0]]
    left /= np.linalg.norm(left, axis=1)[:, None]
    shift = np.sum((xyz[:, :2] - original_xy) * original_left, axis=1)
    lo = historical.right_surface_support_m.to_numpy()
    hi = historical.left_surface_support_m.to_numpy()
    measured = historical.surface_status.eq("historical_local_surface").to_numpy()
    overlaps = (
        measured
        & np.roll(measured, -1)
        & (np.minimum(hi, np.roll(hi, -1)) > np.maximum(lo, np.roll(lo, -1)))
    )
    stable = (
        historical.crossfall_sign_stable.to_numpy()
        & ~historical.registration_sensitive.to_numpy()
    )
    common = overlaps & stable & np.roll(stable, -1)
    stable &= (
        common
        & np.roll(common, 1)
        & (shift >= np.maximum.reduce((lo, np.roll(lo, 1), np.roll(lo, -1))))
        & (shift <= np.minimum.reduce((hi, np.roll(hi, 1), np.roll(hi, -1))))
    )
    offset = shift - historical.fit_lateral_m.to_numpy()
    lateral_slope = (
        historical.crossfall_pct.to_numpy() / 100
        + historical.lateral_hessian_m_inv.to_numpy() * offset
    )
    grade_slope = (
        historical.grade_pct.to_numpy() / 100
        + historical.mixed_hessian_m_inv.to_numpy() * offset
    )
    b = (
        np.sum(left * original_left, axis=1) * lateral_slope
        + np.sum(left * original_tangent, axis=1) * grade_slope
    )
    stable &= np.isfinite(b)
    indices = np.flatnonzero(~stable)
    coordinates = np.arange(len(stable))
    repeated = np.r_[indices[-1] - len(stable), indices, indices[0] + len(stable)]
    right = np.searchsorted(repeated, coordinates, side="right")
    distance = (
        np.minimum(coordinates - repeated[right - 1], repeated[right] - coordinates)
        * spacing
    )
    # Taper inside supported sections to avoid carrying an observation into a gap.
    taper = _smoothstep(distance / BANK_TAPER_M)
    profile = gaussian_filter1d(
        np.where(stable, b, 0.0) * taper, 2 / spacing, mode="wrap"
    )
    source = np.where(stable, np.where(taper >= 1, 1, 2), 0).astype(np.uint8)
    profile[~stable] = 0.0
    return (
        profile,
        source,
        {
            "historical_measurement_station_count": int(measured.sum()),
            "adjacent_common_lateral_support_reference_m": float(
                overlaps.sum() * spacing
            ),
            "bank_stable_interior_reference_m": float((source == 1).sum() * spacing),
            "bank_taper_reference_m": float((source == 2).sum() * spacing),
            "bank_zero_reference_m": float((source == 0).sum() * spacing),
            "sensitivity_crossfall_pct_min_max": [
                100 * float(profile.min()),
                100 * float(profile.max()),
            ],
        },
    )


def _measured_surface(table, s, period, telemetry) -> tuple[np.ndarray, np.ndarray]:
    """Height in the telemetry datum and crossfall from the whole-lap LiDAR fit."""
    spacing = period / len(s)
    height, crossfall = (
        gaussian_filter1d(
            np.interp(s, table["reference_station_m"], table[name], period=period),
            SURFACE_FILTER_M / spacing,
            mode="wrap",
        )
        for name in ("height_m", "crossfall")
    )
    return height - np.median(height - telemetry), crossfall


def _cartesian_polynomials(spline, stations: np.ndarray) -> np.ndarray:
    axes = []
    for component in spline.c.T:
        piecewise = PPoly.from_spline((spline.t, component, spline.k))
        keep = (piecewise.x[:-1] >= stations[0]) & (piecewise.x[:-1] < stations[-1])
        if not np.allclose(piecewise.x[:-1][keep], stations[:-1], atol=1e-10, rtol=0):
            raise RuntimeError("Spa spline breaks do not match simulation stations.")
        axes.append(piecewise.c[:, keep].T)
    return np.stack(axes, axis=1)


def _curvatures(velocity: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, ...]:
    h = np.linalg.norm(velocity[:, :2], axis=1)
    dh = np.sum(velocity[:, :2] * second[:, :2], axis=1) / h
    curvature = (velocity[:, 0] * second[:, 1] - velocity[:, 1] * second[:, 0]) / h**3
    vertical = (h * second[:, 2] - velocity[:, 2] * dh) / np.hypot(
        h, velocity[:, 2]
    ) ** 3
    return h, curvature, vertical


def _validate_corridor(spline, profiles: CubicSpline, length: float) -> dict:
    sample = np.linspace(0, length, int(np.ceil(length * 4)) + 1)
    position = spline(sample)
    velocity = spline(sample, 1)
    h, k, v = _curvatures(velocity, spline(sample, 2))
    limits = profiles(sample)[:, :2]
    left = np.c_[-velocity[:, 1], velocity[:, 0]] / h[:, None]
    scale = 1 - k[:, None] * limits
    width = limits[:, 0] - limits[:, 1]
    curves = position[:, :2, None] + left[:, :, None] * limits[:, None, :]
    rings = [Polygon(curves[:, :, i]) for i in range(2)]
    outer, inner = sorted(rings, key=lambda ring: -ring.area)
    area = Polygon(outer.exterior.coords, [inner.exterior.coords])
    if (
        np.min(scale) <= 0.25
        or np.min(width) <= 0
        or (limits[:, 0] <= 0).any()
        or (limits[:, 1] >= 0).any()
        or not area.is_valid
        or not LineString(position[:, :2]).is_simple
    ):
        raise ValueError(
            "The sampled Spa corridor folds, self-intersects or excludes its reference."
        )
    # Search all XY-nearby distinct stations at 1 m resolution to report branch risk.
    coarse = position[:-1:4, :2]
    close = cKDTree(coarse).query_pairs(120.0, output_type="ndarray")
    index_distance = close[:, 1] - close[:, 0]
    separate = np.minimum(index_distance, len(coarse) - index_distance) > 75
    pairs = close[separate]
    separation = np.linalg.norm(coarse[pairs[:, 0]] - coarse[pairs[:, 1]], axis=1)
    best = int(np.argmin(separation)) if len(separation) else None
    outward = spline(0)
    return {
        "simulation_3d_length_m": float(
            np.trapezoid(np.linalg.norm(velocity, axis=1), sample)
        ),
        "elevation_range_m": float(np.ptp(position[:, 2])),
        "grade_pct_min_max": [
            float(x)
            for x in 100
            * np.array([np.min(velocity[:, 2] / h), np.max(velocity[:, 2] / h)])
        ],
        "min_centerline_station_metric": float(np.min(h)) * (1 - 1e-8),
        "max_station_metric_error": float(np.max(np.abs(h - 1))),
        "max_projection_curvature_inv_m": 1.005 * float(np.max(np.abs(k))),
        "max_horizontal_curvature_inv_m": float(np.max(np.abs(k))),
        "max_abs_vertical_curvature_inv_m": float(np.max(np.abs(v))),
        "sampled_min_offset_tangent_scale": float(np.min(scale)),
        "width_m_min_max": [float(width.min()), float(width.max())],
        "max_abs_boundary_offset_m": float(np.max(np.abs(limits))),
        "min_reference_clearance_m": float(
            min(limits[:, 0].min(), -limits[:, 1].max())
        ),
        "max_abs_width_slope": float(
            np.max(np.abs(profiles(sample, 1)[:, 0] - profiles(sample, 1)[:, 1]))
        ),
        "periodic_seam_position_error_m": float(
            np.linalg.norm(outward - spline(length))
        ),
        "validated_xy_ribbon_and_reference_simple": True,
        "geometry_validation_spacing_m": float(sample[1]),
        "branch_search_nonlocal_station_separation_m": 75.0,
        "branch_search_xy_radius_m": 120.0,
        "closest_detected_branch_pair": (
            {
                "distance_m": float(separation[best]),
                "stations_m": sample[(4 * pairs[best])].tolist(),
            }
            if best is not None
            else None
        ),
    }


def _query_accuracy(
    track: SpaTrack, reference_spline, q: np.ndarray, cumulative: np.ndarray
) -> dict:
    """Compare stored fast queries to exact local solves on the original quintic."""
    nodes, weights = np.polynomial.legendre.leggauss(12)
    rng = np.random.default_rng(16)
    n = 768
    station = np.r_[
        rng.uniform(0, track.length_m, n - 4), 0.02, track.length_m - 0.02, 368, 6734
    ]

    def arc_at(reference: float) -> float:
        winding = np.floor(reference / q[-1])
        wrapped = reference % q[-1]
        index = min(int(np.searchsorted(q, wrapped, side="right") - 1), len(q) - 2)
        a = q[index]
        half = (wrapped - a) / 2
        at = (a + wrapped) / 2 + half * nodes
        speed = np.linalg.norm(reference_spline(at, 1)[:, :2], axis=1)
        return float(
            winding * track.length_m + cumulative[index] + half * (speed @ weights)
        )

    exact_q = np.array(
        [
            brentq(
                lambda reference, wanted: arc_at(reference) - wanted,
                q[i],
                q[i + 1],
                args=(s,),
                xtol=2e-11,
            )
            for s, i in zip(
                station, np.searchsorted(cumulative, station) - 1, strict=True
            )
        ]
    )
    exact = reference_spline(exact_q)
    exact_v = reference_spline(exact_q, 1)
    exact_h, exact_k, exact_v_k = _curvatures(exact_v, reference_spline(exact_q, 2))
    samples = [track.surface(float(s)) for s in station]
    fast = np.array([sample.position for sample in samples])
    stored_k = np.array([sample.frame.curvature_inv_m for sample in samples])
    stored_v_k = np.array(
        [
            sample.normal_curvature(sample.frame.tangent_x, sample.frame.tangent_y)
            for sample in samples
        ]
    )
    error = np.linalg.norm(fast - exact, axis=1)
    tangent_error = np.max(
        np.linalg.norm(
            np.array(
                [(sample.frame.tangent_x, sample.frame.tangent_y) for sample in samples]
            )
            - exact_v[:, :2] / exact_h[:, None],
            axis=1,
        )
    )

    projected_errors = []
    roundtrip_errors = []
    for true_s, q0, sample, weight, delta in zip(
        station,
        exact_q,
        samples,
        rng.uniform(0.1, 0.9, n),
        rng.uniform(-0.9, 0.9, n),
        strict=True,
    ):
        frame = sample.frame
        lateral = weight * frame.left_limit_m + (1 - weight) * frame.right_limit_m
        xy = frame.offset_xy(lateral)
        seed = float(true_s + delta)
        projected = track.project(
            *xy, frame.heading_rad, previous_station_m=seed, max_station_change_m=1.2
        ).position
        if projected is None:
            raise RuntimeError("Known supported Spa projection failed its round-trip.")
        q_projected = brentq(
            lambda r, point: (
                (point - reference_spline(r, extrapolate="periodic")[:2])
                @ reference_spline(r, 1, extrapolate="periodic")[:2]
            ),
            q0 - 2,
            q0 + 2,
            args=(np.asarray(xy),),
            xtol=2e-11,
        )
        exact_station = arc_at(q_projected)
        projected_errors.append(abs(projected.unwrapped_station_m - exact_station))
        roundtrip_errors.append(abs(projected.lateral_m - lateral))

    accuracy = {
        "deterministic_pose_samples": len(samples),
        "exact_evaluator": "prior provisional quintic in frozen station, Gauss–Legendre arc inversion and Brent exact local orthogonality solve",
        "center_xyz_error_m_rmse": float(np.sqrt(np.mean(error**2))),
        "center_xyz_error_m_max": float(error.max()),
        "tangent_angle_error_rad_max": float(tangent_error),
        "horizontal_curvature_error_inv_m_max": float(
            np.max(np.abs(stored_k - exact_k))
        ),
        "vertical_curvature_error_inv_m_max": float(
            np.max(np.abs(stored_v_k - exact_v_k))
        ),
        "projection_station_error_m_max": float(max(projected_errors)),
        "projection_lateral_roundtrip_error_m_max": float(max(roundtrip_errors)),
    }
    if accuracy["center_xyz_error_m_max"] > 0.002 or max(projected_errors) > 0.005:
        raise ValueError(
            f"Spa fast geometry exceeds the numerical error budget: {accuracy}"
        )
    return accuracy


def build(
    output: Path,
    paint_dir: Path = PAINT_DIR,
    trust_paint: bool = False,
    kerbs: Path | None = None,
    surface: Path | None = None,
) -> dict:
    if output.suffix != ".npz":
        raise ValueError("The Spa geometry output must use the .npz extension.")
    if any(
        output.resolve().is_relative_to(directory.resolve())
        for directory in (
            Path("outputs/reconstruction"),
            Path("outputs/independent"),
            Path("outputs/calibration"),
        )
    ):
        raise ValueError(
            "Spa simulation output must be separate from scientific artifacts."
        )
    protected = _verify_frozen()
    registration_path = INDEPENDENT / "registration/registration.json"
    paint_anchors = paint_dir / "anchors.csv"
    paint_sections = paint_dir / "cross_sections.csv"
    paint_summary = paint_dir / "summary.json"
    lidar_path = INDEPENDENT / "lidar/surface/geometry.csv"
    lidar_summary = INDEPENDENT / "lidar/surface/surface_summary.json"
    lidar_validation = INDEPENDENT / "lidar/validation/summary.json"
    conflict_path = INDEPENDENT / "boundary_conflict/source_comparison.csv"
    dtm_path = INDEPENDENT / "elevation/summary.json"
    registration = _read_json(registration_path)
    transform = registration["diagnostic_transform"]
    if transform["scale"] != 1 or transform["reflected"]:
        raise ValueError(
            "The Spa simulation expects the existing proper rigid registration."
        )
    theta = transform["rotation_rad"]
    rotation = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    )
    translation = np.array(transform["translation_m"])
    fragments = []
    for fid, part in pd.read_csv(paint_anchors).groupby("feature_id"):
        part = part.sort_values("arc_3d_m")
        xy = (part[["easting_m", "northing_m"]].to_numpy() - translation) @ rotation
        side = cast(Side, fid.rsplit("/", 1)[1])
        fragments.append(
            BoundarySection(
                fid, side, part.arc_3d_m.iloc[0], part.arc_3d_m.iloc[-1], xy
            )
        )

    original = pd.read_csv(FROZEN / "geometry_1m.csv")
    lidar = pd.read_csv(lidar_path)
    paint = pd.read_csv(paint_sections)
    s = original.arc_3d_m.to_numpy()
    ref_length = registration["lengths_m"]["frozen_reference_3d"]
    spacing = ref_length / len(s)
    if not (
        np.allclose(s, np.arange(len(s)) * spacing, atol=1e-9, rtol=0)
        and np.allclose(s, lidar.arc_3d_m.to_numpy(), atol=1e-9, rtol=0)
        and np.allclose(s, paint.arc_3d_m.to_numpy(), atol=1e-9, rtol=0)
    ):
        raise ValueError("Existing scientific products disagree on their station grid.")

    reference = original[["x_m", "y_m", "z_m"]].to_numpy()
    smoothed = reference.copy()
    smoothed[:, :2] = gaussian_filter1d(
        reference[:, :2], XY_FILTER_M / spacing, axis=0, mode="wrap"
    )
    smoothed[:, 2] = gaussian_filter1d(
        reference[:, 2], Z_FILTER_M / spacing, mode="wrap"
    )
    smoothed_only = smoothed.copy()
    q = np.r_[s, ref_length]
    base = _periodic_spline(q, _close(smoothed), 5)
    derivative = base(s, 1)
    normal = np.c_[-derivative[:, 1], derivative[:, 0]]
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    measured_before = _width_hits(smoothed, derivative, s, fragments, ref_length)
    edges_before, _ = _fill_width(measured_before, spacing)
    shift = np.clip(
        np.zeros(len(s)),
        edges_before[:, 1] + REFERENCE_CLEARANCE_M,
        edges_before[:, 0] - REFERENCE_CLEARANCE_M,
    )
    shift = gaussian_filter1d(shift, SHIFT_FILTER_M / spacing, mode="wrap")
    smoothed[:, :2] += normal * shift[:, None]
    provisional = _periodic_spline(q, _close(smoothed), 5)
    derivative = provisional(s, 1)
    paint_limits = _width_hits(smoothed, derivative, s, fragments, ref_length)
    edges, source = _fill_width(paint_limits, spacing)
    b, bank_source, historical = _historical_profile(
        lidar, original, smoothed, derivative, spacing
    )
    measured_surface = None
    if surface is not None:
        measured_surface = _read_json(surface / "summary.json")
        smoothed[:, 2], b = _measured_surface(
            pd.read_csv(surface / "stations.csv"), s, ref_length, smoothed[:, 2]
        )
        provisional = _periodic_spline(q, _close(smoothed), 5)
        bank_source = np.full(len(s), BANK_SOURCES.index("lidar_2022"), np.uint8)
    conflict_input = pd.read_csv(conflict_path)
    # Shorter ranges stay within the picking allowance.
    conflict_start, conflict_end = max(
        _read_json(paint_summary)["nominally_outside_station_ranges_m"],
        key=lambda interval: interval[1] - interval[0],
    )
    disputed = (s >= conflict_start) & (s <= conflict_end)
    conflict = disputed & (not trust_paint)

    # Gauss-Legendre quadrature of the provisional XY speed per input span.
    nodes, weights = np.polynomial.legendre.leggauss(8)
    at = (q[:-1] + q[1:])[:, None] / 2 + np.diff(q)[:, None] * nodes / 2
    xy_speed = np.linalg.norm(provisional(at, 1)[:, :, :2], axis=2)
    cumulative = np.r_[0, np.cumsum(np.diff(q) / 2 * (xy_speed @ weights))]
    length = float(cumulative[-1])
    station = np.linspace(0, length, int(np.ceil(length / spacing)) + 1)

    # Invert the horizontal arc by interpolating the accumulated integral on the
    # independent ~1 m reference mesh. Use the same correspondence for profiles.
    lag = q - cumulative * (ref_length / length)
    lag[-1] = lag[0]  # Equal up to roundoff, but the periodic spline is strict.
    reference_stations = CubicSpline(cumulative, lag, bc_type="periodic")(
        station
    ) + station * (ref_length / length)
    reference_stations[-1] = ref_length
    reference_stations[0] = 0.0
    sim_spline = _periodic_spline(
        station, _close(provisional(reference_stations[:-1])), 5
    )
    input_profiles = CubicSpline(
        q, _close(np.column_stack((edges, b))), bc_type="periodic"
    )
    # Preserve every intersected source station to within the exported interpolation error.
    profile_values = input_profiles(reference_stations[:-1])
    profiles = CubicSpline(station, _close(profile_values), bc_type="periodic")
    sim_at_reference = np.interp(s, reference_stations, station)
    shifted_metrics = _validate_corridor(sim_spline, profiles, length)
    measured = source == 1
    discrepancy = np.abs(
        profiles(sim_at_reference[measured])[:, :2] - paint_limits[measured]
    )
    dxyz = smoothed - reference
    dxyz_smooth_only = smoothed_only - reference
    k_h = original.horizontal_curvature_inv_m.to_numpy()
    k_v = original.vertical_curvature_inv_m.to_numpy()
    _, kh_sim, kv_sim = _curvatures(
        sim_spline(sim_at_reference, 1), sim_spline(sim_at_reference, 2)
    )
    _, kh_base, kv_base = _curvatures(base(s, 1), base(s, 2))
    anomaly = int(np.argmin(abs(s - 1031.135)))
    arc_min, arc_max = float(conflict_start), float(conflict_end)
    model_conflict = conflict_input[conflict_input.arc_3d_m.between(arc_min, arc_max)]
    manifest = {
        "schema_version": GEOMETRY_VERSION,
        "status": "separate provisional engineering simulation geometry",
        "simulation_horizontal_length_m": length,
        "reference_3d_length_m": ref_length,
        "simulation_station": "horizontal arc metres from the provisional telemetry seam",
        "reference_station": "frozen 3D trajectory arc metres",
        "timing_line": "unverified; one net forward lap can start at any station",
        "vertical_datum": "telemetry-local metres; historical DNG heights excluded from surface elevation",
        "lateral_coordinate": "signed horizontal left-positive metres",
        "geographic_transform": transform,
        "geographic_crs": registration["horizontal_crs"],
        "registration_blocked_rmse_m": registration["hypotheses"]["proper_rigid"][
            "blocked_validation"
        ]["rmse_m"],
        "boundary_sources": dict(enumerate(BOUNDARY_SOURCES)),
        "bank_sources": dict(enumerate(BANK_SOURCES)),
        "station_provenance_interval_convention": "each CSV row extends to the next wrapped frozen station",
        "boundary_epoch": "2024-09-01 imagery, July race-day equivalence unverified",
        "historical_lidar_epoch": "2022-02-28/2022-03-03",
        "source_paint_coverage_reference_m": _read_json(paint_summary)[
            "approximate_supported_arc_m"
        ],
        "sim_boundary_coverage_reference_m": {
            key: float(np.count_nonzero(source == i) * spacing)
            for i, key in enumerate(BOUNDARY_SOURCES)
        },
        "paired_reintersection_abs_error_m_max": float(discrepancy.max()),
        "paint_picking_allowance_m": _read_json(paint_summary)["picking_allowance_m"],
        "boundary_assumptions": {
            "nominal_width_m": NOMINAL_WIDTH_M,
            "short_gap_max_m": SHORT_GAP_M,
            "nominal_transition_m_each_end": WIDTH_TAPER_M,
            "rule": "Quintic smooth-step between paired limits or to a symmetric nominal width. Interpolated width is not a measurement.",
            "independent_evidence": (
                "PICC road edges and April 2022 asphalt corroborate selected places "
                "but can describe shoulders, access and nearby branches. Historical "
                "pavement strips are interior LiDAR fit masks. Neither supplies a "
                "continuous pair of September paint or event-dated track limits."
            ),
        },
        "boundary_conflict": {
            "frozen_reference_interval_m": [arc_min, arc_max],
            "simulation_interval_m": np.interp(
                [arc_min, arc_max], reference_stations, station
            ).tolist(),
            "policy": "Provisional path offsets use existing paint; re-intersect original picks, no edge widening. Absolute registration and event transfer remain unresolved.",
            "local_shift_m_range": [
                float(shift[disputed].min()),
                float(shift[disputed].max()),
            ],
            **({"resolution": PAINT_RESOLUTION} if trust_paint else {}),
            "april_asphalt_minus_september_paint_m": model_conflict.april_2022_minus_september_2024_grid_m.tolist(),
            "picc_minus_september_paint_m": model_conflict.picc_vob_minus_sept_lateral_m.tolist(),
        },
        "surface_assumptions": {
            "default": "Smoothed telemetry-local elevation and zero crossfall.",
            "sensitivity": "Historical crossfall sampled and rotated to the provisional cross section only with stable historical common lateral support; tapered inward from unsupported gaps. Linear cross section across the corridor remains a modeling assumption.",
            "station_equation": "r_xy(s) + l * left_xy(s); z(s) + l * crossfall(s)",
            "crossfall_taper_m": BANK_TAPER_M,
            "historical_dtm_comparison_offset_m": _read_json(dtm_path)[
                "offset_dtm_minus_telemetry_fit_first_half_m"
            ],
            "verified_july_2024_coverage_m": 0.0,
            **historical,
        },
        "reference_filtering": {
            "xy_gaussian_sigma_m": XY_FILTER_M,
            "z_gaussian_sigma_m": Z_FILTER_M,
            "clearance_shift_gaussian_sigma_m": SHIFT_FILTER_M,
            "unfiltered_edge_buffer_target_m": REFERENCE_CLEARANCE_M,
            "rationale": (
                "Reduce sensitivity of second derivatives to knot-scale wiggles "
                "with small position changes. The vertical filter is wider because "
                "local elevation acceleration is more weakly constrained than the "
                "broad grade documented by historical relief and LiDAR."
            ),
            "xyz_rmse_m": float(np.sqrt(np.mean(np.sum(dxyz**2, axis=1)))),
            "xyz_max_displacement_m": float(np.linalg.norm(dxyz, axis=1).max()),
            "z_rmse_m": float(np.sqrt(np.mean(dxyz[:, 2] ** 2))),
            "z_max_displacement_m": float(np.abs(dxyz[:, 2]).max()),
            "smoothing_only_xyz_rmse_m": float(
                np.sqrt(np.mean(np.sum(dxyz_smooth_only**2, axis=1)))
            ),
            "smoothing_only_xyz_max_m": float(
                np.linalg.norm(dxyz_smooth_only, axis=1).max()
            ),
            "frozen_curvature_abs_max_inv_m": [
                float(np.max(np.abs(k_h))),
                float(np.max(np.abs(k_v))),
            ],
            "smoothed_only_curvature_abs_max_inv_m": [
                float(np.max(np.abs(kh_base))),
                float(np.max(np.abs(kv_base))),
            ],
            "anomaly_station_reference_m": float(s[anomaly]),
            "anomaly_frozen_curvatures_inv_m": [
                float(k_h[anomaly]),
                float(k_v[anomaly]),
            ],
            "anomaly_provisional_curvatures_inv_m": [
                float(kh_sim[anomaly]),
                float(kv_sim[anomaly]),
            ],
            "anomaly_reference_3d_speed_mps": 85.833,
            "anomaly_frozen_spatial_estimate_mps2": 75.285,
            "anomaly_provisional_spatial_estimate_mps2_approx": float(
                85.833**2
                * np.hypot(
                    kh_sim[anomaly]
                    / (
                        1
                        + (
                            derivative[anomaly, 2]
                            / np.linalg.norm(derivative[anomaly, :2])
                        )
                        ** 2
                    ),
                    kv_sim[anomaly],
                )
            ),
        },
        "inputs_sha256": {
            path.as_posix(): _digest(path)
            for path in (
                registration_path,
                paint_anchors,
                paint_sections,
                paint_summary,
                lidar_path,
                lidar_summary,
                lidar_validation,
                conflict_path,
                dtm_path,
            )
        },
        "protected_sha256": protected,
        **shifted_metrics,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "xyz_coefficients": _cartesian_polynomials(sim_spline, station),
        "profile_coefficients": profiles.c.transpose(1, 2, 0),
        "reference_station_m": reference_stations,
        "evidence_reference_station_m": s,
        "evidence_codes": np.column_stack(
            (source, conflict.astype(np.uint8), bank_source)
        ),
    }
    with TemporaryDirectory(dir=output.parent) as temp:
        geometry_path = Path(temp) / output.name
        evidence_path = geometry_path.with_suffix(".stations.csv")
        manifest_path = geometry_path.with_suffix(".manifest.json")
        np.savez_compressed(geometry_path, **arrays)
        manifest["geometry_sha256"] = _digest(geometry_path)
        if kerbs is not None:
            manifest["kerbs"] = _read_json(kerbs)["kerbs"]
        if measured_surface is not None:
            manifest["measured_surface"] = {
                "epoch": measured_surface["epoch"],
                "fitted_on_geometry_sha256": measured_surface["geometry_sha256"],
                "stations_sha256": _digest(surface / "stations.csv"),
                "gaussian_sigma_m": SURFACE_FILTER_M,
                "note": "Height and linear crossfall of the whole lap. The survey predates the 2024 event.",
            }
            found = {
                (k["side"], k["start_m"], k["stop_m"]): k["rise_m"]
                for k in measured_surface["kerbs"]
            }
            for kerb in manifest.get("kerbs", []):
                kerb["rise_m"] = found[kerb["side"], kerb["start_m"], kerb["stop_m"]]
            manifest["kerb_rise_offsets_m"] = measured_surface["kerb_offsets_m"]
        manifest["query_accuracy"] = _query_accuracy(
            SpaTrack(arrays, manifest, historical_bank=False),
            provisional,
            q,
            cumulative,
        )
        sampled = sim_spline(sim_at_reference)
        registered = sampled[:, :2] @ rotation.T + translation
        widths = profiles(sim_at_reference)
        pd.DataFrame(
            {
                "reference_station_m": s,
                "simulation_station_m": sim_at_reference,
                "x_m": sampled[:, 0],
                "y_m": sampled[:, 1],
                "z_telemetry_local_m": sampled[:, 2],
                "easting_m": registered[:, 0],
                "northing_m": registered[:, 1],
                "boundary_source": np.array(BOUNDARY_SOURCES)[source],
                "registration_conflict": conflict,
                "left_limit_m": widths[:, 0],
                "right_limit_m": widths[:, 1],
                "width_m": widths[:, 0] - widths[:, 1],
                "left_paint_offset_on_frozen_m": paint.left_offset_m,
                "right_paint_offset_on_frozen_m": paint.right_offset_m,
                "left_paint_offset_on_provisional_m": paint_limits[:, 0],
                "right_paint_offset_on_provisional_m": paint_limits[:, 1],
                "default_crossfall": np.zeros(len(s)),
                "historical_crossfall_sensitivity": widths[:, 2],
                "historical_crossfall_source": np.array(BANK_SOURCES)[bank_source],
                "reference_shift_m": shift,
            }
        ).to_csv(evidence_path, index=False)
        manifest["station_table_sha256"] = _digest(evidence_path)
        if protected != _verify_frozen():
            raise RuntimeError(
                "Protected source artifact changed during geometry generation."
            )
        manifest_path.write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        for path in (geometry_path, evidence_path, manifest_path):
            path.replace(output.parent / path.name)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_SPA_GEOMETRY)
    parser.add_argument("--paint-dir", type=Path, default=PAINT_DIR)
    parser.add_argument("--kerbs", type=Path, help="Picks file with a kerbs list")
    parser.add_argument(
        "--surface",
        type=Path,
        help="Directory of scripts.measure_spa_surface with whole-lap height and crossfall",
    )
    parser.add_argument(
        "--trust-paint",
        action="store_true",
        help="Do not flag paint that disagrees with the stored telemetry path",
    )
    args = parser.parse_args()
    manifest = build(
        args.output, args.paint_dir, args.trust_paint, args.kerbs, args.surface
    )
    print(
        f"{args.output}: {manifest['simulation_horizontal_length_m']:.3f} m horizontal; "
        f"{manifest['simulation_3d_length_m']:.3f} m 3D"
    )


if __name__ == "__main__":
    main()
