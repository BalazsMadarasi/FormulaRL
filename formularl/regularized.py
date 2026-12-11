"""Joint regularized cubic B-spline fitting of ordered native XYZ observations."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import PPoly
from scipy.linalg import lstsq

from formularl.geometry import FloatArray
from formularl.periodic import wrap_arc
from formularl.spline import project_local

MAX_CONDITION = 1e9


@dataclass(frozen=True)
class FitSettings:
    knot_spacing_m: float
    horizontal_penalty_m4: float
    vertical_penalty_m4: float
    huber_xy_m: float | None = None
    huber_z_m: float | None = None
    reproject: bool = False
    corridor_m: float = 12.0
    max_iterations: int = 30
    relative_tolerance: float = 1e-4
    parameter_tolerance_m: float = 0.05
    geometry_tolerance_m: float = 0.02


@dataclass(frozen=True)
class FitIteration:
    iteration: int
    objective_m2: float
    relative_improvement: float
    max_parameter_step_m: float
    max_geometry_step_m: float
    ambiguous: int
    boundary: int
    order_rejected: int
    other_rejected: int


@dataclass(frozen=True)
class JointFit:
    curve: PPoly
    q_m: FloatArray
    controls_m: FloatArray
    knot_spacing_m: float
    horizontal_condition: float
    vertical_condition: float
    status: str
    history: tuple[FitIteration, ...]


# Ascending coefficients of the four cardinal cubics on one unit span.
_CARDINAL = (
    np.array([[1, 4, 1, 0], [-3, 0, 3, 0], [3, -6, 3, 0], [-1, 3, -3, 1]], dtype=float)
    / 6
)


def _design(q: FloatArray, period: float, n: int, derivative: int) -> FloatArray:
    h = period / n
    scaled = wrap_arc(q, period) / h
    span = np.minimum(scaled.astype(int), n - 1)
    frac = scaled - span
    if derivative == 2:
        basis = (2 * _CARDINAL[2] + 6 * frac[:, None] * _CARDINAL[3]) / h**2
    else:
        basis = np.polynomial.polynomial.polyval(frac, _CARDINAL).T
    columns = (span[:, None] + np.arange(-1, 3)) % n
    result = np.zeros((len(q), n))
    result[np.arange(len(q))[:, None], columns] = basis
    return result


def _curve(controls: FloatArray, period: float) -> PPoly:
    n = len(controls)
    h = period / n
    local = controls[(np.arange(n)[:, None] + np.arange(-1, 3)) % n]
    c = np.einsum("kc,ncd->knd", _CARDINAL, local)
    c /= h ** np.arange(4)[:, None, None]
    return PPoly(c[::-1], np.linspace(0, period, n + 1), extrapolate="periodic")


def _solve(
    design: FloatArray,
    penalty: FloatArray,
    values: FloatArray,
    weights: FloatArray,
    strength: float,
) -> tuple[FloatArray, float]:
    root_w = np.sqrt(weights)[:, None]
    data = root_w * design
    rhs = root_w * values
    if strength:
        data = np.vstack((data, np.sqrt(strength) * penalty))
        rhs = np.vstack((rhs, np.zeros((len(penalty), values.shape[1]))))
    controls, _, rank, singular = lstsq(data, rhs, cond=1 / MAX_CONDITION)
    if rank != design.shape[1]:
        raise ValueError(f"Periodic fit is rank deficient ({rank}/{design.shape[1]}).")
    condition = float(singular[0] / singular[-1])
    if condition >= MAX_CONDITION or not np.isfinite(controls).all():
        raise ValueError(f"Invalid or ill-conditioned periodic fit ({condition:.3g}).")
    return controls, condition


def _loss(residual: FloatArray, scale: float | None) -> tuple[FloatArray, FloatArray]:
    if scale is None:
        return residual**2, np.ones_like(residual)
    weight = scale / np.maximum(residual, scale)
    return np.where(
        residual <= scale, residual**2, scale * (2 * residual - scale)
    ), weight


def _residual_terms(
    residual: FloatArray, settings: FitSettings
) -> tuple[FloatArray, FloatArray, FloatArray]:
    xy, w_xy = _loss(np.linalg.norm(residual[:, :2], axis=1), settings.huber_xy_m)
    z, w_z = _loss(np.abs(residual[:, 2]), settings.huber_z_m)
    return xy + z, w_xy, w_z


def _ordered_updates(
    current: FloatArray, proposed: FloatArray, groups: list[np.ndarray], period: float
) -> int:
    """Keep accepted single-row improvements while restoring driver order in-place."""
    count = 0
    for group in groups:
        q = proposed[group].copy()
        old = current[group]
        # Also compare the last row to the first row at the next winding.
        bad = np.flatnonzero(np.diff(np.r_[q, q[0] + period]) < -1e-9)
        while bad.size:
            rejected = np.unique(np.r_[bad, (bad + 1) % len(q)])
            count += int(np.count_nonzero(q[rejected] != old[rejected]))
            q[rejected] = old[rejected]
            bad = np.flatnonzero(np.diff(np.r_[q, q[0] + period]) < -1e-9)
        proposed[group] = q
    return count


def fit_periodic(
    q_m: ArrayLike,
    xyz_m: ArrayLike,
    weights: ArrayLike,
    period_m: float,
    settings: FitSettings,
    *,
    drivers: ArrayLike | None = None,
) -> JointFit:
    """Fit a periodic cubic spline with mean-normalized observation weights.

    q_m is the provisional reference parameter in metres. For reprojection it
    must be unwrapped and ordered within each driver in native row order.
    The roughness objective uses (lambda / period) * integral ||f''(q)||² dq,
    with lambda in m⁴. Reprojection and fitting use the same Huber surrogate.
    """
    q = np.array(q_m, dtype=float, copy=True)
    xyz = np.asarray(xyz_m, dtype=float)
    w = np.asarray(weights, dtype=float)
    strengths = (settings.horizontal_penalty_m4, settings.vertical_penalty_m4)
    positive = (
        period_m,
        settings.knot_spacing_m,
        settings.relative_tolerance,
        settings.parameter_tolerance_m,
        settings.geometry_tolerance_m,
        *(s for s in (settings.huber_xy_m, settings.huber_z_m) if s is not None),
    )
    if (
        q.ndim != 1
        or xyz.shape != (len(q), 3)
        or w.shape != q.shape
        or len(q) < 4
        or not all(np.isfinite(v).all() for v in (xyz, q, w))
        or np.any(w <= 0)
        or not np.isfinite(positive).all()
        or min(positive) <= 0
        or not np.isfinite(strengths).all()
        or min(strengths) < 0
        or settings.max_iterations < 1
    ):
        raise ValueError("Invalid observations or periodic fit settings.")
    if settings.reproject and (
        drivers is None
        or np.shape(drivers) != q.shape
        or not 0 < settings.corridor_m < period_m / 2
    ):
        raise ValueError("Reprojection needs driver identities and a local corridor.")
    n = max(4, round(period_m / settings.knot_spacing_m))
    if n > 4 * len(q):
        raise ValueError(
            "Knot density exceeds the supported size for this observation set."
        )
    h = period_m / n
    gauss = (1 + np.array([-1, 1]) / np.sqrt(3)) / 2
    q_gauss = ((np.arange(n)[:, None] + gauss) * h).ravel()
    penalty = _design(q_gauss, period_m, n, 2) / np.sqrt(2 * n)
    w = w / w.max()
    w = w / w.sum()
    center = w @ xyz
    xyz = xyz - center
    anchors = q.copy()
    group_ids = np.asarray(drivers)
    groups = []
    if settings.reproject:
        groups = [np.flatnonzero(group_ids == name) for name in np.unique(group_ids)]
        if sum(map(len, groups)) != len(q) or any(
            np.any(np.diff(np.r_[q[group], q[group[0]] + period_m]) < -1e-9)
            for group in groups
        ):
            raise ValueError("Reprojection seeds must follow ordered driver progress.")

    def solve(design: FloatArray, xy: FloatArray, z: FloatArray):
        xyc, cond_xy = _solve(design, penalty, xyz[:, :2], w * xy, strengths[0])
        zc, cond_z = _solve(design, penalty, xyz[:, 2:], w * z, strengths[1])
        return np.column_stack((xyc, zc)), cond_xy, cond_z

    def objective(curve: PPoly, at: FloatArray, controls: FloatArray) -> float:
        loss, _, _ = _residual_terms(xyz - curve(at), settings)
        roughness = np.sum((penalty @ controls) ** 2, axis=0)
        return float(
            w @ loss + strengths[0] * sum(roughness[:2]) + strengths[1] * roughness[2]
        )

    design = _design(q, period_m, n, 0)
    controls, cond_xy, cond_z = solve(design, np.ones(len(q)), np.ones(len(q)))
    if not np.any(np.ptp(controls, axis=0) > 1e-10):
        raise ValueError("Periodic fit has no measurable spatial extent.")
    curve = _curve(controls, period_m)
    value = objective(curve, q, controls)
    if not np.isfinite(value):
        raise ValueError("Initial joint fit has a non-finite objective.")
    history = [FitIteration(0, value, 0.0, 0.0, 0.0, 0, 0, 0, 0)]
    status = "fixed_ols"
    if (
        settings.reproject
        or settings.huber_xy_m is not None
        or settings.huber_z_m is not None
    ):
        status = "iteration_limit"
        monitor = np.linspace(0, period_m, 4 * n, endpoint=False)
        for iteration in range(1, settings.max_iterations + 1):
            _, w_xy, w_z = _residual_terms(xyz - curve(q), settings)
            updated_q = q.copy()
            ambiguous = boundary = order_rejected = other_rejected = 0
            if settings.reproject:
                axis_weights = np.column_stack((w_xy, w_xy, w_z))
                try:
                    projections = project_local(
                        curve,
                        xyz,
                        anchors,
                        settings.corridor_m,
                        axis_weights=axis_weights,
                    )
                except (ValueError, np.linalg.LinAlgError):
                    status = "invalid_projection"
                    break
                ambiguous = int(projections.ambiguous.sum())
                boundary = int(projections.boundary.sum())
                original_dist = np.linalg.norm(
                    (xyz - curve(q)) * np.sqrt(axis_weights),
                    axis=1,
                )
                usable = np.isfinite(projections.q) & (
                    projections.distance <= original_dist + 1e-10
                )
                other_rejected = int((~usable).sum())
                usable &= ~(projections.ambiguous | projections.boundary)
                updated_q[usable] = projections.q[usable]
                order_rejected = _ordered_updates(q, updated_q, groups, period_m)
            try:
                new_design = (
                    _design(updated_q, period_m, n, 0) if settings.reproject else design
                )
                updated, new_xy, new_z = solve(new_design, w_xy, w_z)
                candidate = _curve(updated, period_m)
                next_value = objective(candidate, updated_q, updated)
            except (ValueError, np.linalg.LinAlgError):
                status = "invalid_update"
                break
            if not np.isfinite(next_value) or next_value > value + 1e-10 * max(
                1.0, value
            ):
                status = "objective_increase"
                break
            if next_value > value:
                status = "numerical_plateau"
                break
            improvement = (value - next_value) / max(value, 1e-12)
            step = float(np.max(np.abs(updated_q - q)))
            geometry_step = float(
                np.max(np.linalg.norm(candidate(monitor) - curve(monitor), axis=1))
            )
            history.append(
                FitIteration(
                    iteration,
                    next_value,
                    improvement,
                    step,
                    geometry_step,
                    ambiguous,
                    boundary,
                    order_rejected,
                    other_rejected,
                )
            )
            q, controls, curve, value = updated_q, updated, candidate, next_value
            cond_xy, cond_z = new_xy, new_z
            if (
                improvement <= settings.relative_tolerance
                and step <= settings.parameter_tolerance_m
                and geometry_step <= settings.geometry_tolerance_m
            ):
                status = "converged"
                break
    curve.c[-1] += center
    return JointFit(
        curve,
        q,
        controls + center,
        h,
        cond_xy,
        cond_z,
        status,
        tuple(history),
    )
