"""Numerical operations on periodic XYZ splines parameterized in reference metres."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline, PPoly
from scipy.special import roots_legendre

from formularl.geometry import FloatArray
from formularl.periodic import BoolArray, wrap_arc

TANGENT_EPS = 1e-8
LENGTH_TOLERANCE_M = 1e-6
DUPLICATE_TOLERANCE_M = 1e-8


def unique_observations(
    q: FloatArray, xyz: FloatArray, period: float
) -> tuple[FloatArray, FloatArray]:
    """Average coincident parameters within a driver, including near the seam."""
    wrapped = wrap_arc(q, period)
    order = np.argsort(wrapped, kind="stable")
    wrapped = wrapped[order]
    gaps = np.diff(np.r_[wrapped, wrapped[0] + period])
    cut = (int(gaps.argmax()) + 1) % len(wrapped)
    u = np.r_[wrapped[cut:], wrapped[:cut] + period]
    values = xyz[np.r_[order[cut:], order[:cut]]]
    breaks = [0]
    for i in range(1, len(u)):
        if u[i] - u[breaks[-1]] > DUPLICATE_TOLERANCE_M:
            breaks.append(i)
    q = wrap_arc(np.array([g.mean() for g in np.split(u, breaks[1:])]), period)
    order = np.argsort(q)
    return q[order], np.array([g.mean(axis=0) for g in np.split(values, breaks[1:])])[
        order
    ]


def periodic_linear(
    q: FloatArray, xyz: FloatArray, grid: FloatArray, period: float, max_gap: float
) -> FloatArray:
    """Interpolate on the two cyclic neighbors when their span has support."""
    if not len(q):
        return np.full((len(grid), 3), np.nan)
    grid = wrap_arc(grid, period)
    knots, values = unique_observations(q, xyz, period)
    knots = np.r_[knots[-1] - period, knots, knots[0] + period]
    values = np.vstack((values[-1], values, values[0]))
    right = np.searchsorted(knots, grid, side="right")
    left = right - 1
    spans = knots[right] - knots[left]
    fraction = (grid - knots[left]) / spans
    support = spans <= max_gap
    interpolated = values[left] + fraction[:, None] * (values[right] - values[left])
    return np.where((support | (grid == knots[left]))[:, None], interpolated, np.nan)


def periodic_spline(q: FloatArray, xyz: FloatArray, period: float) -> CubicSpline:
    """Close explicitly at the origin so both seam limits can be evaluated."""
    if len(q) < 3 or q[0] != 0 or q[-1] >= period or np.any(np.diff(q) <= 0):
        raise ValueError(
            "Periodic knots must increase from zero and end before the period."
        )
    return CubicSpline(np.r_[q, period], np.vstack((xyz, xyz[0])), bc_type="periodic")


def _length(
    curve: PPoly,
    left: FloatArray,
    right: FloatArray,
    nodes: FloatArray,
    weights: FloatArray,
) -> FloatArray:
    width = right - left
    q = left[:, None] + width[:, None] * nodes
    return width * (np.linalg.norm(curve(q, 1), axis=-1) @ weights)


@dataclass(frozen=True)
class ArcMap:
    curve: PPoly
    cumulative_m: FloatArray
    order: int
    differences: tuple[float, ...]

    @property
    def length_m(self) -> float:
        return float(self.cumulative_m[-1])

    def at_distance(self, distance: FloatArray) -> FloatArray:
        """Invert length inside its own spline span by monotone bisection."""
        if np.any(~np.isfinite(distance) | (distance < 0) | (distance > self.length_m)):
            raise ValueError("Requested distance lies outside the fitted lap.")
        span = np.minimum(
            np.searchsorted(self.cumulative_m, distance, side="right") - 1,
            len(self.cumulative_m) - 2,
        )
        start, stop = self.curve.x[span], self.curve.x[span + 1]
        target = distance - self.cumulative_m[span]
        nodes, weights = roots_legendre(self.order)
        nodes, weights = (nodes + 1) / 2, weights / 2
        lower, upper = start.copy(), stop.copy()
        for _ in range(32):
            middle = (lower + upper) / 2
            before = _length(self.curve, start, middle, nodes, weights) < target
            lower, upper = (
                np.where(before, middle, lower),
                np.where(before, upper, middle),
            )
        return np.where(
            target == 0,
            start,
            np.where(distance == self.length_m, stop, (lower + upper) / 2),
        )

    def at_parameter(self, q: FloatArray) -> FloatArray:
        """Integrate to non-wrapped parameters, including both seam endpoints."""
        if np.any(~np.isfinite(q) | (q < self.curve.x[0]) | (q > self.curve.x[-1])):
            raise ValueError("Requested parameter lies outside the fitted lap.")
        spans = np.minimum(
            np.searchsorted(self.curve.x, q, side="right") - 1, len(self.curve.x) - 2
        )
        nodes, weights = roots_legendre(self.order)
        return self.cumulative_m[spans] + _length(
            self.curve, self.curve.x[spans], q, (nodes + 1) / 2, weights / 2
        )

    def uniform(self, spacing_m: float = 1.0) -> tuple[FloatArray, FloatArray]:
        if not np.isfinite(spacing_m) or spacing_m <= 0:
            raise ValueError("Sample spacing must be finite and positive.")
        n = max(1, round(self.length_m / spacing_m))
        distance = np.linspace(0, self.length_m, n, endpoint=False)
        return distance, self.at_distance(distance)


def arc_map(curve: PPoly) -> ArcMap:
    """Integrate tangent magnitude span by span, with an order-doubling check."""
    previous = None
    differences = []
    for order in (8, 16, 32, 64, 128):
        nodes, weights = roots_legendre(order)
        lengths = _length(
            curve, curve.x[:-1], curve.x[1:], (nodes + 1) / 2, weights / 2
        )
        if previous is not None:
            differences.append(float(np.abs(lengths - previous).sum()))
            if differences[-1] <= LENGTH_TOLERANCE_M:
                cumulative = np.r_[0.0, np.cumsum(lengths)]
                if np.any(np.diff(cumulative) <= 0):
                    raise ValueError(
                        "A zero-length spline span makes the arc inverse non-unique."
                    )
                return ArcMap(curve, cumulative, order, tuple(differences))
        previous = lengths
    raise ValueError(
        f"Spline arc integration did not converge: last difference {differences[-1]:.3g} m."
    )


def differential_geometry(v: FloatArray, a: FloatArray) -> dict[str, FloatArray]:
    """Derivatives of grade and curvature for an arbitrary regular parameter."""
    horizontal = np.linalg.norm(v[:, :2], axis=1)
    speed = np.linalg.norm(v, axis=1)
    usable = (speed > TANGENT_EPS) & (horizontal > TANGENT_EPS)
    grade = np.divide(
        100 * v[:, 2], horizontal, out=np.full_like(speed, np.nan), where=usable
    )
    h_rate = np.divide(
        np.sum(v[:, :2] * a[:, :2], axis=1),
        horizontal,
        out=np.full_like(speed, np.nan),
        where=usable,
    )
    return {
        "tangent_magnitude": speed,
        "inclination_deg": np.where(
            speed > TANGENT_EPS, np.degrees(np.arctan2(v[:, 2], horizontal)), np.nan
        ),
        "gradient_pct": grade,
        "horizontal_curvature_inv_m": np.divide(
            v[:, 0] * a[:, 1] - v[:, 1] * a[:, 0],
            horizontal**3,
            out=np.full_like(speed, np.nan),
            where=usable,
        ),
        "vertical_curvature_inv_m": np.divide(
            horizontal * a[:, 2] - v[:, 2] * h_rate,
            speed**3,
            out=np.full_like(speed, np.nan),
            where=usable,
        ),
    }


@dataclass(frozen=True)
class LocalProjection:
    q: FloatArray
    boundary: BoolArray
    ambiguous: BoolArray
    distance: FloatArray


def _stationary_roots(coefficients: FloatArray) -> FloatArray:
    """Solve the span distance derivative in batches of equal degree."""
    roots = np.full((len(coefficients), 5), np.nan)
    tolerance = 64 * np.finfo(float).eps * np.max(np.abs(coefficients), axis=1)
    degree = np.max(
        np.where(np.abs(coefficients) > tolerance[:, None], np.arange(6), 0), axis=1
    )
    for k in range(1, 6):
        rows = np.flatnonzero(degree == k)
        if not rows.size:
            continue
        values = coefficients[rows, :k] / coefficients[rows, k, None]
        if k == 1:
            roots[rows, 0] = -values[:, 0]
            continue
        companion = np.zeros((len(rows), k, k))
        idx = np.arange(k - 1)
        companion[:, idx + 1, idx] = 1
        companion[:, :, -1] = -values
        eigenvalues = np.linalg.eigvals(companion)
        roots[rows, :k] = np.where(
            np.abs(eigenvalues.imag) <= 1e-8, eigenvalues.real, np.nan
        )
    return roots


def project_local(
    curve: PPoly,
    xyz: FloatArray,
    expected: FloatArray,
    radius: float,
    *,
    axis_weights: FloatArray | None = None,
    ambiguity_distance: float = 0.25,
    ambiguity_separation: float = 8.0,
) -> LocalProjection:
    """Minimize weighted distance in an immutable corridor around each seed.

    Each span uses a unit local parameter. The candidates are span bounds and
    real roots of the quintic derivative of squared distance. Ambiguity
    compares separated stationary minima in the corridor.
    """
    period = curve.x[-1]
    if curve.x[0] != 0 or not 0 < radius < period / 2:
        raise ValueError("Projection needs a zero-based period and a local radius.")
    if xyz.shape != (len(expected), 3) or expected.ndim != 1:
        raise ValueError("Projection needs one XYZ point and anchor per observation.")
    if axis_weights is None:
        axis_weights = np.array([1.0, 1.0, 0.0])
    weights = np.broadcast_to(axis_weights, xyz.shape)
    if (
        not np.isfinite(weights).all()
        or np.any(weights < 0)
        or np.any(weights.max(axis=1) == 0)
    ):
        raise ValueError("Projection weights need positive mass and finite axes.")
    usable = np.isfinite(expected) & np.all(np.isfinite(xyz) | (weights == 0), axis=1)
    rows = np.flatnonzero(usable)
    result, distance = np.full(len(xyz), np.nan), np.full(len(xyz), np.nan)
    boundary, ambiguous = np.zeros(len(xyz), dtype=bool), np.zeros(len(xyz), dtype=bool)
    if not rows.size:
        return LocalProjection(result, boundary, ambiguous, distance)

    widths = np.diff(curve.x)
    coefficients = np.moveaxis(
        (curve.c * widths[None, :, None] ** np.arange(3, -1, -1)[:, None, None])[::-1],
        1,
        0,
    )
    starts = np.r_[curve.x[:-1] - period, curve.x[:-1], curve.x[:-1] + period]
    ends = np.r_[curve.x[1:] - period, curve.x[1:], curve.x[1:] + period]
    anchor = wrap_arc(expected[rows], period)
    first = np.searchsorted(ends, anchor - radius, side="right")
    stop = np.searchsorted(starts, anchor + radius)
    counts = stop - first
    groups = np.repeat(np.arange(len(rows)), counts)
    spans = (
        first[groups]
        + np.arange(len(groups))
        - np.repeat(np.cumsum(counts) - counts, counts)
    )
    span_width = widths[spans % len(widths)]
    local = coefficients[spans % len(widths)].copy()
    point_weights = weights[rows[groups]]
    local[:, 0] -= np.where(point_weights > 0, xyz[rows[groups]], 0)
    local *= np.sqrt(point_weights[:, None, :])
    derivative = np.zeros((len(groups), 6))
    for power in range(1, 4):
        derivative[:, power - 1 : power + 3] += power * np.einsum(
            "nkd,nd->nk", local, local[:, power]
        )
    lo = np.maximum(0, (anchor[groups] - radius - starts[spans]) / span_width)
    hi = np.minimum(1, (anchor[groups] + radius - starts[spans]) / span_width)
    roots = _stationary_roots(derivative)
    roots[(roots < lo[:, None] - 1e-10) | (roots > hi[:, None] + 1e-10)] = np.nan
    roots = np.clip(roots, lo[:, None], hi[:, None])
    candidates = np.column_stack((lo, roots, hi))
    powers = candidates[:, :, None] ** np.arange(4)
    offsets = np.einsum("ntk,nkd->ntd", powers, local)
    norms = np.linalg.norm(offsets, axis=-1)
    norms[~np.isfinite(candidates)] = np.inf
    params = starts[spans, None] + span_width[:, None] * candidates
    local_winner = norms.argmin(axis=1)
    idx = np.arange(len(spans))
    min_norms = norms[idx, local_winner]
    order = np.lexsort((min_norms, groups))
    best = order[np.r_[True, np.diff(groups[order]) != 0]]
    q = params[best, local_winner[best]]
    result[rows] = expected[rows] + (q - anchor)
    distance[rows] = min_norms[best]
    boundary[rows] = np.abs(q - anchor) >= radius - 1e-7

    slopes = np.einsum(
        "ntk,nk->nt",
        roots[:, :, None] ** np.arange(5),
        derivative[:, 1:] * np.arange(1, 6),
    )
    alternate = np.any(
        (slopes >= 0)
        & (norms[:, 1:-1] <= distance[rows[groups], None] + ambiguity_distance)
        & (np.abs(params[:, 1:-1] - q[groups, None]) > ambiguity_separation),
        axis=1,
    )
    np.logical_or.at(ambiguous, rows[groups], alternate)
    return LocalProjection(result, boundary, ambiguous, distance)


def project_xy(
    curve: PPoly, xyz: FloatArray, expected: FloatArray, radius: float
) -> FloatArray:
    """Return continuous XY minima for the original baseline interface."""
    return project_local(curve, xyz, expected, radius).q


def coordinate_extrema(curve: PPoly) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return exact axis extrema and maximum excess outside each knot interval box."""
    low, high, excess = np.empty(3), np.empty(3), np.zeros(3)
    for axis in range(3):
        coordinate = PPoly(curve.c[:, :, axis], curve.x, extrapolate=False)
        knots = coordinate(curve.x)
        q = coordinate.derivative().roots(extrapolate=False)
        q = q[np.isfinite(q) & (q > curve.x[0]) & (q < curve.x[-1])]
        values = coordinate(q)
        low[axis], high[axis] = (
            np.min(np.r_[knots, values]),
            np.max(np.r_[knots, values]),
        )
        if values.size:
            i = np.searchsorted(curve.x, q, side="right") - 1
            below = np.minimum(knots[i], knots[i + 1]) - values
            above = values - np.maximum(knots[i], knots[i + 1])
            excess[axis] = max(0.0, below.max(), above.max())
    return low, high, excess
