"""Horizontal registration in projected metres, preserving the original XYZ frame."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares

from formularl.geometry import FloatArray


@dataclass(frozen=True)
class HorizontalTransform:
    """Apply a possible Y reflection, a counterclockwise rotation, scale and shift."""

    rotation_rad: float
    translation_m: tuple[float, float]
    scale: float = 1.0
    reflected: bool = False

    @property
    def matrix(self) -> FloatArray:
        cosine, sine = np.cos(self.rotation_rad), np.sin(self.rotation_rad)
        rotation = np.array([[cosine, -sine], [sine, cosine]])
        return self.scale * rotation * [1, -1 if self.reflected else 1]

    def apply(self, xy: ArrayLike) -> FloatArray:
        return np.asarray(xy, dtype=float) @ self.matrix.T + self.translation_m

    def inverse(self, xy: ArrayLike) -> FloatArray:
        return (
            (np.asarray(xy, dtype=float) - self.translation_m)
            @ self.matrix
            / (self.scale**2)
        )

    def vectors(self, vectors_xy: ArrayLike) -> FloatArray:
        """Transform displacement or tangent components without translation."""
        return np.asarray(vectors_xy, dtype=float) @ self.matrix.T


def _points(xy: ArrayLike, minimum: int) -> FloatArray:
    points = np.asarray(xy, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or len(points) < minimum
        or not np.isfinite(points).all()
    ):
        raise ValueError(f"Expected at least {minimum} finite XY points.")
    return points


def fit_control_points(
    source_xy: ArrayLike,
    target_xy: ArrayLike,
    *,
    sigma_m: ArrayLike | None = None,
    reflected: bool = False,
    similarity: bool = False,
) -> HorizontalTransform:
    """Fit corresponding controls with optional isotropic 1/sigma² weights.

    A noncollinear control network is required to discriminate handedness.
    ``sigma_m`` describes per-coordinate error and excludes shared systematics.
    """
    source = _points(source_xy, 3)
    target = _points(target_xy, 3)
    if source.shape != target.shape:
        raise ValueError("Every source control must have a target control.")
    sigma = (
        np.ones(len(source)) if sigma_m is None else np.asarray(sigma_m, dtype=float)
    )
    if sigma.shape != (len(source),) or not np.all(np.isfinite(sigma) & (sigma > 0)):
        raise ValueError("Control uncertainties must be finite and positive.")
    weights = (sigma.min() / sigma) ** 2
    center_source = np.average(source, axis=0, weights=weights)
    center_target = np.average(target, axis=0, weights=weights)
    x = (source - center_source) * [1, -1 if reflected else 1]
    y = target - center_target
    if min(np.linalg.matrix_rank(x), np.linalg.matrix_rank(y)) < 2:
        raise ValueError("Control points must span two dimensions in both frames.")
    dot = np.sum(weights * np.sum(x * y, axis=1))
    cross = np.sum(weights * (x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]))
    strength = np.hypot(dot, cross)
    variance = np.sum(weights * np.sum(x**2, axis=1))
    target_variance = np.sum(weights * np.sum(y**2, axis=1))
    if strength <= np.finfo(float).eps * np.sqrt(variance * target_variance):
        raise ValueError("Control points do not identify a unique rotation.")
    angle = float(np.arctan2(cross, dot))
    scale = float(strength / variance) if similarity else 1.0
    return _about_centers(angle, scale, reflected, center_source, center_target)


def _about_centers(
    angle: float,
    scale: float,
    reflected: bool,
    source_center: FloatArray,
    target_center: FloatArray,
) -> HorizontalTransform:
    angle = float(np.arctan2(np.sin(angle), np.cos(angle)))
    centered = HorizontalTransform(angle, (0.0, 0.0), scale, reflected)
    east, north = target_center - centered.vectors(source_center)
    return HorizontalTransform(angle, (float(east), float(north)), scale, reflected)


def reproject_xy(xy: ArrayLike, source_crs: str, target_crs: str) -> FloatArray:
    """Transform horizontal GIS coordinates in longitude/easting-first axis order."""
    from pyproj import Transformer

    points = _points(xy, 1)
    operation = Transformer.from_crs(
        source_crs, target_crs, always_xy=True, allow_ballpark=False
    )
    east, north = operation.transform(points[:, 0], points[:, 1], errcheck=True)
    return np.column_stack((east, north))


def _closed_arc(points: FloatArray) -> tuple[FloatArray, FloatArray]:
    closed = np.vstack((points, points[0]))
    run = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    if not np.all(run > 0):
        raise ValueError("Use a closed route with no repeated adjacent or seam points.")
    return closed, np.r_[0.0, np.cumsum(run)]


def _closed_interpolate(
    closed: FloatArray, arc: FloatArray, distance: FloatArray
) -> FloatArray:
    distance = distance % arc[-1]
    return np.column_stack(
        [np.interp(distance, arc, coordinate) for coordinate in closed.T]
    )


def _phase_seed(
    source: FloatArray,
    source_fraction: FloatArray,
    route: FloatArray,
    route_arc: FloatArray,
    use: NDArray[np.bool_],
    reflected: bool,
) -> tuple[HorizontalTransform, float]:
    """Seed nearest-segment optimization by scanning phase on constant-speed arcs."""
    x = source[use] * [1, -1 if reflected else 1]
    center_x = x.mean(axis=0)
    x -= center_x
    shift = np.arange(len(source)) / len(source) * route_arc[-1]
    target_s = shift[:, None] + source_fraction[use] * route_arc[-1]
    y = _closed_interpolate(route, route_arc, target_s.ravel()).reshape(
        len(shift), -1, 2
    )
    center_y = y.mean(axis=1)
    y -= center_y[:, None, :]
    dot = y[:, :, 0] @ x[:, 0] + y[:, :, 1] @ x[:, 1]
    cross = y[:, :, 1] @ x[:, 0] - y[:, :, 0] @ x[:, 1]
    loss = np.sum(y**2, axis=(1, 2)) - 2 * np.hypot(dot, cross)
    best = int(np.argmin(loss))
    seed = _about_centers(
        float(np.arctan2(cross[best], dot[best])),
        1.0,
        reflected,
        source[use].mean(axis=0),
        center_y[best],
    )
    return seed, float(shift[best])


@dataclass(frozen=True)
class RouteRegistration:
    """Provisional shape fit and a closest-point comparison for every query."""

    transform: HorizontalTransform
    phase_m: float
    route_arc_m: FloatArray
    route_xy_m: FloatArray
    lateral_m: FloatArray
    distance_m: FloatArray
    near_search_limit: NDArray[np.bool_]
    converged: bool


def fit_route(
    source_xy: ArrayLike,
    route_xy: ArrayLike,
    *,
    fit_mask: ArrayLike | None = None,
    reflected: bool = False,
    similarity: bool = False,
    search_half_window_m: float = 100.0,
    robust_scale_m: float = 3.0,
) -> RouteRegistration:
    """Fit point-to-segment distance on closed, co-directional course outlines.

    Both paths omit the repeated seam point. Distance is a route-shape diagnostic
    and includes unknown effects of lateral path choice and cartographic error.
    Progress is used to restrict candidate segments and is absent from the objective.
    """
    source = _points(source_xy, 4)
    route, route_arc = _closed_arc(_points(route_xy, 4))
    _, source_arc = _closed_arc(source)
    use = (
        np.ones(len(source), dtype=bool)
        if fit_mask is None
        else np.asarray(fit_mask, dtype=bool)
    )
    if use.shape != (len(source),) or np.count_nonzero(use) < 4:
        raise ValueError("Select at least four source points for a route fit.")
    if not (
        np.isfinite(robust_scale_m)
        and robust_scale_m > 0
        and 0 < search_half_window_m < route_arc[-1] / 2
    ):
        raise ValueError("Require a positive robust scale and a proper arc window.")
    source_fraction = source_arc[:-1] / source_arc[-1]
    seed, phase = _phase_seed(source, source_fraction, route, route_arc, use, reflected)
    expected = source_fraction * route_arc[-1] + phase
    starts = route[:-1]
    delta = np.diff(route, axis=0)
    length = np.diff(route_arc)
    middle = route_arc[:-1] + length / 2
    cyclic_delta = (middle - expected[:, None] + route_arc[-1] / 2) % route_arc[-1]
    candidate = np.abs(cyclic_delta - route_arc[-1] / 2) <= (
        search_half_window_m + length / 2
    )
    counts = candidate.sum(axis=1)
    indices = np.zeros((len(source), counts.max()), dtype=int)
    positions = np.arange(indices.shape[1]) < counts[:, None]
    indices[positions] = np.nonzero(candidate)[1]
    candidate_starts = starts[indices]
    candidate_delta = delta[indices]
    candidate_length = length[indices]
    source_center = source[use].mean(axis=0)
    target_center = seed.apply(source_center)

    def transform(parameters: FloatArray) -> HorizontalTransform:
        angle, east, north, *log_scale = parameters
        scale = float(np.exp(log_scale[0])) if similarity else 1.0
        return _about_centers(
            angle, scale, reflected, source_center, target_center + [east, north]
        )

    def project(xy: FloatArray, rows: NDArray[np.bool_]):
        segment_start = candidate_starts[rows]
        segment_delta = candidate_delta[rows]
        segment_length = candidate_length[rows]
        relative = xy[:, None, :] - segment_start
        fraction = np.clip(
            np.sum(relative * segment_delta, axis=2) / segment_length**2, 0, 1
        )
        distance_sq = np.sum((relative - fraction[..., None] * segment_delta) ** 2, 2)
        distance_sq[~positions[rows]] = np.inf
        best = distance_sq.argmin(axis=1)
        row = np.arange(len(xy))
        return (
            indices[rows][row, best],
            fraction[row, best],
            np.sqrt(distance_sq[row, best]),
        )

    def residual(parameters: FloatArray) -> FloatArray:
        return project(transform(parameters).apply(source[use]), use)[2]

    initial = [seed.rotation_rad, 0.0, 0.0]
    limits = np.array([np.inf, np.inf, np.inf])
    if similarity:
        initial.append(0.0)
        limits = np.r_[limits, np.log(2.0)]
    solution = least_squares(
        residual,
        initial,
        bounds=(-limits, limits),
        loss="soft_l1",
        f_scale=robust_scale_m,
        x_scale=[0.01, 1.0, 1.0, 0.01] if similarity else [0.01, 1.0, 1.0],
        max_nfev=100,
    )
    fitted = transform(solution.x)
    transformed = fitted.apply(source)
    segment, fraction, distance = project(transformed, np.ones_like(use))
    matched = starts[segment] + fraction[:, None] * delta[segment]
    arc = (route_arc[segment] + fraction * length[segment]) % route_arc[-1]
    unit_tangent = delta[segment] / length[segment, None]
    left = np.column_stack((-unit_tangent[:, 1], unit_tangent[:, 0]))
    lateral = np.sum((transformed - matched) * left, axis=1)
    gap = (arc - expected + route_arc[-1] / 2) % route_arc[-1] - route_arc[-1] / 2
    return RouteRegistration(
        fitted,
        phase,
        arc,
        matched,
        lateral,
        distance,
        np.abs(gap) >= search_half_window_m,
        solution.success,
    )
