"""Periodic offset geometry and constrained offline fitting on the Spa surface."""

from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.sparse import bmat, csr_matrix, eye
from scipy.spatial import cKDTree

from formularl.spa_track import SpaTrack

KERB_WIDTH_ERROR_M = 0.2
# Kerbs that rise higher than this could touch the floor of the car. It is an
# assumption of the order of a Formula 1 ride height, not a measurement.
KERB_RISE_LIMIT_M = 0.05


@dataclass(frozen=True)
class Footprint:
    """Horizontal planning envelope, measured from the CG."""

    half_width_m: float = 1.0
    front_m: float = 2.8
    rear_m: float = 2.8
    paint_margin_m: float = 0.5
    # How far the body may pass a painted line that has a measured kerb behind it.
    kerb_use_m: float = 0.0

    def __post_init__(self):
        sizes = (self.half_width_m, self.front_m, self.rear_m, self.paint_margin_m)
        if not np.isfinite(sizes).all() or min(sizes) <= 0 or max(sizes[:3]) > 4:
            raise ValueError("Invalid Spa planning footprint or margin")
        # The centre of the car must stay inside the line.
        if not 0 <= self.kerb_use_m < self.half_width_m:
            raise ValueError("Invalid Spa kerb allowance")

    def margin(self, evidence):
        if evidence.boundary_conflict or evidence.boundary_source == "nominal":
            return self.paint_margin_m + 1.0
        if evidence.boundary_source == "paint":
            return self.paint_margin_m
        return self.paint_margin_m + 0.5

    def margins(self, track: SpaTrack, station: float) -> tuple[float, float]:
        """Room the body keeps to the right and left line, negative on a kerb."""
        evidence = track.evidence(station)
        margin = self.margin(evidence)
        if not self.kerb_use_m or margin > self.paint_margin_m:
            return margin, margin
        return tuple(
            -min(self.kerb_use_m, width - KERB_WIDTH_ERROR_M, reach)
            if width
            else margin
            for width, reach in zip(
                track.kerb_widths(station),
                track.kerb_reach(station, KERB_RISE_LIMIT_M),
                strict=True,
            )
        )


def periodic_basis(station, length, count):
    """Value and station derivatives of a uniform periodic cubic B-spline."""
    spacing = length / count
    position = (station % length) / spacing
    span = np.floor(position).astype(int)
    t = position - span
    columns = (span[:, None] + np.arange(-1, 3)) % count
    rows = np.repeat(np.arange(len(station)), 4)
    values = (
        np.column_stack(
            (
                (1 - t) ** 3,
                4 - 6 * t**2 + 3 * t**3,
                1 + 3 * t + 3 * t**2 - 3 * t**3,
                t**3,
            )
        )
        / 6
    )
    first = np.column_stack(
        (-((1 - t) ** 2), -4 * t + 3 * t**2, 1 + 2 * t - 3 * t**2, t**2)
    ) / (2 * spacing)
    second = np.column_stack((1 - t, 3 * t - 2, 1 - 3 * t, t)) / spacing**2
    matrices = tuple(
        csr_matrix((v.ravel(), (rows, columns.ravel())), shape=(len(station), count))
        for v in (values, first, second)
    )
    return matrices, columns


@dataclass(frozen=True)
class LineSamples:
    station: np.ndarray
    offset: np.ndarray
    position: np.ndarray
    tangent: np.ndarray
    left: np.ndarray
    normal: np.ndarray
    metric: np.ndarray
    chart_metric: np.ndarray
    curvature: np.ndarray
    normal_curvature: np.ndarray

    @property
    def segment_lengths(self):
        """Integrate the metric on a uniform grid of endpoints and midpoints."""
        start = self.metric[::2]
        ds = 2 * (self.station[1] - self.station[0])
        return ds / 6 * (start + 4 * self.metric[1::2] + np.roll(start, -1))


class StationGrid:
    """Cache reference geometry while optimizing a line on a fixed station grid."""

    def __init__(
        self,
        track: SpaTrack,
        count: int,
        knots: int,
        footprint: Footprint,
        *,
        stations=None,
    ):
        self.track = track
        self.station = (
            np.linspace(0, track.length_m, 2 * count, endpoint=False)
            if stations is None
            else stations
        )
        surface = [track.surface(float(s)) for s in self.station]
        frame = [v.frame for v in surface]
        self.center = np.array([v.position for v in surface])
        self.direction = np.array([(f.tangent_x, f.tangent_y) for f in frame])
        self.perpendicular = self.direction[:, ::-1] * [-1, 1]
        self.k = np.array([f.curvature_inv_m for f in frame])
        self.bank = np.array([v.crossfall_slope for v in surface])
        self.derivatives = np.array(
            [track.station_derivatives(float(s)) for s in self.station]
        ).T
        self.limits = np.array([(f.right_limit_m, f.left_limit_m) for f in frame])
        self.margins = np.array(
            [footprint.margins(track, float(s)) for s in self.station]
        )
        self.basis, self.support = periodic_basis(self.station, track.length_m, knots)

    def geometry(self, offset, first, second):
        m, m1, k1, z1, z2, b1, b2 = self.derivatives
        chart = m * (1 - self.k * offset)
        turn = m * self.k
        chart_derivative = m1 * (1 - self.k * offset) - m * (
            k1 * offset + self.k * first
        )
        dx = chart[:, None] * self.direction + first[:, None] * self.perpendicular
        ddx = (chart_derivative - first * turn)[:, None] * self.direction + (
            chart * turn + second
        )[:, None] * self.perpendicular
        dz = z1 + b1 * offset + self.bank * first
        ddz = z2 + b2 * offset + 2 * b1 * first + self.bank * second
        derivative = np.column_stack((dx, dz))
        acceleration = np.column_stack((ddx, ddz))
        slope = (z1 + b1 * offset) / chart
        gradient = (
            slope[:, None] * self.direction + self.bank[:, None] * self.perpendicular
        )
        upward = np.column_stack((-gradient, np.ones(len(offset))))
        normal = upward / np.linalg.norm(upward, axis=1)[:, None]
        metric = np.linalg.norm(derivative, axis=1)
        tangent = derivative / metric[:, None]
        left = np.cross(normal, tangent)
        curvature = np.einsum("ij,ij->i", left, acceleration) / metric**2
        normal_curvature = np.einsum("ij,ij->i", normal, acceleration) / metric**2
        return tangent, left, normal, metric, chart, curvature, normal_curvature

    def line(self, coefficients):
        offset, first, second = (matrix @ coefficients for matrix in self.basis)
        position = self.center + offset[:, None] * np.column_stack(
            (self.perpendicular, self.bank)
        )
        return LineSamples(
            self.station, offset, position, *self.geometry(offset, first, second)
        )

    def corridor(self, footprint: Footprint):
        """Offsets allowed at each sample by the edges, margins and local chart."""
        erosion = self.margins + footprint.half_width_m + 0.15
        lower = self.limits[:, 0] + erosion[:, 0]
        upper = self.limits[:, 1] - erosion[:, 1]
        # Reserve a positive chart metric in the optimization itself.
        curvature = self.k
        positive = curvature > 0
        negative = curvature < 0
        upper[positive] = np.minimum(upper[positive], 0.8 / curvature[positive])
        lower[negative] = np.maximum(lower[negative], 0.8 / curvature[negative])
        return lower, upper

    def coefficient_bounds(self, footprint: Footprint):
        # The nonnegative spline basis sums to one. Restrict every contributing
        # coefficient to the intersection of its sampled corridor bounds. This is
        # sufficient but wastes width wherever an edge moves within four knots.
        lower, upper = self.corridor(footprint)
        count = self.basis[0].shape[1]
        low = np.full(count, -np.inf)
        high = np.full(count, np.inf)
        np.maximum.at(low, self.support.ravel(), np.repeat(lower, 4))
        np.minimum.at(high, self.support.ravel(), np.repeat(upper, 4))
        if np.any(low > high):
            raise ValueError("The chosen spline support has an empty planning corridor")
        return low, high


def smoothest_line(grid, footprint):
    """Coefficients of the least bent offset spline inside the sampled corridor.

    Unlike ``coefficient_bounds`` this needs no width that all four knots share, so
    it also starts the optimizer where a narrow road moves across its reference.
    """
    lower, upper = grid.corridor(footprint)
    basis, count = grid.basis[0], grid.basis[0].shape[1]
    bend = eye(count) * -2 + sum(
        csr_matrix((np.ones(count), (np.arange(count), (np.arange(count) + k) % count)))
        for k in (-1, 1)
    )
    slack = eye(count)
    result = linprog(
        np.r_[np.zeros(count), np.ones(count)],
        A_ub=bmat(
            [[basis, None], [-basis, None], [bend, -slack], [-bend, -slack]], "csr"
        ),
        b_ub=np.r_[upper, -lower, np.zeros(2 * count)],
        bounds=[(None, None)] * count + [(0, None)] * count,
        method="highs",
    )
    if result.x is None:
        raise ValueError("The road is too narrow for the car and its margins")
    return result.x[:count]


def minimum_curvature(grid, bounds, iterations):
    """Fit the integral of geodesic curvature squared with a small length cost."""
    lower, upper = bounds
    initial = np.clip(np.zeros(len(lower)), lower, upper)
    spacing = grid.station[1] - grid.station[0]

    def integrand(offset, first, second):
        _, _, _, metric, _, curvature, _ = grid.geometry(offset, first, second)
        return (curvature**2 + 1e-5) * metric + 1e-7 * offset**2

    def objective(coefficients):
        values = [matrix @ coefficients for matrix in grid.basis]
        result = integrand(*values)
        gradient = np.zeros(len(coefficients))
        for i, matrix in enumerate(grid.basis):
            plus, minus = values.copy(), values.copy()
            plus[i] = plus[i] + 1e-5
            minus[i] = minus[i] - 1e-5
            gradient += matrix.T @ ((integrand(*plus) - integrand(*minus)) / 2e-5)
        return spacing * result.sum(), spacing * gradient

    result = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(lower, upper, strict=True)),
        options={"maxiter": iterations, "ftol": 1e-11, "gtol": 1e-8},
    )
    return initial, result


def has_crossing(xy):
    """Find intersections between nonadjacent chords on the dense periodic mesh."""
    end = np.roll(xy, -1, axis=0)
    delta = end - xy
    radius = np.linalg.norm(delta, axis=1).max()
    if radius <= 0:
        return True
    i, j = cKDTree((xy + end) / 2).query_pairs(radius, output_type="ndarray").T
    keep = (j - i > 1) & (j - i < len(xy) - 1)
    i, j = i[keep], j[keep]

    def cross(a, b):
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    side_a = cross(delta[i], xy[j] - xy[i]) * cross(delta[i], end[j] - xy[i])
    side_b = cross(delta[j], xy[i] - xy[j]) * cross(delta[j], end[i] - xy[j])
    boxes = np.all(
        np.maximum(np.minimum(xy[i], end[i]), np.minimum(xy[j], end[j]))
        <= np.minimum(np.maximum(xy[i], end[i]), np.maximum(xy[j], end[j])),
        axis=1,
    )
    return bool(np.any((side_a <= 0) & (side_b <= 0) & boxes))


def geometry_report(grid, line, footprint, *, require_margin=True):
    """Audit the dense trajectory and rectangular footprint against the frozen track."""
    track = grid.track
    limits = grid.limits
    cg_clearance = np.minimum(line.offset - limits[:, 0], limits[:, 1] - line.offset)
    xy = line.position[:, :2]
    headings = np.arctan2(line.tangent[:, 1], line.tangent[:, 0])
    forward = np.column_stack((np.cos(headings), np.sin(headings)))
    left = forward[:, ::-1] * [-1, 1]
    footprint_clearance = np.inf
    margin_clearance = np.inf
    projection_errors = 0
    expected_branch = min(8.0, 0.49 / track.max_curvature_inv_m)
    for i, station in enumerate(grid.station):
        heading = float(headings[i])
        center = track.project(*xy[i], heading)
        if (
            center.position is None
            or abs(
                (center.position.frame.station_m - station + track.length_m / 2)
                % track.length_m
                - track.length_m / 2
            )
            > 1e-4
        ):
            projection_errors += 1
        for longitudinal in (-footprint.rear_m, 0.0, footprint.front_m):
            for lateral in (-footprint.half_width_m, footprint.half_width_m):
                corner = xy[i] + longitudinal * forward[i] + lateral * left[i]
                projected = track.project(
                    *corner,
                    heading,
                    previous_station_m=float(station),
                    max_station_change_m=expected_branch,
                )
                if projected.position is None:
                    projection_errors += 1
                    continue
                position = projected.position
                clearances = (
                    position.lateral_m - position.frame.right_limit_m,
                    position.frame.left_limit_m - position.lateral_m,
                )
                footprint_clearance = min(footprint_clearance, *clearances)
                there = footprint.margins(track, position.frame.station_m)
                for clearance, *required in zip(
                    clearances, grid.margins[i], there, strict=True
                ):
                    margin_clearance = min(margin_clearance, clearance - max(required))
    crossing = has_crossing(xy)
    curvature_step = np.roll(line.curvature, -1) - line.curvature
    segment_lengths = line.segment_lengths
    return {
        "feasible": bool(
            np.isfinite(line.position).all()
            and np.isfinite(line.curvature).all()
            and line.chart_metric.min() > 0
            and segment_lengths.min() > 0
            and cg_clearance.min() > 0
            and footprint_clearance > -footprint.kerb_use_m
            and (margin_clearance >= 0 if require_margin else True)
            and not crossing
            and not projection_errors
        ),
        "samples": len(xy),
        "sample_spacing_m": float(grid.station[1]),
        "path_length_m": float(segment_lengths.sum()),
        "abs_curvature_p50_p95_p99_inv_m": np.quantile(
            abs(line.curvature), [0.50, 0.95, 0.99]
        ).tolist(),
        "peak_abs_curvature_inv_m": float(abs(line.curvature).max()),
        "absolute_curvature_variation_inv_m": float(abs(curvature_step).sum()),
        "curvature_squared_integral_inv_m": float(
            (line.curvature**2 * line.metric).mean() * track.length_m
        ),
        "min_cg_clearance_m": float(cg_clearance.min()),
        "min_footprint_clearance_m": float(footprint_clearance)
        if np.isfinite(footprint_clearance)
        else None,
        "min_footprint_margin_residual_m": float(margin_clearance)
        if np.isfinite(margin_clearance)
        else None,
        "uncertainty_margin_enforced": require_margin,
        "min_chart_metric": float(line.chart_metric.min()),
        "self_intersection": crossing,
        "projection_errors": projection_errors,
        "seam_curvature_sample_change_inv_m": float(curvature_step[-1]),
    }


def station_count(length, spacing):
    return max(4, ceil(length / spacing))


def seam_report(line):
    """Compare one-sided estimates of pose, tangent and curvature at station zero."""
    position, tangent, curvature = (
        float(np.linalg.norm((2 * values[1] - values[0]) - (2 * values[2] - values[3])))
        for values in (line.position, line.tangent, line.curvature)
    )
    return {
        "seam_position_residual_m": position,
        "seam_tangent_residual": tangent,
        "seam_curvature_residual_inv_m": curvature,
        "seam_continuous": position < 1e-4 and tangent < 1e-5 and curvature < 2e-5,
    }
