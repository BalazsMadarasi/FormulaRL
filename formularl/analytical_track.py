"""Arc-length planar fixtures with continuous curvature and local projection."""

from bisect import bisect_right
from cmath import exp
from dataclasses import dataclass
from math import atan2, cos, isfinite, pi, sin, sqrt
from typing import Protocol

import numpy as np
from scipy.special import fresnel

from formularl.geometry import FloatArray
from formularl.periodic import wrap_arc

PROJECTION_TOLERANCE_M = 1e-8


@dataclass(frozen=True, slots=True)
class TrackFrame:
    """Centreline position, orthonormal horizontal frame and metric curvature."""

    station_m: float
    x_m: float
    y_m: float
    tangent_x: float
    tangent_y: float
    curvature_inv_m: float
    half_width_m: float
    left_offset_m: float | None = None
    right_offset_m: float | None = None

    @property
    def left_limit_m(self) -> float:
        return self.half_width_m if self.left_offset_m is None else self.left_offset_m

    @property
    def right_limit_m(self) -> float:
        return (
            -self.half_width_m if self.right_offset_m is None else self.right_offset_m
        )

    @property
    def heading_rad(self) -> float:
        return atan2(self.tangent_y, self.tangent_x)

    @property
    def surface_normal(self) -> tuple[float, float, float]:
        return 0.0, 0.0, 1.0

    def offset_xy(self, lateral_m: float) -> tuple[float, float]:
        return (
            self.x_m - self.tangent_y * lateral_m,
            self.y_m + self.tangent_x * lateral_m,
        )

    @property
    def left_boundary_xy(self) -> tuple[float, float]:
        return self.offset_xy(self.left_limit_m)

    @property
    def right_boundary_xy(self) -> tuple[float, float]:
        return self.offset_xy(self.right_limit_m)


@dataclass(frozen=True, slots=True)
class TrackPosition:
    """Projection with both circular station and continuous signed station."""

    frame: TrackFrame
    unwrapped_station_m: float
    lateral_m: float
    heading_error_rad: float

    @property
    def left_clearance_m(self) -> float:
        return self.frame.left_limit_m - self.lateral_m

    @property
    def right_clearance_m(self) -> float:
        return self.lateral_m - self.frame.right_limit_m

    @property
    def on_track(self) -> bool:
        return self.frame.right_limit_m <= self.lateral_m <= self.frame.left_limit_m


@dataclass(frozen=True, slots=True)
class Projection:
    position: TrackPosition | None
    status: str

    @property
    def valid(self) -> bool:
        return self.position is not None


class DrivingTrack(Protocol):
    """Periodic horizontal station and signed normal-coordinate driving queries."""

    name: str
    length_m: float
    max_curvature_inv_m: float
    min_station_metric: float

    def frame(self, station_m: float) -> TrackFrame: ...

    def lookahead_curvatures(
        self, station_m: float, distances_m: tuple[float, ...]
    ) -> tuple[float, ...]: ...

    def project(
        self,
        x_m: float,
        y_m: float,
        heading_rad: float,
        *,
        previous_station_m: float | None = None,
        max_station_change_m: float | None = None,
    ) -> Projection: ...


@dataclass(frozen=True, slots=True)
class _Section:
    start_m: float
    origin: complex
    heading_rad: float
    curvature_inv_m: float
    slope_inv_m2: float

    def at(self, distance: float) -> tuple[complex, float, float]:
        k, a = self.curvature_inv_m, self.slope_inv_m2
        if a:
            # Complete the square in the integral of exp(i (k s + a s²/2)).
            scale = sqrt(abs(a) / pi)
            z0 = scale * k / a
            s0, c0 = fresnel(z0)
            s1, c1 = fresnel(z0 + scale * distance)
            integral = complex(c1 - c0, (s1 - s0) * (1 if a > 0 else -1)) / scale
            displacement = exp(1j * (self.heading_rad - k * k / (2 * a))) * integral
        else:
            half_turn = k * distance / 2
            chord = distance if not k else 2 * sin(half_turn) / k
            displacement = exp(1j * (self.heading_rad + half_turn)) * chord
        heading = self.heading_rad + distance * (k + a * distance / 2)
        return self.origin + displacement, heading, k + a * distance


class AnalyticalTrack:
    """A convex flat circuit made from one or two matched half turns."""

    min_station_metric = 1.0

    def __init__(
        self, name: str, width_m: float, pieces: tuple[tuple[float, float, float], ...]
    ) -> None:
        if not isfinite(width_m) or width_m <= 0 or not pieces:
            raise ValueError(
                "A track needs finite positive width and at least one piece."
            )
        if any(
            not all(map(isfinite, piece)) or piece[0] <= 0 or min(piece[1:]) < 0
            for piece in pieces
        ):
            raise ValueError(
                "Track pieces need positive lengths and nonnegative curvature."
            )
        if any(
            a[2] != b[1] for a, b in zip(pieces, (*pieces[1:], pieces[0]), strict=True)
        ):
            raise ValueError("Adjacent pieces must have matching curvature.")
        self.name = name
        self.width_m = width_m
        self.max_curvature_inv_m = max(max(k0, k1) for _, k0, k1 in pieces)
        if self.max_curvature_inv_m * width_m / 2 >= 1:
            raise ValueError(
                "The inner track boundary must have positive tangent scale."
            )
        self.pieces = pieces
        sections = []
        station, origin, heading = 0.0, 0j, 0.0
        for length, k0, k1 in pieces:
            section = _Section(station, origin, heading, k0, (k1 - k0) / length)
            sections.append(section)
            origin, heading, _ = section.at(length)
            station += length
        if abs(origin) > 1e-8 or abs(heading - 2 * pi) > 1e-10:
            raise ValueError("The convex circuit must close in position and turn once.")
        self.length_m = station
        self._sections = tuple(sections)
        self._starts = tuple(section.start_m for section in sections)
        self._grid_step = station / max(16, int(station / 2))
        self._grid = np.arange(max(16, int(station / 2))) * self._grid_step
        self._grid_xy = np.array([(p.x_m, p.y_m) for p in map(self.frame, self._grid)])

    @classmethod
    def circle(cls, radius_m: float = 65.0, width_m: float = 12.0) -> "AnalyticalTrack":
        if not isfinite(radius_m) or radius_m <= 0:
            raise ValueError("Circle radius must be positive and finite.")
        curvature = 1 / radius_m
        return cls("circle", width_m, ((2 * pi * radius_m, curvature, curvature),))

    @classmethod
    def circuit(cls, width_m: float = 12.0) -> "AnalyticalTrack":
        half = []
        for straight, radius in ((200.0, 50.0), (70.0, 85.0)):
            ramp = 24.0
            k = 1 / radius
            half.extend(
                (
                    (straight, 0.0, 0.0),
                    (ramp, 0.0, k),
                    (pi * radius / 2 - ramp, k, k),
                    (ramp, k, 0.0),
                )
            )
        return cls("analytical_circuit", width_m, tuple(half) * 2)

    def frame(self, station_m: float) -> TrackFrame:
        if not isfinite(station_m):
            raise ValueError("Track station must be finite.")
        s = station_m % self.length_m
        section = self._sections[bisect_right(self._starts, s) - 1]
        z, heading, curvature = section.at(s - section.start_m)
        return TrackFrame(
            s, z.real, z.imag, cos(heading), sin(heading), curvature, self.width_m / 2
        )

    def lookahead_curvatures(
        self, station_m: float, distances_m: tuple[float, ...]
    ) -> tuple[float, ...]:
        """Signed curvature at offsets ahead of a periodic station."""
        values = []
        for distance in distances_m:
            s = (station_m + distance) % self.length_m
            if not isfinite(s):
                raise ValueError("Lookahead coordinates must be finite.")
            section = self._sections[bisect_right(self._starts, s) - 1]
            values.append(
                section.curvature_inv_m + section.slope_inv_m2 * (s - section.start_m)
            )
        return tuple(values)

    def sample(self, spacing_m: float = 2.0) -> tuple[FloatArray, FloatArray]:
        if not isfinite(spacing_m) or spacing_m <= 0:
            raise ValueError("Track sample spacing must be positive and finite.")
        station = wrap_arc(np.arange(0, self.length_m, spacing_m), self.length_m)
        xy = np.array([(p.x_m, p.y_m) for p in map(self.frame, station)])
        return station, xy

    def _stationary_projection(
        self, x: float, y: float, heading: float, seed: float, limit: float
    ) -> TrackPosition | None:
        s = seed
        for _ in range(12):
            frame = self.frame(s)
            dx, dy = x - frame.x_m, y - frame.y_m
            along = dx * frame.tangent_x + dy * frame.tangent_y
            left = dy * frame.tangent_x - dx * frame.tangent_y
            metric = 1 - frame.curvature_inv_m * left
            if metric <= 1e-9:
                return None
            if abs(along) <= PROJECTION_TOLERANCE_M:
                error = heading - frame.heading_rad
                return TrackPosition(frame, s, left, atan2(sin(error), cos(error)))
            s += along / metric
            if abs(s - seed) > limit:
                return None
        return None

    def project(
        self,
        x_m: float,
        y_m: float,
        heading_rad: float,
        *,
        previous_station_m: float | None = None,
        max_station_change_m: float | None = None,
    ) -> Projection:
        """Project globally at initialization or locally inside a signed travel bound."""
        if not all(map(isfinite, (x_m, y_m, heading_rad))):
            raise ValueError("Projection requires a finite pose.")
        if previous_station_m is not None:
            if (
                not isfinite(previous_station_m)
                or max_station_change_m is None
                or not isfinite(max_station_change_m)
                or not 0 < max_station_change_m < self.length_m / 4
                or max_station_change_m * self.max_curvature_inv_m >= 0.5
            ):
                raise ValueError(
                    "Local projection needs a finite station and a short positive bound."
                )
            position = self._stationary_projection(
                x_m,
                y_m,
                heading_rad,
                previous_station_m,
                max_station_change_m,
            )
            return Projection(
                position, "ok" if position is not None else "local_projection_failed"
            )
        if max_station_change_m is not None:
            raise ValueError("A travel bound requires a previous station.")

        offset = self._grid_xy - (x_m, y_m)
        distance2 = np.einsum("ij,ij->i", offset, offset)
        if np.ptp(distance2) <= 1e-8:
            return Projection(None, "ambiguous_projection")
        candidates = np.flatnonzero(
            (distance2 <= np.roll(distance2, 1)) & (distance2 <= np.roll(distance2, -1))
        )
        solutions = []
        for idx in candidates:
            position = self._stationary_projection(
                x_m,
                y_m,
                heading_rad,
                float(self._grid[idx]),
                2 * self._grid_step,
            )
            if position is not None:
                solutions.append(position)
        if not solutions:
            return Projection(None, "no_projection")
        solutions.sort(key=lambda position: abs(position.lateral_m))
        best = solutions[0]
        if any(
            abs(abs(other.lateral_m) - abs(best.lateral_m)) <= 1e-7
            and abs(
                (other.frame.station_m - best.frame.station_m + self.length_m / 2)
                % self.length_m
                - self.length_m / 2
            )
            > 1e-5
            for other in solutions[1:]
        ):
            return Projection(None, "ambiguous_projection")
        return Projection(
            TrackPosition(
                best.frame, best.frame.station_m, best.lateral_m, best.heading_error_rad
            ),
            "ok",
        )
