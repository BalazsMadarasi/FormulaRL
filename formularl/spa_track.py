"""Continuous provisional Spa corridor and local horizontal projection."""

import json
from dataclasses import dataclass
from hashlib import sha256
from math import atan2, cos, hypot, isfinite, sin, sqrt
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from formularl.analytical_track import (
    PROJECTION_TOLERANCE_M,
    Projection,
    TrackFrame,
    TrackPosition,
)

DEFAULT_SPA_GEOMETRY = Path("outputs/spa_simulation/spa_v1.npz")
GEOMETRY_VERSION = 1
# Median stations where six 2025 qualifying laps opened and closed the rear wing.
SPA_DRS_ZONES_M = ((1604.5, 2294.0), (6815.0, 263.0))
BOUNDARY_SOURCES = ("nominal", "paint", "interpolation", "nominal_transition")
BANK_SOURCES = ("zero_assumption", "historical_informed", "taper", "lidar_2022")

# 2025 Formula 1 cars may be 2.0 m wide, on 0.305 m front and 0.405 m rear tyres.
CAR_HALF_WIDTH_M = 1.0
TYRE_WIDTH_M = 0.355
# Heights of a kerb fade in over this distance at its ends.
KERB_RAMP_M = 5.0

Vector3 = tuple[float, float, float]
HeightDerivatives = tuple[float, float, float, float, float]


@dataclass(frozen=True, slots=True)
class SurfaceEvidence:
    boundary_source: str
    boundary_conflict: bool
    historical_bank_source: str


@dataclass(frozen=True, slots=True)
class SpaSurface:
    frame: TrackFrame
    lateral_m: float
    position: Vector3
    longitudinal: Vector3
    lateral: Vector3
    normal: Vector3
    grade_rad: float
    bank_rad: float
    crossfall_slope: float
    height_derivatives: HeightDerivatives

    @property
    def on_corridor(self) -> bool:
        return self.frame.right_limit_m <= self.lateral_m <= self.frame.left_limit_m

    def normal_curvature(self, heading_x: float, heading_y: float) -> float:
        """Signed normal curvature along a horizontal heading lifted to the road."""
        gx, gy, hxx, hxy, hyy = self.height_derivatives
        vertical = gx * heading_x + gy * heading_y
        speed2 = heading_x**2 + heading_y**2 + vertical**2
        hessian = hxx * heading_x**2 + 2 * hxy * heading_x * heading_y
        hessian += hyy * heading_y**2
        return self.normal[2] * hessian / speed2


def _quintic(c: tuple[float, ...], t: float) -> float:
    a, b, d, e, f, g = c
    return ((((a * t + b) * t + d) * t + e) * t + f) * t + g


def _first(c: tuple[float, ...], t: float) -> float:
    a, b, d, e, f, _ = c
    return (((5 * a * t + 4 * b) * t + 3 * d) * t + 2 * e) * t + f


def _second(c: tuple[float, ...], t: float) -> float:
    a, b, d, e, _, _ = c
    return ((20 * a * t + 12 * b) * t + 6 * d) * t + 2 * e


def _third(c: tuple[float, ...], t: float) -> float:
    a, b, d, _, _, _ = c
    return (60 * a * t + 24 * b) * t + 6 * d


def _cubic(c: tuple[float, ...], t: float) -> float:
    a, b, d, e = c
    return ((a * t + b) * t + d) * t + e


class SpaTrack:
    """Horizontal arc station on a periodic quintic, with a height-graph surface."""

    name = "spa"

    def __init__(
        self, arrays: dict[str, np.ndarray], manifest: dict, historical_bank: bool
    ) -> None:
        self.manifest = manifest
        self.geometry_sha256: str = manifest["geometry_sha256"]
        self.length_m = float(manifest["simulation_horizontal_length_m"])
        self.reference_length_m = float(manifest["reference_3d_length_m"])
        self.max_curvature_inv_m = float(manifest["max_projection_curvature_inv_m"])
        self.min_station_metric = float(manifest["min_centerline_station_metric"])
        # A surface measured along the whole lap is part of the track, not an option.
        self.historical_bank = historical_bank or bool(manifest.get("measured_surface"))
        # Opening and closing stations. Without zones the wing stays closed.
        self.drs_zones: tuple[tuple[float, float], ...] = ()
        # Stretches with other grip than the road: start, stop and share of its grip.
        # Assumed conditions for robustness studies. Drivers are not told.
        self.grip_patches: tuple[tuple[float, float, float], ...] = ()
        # Measured kerbs beyond the white lines, in frozen reference stations.
        self.kerbs: list[dict] = manifest.get("kerbs", [])
        # Grip of a kerb relative to asphalt. No measurement exists, so dry paint
        # counts as asphalt unless a study sets another value.
        self.kerb_grip = 1.0
        xyz = arrays["xyz_coefficients"]
        profiles = arrays["profile_coefficients"]
        self._count = len(xyz)
        reference = arrays["reference_station_m"]
        evidence = arrays["evidence_reference_station_m"]
        codes = arrays["evidence_codes"]
        if (
            not all(
                isfinite(value) and value > 0
                for value in (
                    self.length_m,
                    self.reference_length_m,
                    self.max_curvature_inv_m,
                    self.min_station_metric,
                )
            )
            or self._count < 5
            or xyz.shape != (self._count, 3, 6)
            or profiles.shape != (self._count, 3, 4)
            or reference.shape != (self._count + 1,)
            or evidence.ndim != 1
            or not len(evidence)
            or codes.shape != (len(evidence), 3)
            or not np.issubdtype(codes.dtype, np.integer)
            or not all(np.isfinite(values).all() for values in arrays.values())
            or reference[0] != 0
            or reference[-1] != self.reference_length_m
            or np.any(np.diff(reference) <= 0)
            or evidence[0] != 0
            or evidence[-1] >= self.reference_length_m
            or np.any(np.diff(evidence) <= 0)
            or np.any(codes < 0)
            or np.any(codes >= (len(BOUNDARY_SOURCES), 2, len(BANK_SOURCES)))
        ):
            raise ValueError("Invalid Spa simulation coefficient or provenance data.")
        self.spacing_m = self.length_m / self._count
        self._inverse_spacing = 1 / self.spacing_m
        self._stations = np.linspace(0, self.length_m, self._count + 1)
        self._reference_stations = reference
        self._evidence_station = evidence
        self._evidence_codes = codes
        self._xyz = tuple(tuple(map(tuple, row)) for row in xyz.tolist())
        self._profiles = tuple(tuple(map(tuple, row)) for row in profiles.tolist())
        self._index = cKDTree(xyz[:, :2, -1])
        self._edges = profiles[:, :2].reshape(self._count, 8)
        self._kerb_table = self._build_kerbs()

    @classmethod
    def load(
        cls, path: Path | str = DEFAULT_SPA_GEOMETRY, *, historical_bank: bool = False
    ) -> "SpaTrack":
        path = Path(path)
        manifest_path = path.with_suffix(".manifest.json")
        if not path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(
                f"Spa simulation geometry and its manifest must exist at {path}. "
                "Run python -m scripts.build_spa_simulation."
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != GEOMETRY_VERSION:
            raise ValueError("Unsupported Spa simulation geometry schema.")
        if sha256(path.read_bytes()).hexdigest() != manifest.get("geometry_sha256"):
            raise ValueError("Spa simulation geometry checksum mismatch.")
        with np.load(path, allow_pickle=False) as archive:
            return cls(dict(archive), manifest, historical_bank)

    def _span(self, station_m: float) -> tuple[float, int, float]:
        if not isfinite(station_m):
            raise ValueError("Spa station must be finite.")
        station = station_m % self.length_m
        index = min(int(station * self._inverse_spacing), self._count - 1)
        return station, index, station - index * self.spacing_m

    def _horizontal(
        self, index: int, t: float
    ) -> tuple[float, float, float, float, float, float, float]:
        x, y, _ = self._xyz[index]
        vx, vy = _first(x, t), _first(y, t)
        ax, ay = _second(x, t), _second(y, t)
        metric = hypot(vx, vy)
        tx, ty = vx / metric, vy / metric
        curvature = (tx * ay - ty * ax) / metric**2
        return (
            _quintic(x, t),
            _quintic(y, t),
            tx,
            ty,
            curvature,
            metric,
            tx * ax + ty * ay,
        )

    def _frame(
        self, station: float, index: int, t: float, horizontal: tuple[float, ...]
    ) -> TrackFrame:
        x, y, tx, ty, curvature, _, _ = horizontal
        left_c, right_c, _ = self._profiles[index]
        left, right = _cubic(left_c, t), _cubic(right_c, t)
        return TrackFrame(
            station, x, y, tx, ty, curvature, (left - right) / 2, left, right
        )

    def frame(self, station_m: float) -> TrackFrame:
        station, index, t = self._span(station_m)
        return self._frame(station, index, t, self._horizontal(index, t))

    def station_derivatives(self, station_m: float) -> tuple[float, ...]:
        """Return XY metric, its derivative, curvature derivative, and Z/bank derivatives."""
        _, index, t = self._span(station_m)
        _, _, tx, ty, curvature, metric, metric_derivative = self._horizontal(index, t)
        x, y, z = self._xyz[index]
        curvature_derivative = (
            tx * _third(y, t) - ty * _third(x, t)
        ) / metric**2 - 3 * curvature * metric_derivative / metric
        b1 = b2 = 0.0
        if self.historical_bank:
            a, d, e, _ = self._profiles[index][2]
            b1 = (3 * a * t + 2 * d) * t + e
            b2 = 6 * a * t + 2 * d
        return (
            metric,
            metric_derivative,
            curvature_derivative,
            _first(z, t),
            _second(z, t),
            b1,
            b2,
        )

    def reference_station(self, station_m: float) -> float:
        """Map wrapped simulation XY metres to wrapped frozen 3D metres."""
        _, index, t = self._span(station_m)
        start, end = self._reference_stations[index : index + 2]
        return float(start + (end - start) * t * self._inverse_spacing)

    def simulation_station(self, reference_station_m: float) -> float:
        """Map frozen 3D metres to wrapped simulation XY metres."""
        if not isfinite(reference_station_m):
            raise ValueError("Frozen reference station must be finite.")
        return float(
            np.interp(
                reference_station_m % self.reference_length_m,
                self._reference_stations,
                self._stations,
            )
        )

    def evidence(self, station_m: float) -> SurfaceEvidence:
        ref = self.reference_station(station_m)
        index = np.searchsorted(self._evidence_station, ref, side="right") - 1
        boundary, conflict, bank = self._evidence_codes[index]
        return SurfaceEvidence(
            BOUNDARY_SOURCES[boundary],
            bool(conflict),
            BANK_SOURCES[bank if self.historical_bank else 0],
        )

    def kerb_widths(self, station_m: float) -> tuple[float, float]:
        """Kerb widths beyond the right and left white lines, zero without one."""
        ref = self.reference_station(station_m)
        widths = {"right": 0.0, "left": 0.0}
        for kerb in self.kerbs:
            if kerb["start_m"] <= ref <= kerb["stop_m"]:
                widths[kerb["side"]] = max(widths[kerb["side"]], kerb["width_m"])
        return widths["right"], widths["left"]

    def kerb_reach(self, station_m: float, max_rise_m: float) -> tuple[float, float]:
        """Distance beyond the right and left line at which a kerb gets this high."""
        reach = {"right": float("inf"), "left": float("inf")}
        ref = self.reference_station(station_m)
        for kerb in self.kerbs if self.has_kerb_surface else ():
            if kerb["start_m"] <= ref <= kerb["stop_m"]:
                high = np.flatnonzero(np.asarray(kerb["rise_m"]) > max_rise_m)
                if len(high):
                    i = max(int(high[0]), 1)
                    offsets = self.manifest["kerb_rise_offsets_m"][i - 1 : i + 1]
                    rises = kerb["rise_m"][i - 1 : i + 1]
                    side = kerb["side"]
                    at = float(np.interp(max_rise_m, rises, offsets))
                    reach[side] = min(reach[side], at)
        return reach["right"], reach["left"]

    def _build_kerbs(self) -> np.ndarray | None:
        """Presence and measured rise by station, side (right, left) and offset."""
        if not self.kerbs or "rise_m" not in self.kerbs[0]:
            return None
        offsets = np.asarray(self.manifest["kerb_rise_offsets_m"])
        self._kerb_step = float(offsets[1])
        table = np.zeros((self._count + 1, 2, len(offsets) + 1))
        ref = self._reference_stations
        for kerb in self.kerbs:
            inside = np.minimum(ref - kerb["start_m"], kerb["stop_m"] - ref)
            weight = np.clip(inside / KERB_RAMP_M, 0, 1)[:, None]
            rise = np.asarray(kerb["rise_m"]) - kerb["rise_m"][0]
            side = int(kerb["side"] == "left")
            use = weight[:, 0] > table[:, side, 0]
            table[use, side] = weight[use] * np.r_[1, rise]
        return table

    @property
    def has_kerb_surface(self) -> bool:
        return self._kerb_table is not None

    def _rise(self, row: np.ndarray, offset: np.ndarray) -> np.ndarray:
        """Interpolate rises stored from column 1 at a distance beyond the line."""
        place = np.maximum(offset, 0) / self._kerb_step
        low = np.minimum(place.astype(int), row.shape[-1] - 3)
        a, b = (
            np.take_along_axis(row, (low + k)[..., None], -1)[..., 0] for k in (1, 2)
        )
        return a + np.minimum(place - low, 1.0) * (b - a)

    def kerb_contact(self, station_m, lateral_m) -> tuple:
        """Slope and cover of the kerb under the right and the left wheels.

        Slopes rise away from the road and are averaged over the tyre. Cover is the
        share of the tyre beyond the white line. Accepts arrays of cars.
        """
        station = np.mod(station_m, self.length_m)
        lateral = np.asarray(lateral_m, dtype=float)
        index = np.minimum(
            (station * self._inverse_spacing).astype(int), self._count - 1
        )
        t = station - index * self.spacing_m
        edge = self._edges.take(index, axis=0).T
        left = ((edge[0] * t + edge[1]) * t + edge[2]) * t + edge[3]
        right = ((edge[4] * t + edge[5]) * t + edge[6]) * t + edge[7]
        ahead = t * self._inverse_spacing
        slopes, covers = [], []
        for side, over in (
            (0, right - lateral + CAR_HALF_WIDTH_M),
            (1, lateral + CAR_HALF_WIDTH_M - left),
        ):
            row = (1 - ahead)[..., None] * self._kerb_table[index, side]
            row = row + ahead[..., None] * self._kerb_table[index + 1, side]
            outer = self._rise(row, over)
            inner = self._rise(row, over - TYRE_WIDTH_M)
            slopes.append((outer - inner) / TYRE_WIDTH_M)
            covers.append(row[..., 0] * np.clip(over / TYRE_WIDTH_M, 0, 1))
        return (*slopes, *covers)

    def kerb_at(self, frame: TrackFrame, lateral_m: float) -> tuple[float, ...]:
        """Scalar ``kerb_contact``, empty where no wheel reaches a white line."""
        reach = CAR_HALF_WIDTH_M
        if self._kerb_table is None or (
            frame.right_limit_m + reach <= lateral_m <= frame.left_limit_m - reach
        ):
            return ()
        values = self.kerb_contact(np.array(frame.station_m), np.array(lateral_m))
        return tuple(float(v) for v in values)

    def in_drs_zone(self, station_m):
        """Whether the wing may open at one station or an array of them."""
        return np.any(
            [
                np.mod(station_m - a, self.length_m) < (b - a) % self.length_m
                for a, b in self.drs_zones
            ],
            axis=0,
        )

    def grip_at(self, station_m):
        """Share of the road's grip at one station or an array of them."""
        share = np.ones_like(station_m, dtype=float)
        for start, stop, factor in self.grip_patches:
            inside = np.mod(station_m - start, self.length_m) < (
                (stop - start) % self.length_m
            )
            share = np.where(inside, share * factor, share)
        return share

    def lookahead_curvatures(
        self, station_m: float, distances_m: tuple[float, ...]
    ) -> tuple[float, ...]:
        values = []
        for distance in distances_m:
            _, index, t = self._span(station_m + distance)
            x, y, _ = self._xyz[index]
            vx, vy = _first(x, t), _first(y, t)
            values.append(
                (vx * _second(y, t) - vy * _second(x, t)) / hypot(vx, vy) ** 3
            )
        return tuple(values)

    def surface(self, station_m: float, lateral_m: float = 0.0) -> SpaSurface:
        """Query a ruled cross section at a signed horizontal lateral offset."""
        station, index, t = self._span(station_m)
        horizontal = self._horizontal(index, t)
        x, y, tx, ty, curvature, metric, metric_derivative = horizontal
        xc, yc, zc = self._xyz[index]
        z, z1, z2 = _quintic(zc, t), _first(zc, t), _second(zc, t)
        b = b1 = b2 = 0.0
        if self.historical_bank:
            bc = self._profiles[index][2]
            a, d, e, _ = bc
            b = _cubic(bc, t)
            b1 = (3 * a * t + 2 * d) * t + e
            b2 = 6 * a * t + 2 * d
        lateral_scale = 1 - curvature * lateral_m
        cross_section_metric = metric * lateral_scale
        if not isfinite(lateral_m) or cross_section_metric <= 0:
            raise ValueError("Spa lateral offset exceeds the regular surface chart.")
        curvature_derivative = (
            tx * _third(yc, t) - ty * _third(xc, t)
        ) / metric**2 - 3 * curvature * metric_derivative / metric
        cross_section_metric_derivative = (
            metric_derivative * lateral_scale
            - metric * curvature_derivative * lateral_m
        )
        longitudinal_slope = (z1 + lateral_m * b1) / cross_section_metric
        longitudinal_slope_derivative = (
            z2 + lateral_m * b2 - longitudinal_slope * cross_section_metric_derivative
        ) / cross_section_metric
        # Rotate the gradient and Hessian from the XY tangent/left frame.
        # The off-diagonal term includes rotation of the local basis.
        htt = (
            longitudinal_slope_derivative - b * metric * curvature
        ) / cross_section_metric
        htl = (b1 + longitudinal_slope * metric * curvature) / cross_section_metric
        gx, gy = longitudinal_slope * tx - b * ty, longitudinal_slope * ty + b * tx
        hxx = htt * tx * tx - 2 * htl * tx * ty
        hxy = htt * tx * ty + htl * (tx * tx - ty * ty)
        hyy = htt * ty * ty + 2 * htl * tx * ty
        normal_scale = sqrt(1 + gx * gx + gy * gy)
        ts, ls = hypot(1, longitudinal_slope), hypot(1, b)
        return SpaSurface(
            self._frame(station, index, t, horizontal),
            lateral_m,
            (x - lateral_m * ty, y + lateral_m * tx, z + lateral_m * b),
            (tx / ts, ty / ts, longitudinal_slope / ts),
            (-ty / ls, tx / ls, b / ls),
            (-gx / normal_scale, -gy / normal_scale, 1 / normal_scale),
            atan2(longitudinal_slope, 1),
            atan2(b, ts),
            b,
            (gx, gy, hxx, hxy, hyy),
        )

    def surface_preview(
        self, station_m: float, distances_m: tuple[float, ...]
    ) -> tuple[tuple[float, float, float, float, float], ...]:
        """Preview grade, normal curvature, crossfall and signed width limits."""
        values = []
        for distance in distances_m:
            _, index, t = self._span(station_m + distance)
            x, y, z = self._xyz[index]
            vx, vy = _first(x, t), _first(y, t)
            ax, ay = _second(x, t), _second(y, t)
            metric = hypot(vx, vy)
            grade = _first(z, t) / metric
            curvature = (vx * ay - vy * ax) / metric**3
            left, right, bank = self._profiles[index]
            b = _cubic(bank, t) if self.historical_bank else 0.0
            htt = (
                _second(z, t) - grade * (vx * ax + vy * ay) / metric
            ) / metric**2 - b * curvature
            normal_curvature = htt / ((1 + grade**2) * sqrt(1 + grade**2 + b**2))
            values.append(
                (grade, normal_curvature, b, _cubic(left, t), _cubic(right, t))
            )
        return tuple(values)

    def _stationary_projection(
        self, x: float, y: float, heading: float, seed: float, travel: float
    ) -> TrackPosition | None:
        station = seed
        for _ in range(10):
            wrapped, index, t = self._span(station)
            horizontal = self._horizontal(index, t)
            xc, yc, tx, ty, curvature, metric, _ = horizontal
            dx, dy = x - xc, y - yc
            along = dx * tx + dy * ty
            lateral = -dx * ty + dy * tx
            scale = metric * (1 - curvature * lateral)
            if scale <= 1e-9:
                return None
            if abs(along) <= PROJECTION_TOLERANCE_M:
                error = heading - atan2(ty, tx)
                frame = self._frame(wrapped, index, t, horizontal)
                return TrackPosition(
                    frame, station, lateral, atan2(sin(error), cos(error))
                )
            station += along / scale
            if abs(station - seed) > travel + 1e-7:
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
        """Use a bounded local Newton solve, or a spatial index for initial queries."""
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
                    "Local Spa projection requires a short positive bound."
                )
            position = self._stationary_projection(
                x_m, y_m, heading_rad, previous_station_m, max_station_change_m
            )
            return Projection(
                position, "ok" if position is not None else "local_projection_failed"
            )
        if max_station_change_m is not None:
            raise ValueError("A travel bound requires a previous station.")

        distance, _ = self._index.query((x_m, y_m))
        nearby = self._index.query_ball_point((x_m, y_m), distance + self.spacing_m)
        solutions = []
        for index in nearby:
            position = self._stationary_projection(
                x_m, y_m, heading_rad, float(self._stations[index]), 2 * self.spacing_m
            )
            if position is not None:
                solutions.append(position)
        if not solutions:
            return Projection(None, "no_projection")
        best = min(solutions, key=lambda position: abs(position.lateral_m))
        for other in solutions:
            station_separation = abs(
                (
                    other.unwrapped_station_m
                    - best.unwrapped_station_m
                    + self.length_m / 2
                )
                % self.length_m
                - self.length_m / 2
            )
            if (
                station_separation > 2 * self.spacing_m
                and abs(abs(other.lateral_m) - abs(best.lateral_m)) < 0.01
            ):
                return Projection(None, "ambiguous_projection")
        return Projection(
            TrackPosition(
                best.frame, best.frame.station_m, best.lateral_m, best.heading_error_rad
            ),
            "ok",
        )
