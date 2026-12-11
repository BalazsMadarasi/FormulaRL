"""Serialize and evaluate a continuous XYZ reference by fitted 3D arc length."""

import json
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import PPoly

from formularl.geometry import FloatArray
from formularl.periodic import wrap_arc
from formularl.spline import TANGENT_EPS, ArcMap, arc_map, differential_geometry

SCHEMA_VERSION = 1
REPRESENTATION = "periodic_cubic_ppoly_xyz"
CONVENTION = {
    "coordinates": "original telemetry X and Y horizontal, Z up, metres",
    "parameter": "provisional reference 3D arc metres",
    "progress": "fitted 3D arc length divided by fitted lap length",
    "heading": "radians, positive from +X toward +Y",
    "inclination": "degrees, positive uphill",
    "gradient": "rise divided by horizontal run, percent",
    "horizontal_curvature": "inverse metres, positive left in XY",
    "vertical_curvature": "inclination change in radians per fitted 3D metre",
    "coefficients": "descending powers of (q - left break), then span, then XYZ",
}


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _periodic_copy(curve: PPoly) -> PPoly:
    breaks = np.asarray(curve.x, dtype=float)
    coefficients = np.asarray(curve.c, dtype=float)
    width = np.diff(breaks)[:, None]
    if (
        len(breaks) < 2
        or breaks[0] != 0
        or not np.isfinite(breaks).all()
        or np.any(width <= 0)
        or coefficients.shape != (4, len(breaks) - 1, 3)
        or not np.isfinite(coefficients).all()
    ):
        raise ValueError("Expected finite XYZ cubics with increasing breaks from zero.")
    # Each row contains the polynomial terms at the right edge of its own span.
    cubic, quadratic, linear, constant = coefficients
    joins = (
        (
            np.stack(
                (cubic * width**3, quadratic * width**2, linear * width, constant)
            ),
            constant,
        ),
        (np.stack((3 * cubic * width**2, 2 * quadratic * width, linear)), linear),
        (np.stack((6 * cubic * width, 2 * quadratic)), 2 * quadratic),
    )
    eps = np.finfo(float).eps
    for derivative, (terms, left_edge) in enumerate(joins):
        right_edge = terms.sum(axis=0)
        next_edge = np.roll(left_edge, -1, axis=0)
        scale = np.maximum(1, np.abs(terms).sum(axis=0) + np.abs(next_edge))
        tolerance = 512 * eps * scale
        if derivative == 2:
            # Interpolating cubics form second derivatives from slopes divided
            # by span width. Allow roundoff from solving for the slopes and
            # its amplification at closely spaced knots. The absolute floor
            # is in fitted metres per squared reference metre.
            adjacent_width = np.minimum(width, np.roll(width, -1, axis=0))
            slope_scale = np.abs(linear) + np.abs(np.roll(linear, -1, axis=0))
            tolerance += 1e-10 + 32 * eps * slope_scale / adjacent_width
        if not np.isfinite(right_edge).all() or np.any(
            np.abs(right_edge - next_edge) > tolerance
        ):
            raise ValueError("Reference spline must be C2 at every join and the seam.")
    return PPoly(coefficients.copy(), breaks.copy(), extrapolate="periodic")


@dataclass(frozen=True)
class ReferencePath:
    """Periodic arc-length queries on a versioned continuous reference estimate."""

    arc: ArcMap
    metadata: dict = field(default_factory=dict)

    @property
    def curve(self) -> PPoly:
        return self.arc.curve

    @property
    def length_m(self) -> float:
        return self.arc.length_m

    @classmethod
    def from_curve(cls, curve: PPoly, metadata: dict | None = None) -> "ReferencePath":
        periodic = _periodic_copy(curve)
        arc = arc_map(periodic)
        for array in (periodic.x, periodic.c, arc.cumulative_m):
            array.setflags(write=False)
        return cls(arc, {} if metadata is None else metadata)

    def save(self, path: Path, metadata: dict | None = None) -> None:
        """Write portable coefficients and provenance with a canonical payload digest."""
        payload = {
            "schema_version": SCHEMA_VERSION,
            "representation": REPRESENTATION,
            "coordinate_convention": CONVENTION,
            "breaks_q_m": self.curve.x.tolist(),
            "coefficients": self.curve.c.tolist(),
            "length_m": self.length_m,
            "arc_quadrature_order": self.arc.order,
            "arc_quadrature_differences_m": self.arc.differences,
            "metadata": self.metadata if metadata is None else metadata,
        }
        data = _json_bytes(
            {"payload": payload, "sha256": sha256(_json_bytes(payload)).hexdigest()}
        )
        path = Path(path)
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(data + b"\n")
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> "ReferencePath":
        """Check integrity, reconstruct the polynomial and recompute its fitted arc."""
        record = json.loads(Path(path).read_bytes())
        if not isinstance(record, dict) or not isinstance(record.get("payload"), dict):
            raise TypeError("Reference path must contain an object payload.")
        payload = record["payload"]
        if sha256(_json_bytes(payload)).hexdigest() != record.get("sha256"):
            raise ValueError("Reference path payload checksum mismatch.")
        if (
            payload.get("schema_version") != SCHEMA_VERSION
            or payload.get("representation") != REPRESENTATION
            or payload.get("coordinate_convention") != CONVENTION
            or not isinstance(payload.get("metadata"), dict)
        ):
            raise ValueError("Unsupported reference path format or metadata.")
        try:
            curve = PPoly(payload["coefficients"], payload["breaks_q_m"])
            stored_length = float(payload["length_m"])
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError("Invalid continuous reference path data.") from error
        reference = cls.from_curve(curve, payload["metadata"])
        if not np.isclose(reference.length_m, stored_length, atol=1e-6, rtol=0):
            raise ValueError(
                "Stored fitted length disagrees with the continuous curve."
            )
        return reference

    def evaluate(self, distance_m: ArrayLike) -> dict[str, NDArray]:
        """Wrap finite distances and return geometry with the same shape as the query."""
        distance = np.asarray(distance_m, dtype=float)
        if not np.isfinite(distance).all():
            raise ValueError("Reference path distances must be finite.")
        s = wrap_arc(distance.ravel(), self.length_m)
        q = self.arc.at_distance(s)
        table = self._geometry(s, q)
        return {key: value.reshape(distance.shape) for key, value in table.items()}

    def sample(
        self, spacing_m: float = 1.0, observation_q_m: ArrayLike | None = None
    ) -> dict[str, NDArray]:
        """Sample uniformly around the fitted 3D arc without duplicating the seam."""
        s, q = self.arc.uniform(spacing_m)
        table = self._geometry(s, q)
        if observation_q_m is not None:
            observed = np.asarray(observation_q_m, dtype=float)
            if (
                observed.ndim != 1
                or not observed.size
                or not np.isfinite(observed).all()
            ):
                raise ValueError(
                    "Sample support requires finite 1D observation parameters."
                )
            period = self.curve.x[-1]
            observed = np.unique(wrap_arc(observed, period))
            extended = np.r_[observed[-1] - period, observed, observed[0] + period]
            right = np.searchsorted(extended, q, side="right")
            left_q, right_q = extended[right - 1], extended[right]
            table["nearest_observation_reference_m"] = np.minimum(
                q - left_q, right_q - q
            )
            table["observation_bracket_reference_m"] = right_q - left_q
        return table

    def _geometry(self, s: FloatArray, q: FloatArray) -> dict[str, NDArray]:
        xyz = self.curve(q)
        velocity = self.curve(q, 1)
        geometry = differential_geometry(velocity, self.curve(q, 2))
        speed = geometry["tangent_magnitude"]
        horizontal = np.linalg.norm(velocity[:, :2], axis=1)
        tangent = np.divide(
            velocity,
            speed[:, None],
            out=np.full_like(velocity, np.nan),
            where=speed[:, None] > TANGENT_EPS,
        )
        return {
            "arc_3d_m": s,
            "periodic_u": s / self.length_m,
            "reference_q_m": q,
            "x_m": xyz[:, 0],
            "y_m": xyz[:, 1],
            "z_m": xyz[:, 2],
            "unit_tangent_x": tangent[:, 0],
            "unit_tangent_y": tangent[:, 1],
            "unit_tangent_z": tangent[:, 2],
            "heading_rad": np.where(
                horizontal > TANGENT_EPS,
                np.arctan2(velocity[:, 1], velocity[:, 0]),
                np.nan,
            ),
            "geometry_valid": (speed > TANGENT_EPS) & (horizontal > TANGENT_EPS),
            **geometry,
        }
