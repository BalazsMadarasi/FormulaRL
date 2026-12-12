"""Fit and evaluate a measured local graph of a reviewed historical road deck."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from formularl.geometry import FloatArray


@dataclass(frozen=True)
class SurfaceFit:
    """Coefficients of z = z₀ + g x + c y + (hxx x² + 2 hxy xy + hyy y²)/2."""

    coefficients: FloatArray
    degree: int
    points: int
    cells: int
    cell_rmse_m: float
    point_rmse_m: float
    point_inlier_fraction: float

    def evaluate(self, along_m: float, left_m: float) -> tuple[float, float, float]:
        """Return elevation and the along and left-positive derivatives."""
        return _evaluate(self.coefficients, along_m, left_m)


def _evaluate(
    coefficients: FloatArray, x: float, y: float
) -> tuple[float, float, float]:
    z, g, c, hxx, hxy, hyy = coefficients
    return (
        float(z + g * x + c * y + (hxx * x * x + 2 * hxy * x * y + hyy * y * y) / 2),
        float(g + hxx * x + hxy * y),
        float(c + hxy * x + hyy * y),
    )


@dataclass(frozen=True)
class BlockCheck:
    """Results of holding out successive spatial strips along each local axis."""

    rmse_m: float
    along_rmse_m: float
    lateral_rmse_m: float
    worst_strip_rmse_m: float
    crossfall_deleted_range: tuple[float, float]
    blocks: int


def cell_medians(points: FloatArray, cell_m: float) -> FloatArray:
    """Give equally weighted spatial cells and retain each occupied cell once."""
    if cell_m == 0:
        return points
    keys, group = np.unique(
        np.floor(points[:, :2] / cell_m).astype(np.int32),
        axis=0,
        return_inverse=True,
    )
    stops = np.cumsum(np.bincount(group))
    stops = stops[: len(keys)]
    starts = np.r_[0, stops[:-1]]
    low, high = (starts + stops - 1) // 2, (starts + stops) // 2
    medians = []
    for column in points.T:
        ordered = column[np.lexsort((column, group))]
        medians.append((ordered[low] + ordered[high]) / 2)
    return np.column_stack(medians)


def _design(xy: FloatArray, degree: int) -> FloatArray:
    x, y = xy.T
    linear = np.column_stack((np.ones(len(x)), x, y))
    if degree == 1:
        return linear
    return np.column_stack((linear, x * x / 2, x * y, y * y / 2))


def _regress(samples: FloatArray, degree: int, huber: float) -> FloatArray | None:
    """IRLS on dimensionless coordinates and centred heights."""
    if len(samples) < (12 if degree == 1 else 24):
        return None
    radius = np.max(np.abs(samples[:, :2]), axis=0)
    if np.min(radius) < 0.9:
        return None
    design = _design(samples[:, :2] / radius, degree)
    base = float(np.median(samples[:, 2]))
    heights = samples[:, 2] - base
    weighted_design, weighted_z = design, heights
    for _ in range(4 if huber > 0 else 1):
        coeff, _, rank, singular = np.linalg.lstsq(
            weighted_design, weighted_z, rcond=None
        )
        if rank != design.shape[1] or singular[0] / singular[-1] > 45:
            return None
        residuals = heights - design @ coeff
        centre = np.median(residuals)
        dispersion = max(0.012, 1.4826 * np.median(np.abs(residuals - centre)))
        if huber > 0:
            sqrt_weight = np.sqrt(
                np.minimum(1, huber * dispersion / np.maximum(np.abs(residuals), 1e-12))
            )
            weighted_design = design * sqrt_weight[:, None]
            weighted_z = heights * sqrt_weight
    coeff[0] += base
    x, y = radius
    scale = np.array([1, x, y, x * x, x * y, y * y])
    return np.pad(coeff / scale[: len(coeff)], (0, 6 - len(coeff)))


def has_balanced_support(samples: FloatArray) -> bool:
    """Require a two-sided fit near the origin with occupied cells in each quadrant."""
    if len(samples) < 18 or np.any(np.ptp(samples[:, :2], axis=0) < [4, 3]):
        return False
    signs = (samples[:, 0] > 0).astype(int) + 2 * (samples[:, 1] > 0)
    return bool(np.all(np.bincount(signs, minlength=4) >= 3))


def fit_patch(
    points: FloatArray,
    samples: FloatArray,
    *,
    degree: int,
    huber: float = 1.5,
) -> SurfaceFit | None:
    """Estimate a plane or paraboloid from supported samples."""
    if degree not in (1, 2):
        raise ValueError("Surface degree must be 1 or 2.")
    if not has_balanced_support(samples):
        return None
    coeff = _regress(samples, degree, huber)
    if coeff is None:
        return None
    terms = 3 if degree == 1 else 6
    cell_residual = samples[:, 2] - _design(samples[:, :2], degree) @ coeff[:terms]
    raw_residual = points[:, 2] - _design(points[:, :2], degree) @ coeff[:terms]
    return SurfaceFit(
        coeff,
        degree,
        len(points),
        len(samples),
        float(np.sqrt(np.mean(cell_residual**2))),
        float(np.sqrt(np.mean(raw_residual**2))),
        float(np.mean(np.abs(raw_residual) <= 0.15)),
    )


def blocked_check(samples: FloatArray, degree: int) -> BlockCheck | None:
    """Test contiguous spatial strips from opposite axes using two partitions.

    These diagnostics exclude a strip at a time from the fit, including at the
    aperture edges. They describe local prediction and slope sensitivity with
    shared flight data and neighbours outside the omitted strip.
    """
    errors = []
    worst, slopes = [], []
    terms = 3 if degree == 1 else 6
    for axis in (0, 1):
        coordinate = samples[:, axis]
        # Split geometry rather than shuffling dense or sparse returns.
        cuts = np.linspace(coordinate.min(), coordinate.max(), 5)
        blocks = np.searchsorted(cuts[1:-1], coordinate, side="right")
        residuals = np.full(len(samples), np.nan)
        for block in range(4):
            held_out = blocks == block
            if held_out.sum() < 3:
                return None
            coeff = _regress(samples[~held_out], degree, 1.5)
            if coeff is None:
                return None
            withheld = samples[held_out]
            diff = withheld[:, 2] - _design(withheld[:, :2], degree) @ coeff[:terms]
            residuals[held_out] = diff
            worst.append(np.sqrt(np.mean(diff**2)))
            slopes.append(coeff[2])
        errors.append(float(np.sqrt(np.mean(residuals**2))))
    return BlockCheck(
        float(np.sqrt(np.mean(np.square(errors)))),
        errors[0],
        errors[1],
        float(max(worst)),
        (float(min(slopes)), float(max(slopes))),
        len(worst),
    )


def supported_lateral_interval(
    points: FloatArray, half_width_m: float, *, step_m: float = 0.5
) -> tuple[float, float] | None:
    """Find contiguous near-section bins bracketed by returns on both along sides."""
    breaks = np.arange(
        -np.floor(half_width_m / step_m) * step_m,
        half_width_m + step_m * 0.01,
        step_m,
    )
    at_section = np.abs(points[:, 0]) <= 2.0
    negative, _ = np.histogram(points[at_section & (points[:, 0] < 0), 1], breaks)
    positive, _ = np.histogram(points[at_section & (points[:, 0] >= 0), 1], breaks)
    accepted = (negative >= 2) & (positive >= 2)
    centre = int(np.searchsorted(breaks, 0))
    if (
        centre == 0
        or centre == len(accepted)
        or not accepted[centre - 1 : centre + 1].all()
    ):
        return None
    lo, hi = centre - 1, centre + 1
    while lo > 0 and accepted[lo - 1]:
        lo -= 1
    while hi < len(accepted) and accepted[hi]:
        hi += 1
    # Use bin centres as limits to avoid claiming precision at the outer edge.
    low, high = breaks[lo] + step_m / 2, breaks[hi] - step_m / 2
    if high - low < 2:
        return None
    return float(low), float(high)


def normal_enu(grade: float, crossfall: float, forward: FloatArray) -> FloatArray:
    """Convert the surface gradient into an upward unit vector in ENU."""
    left = np.array([-forward[1], forward[0]])
    vector = np.r_[-grade * forward - crossfall * left, 1]
    return vector / np.linalg.norm(vector)


@dataclass(frozen=True)
class CrossSectionQuery:
    """Local source-epoch geometry at a supported point of an exported section."""

    status: str
    elevation_m: float | None = None
    normal_enu: tuple[float, float, float] | None = None
    point_epochs: str | None = None
    registration_sensitive_at_fit_origin: bool | None = None
    valid_for_july_2024: bool = False


@dataclass(frozen=True)
class HistoricalCrossSections:
    """A read-only set of sampled sections with no longitudinal interpolation."""

    period_m: float
    arc_m: FloatArray
    forward: FloatArray
    coefficients: FloatArray
    fit_offset_m: FloatArray
    support_m: FloatArray
    status: tuple[str, ...]
    point_epochs: tuple[str, ...]
    registration_sensitive: np.ndarray

    @classmethod
    def load(cls, path: Path, period_m: float) -> "HistoricalCrossSections":
        """Load the historical geometry CSV once for repeat queries."""
        import pandas as pd

        table = pd.read_csv(path, keep_default_na=False, na_values=[""])
        s = table["arc_3d_m"].to_numpy(dtype=float)
        if not (
            len(s) > 0
            and np.isfinite(period_m)
            and 0 <= s[0] <= s[-1] < period_m
            and np.all(np.diff(s) > 0)
        ):
            raise ValueError("Invalid sampled station grid or period.")
        forward = table[["unit_tangent_east", "unit_tangent_north"]].to_numpy(
            dtype=float
        )
        magnitude = np.linalg.norm(forward, axis=1, keepdims=True)
        np.divide(forward, magnitude, out=forward, where=magnitude > 0)
        columns = (
            "elevation_m",
            "grade_pct",
            "crossfall_pct",
            "along_hessian_m_inv",
            "mixed_hessian_m_inv",
            "lateral_hessian_m_inv",
        )
        coefficients = table.reindex(columns=columns).to_numpy(dtype=float)
        coefficients[:, 1:3] /= 100
        fit_offset = table["fit_lateral_m"].to_numpy(dtype=float)
        support = table[["right_surface_support_m", "left_surface_support_m"]].to_numpy(
            dtype=float
        )
        status = table["surface_status"].astype(str)
        measured = status.eq("historical_local_surface").to_numpy()
        if not (
            np.isfinite(forward[measured]).all()
            and np.all(magnitude[measured] > 0)
            and np.isfinite(coefficients[measured]).all()
            and np.all(support[measured, 0] < fit_offset[measured])
            and np.all(support[measured, 1] > fit_offset[measured])
        ):
            raise ValueError("Invalid coefficients or support for a measured section.")
        epochs = table.get("point_epochs", pd.Series("", index=table.index))
        return cls(
            period_m,
            s,
            forward,
            coefficients,
            fit_offset,
            support,
            tuple(status),
            tuple(epochs.fillna("").astype(str)),
            table["registration_sensitive"].to_numpy(dtype=bool),
        )

    def query(self, arc_3d_m: float, lateral_m: float) -> CrossSectionQuery:
        """Evaluate at an exported station (within 1 µm) and supported left offset."""
        if not np.isfinite(arc_3d_m) or not np.isfinite(lateral_m):
            raise ValueError("Expected finite station and lateral offset.")
        wrapped = arc_3d_m % self.period_m
        index = int(np.searchsorted(self.arc_m, wrapped))
        indices = ((index - 1) % len(self.arc_m), index % len(self.arc_m))

        def distance(i: int) -> float:
            gap = abs(self.arc_m[i] - wrapped)
            return min(gap, self.period_m - gap)

        chosen = min(indices, key=distance)
        if distance(chosen) > 1e-6:
            return CrossSectionQuery("station_between_exported_sections")
        status = self.status[chosen]
        if status != "historical_local_surface":
            return CrossSectionQuery(status)
        lo, hi = self.support_m[chosen]
        if not lo <= lateral_m <= hi:
            return CrossSectionQuery("outside_measured_lateral_support")
        z, grade, crossfall = _evaluate(
            self.coefficients[chosen], 0, lateral_m - self.fit_offset_m[chosen]
        )
        normal = normal_enu(grade, crossfall, self.forward[chosen])
        return CrossSectionQuery(
            status,
            z,
            (float(normal[0]), float(normal[1]), float(normal[2])),
            self.point_epochs[chosen],
            bool(self.registration_sensitive[chosen]),
        )
