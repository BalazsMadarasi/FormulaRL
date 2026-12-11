"""Independent raster profile checks and local road-surface measurements."""

from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from formularl.geometry import FloatArray

if TYPE_CHECKING:
    from affine import Affine


def affine_coordinates(
    transform: "Affine", x: ArrayLike, y: ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Apply a raster affine to arrays of corresponding coordinates."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return (
        transform.a * x + transform.b * y + transform.c,
        transform.d * x + transform.e * y + transform.f,
    )


def sample_elevation_grid(
    path: Path, xy: ArrayLike, *, horizontal_epsg: int = 3812, nearest: bool = False
) -> FloatArray:
    """Interpolate pixel centres without borrowing data across a nodata edge."""
    import rasterio

    points = np.asarray(xy, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected finite easting/northing pairs.")
    result = np.full(len(points), np.nan)
    with rasterio.open(path) as source:
        # A compound CRS can encode both the projected grid and vertical datum.
        from pyproj import CRS

        if source.crs is None:
            raise ValueError(f"{path} has no CRS.")
        crs = CRS.from_wkt(source.crs.to_wkt())
        horizontal = crs.sub_crs_list[0] if crs.is_compound else crs
        if horizontal.to_epsg() != horizontal_epsg:
            raise ValueError(f"{path} does not use horizontal EPSG:{horizontal_epsg}.")
        if source.count != 1:
            raise ValueError(f"{path} is not a single-band elevation grid.")
        if nearest:
            cols, rows = affine_coordinates(
                ~source.transform, points[:, 0], points[:, 1]
            )
            inside = (
                (cols >= 0)
                & (cols < source.width)
                & (rows >= 0)
                & (rows < source.height)
            )
            for index, values in zip(
                np.flatnonzero(inside),
                source.sample(points[inside], masked=True),
                strict=True,
            ):
                if not np.ma.is_masked(values[0]):
                    result[index] = float(values[0])
            return result
        # Interpolation coordinates are indices of pixel centres.
        columns, rows = affine_coordinates(
            ~source.transform, points[:, 0], points[:, 1]
        )
        columns, rows = columns - 0.5, rows - 0.5
        col, row = np.floor(columns).astype(int), np.floor(rows).astype(int)
        valid = (
            (col >= 0)
            & (row >= 0)
            & (col + 1 < source.width)
            & (row + 1 < source.height)
        )
        if not valid.any():
            return result
        col, row = col[valid], row[valid]
        c0, r0 = int(col.min()), int(row.min())
        window = rasterio.windows.Window(
            c0, r0, int(col.max()) - c0 + 2, int(row.max()) - r0 + 2
        )
        values = source.read(1, window=window, masked=True).astype(float).filled(np.nan)
        dc, dr = columns[valid] - col, rows[valid] - row
        col, row = col - c0, row - r0
        result[valid] = (
            values[row, col] * (1 - dc) * (1 - dr)
            + values[row, col + 1] * dc * (1 - dr)
            + values[row + 1, col] * (1 - dc) * dr
            + values[row + 1, col + 1] * dc * dr
        )
    return result


def native_elevation_points(
    paths: list[Path], bounds: tuple[float, float, float, float]
) -> FloatArray:
    """Read finite Lambert 2008 pixel centres within a local metric rectangle."""
    import rasterio

    tiles = []
    for path in paths:
        with rasterio.open(path) as source:
            if source.crs is None or source.crs.to_epsg() != 3812 or source.count != 1:
                raise ValueError(f"{path} is not a Lambert 2008 elevation grid.")
            if (
                source.bounds.right <= bounds[0]
                or source.bounds.left >= bounds[2]
                or source.bounds.top <= bounds[1]
                or source.bounds.bottom >= bounds[3]
            ):
                continue
            area = rasterio.windows.from_bounds(*bounds, transform=source.transform)
            x0, y0 = np.floor([area.col_off, area.row_off]).astype(int)
            x1, y1 = np.ceil(
                [area.col_off + area.width, area.row_off + area.height]
            ).astype(int)
            area = rasterio.windows.Window(x0, y0, x1 - x0, y1 - y0).intersection(
                rasterio.windows.Window(0, 0, source.width, source.height)
            )
            array = source.read(1, window=area, masked=True)
            row, col = np.nonzero(~np.ma.getmaskarray(array) & np.isfinite(array.data))
            transform = source.window_transform(area)
            east, north = rasterio.transform.xy(transform, row, col)
            tiles.append(np.c_[east, north, array.data[row, col]])
    return np.concatenate(tiles) if tiles else np.empty((0, 3))


def periodic_secant_grade(
    z: ArrayLike,
    horizontal_seg_m: ArrayLike,
    support: ArrayLike,
    half_window: int,
) -> FloatArray:
    """Finite-window elevation rise/run, requiring every intervening station."""
    heights = np.asarray(z, dtype=float)
    distances = np.asarray(horizontal_seg_m, dtype=float)
    valid = np.asarray(support, dtype=bool)
    if (
        heights.ndim != 1
        or distances.shape != heights.shape
        or valid.shape != heights.shape
        or not 1 <= half_window < len(heights) / 2
        or not np.isfinite(distances).all()
        or np.any(distances <= 0)
    ):
        raise ValueError("Expected a complete positive run array and valid window.")
    valid = valid & np.isfinite(heights)
    start = np.arange(len(heights)) - half_window + len(heights)
    finish = start + 2 * half_window
    run = np.r_[0, np.cumsum(np.tile(distances, 3))]
    missing = np.r_[0, np.cumsum(np.tile(~valid, 3))]
    rise = np.roll(heights, -half_window) - np.roll(heights, half_window)
    return np.where(
        missing[finish + 1] == missing[start],
        100 * rise / (run[finish] - run[start]),
        np.nan,
    )


@dataclass(frozen=True)
class SurfacePlane:
    """Fit z = elevation + grade * along + crossfall * left."""

    elevation_m: float
    grade: float
    crossfall: float
    crossfall_block_se: float
    plane_rmse_m: float
    points: int
    cells: int


def fit_surface_plane(
    local_xyz: ArrayLike, *, cell_m: float = 1.0, minimum_span_m: float = 4.0
) -> SurfacePlane | None:
    """Fit cell medians with spatial deletion uncertainty.

    Input points must already have been assigned to one paved road deck.
    Cell medians limit density weighting and the influence of isolated returns.
    The deletion standard error describes local fit stability and excludes
    absolute datum uncertainty, systematic scan errors and alignment.
    """
    points = np.asarray(local_xyz, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not np.isfinite(points).all()
        or not np.isfinite([cell_m, minimum_span_m]).all()
        or cell_m <= 0
        or minimum_span_m <= 0
    ):
        raise ValueError("Expected finite along/left/elevation points and scales.")
    if len(points) < 12:
        return None

    keys, inverse = np.unique(
        np.floor(points[:, :2] / cell_m).astype(int), axis=0, return_inverse=True
    )
    if len(keys) < 12:
        return None
    groups = np.argsort(inverse)
    splits = np.r_[0, np.cumsum(np.bincount(inverse))]
    samples = np.array(
        [
            np.median(points[groups[start:end]], axis=0)
            for start, end in pairwise(splits)
        ]
    )
    if np.any(np.ptp(samples[:, :2], axis=0) < minimum_span_m):
        return None
    # Avoid an extrapolated centre estimate when one side has little support.
    for axis in (0, 1):
        coordinate = samples[:, axis]
        if min(np.sum(coordinate < 0), np.sum(coordinate > 0)) < 3:
            return None

    design = np.column_stack((np.ones(len(samples)), samples[:, :2]))
    heights = samples[:, 2]
    parameters, _, rank, singular = np.linalg.lstsq(design, heights, rcond=None)
    if rank != 3 or singular[0] / singular[-1] > 25:
        return None
    residuals = heights - design @ parameters

    # Analytic leave-one-cell-out coefficients from the OLS deletion identity.
    inverse_gram = np.linalg.inv(design.T @ design)
    influence = design @ inverse_gram
    leverage = np.sum(influence * design, axis=1)
    if np.any(leverage >= 1 - 1e-8):
        return None
    deleted = parameters[2] - influence[:, 2] * residuals / (1 - leverage)
    standard_error = np.sqrt(
        (len(samples) - 1) * np.mean((deleted - deleted.mean()) ** 2)
    )
    return SurfacePlane(
        float(parameters[0]),
        float(parameters[1]),
        float(parameters[2]),
        float(standard_error),
        float(np.sqrt(np.mean(residuals**2))),
        len(points),
        len(samples),
    )
