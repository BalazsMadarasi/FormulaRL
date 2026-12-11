"""Unwrap georeferenced orthophoto tiles for inspection of circuit markings."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import rasterio
from numpy.typing import NDArray
from pyproj import Transformer
from rasterio.windows import Window

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path("outputs/independent/spa")
CACHE = Path("cache/independent/spa")


def section_frame(
    registered: pd.DataFrame, station: NDArray
) -> tuple[NDArray, NDArray]:
    arc = registered["arc_3d_m"].to_numpy()
    period = len(arc) * np.diff(arc).mean()
    fields = ("easting_m", "northing_m", "unit_tangent_east", "unit_tangent_north")
    xy = np.column_stack(
        [np.interp(station, arc, registered[field], period=period) for field in fields]
    )
    direction = xy[:, 2:]
    left = np.column_stack((-direction[:, 1], direction[:, 0]))
    return xy[:, :2], left / np.linalg.norm(left, axis=1)[:, None]


def sample_rgb(tiles: list[Path], xy: NDArray) -> NDArray:
    """Read only the pixel windows intersected by the plot or extraction."""
    flat = xy.reshape(-1, 2)
    colors = np.full((len(flat), 3), np.nan)
    for path in tiles:
        with rasterio.open(path) as source:
            if source.count < 3 or source.crs is None:
                raise ValueError(f"{path} lacks georeferenced RGB bands.")
            transform = Transformer.from_crs(
                3812, source.crs, always_xy=True, allow_ballpark=False
            )
            easting, northing = transform.transform(
                flat[:, 0], flat[:, 1], errcheck=True
            )
            row, col = map(
                np.asarray,
                rasterio.transform.rowcol(source.transform, easting, northing),
            )
            inside = np.flatnonzero(
                (row >= 0)
                & (col >= 0)
                & (row < source.height)
                & (col < source.width)
                & ~np.isfinite(colors[:, 0])
            )
            if not len(inside):
                continue
            row, col = row[inside], col[inside]
            r0, c0 = int(row.min()), int(col.min())
            area = Window(c0, r0, int(col.max()) - c0 + 1, int(row.max()) - r0 + 1)
            rgb = source.read([1, 2, 3], window=area, masked=True)
            colors[inside] = rgb[:, row - r0, col - c0].astype(float).filled(np.nan).T
    return colors.reshape((*xy.shape[:-1], 3))


def render_section(
    registered: pd.DataFrame,
    tiles: list[Path],
    start: float,
    end: float,
    offset_m: float,
    output: Path,
    title: str = "SPW orthophoto, 1 September 2024",
) -> None:
    station = np.arange(start, end + 0.125, 0.25)
    cross = np.arange(-offset_m, offset_m + 0.125, 0.25)
    xy, left = section_frame(registered, station)
    points = xy[None, :, :] + cross[:, None, None] * left[None, :, :]
    pixels = sample_rgb(tiles, points)
    if not np.isfinite(pixels).any():
        raise ValueError(f"No orthophoto data from station {start} to {end}.")
    fig, axis = plt.subplots(figsize=(13, 4), layout="constrained")
    axis.imshow(
        np.nan_to_num(pixels).astype(np.uint8),
        origin="lower",
        extent=(
            station[0] - 0.125,
            station[-1] + 0.125,
            cross[0] - 0.125,
            cross[-1] + 0.125,
        ),
        interpolation="nearest",
        aspect="auto",
    )
    axis.set(
        xlabel="Frozen reference station (m)",
        ylabel="Left of provisional alignment (m)",
        title=title,
    )
    axis.axhline(0, color="cyan", alpha=0.5, lw=0.8)
    axis.xaxis.set_major_locator(MultipleLocator(10))
    axis.yaxis.set_major_locator(MultipleLocator(2))
    axis.grid(color="white", alpha=0.23, linewidth=0.6)
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registered",
        type=Path,
        default=ROOT / "registration/registered_reference.csv",
    )
    parser.add_argument("--images", type=Path, nargs="+")
    parser.add_argument(
        "--section", type=float, nargs=2, action="append", required=True
    )
    parser.add_argument("--offset-m", type=float, default=16.0)
    parser.add_argument("--title", default="SPW orthophoto, 1 September 2024")
    parser.add_argument("--output", type=Path, default=ROOT / "orthophoto_sections")
    args = parser.parse_args()
    tiles = args.images or sorted(CACHE.glob("orthophoto_2024_map_*.tif"))
    if not tiles:
        parser.error("Provide georeferenced SPW RGB files.")
    registered = pd.read_csv(args.registered)
    for start, end in args.section:
        if not 0 < end - start <= 400 or not 1 <= args.offset_m <= 30:
            parser.error("Use a section up to 400 m long and offset within 1–30 m.")
        name = f"orthophoto_{start:g}_{end:g}.png"
        render_section(
            registered, tiles, start, end, args.offset_m, args.output / name, args.title
        )
        print(args.output / name)


if __name__ == "__main__":
    main()
