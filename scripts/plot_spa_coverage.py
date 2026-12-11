"""Plot source coverage and measured paint over the georeferenced SPW image."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import rasterio
from numpy.typing import NDArray
from pyproj import Transformer
from rasterio.enums import Resampling

from scripts.inspect_spa_ortho import CACHE, ROOT

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


def project(xy: NDArray, source: int) -> NDArray:
    transformer = Transformer.from_crs(
        source, 31370, always_xy=True, allow_ballpark=False
    )
    return np.column_stack(transformer.transform(*xy.T, errcheck=True))


def plot(
    tiles: list[Path], registration: Path, boundaries: Path, lidar: Path, output: Path
) -> None:
    ref = pd.read_csv(registration / "registered_reference.csv")
    route = pd.read_csv(registration / "osm_route_vertices.csv")
    columns = ["easting_m", "northing_m"]
    ref_xy, route_xy = (
        project(table[columns].to_numpy(), 3812) for table in (ref, route)
    )
    fig, axis = plt.subplots(figsize=(11, 12), layout="constrained")
    for path in tiles:
        with rasterio.open(path) as source:
            if source.crs is None or source.crs.to_epsg() != 31370:
                raise ValueError(
                    f"{path} lacks the expected Lambert 72 georeferencing."
                )
            image = source.read(
                [1, 2, 3],
                out_shape=(3, source.height // 3, source.width // 3),
                resampling=Resampling.average,
            )
            a, b, c, d = source.bounds
            axis.imshow(np.moveaxis(image, 0, -1), extent=(a, c, b, d), alpha=0.82)
    for feature in json.loads(lidar.read_bytes())["features"]:
        for ring in feature["geometry"]["rings"]:
            axis.plot(
                *project(np.asarray(ring)[:, :2], 3812).T,
                color="white",
                lw=0.6,
                alpha=0.6,
                ls="--",
            )
    axis.plot(*np.r_[route_xy, [route_xy[0]]].T, color="#fdbd49", lw=1.2)
    axis.plot(*np.r_[ref_xy, [ref_xy[0]]].T, color="#38f3ff", lw=1)

    for feature in json.loads((boundaries / "september_paint.geojson").read_bytes())[
        "features"
    ]:
        paint = project(np.asarray(feature["geometry"]["coordinates"]), 4326)
        axis.plot(*paint.T, color="#fa65ef", lw=2.2)
    for station in (0, 1000, 2000, 3000, 4000, 5000, 6000):
        x, y = ref_xy[round(station)]
        axis.annotate(
            f"{station:,} m",
            (x, y),
            xytext=(7, 5),
            textcoords="offset points",
            color="white",
            fontsize=9,
            weight="bold",
        )
    axis.set(
        title="Spa-Francorchamps · September 2024 orthophoto and measured paint",
        xlabel="Lambert 72 easting (m)",
        ylabel="Lambert 72 northing (m)",
        xlim=(ref_xy[:, 0].min() - 105, ref_xy[:, 0].max() + 105),
        ylim=(ref_xy[:, 1].min() - 105, ref_xy[:, 1].max() + 105),
        aspect="equal",
    )
    axis.ticklabel_format(useOffset=False, style="plain")
    axis.legend(
        handles=[
            Line2D(
                [], [], color="#38f3ff", label="Frozen reference, provisional alignment"
            ),
            Line2D(
                [], [], color="#fdbd49", label="Current OpenStreetMap circuit route"
            ),
            Line2D([], [], color="#fa65ef", lw=2, label="Measured September paint"),
            Line2D(
                [],
                [],
                color="dimgray",
                ls="--",
                label="LiDAR tile index, coverage only",
            ),
        ],
        loc="lower left",
    )
    fig.supxlabel(
        "Sources  ·  SPW orthophotos and LiDAR index (CC BY 4.0, plotted with modifications)  ·  © OpenStreetMap contributors",
        fontsize=8,
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=145)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, nargs="+")
    parser.add_argument("--registration", type=Path, default=ROOT / "registration")
    parser.add_argument("--boundaries", type=Path, default=ROOT / "boundaries")
    parser.add_argument(
        "--lidar-index", type=Path, default=CACHE / "lidar_tile_index.json"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "coverage.png")
    args = parser.parse_args()
    tiles = args.images or sorted(CACHE.glob("orthophoto_2024_map_*.tif"))
    if not tiles:
        parser.error("Provide georeferenced SPW RGB tiles.")
    plot(tiles, args.registration, args.boundaries, args.lidar_index, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
