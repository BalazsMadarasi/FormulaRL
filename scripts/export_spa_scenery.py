"""Build viewer-only scenery from local SPW orthophotos, DTM, PICC and LiDAR."""

import json
from pathlib import Path

import numpy as np
from affine import Affine
from PIL import Image
from rasterio import open as open_raster
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

CRS = "EPSG:3812"
CANOPY_CELL_M = 8.0
HEIGHT_BIN_M = 2.0
HEIGHT_BINS = 21
SEED = 240901
# Roof centerlines read from the September images in Lambert 2008. Widths and
# heights are approximate visual dimensions, with no infrastructure survey fit.
ROOFS = (
    (
        "Main pit building",
        "pits",
        (763348, 627291),
        (763462, 627092),
        25,
        9,
        "#d4d2c8",
        12,
    ),
    (
        "Main straight grandstand",
        "grandstand",
        (763375, 627106),
        (763415, 627035),
        23,
        8,
        "#ac4e40",
        7,
    ),
    (
        "Raidillon grandstand",
        "grandstand",
        (763925, 626885),
        (763957, 626767),
        25,
        8,
        "#92928a",
        12,
    ),
)


def warp_mosaic(files: list[Path], transform: Affine, shape: tuple[int, int]):
    """Reproject each cached clip into the same north-up grid before joining."""
    rgb = np.zeros((*shape, 3), dtype="uint8")
    coverage = np.zeros(shape, dtype=bool)
    for path in files:
        with (
            open_raster(path) as src,
            WarpedVRT(
                src,
                crs=CRS,
                transform=transform,
                width=shape[1],
                height=shape[0],
                add_alpha=src.count != 4,
                resampling=Resampling.average,
                warp_mem_limit=32,
            ) as vrt,
        ):
            data = vrt.read()
        valid = data[3] > 127
        rgb[valid] = data[:3, valid].T
        coverage |= valid
    return rgb, coverage


def feather(mask: np.ndarray, pixels: float) -> np.ndarray:
    if mask.all():
        return np.ones(mask.shape, dtype="float32")
    # Padding the atlas edges as valid prevents a fade where terrain ends.
    padded = np.pad(mask, 1, mode="edge")
    distance = distance_transform_edt(padded)[1:-1, 1:-1]
    return np.clip(distance / pixels, 0, 1).astype("float32")


def ortho_asset(output, source, matrix, translation, origin, low, high):
    recent = sorted(source.glob("orthophoto_2024_map_*.tif"))
    historical = sorted(source.glob("orthophoto_2022_map_*.tif"))
    if not (recent or historical):
        return None
    size = high - low
    pixel = max(0.75, max(size) / 3072)
    cols, rows = np.ceil(size / pixel).astype(int)
    x_step, y_step = size / (cols, rows)
    transform = Affine(x_step, 0, low[0], 0, -y_step, high[1])
    shape = (int(rows), int(cols))
    rgb, recent_mask = warp_mosaic(recent, transform, shape)
    old, old_mask = warp_mosaic(historical, transform, shape)
    coverage = recent_mask | old_mask
    if not np.any(coverage):
        return None

    # Cross-fade acquisitions only where both actually have samples.
    old_only = old_mask & ~recent_mask
    rgb[old_only] = old[old_only]
    if np.any(old_only) and np.any(recent_mask & old_mask):
        recent_weight = feather(recent_mask, 12 / pixel)
        blend = recent_mask & old_mask & (recent_weight < 1)
        weight = recent_weight[blend, None]
        rgb[blend] = np.round(rgb[blend] * weight + old[blend] * (1 - weight))
    del old
    alpha = feather(coverage, 30 / pixel)
    # Replicate a narrow band of edge color so mip filtering does not pull in black.
    if not coverage.all():
        distances, indices = distance_transform_edt(~coverage, return_indices=True)
        gutter = ~coverage & (distances <= 24)
        rgb[gutter] = rgb[indices[0][gutter], indices[1][gutter]]
        del distances, indices
    atlas = np.dstack((rgb, np.round(alpha * 255).astype("uint8")))
    Image.fromarray(atlas).save(output / "terrain-ortho.png", compress_level=3)
    grid_origin = matrix @ origin[:2] + translation
    uv = np.column_stack((matrix[:, 0], -matrix[:, 1], grid_origin - low))
    uv /= size[:, None]
    return {
        "file": "terrain-ortho.png",
        "size": [int(cols), int(rows)],
        "bounds": [*low.tolist(), *high.tolist()],
        "viewToUv": uv.tolist(),
        "pixel_size_m": [x_step, y_step],
        "coverage": float(coverage.mean()),
        "september_2024_coverage": float(recent_mask.mean()),
        "april_2022_only_coverage": float(old_only.mean()),
        "files": [p.name for p in recent + historical],
    }


def terrain_height(xy, low, high, step, grid):
    """Interpolate the same north-up triangles that the viewer draws."""
    uv = (xy - (low[0], high[1])) / (step, -step)
    x, y = np.floor(uv).astype(int).T
    supported = (x >= 0) & (y >= 0) & (x < grid.shape[1] - 1) & (y < grid.shape[0] - 1)
    x = x.clip(0, grid.shape[1] - 2)
    y = y.clip(0, grid.shape[0] - 2)
    u, v = (uv - np.column_stack((x, y))).T
    a, b, c, d = grid[y, x], grid[y, x + 1], grid[y + 1, x], grid[y + 1, x + 1]
    first = u + v <= 1
    height = np.where(
        first,
        a * (1 - u - v) + b * u + c * v,
        d * (u + v - 1) + b * (1 - v) + c * (1 - u),
    )
    return np.where(supported, height, np.nan)


def sections_model(grid_xy, axis, z, matrix, translation, origin, center):
    """Bays of a long building along a map ``axis``, in viewer coordinates."""
    count = len(grid_xy)
    local = (grid_xy - translation) @ np.linalg.inv(matrix).T
    direction = (axis @ np.linalg.inv(matrix).T) * (1, -1)
    heading = np.arctan2(direction[0], direction[1])
    middle = local[count // 2]
    closest = center[np.argmin(np.linalg.norm(center[:, :2] - middle, axis=1)), :2]
    side = np.sign(((closest - middle) * (1, -1)) @ (np.cos(heading), -np.sin(heading)))
    view_xy = (local - origin[:2]) * (1, -1)
    sections = np.column_stack(
        (
            view_xy[:, 0],
            z - origin[2],
            view_xy[:, 1],
            np.full(count, heading),
            np.full(count, np.linalg.norm(direction)),
        )
    )
    return {"sections": sections.tolist(), "trackSide": int(side)}


def roof_models(source, matrix, translation, origin, center, low, high, step, ground):
    photo_bounds = []
    for path in sorted(source.glob("orthophoto_2024_map_*.tif")):
        with open_raster(path) as src:
            photo_bounds.append(transform_bounds(src.crs, CRS, *src.bounds))
    models, footprints = [], []
    for name, kind, a, b, width, height, roof, count in ROOFS:
        endpoints = np.array([a, b])
        axis = (endpoints[1] - endpoints[0]) / count
        grid_xy = endpoints[0] + np.arange(0.5, count)[:, None] * axis
        if not all(
            any(w < e < r and s < n < t for w, s, r, t in photo_bounds)
            for e, n in grid_xy
        ):
            continue
        z = terrain_height(grid_xy, low, high, step, ground)
        if not np.all(np.isfinite(z)):
            continue
        models.append(
            {
                "name": name,
                "kind": kind,
                "width": width,
                "height": height,
                "roof": roof,
                **sections_model(grid_xy, axis, z, matrix, translation, origin, center),
            }
        )
        across = np.array([axis[1], -axis[0]]) / np.linalg.norm(axis) * width / 2
        footprints.append(
            Polygon(
                [
                    endpoints[0] - across,
                    endpoints[0] + across,
                    endpoints[1] + across,
                    endpoints[1] - across,
                ]
            )
        )
    return models, footprints


def paved_mask(source: Path, low: np.ndarray, high: np.ndarray, footprints):
    path = source / "picc_road_surfaces.json"
    polygons = list(footprints)
    if path.is_file():
        data = json.loads(path.read_bytes())
        if data["spatialReference"]["latestWkid"] != 3812:
            raise ValueError(f"Expected {CRS} for {path}.")
        # Fill outer rings conservatively, including holes, to protect roads and islands.
        polygons.extend(
            Polygon([(x, y) for x, y, *_ in ring])
            for feature in data["features"]
            for ring in feature["geometry"]["rings"]
            if len(ring) >= 4
        )
    transform = Affine(1, 0, low[0], 0, -1, high[1])
    cols, rows = np.ceil(high - low).astype(int)
    if not polygons:
        return None, None
    mask = rasterize(
        [p.buffer(2) for p in polygons],
        out_shape=(rows, cols),
        transform=transform,
        all_touched=True,
    ).astype(bool)
    return mask, path.name if path.is_file() else None


def vegetation_asset(
    output,
    source,
    matrix,
    translation,
    origin,
    center,
    low,
    high,
    step,
    ground,
    display_ground,
    road_width,
    footprints,
):
    files = sorted((source / "lidar/corridor").glob("*.npz"))
    if not files:
        return None
    cols, rows = np.ceil((high - low) / CANOPY_CELL_M).astype(int)
    cells = rows * cols
    total = np.zeros(cells, dtype="int64")
    histogram = np.zeros((cells, HEIGHT_BINS), dtype="int64")
    for path in files:
        with np.load(path) as tile:
            xy, levels = tile["xy"], tile["classification"]
            x, y = np.floor((xy - low) / CANOPY_CELL_M).astype(int).T
            valid = (x >= 0) & (x < cols) & (y >= 0) & (y < rows)
            index = y * cols + x
            total += np.bincount(index[valid], minlength=cells)
            # SPW uses class 4 for high vegetation. The coeval DTM supplies ground.
            canopy = valid & (levels == 4)
            xy = xy[canopy]
            height = tile["z"][canopy] - terrain_height(xy, low, high, step, ground)
            valid_height = (height >= 3.5) & (height <= 40)
            bands = (height[valid_height] / HEIGHT_BIN_M).astype(int)
            bins = index[canopy][valid_height] * HEIGHT_BINS + bands
            histogram += np.bincount(bins, minlength=cells * HEIGHT_BINS).reshape(
                histogram.shape
            )

    counts = histogram.sum(axis=1)
    occupied = np.flatnonzero((counts >= 20) & (counts >= total * 0.19))
    cdf = histogram[occupied].cumsum(axis=1)
    upper = np.argmax(cdf >= counts[occupied, None] * 0.85, axis=1)
    heights = np.clip((upper + 0.5) * HEIGHT_BIN_M, 5, 33)
    density = counts[occupied] / np.maximum(total[occupied], 1)
    rng = np.random.default_rng(SEED)
    offsets = np.array([[0.25, 0.25], [0.75, 0.75]])
    cell_xy = np.column_stack((occupied % cols, occupied // cols))
    xy = low + CANOPY_CELL_M * (
        cell_xy[:, None] + offsets + rng.uniform(-0.2, 0.2, (len(occupied), 2, 2))
    )
    keep = rng.random((len(occupied), 2)) < np.column_stack(
        (
            np.minimum(1, density * 2.8),
            np.clip((density - 0.35) * 1.05, 0, 0.6),
        )
    )
    xy = xy[keep]
    heights = np.broadcast_to(heights[:, None], keep.shape)[keep] * rng.uniform(
        0.74, 1.12, len(xy)
    )
    local = (xy - translation) @ np.linalg.inv(matrix).T
    base = terrain_height(xy, low, high, step, display_ground)
    original = terrain_height(xy, low, high, step, ground)
    distances, _ = cKDTree(center[:, :2]).query(local)
    # Clearance includes most of the crown overhang, not just the trunk location.
    clearance = road_width + 4 + heights * 0.20
    keep = np.isfinite(base) & np.isfinite(original) & (distances >= clearance)
    mask, picc = paved_mask(source, low, high, footprints)
    if mask is not None:
        col, row = np.floor((xy - (low[0], high[1])) / (1, -1)).astype(int).T
        keep &= ~mask[row.clip(0, mask.shape[0] - 1), col.clip(0, mask.shape[1] - 1)]
    local = local[keep] - origin[:2]
    heights = heights[keep]
    trees = np.column_stack(
        (
            local[:, 0],
            base[keep] - origin[2],
            -local[:, 1],
            heights,
            rng.random(len(heights)),
            rng.random(len(heights)),
        )
    ).astype("<f4")
    trees.tofile(output / "terrain-trees.bin")
    return {
        "file": "terrain-trees.bin",
        "count": len(trees),
        "density_cells": len(occupied),
        "cell_m": CANOPY_CELL_M,
        "seed": SEED,
        "minimum_road_clearance_m": road_width + 4,
        "historical_corridor_tiles": len(files),
        "picc_exclusion": picc,
        "canopy_height_p10_p50_p90_m": np.percentile(heights, (10, 50, 90)).tolist()
        if len(heights)
        else [],
    }


def export_scenery(
    output,
    source,
    matrix,
    translation,
    origin,
    center,
    low,
    high,
    step,
    heights,
    display_ground,
    road_width,
):
    structures, footprints = roof_models(
        source,
        matrix,
        translation,
        origin,
        center,
        low,
        high,
        step,
        display_ground,
    )
    return {
        "imagery": ortho_asset(output, source, matrix, translation, origin, low, high),
        "structures": structures,
        "vegetation": vegetation_asset(
            output,
            source,
            matrix,
            translation,
            origin,
            center,
            low,
            high,
            step,
            heights,
            display_ground,
            road_width,
            footprints,
        ),
    }
