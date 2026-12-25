"""Build viewer scenery for any circuit from OpenStreetMap and elevation tiles.

Writes the assets that ``export_spa_scenery`` derives from the Walloon survey. Ground
cover, buildings, stands, barriers and woods stand where the map has them. Missing
heights, single tree positions and kerbs are illustrative.
"""

import json
from pathlib import Path

import numpy as np
from affine import Affine
from PIL import Image
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

from formularl.spa_racing_plan import RacingPlan
from scripts.build_provisional_track import OTHER_SPORTS
from scripts.export_spa_scenery import sections_model, terrain_height

SEED = 240901
ATLAS_CELL_M = 1.0
# Ground this close to the track is mown, unless the map says otherwise.
MOWN_M = 130.0
TREE_SPACING_M = 7.5
TREE_REACH_M = 750.0
BUILDING_REACH_M = 900.0
BARRIER_REACH_M = 70.0
BARRIER_STEP_M = 3.0
WOODS = {"wood", "scrub", "forest", "tree_row"}
FIELDS = {"farmland", "meadow", "grassland", "heath", "orchard", "farmyard", "wetland"}
SANDS = {"sand", "gravel", "beach", "shingle", "bare_rock", "scree"}
HARD = {"asphalt", "concrete", "paved", "paving_stones", "concrete:plates"}
ROAD_WIDTHS_M = {
    **dict.fromkeys(("motorway", "trunk"), 11.0),
    **dict.fromkeys(("primary", "secondary"), 8.0),
    **dict.fromkeys(("tertiary", "unclassified", "residential"), 6.0),
    **dict.fromkeys(("motorway_link", "trunk_link", "secondary_link"), 6.0),
    "service": 4.5,
    "pedestrian": 5.0,
    "footway": 1.8,
    "cycleway": 2.2,
    "track": 3.0,
    "raceway": 11.0,
}
# Metres above the ground where the map has neither a height nor storeys.
HOUSES = {"house", "detached", "semidetached_house", "residential", "farm", "bungalow"}
KERB_LINE_M = 2.4  # A planned line this close to the edge would use a kerb.
KERB_CURVATURE = 1 / 450


class Map:
    """OpenStreetMap elements projected into the metric system of the circuit."""

    def __init__(self, path: Path, crs: str):
        from pyproj import Transformer

        move = Transformer.from_crs("EPSG:4326", crs, always_xy=True)

        def project(nodes):
            points = np.array([(n["lon"], n["lat"]) for n in nodes if n])
            return np.column_stack(move.transform(*points.T))

        self.lines, self.areas = [], []
        for item in json.loads(path.read_text(encoding="utf-8"))["elements"]:
            tags = item.get("tags", {})
            if item["type"] == "way":
                points = project(item["geometry"])
                closed = len(points) > 3 and np.allclose(points[0], points[-1])
                if closed and "barrier" not in tags and not self._road_loop(tags):
                    self.areas.append((tags, Polygon(points).buffer(0)))
                elif len(points) > 1:
                    self.lines.append((tags, LineString(points)))
                continue
            rings = {"outer": [], "inner": []}
            for member in item.get("members", []):
                if member.get("geometry") and member.get("role") in rings:
                    line = LineString(project(member["geometry"]))
                    rings[member["role"]].append(line)
            outer, inner = (
                unary_union(list(polygonize(unary_union(rings[role]))))
                if rings[role]
                else Polygon()
                for role in ("outer", "inner")
            )
            if not outer.is_empty:
                self.areas.append((tags, outer.difference(inner)))

    @staticmethod
    def _road_loop(tags) -> bool:
        return "highway" in tags and tags.get("area") != "yes"

    @staticmethod
    def kinds(tags) -> set:
        keys = ("natural", "landuse", "leisure", "surface")
        return {tags[key] for key in keys if key in tags}


def number(text) -> float | None:
    try:
        return float(str(text).split()[0].replace(",", "."))
    except (ValueError, IndexError):
        return None


def building_height(tags, area: float) -> float:
    height, storeys = number(tags.get("height")), number(tags.get("building:levels"))
    if height:
        return height
    if storeys:
        return 3.3 * storeys + 0.5
    if tags["building"] in HOUSES:
        return 5.4
    if tags["building"] in ("garage", "garages", "shed", "carport"):
        return 2.6
    return 8.5 if area > 900 else 5.5 if area > 200 else 3.6


def cover_atlas(world: Map, corridor, low, high):
    """Paved, sand, vegetation and dry-land shares of the ground, north up.

    Vegetation is 0 for mown grass, a half for fields and 1 for woodland.
    """
    cols, rows = np.ceil((high - low) / ATLAS_CELL_M).astype(int)
    transform = Affine(
        (high[0] - low[0]) / cols, 0, low[0], 0, -(high[1] - low[1]) / rows, high[1]
    )

    def paint(shapes):
        shapes = [s for s in shapes if not s.is_empty]
        if not shapes:
            return np.zeros((rows, cols), dtype=bool)
        return rasterize(shapes, out_shape=(rows, cols), transform=transform) > 0

    areas = [(tags, world.kinds(tags), shape) for tags, shape in world.areas]
    track = paint([corridor])
    away = distance_transform_edt(~track) * ATLAS_CELL_M
    green = np.where(away > MOWN_M, 0.5, 0.0)
    green[paint([a for _, k, a in areas if k & FIELDS]) & (away > 25)] = 0.5
    green[paint([a for _, k, a in areas if "grass" in k])] = 0.0
    wood = paint([a for _, k, a in areas if k & WOODS])
    green[wood] = 1.0
    sand = paint([a for t, k, a in areas if k & SANDS and "building" not in t])
    roads = [
        line.buffer(ROAD_WIDTHS_M[t["highway"]] / 2, cap_style="flat")
        for t, line in world.lines
        if t.get("highway") in ROAD_WIDTHS_M
        and t.get("sport") not in OTHER_SPORTS
        # The map line of the circuit itself differs from the model by metres.
        and not (
            t["highway"] == "raceway"
            and line.intersection(corridor).length > 0.6 * line.length
        )
    ]
    paved = paint(
        [
            a
            for t, k, a in areas
            if k & HARD
            or t.get("amenity") == "parking"
            and t.get("surface", "asphalt") in HARD
            or "building" in t
        ]
        + roads
    )
    sand &= ~paved
    water = paint(
        [a for t, k, a in areas if "water" in k or "swimming_pool" in k or "water" in t]
    )
    water &= ~track & ~paved
    layers = [paved & ~water, sand, green, ~water]
    data = np.dstack(
        [gaussian_filter(np.asarray(v, dtype="float32"), 0.7) for v in layers]
    )
    return np.round(data * 255).astype("uint8"), paved | sand | water, wood, transform


def look_up(mask, transform, xy):
    col, row = (~transform) @ (xy[:, 0], xy[:, 1])
    inside = (col >= 0) & (row >= 0) & (col < mask.shape[1]) & (row < mask.shape[0])
    col = np.clip(col.astype(int), 0, mask.shape[1] - 1)
    row = np.clip(row.astype(int), 0, mask.shape[0] - 1)
    return inside & mask[row, col]


def tree_table(world, wood, blocked, transform, road_tree, room, low, high):
    """Map position, height, species seed and shade of every tree and hedge plant."""
    rng = np.random.default_rng(SEED)
    grid = np.stack(
        np.meshgrid(
            np.arange(low[0], high[0], TREE_SPACING_M),
            np.arange(low[1], high[1], TREE_SPACING_M),
        ),
        axis=-1,
    ).reshape(-1, 2)
    grid = grid + rng.uniform(-0.45, 0.45, grid.shape) * TREE_SPACING_M
    grid = grid[look_up(wood, transform, grid)]
    parts = [np.column_stack((grid, rng.uniform(9, 18, len(grid))))]
    for tags, line in world.lines:
        hedge = tags.get("barrier") == "hedge"
        if hedge or tags.get("natural") == "tree_row":
            at = np.arange(0, line.length, 2.2 if hedge else 9.0)
            points = np.array([line.interpolate(d).coords[0] for d in at])
            size = rng.uniform(*((1.8, 3.2) if hedge else (8, 14)), len(at))
            parts.append(np.column_stack((points, size)))
    trees = np.concatenate(parts)
    distance = road_tree.query(trees[:, :2])[0]
    clear = distance > room + 5 + 0.25 * trees[:, 2]
    keep = clear & (distance < TREE_REACH_M) & ~look_up(blocked, transform, trees)
    trees = trees[keep]
    count = len(trees)
    # Seeds from 0.46 are broadleaved in the viewer. A few conifers mix in.
    seed = np.where(
        rng.random(count) < 0.12, 0.46 * rng.random(count), rng.uniform(0.46, 1, count)
    )
    return np.column_stack((trees, seed, rng.random(count)))


def stand_sections(shape: Polygon):
    """Map axis, bay centres and width of a straight stand, None for other shapes."""
    box = shape.minimum_rotated_rectangle
    if box.geom_type != "Polygon" or shape.area < 0.72 * box.area:
        return None
    corners = np.array(box.exterior.coords)[:4]
    sides = np.roll(corners, -1, 0) - corners
    long = int(np.linalg.norm(sides[1]) > np.linalg.norm(sides[0]))
    length, width = np.linalg.norm(sides[long]), np.linalg.norm(sides[1 - long])
    if width < 5 or length < 12:
        return None
    start = (corners[long] + corners[(long + 3) % 4]) / 2
    count = max(1, round(length / 11))
    axis = sides[long] / count
    return start + np.arange(0.5, count)[:, None] * axis, axis, float(width)


def kerbs_from_plan(track, plan: RacingPlan, stations) -> list[dict]:
    """Kerbs where the planned line reaches the edge of a bend. Illustrative."""
    at = stations[:-1]
    offset = np.interp(at, plan.station, plan.offset)
    bend = np.abs(np.interp(at, plan.station, plan.curvature)) > KERB_CURVATURE
    # An exit kerb continues after the line has straightened.
    bend = (
        np.convolve(np.r_[bend[-20:], bend, bend[:20]], np.ones(41), "same")[20:-20] > 0
    )
    frames = [track.frame(s) for s in at]
    limits = np.array([(f.left_limit_m, f.right_limit_m) for f in frames])
    result = []
    for side, room in (
        ("left", limits[:, 0] - offset),
        ("right", offset - limits[:, 1]),
    ):
        use = bend & (room < KERB_LINE_M)
        edges = np.flatnonzero(np.diff(np.r_[False, use, False].astype(int)))
        for first, stop in edges.reshape(-1, 2):
            first, last = max(0, first - 4), min(len(at) - 1, stop + 4)
            if result and result[-1]["side"] == side and first - result[-1]["last"] < 8:
                result[-1]["last"] = int(last)
            elif at[last] - at[first] > 14:
                result.append({"first": int(first), "last": int(last), "side": side})
    return result


def export_scenery(
    output,
    circuit,
    track,
    stations,
    matrix,
    translation,
    origin,
    center,
    low,
    high,
    step,
    ground,
):
    """Write the atlas, trees and placed structures. ``ground`` is the drawn terrain."""
    world = Map(circuit.cache / "osm_landcover.json", circuit.crs)
    inverse = np.linalg.inv(matrix).T
    frames = [track.frame(s) for s in stations]
    axis = np.array([(f.x_m, f.y_m) for f in frames])
    normal = np.array([(-f.tangent_y, f.tangent_x) for f in frames])
    left, right = (
        (axis + normal * np.array([[getattr(f, name)] for f in frames])) @ matrix.T
        + translation
        for name in ("left_limit_m", "right_limit_m")
    )
    corridor = unary_union(
        [
            Polygon((left[i], left[i + 1], right[i + 1], right[i])).buffer(0.05)
            for i in range(len(left) - 1)
        ]
    )
    placed = axis @ matrix.T + translation
    road_tree = cKDTree(placed)
    room = max(max(f.left_limit_m, -f.right_limit_m) for f in frames)

    atlas, blocked, wood, transform = cover_atlas(world, corridor, low, high)
    Image.fromarray(atlas).save(output / "terrain-cover.png", compress_level=6)
    grid_origin = matrix @ origin[:2] + translation
    uv = np.column_stack((matrix[:, 0], -matrix[:, 1], grid_origin - low))
    uv /= (high - low)[:, None]

    def heights(xy):
        return terrain_height(np.asarray(xy, float), low, high, step, ground)

    def view(xy, z):
        local = (xy - translation) @ inverse - origin[:2]
        return np.column_stack((local[:, 0], z - origin[2], -local[:, 1]))

    trees = tree_table(world, wood, blocked, transform, road_tree, room, low, high)
    z = heights(trees[:, :2])
    trees, z = trees[np.isfinite(z)], z[np.isfinite(z)]
    np.column_stack((view(trees[:, :2], z), trees[:, 2:])).astype("<f4").tofile(
        output / "terrain-trees.bin"
    )

    structures, houses = [], []
    for tags, shape in world.areas:
        if tags.get("building", "no") in ("no", "bridge", "roof", "construction"):
            continue
        if shape.geom_type != "Polygon" or shape.area < 12:
            continue
        middle = np.array(shape.centroid.coords[0])
        if road_tree.query(middle)[0] > BUILDING_REACH_M or shape.intersects(corridor):
            continue
        pits = tags.get("name") == circuit.pit_building
        if (pits or tags["building"] == "grandstand") and (
            bays := stand_sections(shape)
        ):
            grid_xy, bay, width = bays
            z = heights(grid_xy)
            if np.isfinite(z).all():
                structures.append(
                    {
                        "name": tags.get("name", "Grandstand"),
                        "kind": "pits" if pits else "grandstand",
                        "width": width,
                        "height": 9.0 if pits else min(11.0, max(6.5, 0.42 * width)),
                        "roof": "#8d9192",
                        **sections_model(
                            grid_xy, bay, z, matrix, translation, origin, center
                        ),
                    }
                )
                continue
        ring = np.array(shape.simplify(0.4).exterior.coords)[:-1]
        z = heights(ring)
        if len(ring) < 3 or not np.isfinite(z).all():
            continue
        houses.append(
            {
                "ring": np.round(view(ring, z)[:, [0, 2]], 2).tolist(),
                "base": round(float(z.min() - origin[2]), 2),
                "height": building_height(tags, shape.area),
                "house": tags["building"] in HOUSES,
            }
        )

    barriers = []
    keep_out = corridor.buffer(2.0)
    for tags, line in world.lines:
        kind = tags.get("barrier")
        if kind not in ("guard_rail", "wall", "fence", "wire_fence", "retaining_wall"):
            continue
        parts = line.difference(keep_out)
        for part in getattr(parts, "geoms", [parts]):
            if part.length < 9:
                continue
            at = np.linspace(
                0, part.length, max(2, round(part.length / BARRIER_STEP_M)) + 1
            )
            points = np.array([part.interpolate(d).coords[0] for d in at])
            near = road_tree.query(points)[0] < BARRIER_REACH_M + room
            z = heights(points)
            near &= np.isfinite(z)
            seen = view(points, z)
            edges = np.flatnonzero(np.diff(np.r_[False, near, False].astype(int)))
            for first, stop in edges.reshape(-1, 2):
                if stop - first > 2:
                    barriers.append(
                        {
                            "kind": "fence" if "fence" in kind else "rail",
                            "points": np.round(seen[first:stop], 2).tolist(),
                        }
                    )
    return {
        "imagery": {
            "file": "terrain-cover.png",
            "cover": True,
            "size": [atlas.shape[1], atlas.shape[0]],
            "bounds": [*low.tolist(), *high.tolist()],
            "viewToUv": uv.tolist(),
        },
        "structures": structures,
        "houses": houses,
        "barriers": barriers,
        "corners": corner_names(world, placed, stations),
        "vegetation": {"file": "terrain-trees.bin", "count": len(trees), "seed": SEED},
    }


def corner_names(world: Map, placed, stations) -> list[dict]:
    """Named raceway sections on the circuit, for its map."""
    tree, found = cKDTree(placed), {}
    for tags, line in world.lines:
        name = tags.get("name")
        if tags.get("highway") != "raceway" or not name or "pit" in name.lower():
            continue
        at = np.linspace(0, line.length, 9)
        distance, index = tree.query([line.interpolate(d).coords[0] for d in at])
        if np.max(distance) < 14 and line.length > found.get(name, (0, 0))[0]:
            found[name] = line.length, int(index[4])
    return [{"name": name, "row": row} for name, (_, row) in found.items()]


def relief_asset(output: Path, circuit, low, high, datum: float) -> dict:
    """Heights on a 16 m grid around the survey, in the format of spa-relief.bin."""
    from rasterio import open as open_raster
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    middle = (low + high) / 2
    west, north = np.round(middle + (-4096, 4096))
    with (
        open_raster(circuit.cache / "relief.tif") as source,
        WarpedVRT(
            source,
            crs=circuit.crs,
            transform=Affine(16, 0, west, 0, -16, north),
            width=512,
            height=512,
            resampling=Resampling.bilinear,
        ) as grid,
    ):
        heights = grid.read(1)
    # Decimetres above 100 m below the datum, so that land below sea level fits.
    (output / "relief.bin").write_bytes(
        np.array([west, north], dtype="<u4").tobytes()
        + np.rint((np.clip(heights, -99, None) + 100) * 10).astype("<u2").tobytes()
    )
    return {"file": "relief.bin", "datum": datum + 100}
