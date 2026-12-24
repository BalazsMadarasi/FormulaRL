"""Reconstruct selected September paint edges and compare PICC and RGB evidence."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely import LineString, STRtree

from formularl.boundary_geometry import BoundarySection, Side, evaluate_cross_sections
from scripts.compare_spa_elevation import fingerprint, periodic_ranges
from scripts.inspect_spa_ortho import CACHE, ROOT, sample_rgb, section_frame

PICKS = Path("configs/spa_september_boundary_picks.json")


def build_fragments(
    registered: pd.DataFrame, selection: dict, tiles: list[Path]
) -> tuple[list[BoundarySection], pd.DataFrame]:
    fragments = []
    rows = []
    trials = np.arange(-0.75, 0.751, 0.25)
    for record in selection["sections"]:
        picks = np.asarray(record["picks"], dtype=float)
        station = picks[:, 0]
        if not np.all(np.diff(station) > 0):
            raise ValueError(f"Unordered anchors for {record['id']}.")
        xy, left = section_frame(registered, station)
        for column, side in enumerate(("left", "right"), start=1):
            offset = picks[:, column]
            vertices = xy + offset[:, None] * left
            samples = vertices[:, None, :] + trials[None, :, None] * left[:, None, :]
            rgb = sample_rgb(tiles, samples)
            if not np.isfinite(rgb).all():
                raise ValueError(f"Missing imagery for {record['id']}/{side}.")
            neutral_brightness = rgb.min(axis=2)
            peak = np.argmax(neutral_brightness, axis=1)
            prominence = neutral_brightness.max(axis=1) - np.median(
                neutral_brightness, axis=1
            )
            fid = f"{record['id']}/{side}"
            rows.extend(
                {
                    "feature_id": fid,
                    "arc_3d_m": s,
                    "easting_m": point[0],
                    "northing_m": point[1],
                    "visual_left_offset_m": offset_value,
                    "brightest_neutral_minus_pick_m": trials[index],
                    "brightness_peak_on_search_edge": index in (0, len(trials) - 1),
                    "brightness_peak_above_median_8bit": contrast,
                }
                for s, point, offset_value, index, contrast in zip(
                    station, vertices, offset, peak, prominence, strict=True
                )
            )
            fragments.append(
                BoundarySection(
                    fid, cast(Side, side), station[0], station[-1], vertices
                )
            )
    return fragments, pd.DataFrame(rows)


def load_picc_paint_and_edges(path: Path) -> tuple[list[LineString], list[dict]]:
    data = json.loads(path.read_bytes())
    if data["spatialReference"]["latestWkid"] != 3812:
        raise ValueError("PICC input must be in Lambert 2008.")
    lines, attributes = [], []
    for feature in data["features"]:
        props = feature["attributes"]
        if props["NATUR_CODE"] in {"VOB", "MLC"}:
            for vertices in feature["geometry"]["paths"]:
                lines.append(LineString(np.asarray(vertices)[:, :2]))
                attributes.append(props)
    return lines, attributes


def compare_picc(anchors: pd.DataFrame, source: Path) -> tuple[pd.DataFrame, dict]:
    lines, attributes = load_picc_paint_and_edges(source)
    picks = shapely.points(anchors[["easting_m", "northing_m"]].to_numpy())
    for nature in ("VOB", "MLC"):
        indices = [
            i for i, record in enumerate(attributes) if record["NATUR_CODE"] == nature
        ]
        tree = STRtree([lines[i] for i in indices])
        indices = np.asarray(indices)[tree.nearest(picks)]
        distance = shapely.distance(picks, [lines[i] for i in indices])
        anchors[f"picc_{nature}_nearest_distance_m"] = distance
        anchors[f"picc_{nature}_nearest_objectid"] = [
            attributes[i]["OBJECTID"] for i in indices
        ]
        anchors[f"picc_{nature}_nearest_survey_date_epoch_ms"] = [
            attributes[i]["DATE_LEVE"] for i in indices
        ]
    summary = {}
    for nature in ("VOB", "MLC"):
        distance = anchors[f"picc_{nature}_nearest_distance_m"].to_numpy()
        summary[nature] = {
            "nearby_anchor_count_le_1m": int(np.sum(distance <= 1)),
            "distance_m_median": float(np.median(distance)),
            "distance_m_p95": float(np.quantile(distance, 0.95)),
        }
    return anchors, summary


def local_turns(registered: pd.DataFrame, section: list[BoundarySection]) -> dict:
    """Compare broad heading change without differentiating hand-picked vertices."""
    stations = np.arange(990, 1076.01, 0.25)
    origin, left = section_frame(registered, stations)
    pairs = evaluate_cross_sections(
        origin,
        np.c_[left[:, 1], -left[:, 0]],
        stations,
        section,
        period_m=registered["arc_3d_m"].iloc[-1]
        + np.diff(registered["arc_3d_m"]).mean(),
        max_offset_m=20,
    )
    left_xy = np.array([hit.left.point_xy_m for hit in pairs])
    right_xy = np.array([hit.right.point_xy_m for hit in pairs])
    curves = {
        "frozen_telemetry": origin,
        "september_paint_midpoints": (left_xy + right_xy) / 2,
    }
    table = {}
    for full in (20, 40, 60):
        half = full / 2
        # Two 10 m headings with their midpoints at +/- half the comparison scale.
        index = np.round(
            (
                np.array(
                    [1031 - half - 5, 1031 - half + 5, 1031 + half - 5, 1031 + half + 5]
                )
                - 990
            )
            * 4
        ).astype(int)
        table[str(full)] = {}
        for name, curve in curves.items():
            first = curve[index[1]] - curve[index[0]]
            last = curve[index[3]] - curve[index[2]]
            determinant = first[0] * last[1] - first[1] * last[0]
            table[str(full)][name] = float(
                np.degrees(np.arctan2(determinant, first @ last))
            )
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registered",
        type=Path,
        default=ROOT / "registration/registered_reference.csv",
    )
    parser.add_argument("--picks", type=Path, default=PICKS)
    parser.add_argument("--additional-picks", type=Path, nargs="+", default=[])
    parser.add_argument("--picc", type=Path, default=CACHE / "picc_road_lines.json")
    parser.add_argument("--images", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=ROOT / "boundaries")
    args = parser.parse_args()
    tiles = args.images or sorted(CACHE.glob("orthophoto_2024_map_*.tif"))
    if not tiles:
        parser.error("Provide georeferenced orthophoto tiles.")
    if args.output.resolve().is_relative_to(
        Path("outputs/reconstruction/final").resolve()
    ):
        parser.error("Use an output directory outside the frozen artifact directory.")

    reference = pd.read_csv(args.registered)
    picks = json.loads(args.picks.read_bytes())
    extension_ids: set[str] = set()
    for path in args.additional_picks:
        extension = json.loads(path.read_bytes())
        for field in ("image_epoch", "position_interpretation_allowance_m"):
            if extension[field] != picks[field]:
                raise ValueError(f"Additional picks disagree on {field}.")
        extension_ids |= {record["id"] for record in extension["sections"]}
        picks["sections"].extend(extension["sections"])
        if len({record["id"] for record in picks["sections"]}) != len(
            picks["sections"]
        ):
            raise ValueError("Duplicate paint fragment identifier.")
    sections, anchors = build_fragments(reference, picks, tiles)
    lines = {section.feature_id: LineString(section.xy_m) for section in sections}
    if any(not geometry.is_simple for geometry in lines.values()):
        raise ValueError("Self-intersecting boundary fragment.")
    if any(a.intersects(b) for a, b in combinations(lines.values(), 2)):
        raise ValueError("Independent boundary fragments intersect.")

    anchors, picc = compare_picc(anchors, args.picc)
    arc = reference["arc_3d_m"].to_numpy()
    step = float(np.diff(arc).mean())
    xy = reference[["easting_m", "northing_m"]].to_numpy()
    tangent = reference[["unit_tangent_east", "unit_tangent_north"]].to_numpy()
    crosses = evaluate_cross_sections(
        xy, tangent, arc, sections, period_m=step * len(arc), max_offset_m=20.0
    )
    widths = np.array([cross.width_m for cross in crosses])
    left = np.array([cross.left.offset_m for cross in crosses])
    right = np.array([cross.right.offset_m for cross in crosses])
    valid = np.isfinite(widths)
    allowance = picks["position_interpretation_allowance_m"]
    outside = valid & ((left < 0) | (right > 0))
    margin_outside = valid & ((left < -allowance) | (right > allowance))
    profile = reference[["arc_3d_m", "easting_m", "northing_m"]].copy()
    profile["left_offset_m"], profile["right_offset_m"] = left, right
    profile["white_line_to_white_line_m"] = widths
    profile["left_feature_id"] = ["|".join(cross.left.feature_ids) for cross in crosses]
    profile["right_feature_id"] = [
        "|".join(cross.right.feature_ids) for cross in crosses
    ]
    profile["section_status"] = [cross.status for cross in crosses]
    profile["inside_september_paint_with_allowance"] = (
        valid & (left > allowance) & (right < -allowance)
    )
    section_stats = []
    for record in picks["sections"]:
        prefix = record["id"]
        supported = profile["left_feature_id"].eq(f"{prefix}/left") & valid
        indices = np.flatnonzero(supported)
        if not len(indices):
            continue
        left_xy = np.array([crosses[i].left.point_xy_m for i in indices])
        right_xy = np.array([crosses[i].right.point_xy_m for i in indices])
        centre_xy = (left_xy + right_xy) / 2
        contiguous = np.diff(indices) == 1
        ref_length = np.linalg.norm(
            np.diff(xy[indices], axis=0)[contiguous], axis=1
        ).sum()
        centre_length = np.linalg.norm(
            np.diff(centre_xy, axis=0)[contiguous], axis=1
        ).sum()
        section_stats.append(
            {
                "id": prefix,
                "station_count": len(indices),
                "start_arc_m": float(arc[indices[0]]),
                "end_arc_m": float(arc[indices[-1]]),
                "width_p05_median_p95_grid_m": np.quantile(
                    widths[supported], [0.05, 0.5, 0.95]
                ).tolist(),
                "september_paint_midpoint_polygonal_length_grid_m": float(
                    centre_length
                ),
                "reference_xy_polygonal_length_at_same_stations_grid_m": float(
                    ref_length
                ),
            }
        )

    transform = Transformer.from_crs(3812, 4326, always_xy=True)
    features = []
    for section in sections:
        lon, lat = transform.transform(*section.xy_m.T)
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "id": section.feature_id,
                    "side": section.side,
                    "epoch": picks["image_epoch"],
                    "source": picks["source"],
                    "geometry": "manual paint anchors connected by straight chords",
                    "start_arc_m": section.start_arc_m,
                    "end_arc_m": section.end_arc_m,
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": np.c_[lon, lat].tolist(),
                },
            }
        )
    summary = {
        "status": "partial measured September 2024 white-marking geometry",
        "metric_frame": "EPSG:3812",
        "export_geojson_frame": "OGC:CRS84 (longitude, latitude)",
        "grand_prix_white_line_status": "event-week equivalence unverified",
        "station_count": len(arc),
        "supported_station_count": int(valid.sum()),
        "approximate_supported_arc_m": float(valid.sum() * step),
        "approximate_supported_arc_fraction": float(valid.mean()),
        "unsupported_station_ranges_m": periodic_ranges(arc, ~valid, step),
        "nominally_outside_station_ranges_m": periodic_ranges(arc, outside, step),
        "outside_by_more_than_picking_allowance_ranges_m": periodic_ranges(
            arc, margin_outside, step
        ),
        "picking_allowance_m": allowance,
        "width_m_p05_median_p95": np.quantile(
            widths[valid], [0.05, 0.5, 0.95]
        ).tolist(),
        "width_m_min_max": [float(np.min(widths[valid])), float(np.max(widths[valid]))],
        "section_widths_and_comparable_planar_lengths": section_stats,
        "partial_midpoint_length_minus_reference_xy_grid_m": sum(
            item["september_paint_midpoint_polygonal_length_grid_m"]
            - item["reference_xy_polygonal_length_at_same_stations_grid_m"]
            for item in section_stats
        ),
        "brightness_diagnostic": {
            "manual_anchor_count": len(anchors),
            "brightest_candidate_at_band_edge_count": int(
                anchors["brightness_peak_on_search_edge"].sum()
            ),
            "median_absolute_change_m": float(
                anchors["brightest_neutral_minus_pick_m"].abs().median()
            ),
            "role": "sensitivity only; nearby bright kerbs, runoff and shoulders can win",
        },
        "nearest_picc_feature_distance": picc,
        "heading_change_deg_near_1031_by_station_separation_m": local_turns(
            reference,
            [
                section
                for section in sections
                if section.feature_id.startswith("raidillon_approach/")
            ],
        ),
        "inputs": {
            "picks": fingerprint(args.picks),
            "picc": fingerprint(args.picc),
            "registration": fingerprint(args.registered),
            "orthophoto_tiles": [fingerprint(tile) for tile in tiles],
        },
    }
    if args.additional_picks:
        is_additional = (
            profile["left_feature_id"].str.split("/").str[0].isin(extension_ids)
        )
        additional = valid & is_additional
        files = [fingerprint(path) for path in args.additional_picks]
        summary["inputs"]["additional_picks"] = files[0] if len(files) == 1 else files
        summary["additional_fragments"] = {
            "ids": sorted(extension_ids),
            "supported_station_count": int(additional.sum()),
            "approximate_supported_arc_m": float(additional.sum() * step),
            "width_m_p05_median_p95": np.quantile(
                widths[additional], [0.05, 0.5, 0.95]
            ).tolist(),
        }

    args.output.mkdir(exist_ok=True, parents=True)
    anchors.to_csv(args.output / "anchors.csv", index=False)
    profile.to_csv(args.output / "cross_sections.csv", index=False)
    (args.output / "september_paint.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(args.output / "summary.json")


if __name__ == "__main__":
    main()
