"""Compare historical LiDAR surface and imagery with Spa's independent sources."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

from formularl.boundary_geometry import BoundarySection, evaluate_cross_sections
from formularl.geospatial_registration import HorizontalTransform
from formularl.spa_surface import periodic_secant_grade
from scripts.compare_spa_elevation import (
    describe,
    fingerprint,
    periodic_ranges,
    sample_grids,
)
from scripts.inspect_spa_ortho import CACHE, ROOT, section_frame

LIDAR = ROOT / "lidar"
ARC = "arc_3d_m"
XY = ["easting_m", "northing_m"]
TANGENT = ["unit_tangent_east", "unit_tangent_north"]
APEX = "elevation_m"
AT_REFERENCE = "reference_elevation_m"
GRADE = "grade_pct"
CROSSFALL = "crossfall_pct"
DISPUTE = [4970, 5018]


def compare_elevation(
    registered: pd.DataFrame,
    surface: pd.DataFrame,
    dtm_paths: list[Path],
    dtm_reference: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    arc = registered[ARC].to_numpy()
    step = float(np.diff(arc).mean())
    origin = registered[XY].to_numpy()
    tangent = registered[TANGENT].to_numpy()
    left = tangent[:, ::-1] * [-1, 1]
    apex = surface[XY].to_numpy()
    valid = np.isfinite(surface[APEX].to_numpy()) & np.isfinite(apex).all(axis=1)
    if not valid.any():
        raise ValueError("Surface export contains no finite LiDAR estimates.")
    dtm_apex = np.full(len(arc), np.nan)
    dtm_apex[valid] = sample_grids(dtm_paths, apex[valid])
    dtm_grade = np.full(len(arc), np.nan)
    endpoints = (
        apex[valid, None, :]
        + tangent[valid, None, :] * np.array([-4, 4])[None, :, None]
    )
    dtm_grade[valid] = np.diff(sample_grids(dtm_paths, endpoints), axis=1)[:, 0] * 12.5
    cross = (
        valid
        & (surface["left_surface_support_m"] >= surface["fit_lateral_m"] + 1)
        & (surface["right_surface_support_m"] <= surface["fit_lateral_m"] - 1)
    )
    dtm_cross = np.full(len(arc), np.nan)
    endpoints = (
        apex[cross, None, :] + left[cross, None, :] * np.array([-1, 1])[None, :, None]
    )
    dtm_cross[cross] = np.diff(sample_grids(dtm_paths, endpoints), axis=1)[:, 0] * 50

    z_freeze = registered["z_m"].to_numpy()
    z_reference = surface[AT_REFERENCE].to_numpy()
    dtm_z = dtm_reference["historical_dtm_dng_m"].to_numpy()
    d_z = z_reference - z_freeze
    first = arc < (len(arc) * step / 2)
    fit_half = d_z[first & np.isfinite(d_z)]
    offset = float(np.median(fit_half)) if len(fit_half) else None
    shifted = d_z - offset if offset is not None else np.full(len(arc), np.nan)
    fit_reference = np.isfinite(z_reference)
    terrain_delta = np.where(fit_reference, dtm_z - z_freeze, np.nan)
    terrain_fit_half = terrain_delta[first & np.isfinite(terrain_delta)]
    terrain_offset = (
        float(np.median(terrain_fit_half)) if len(terrain_fit_half) else None
    )
    table = pd.DataFrame(
        {
            ARC: arc,
            "lidar_apex_dng_m": surface[APEX],
            "dtm_at_lidar_apex_dng_m": dtm_apex,
            "lidar_at_reference_dng_m": z_reference,
            "dtm_at_reference_dng_m": dtm_z,
            "telemetry_local_z_m": z_freeze,
            "lidar_minus_dtm_at_apex_m": surface[APEX] - dtm_apex,
            "lidar_minus_dtm_at_reference_m": z_reference - dtm_z,
            "lidar_minus_telemetry_at_reference_m": d_z,
            "lidar_minus_shifted_telemetry_m": shifted,
            "lidar_grade_at_apex_pct": surface[GRADE],
            "dtm_8m_grade_at_apex_pct": dtm_grade,
            "lidar_crossfall_at_apex_pct": surface[CROSSFALL].where(cross),
            "dtm_2m_crossfall_at_apex_pct": dtm_cross,
        }
    )
    run = np.linalg.norm(np.roll(origin, -1, axis=0) - origin, axis=1)
    by_scale = {}
    for window in (20, 50, 100):
        half = round(window / (2 * step))
        grade = {
            name: periodic_secant_grade(z, run, fit_reference, half)
            for name, z in (
                ("lidar", z_reference),
                ("dtm", dtm_z),
                ("telemetry", z_freeze),
            )
        }
        inclination = {
            name: (
                np.roll(np.arctan(g / 100), -half) - np.roll(np.arctan(g / 100), half)
            )
            / (2 * half * step)
            for name, g in grade.items()
        }
        for name, value in grade.items():
            table[f"{name}_grade_{window}m_pct"] = value
            table[f"{name}_inclination_change_{window}m_rad_per_m"] = inclination[name]
        by_scale[str(window)] = {
            "lidar_minus_dtm_grade_pct_points": describe(grade["lidar"] - grade["dtm"]),
            "lidar_minus_telemetry_grade_pct_points": describe(
                grade["lidar"] - grade["telemetry"]
            ),
            "lidar_minus_dtm_inclination_change_rad_per_m": describe(
                inclination["lidar"] - inclination["dtm"]
            ),
            "lidar_minus_telemetry_inclination_change_rad_per_m": describe(
                inclination["lidar"] - inclination["telemetry"]
            ),
        }
    return table, {
        "lidar_minus_dtm_m_at_lidar_apex": describe(surface[APEX] - dtm_apex),
        "lidar_minus_dtm_m_at_reference": describe(z_reference - dtm_z),
        "lidar_minus_telemetry_first_half_offset_m": offset,
        "dtm_minus_telemetry_first_half_offset_m_on_lidar_support": terrain_offset,
        "dtm_minus_telemetry_second_half_residual_m_on_lidar_support": (
            describe(terrain_delta[~first] - terrain_offset)
            if terrain_offset is not None
            else {"count": 0}
        ),
        "lidar_minus_telemetry_first_half_m": describe(fit_half),
        "lidar_minus_telemetry_second_half_after_first_half_offset_m": describe(
            shifted[~first]
        ),
        "lidar_minus_telemetry_second_half_after_prior_dtm_offset_m": describe(
            d_z[~first] - 0.954
        ),
        "local_lidar_minus_dtm_grade_pct_points": describe(surface[GRADE] - dtm_grade),
        "local_lidar_minus_dtm_crossfall_pct_points": describe(
            surface[CROSSFALL] - dtm_cross
        ),
        "multiscale_comparisons_at_reference": by_scale,
        "limitations": [
            "LiDAR and DTM share a source campaign. The comparison checks correspondence, not survey accuracy.",
            "The comparison pairs 8 m DTM grade and 2 m DTM crossfall secants with local LiDAR fit slopes.",
            "Telemetry vertical datum and measurement point are unresolved. The empirical offset absorbs source and path differences.",
            "Only contiguous windows with LiDAR support at lateral zero contribute to the multiscale diagnostics.",
        ],
    }


def compare_sparse(
    registered: pd.DataFrame,
    surface: pd.DataFrame,
    relief: pd.DataFrame,
    patches: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Compare nearby supported fit centres and samples on the reference path."""
    arc = registered[ARC].to_numpy()
    z_source = relief.copy()
    distances, index = cKDTree(arc[:, None]).query(z_source[[ARC]].to_numpy())
    base = surface.iloc[index].reset_index(drop=True)
    offset = z_source["offset_left_m"].to_numpy()
    in_profile = (
        (distances <= 0.51)
        & (offset >= base["right_surface_support_m"])
        & (offset <= base["left_surface_support_m"])
        & (np.abs(offset - base["fit_lateral_m"]) <= 1)
    )
    ds = (z_source[ARC] - base[ARC]) / np.hypot(1, base[GRADE] / 100)
    estimate = (
        base[APEX]
        + base[GRADE] / 100 * ds
        + base[CROSSFALL] / 100 * (offset - base["fit_lateral_m"])
    )
    estimate = np.where(
        offset == 0,
        base[AT_REFERENCE] + base["reference_grade_pct"] / 100 * ds,
        estimate,
    )
    z_source["lidar_local_elevation_dng_m"] = np.where(in_profile, estimate, np.nan)
    for name in ("dtm", "dsm"):
        z_source[f"lidar_minus_{name}_m"] = (
            z_source["lidar_local_elevation_dng_m"]
            - z_source[f"{name}_elevation_m_dng"]
        )

    patch = patches.copy()
    origins, left = section_frame(registered, patch[ARC].to_numpy())
    offset = np.einsum("ij,ij->i", patch[XY].to_numpy() - origins, left)
    distances, index = cKDTree(arc[:, None]).query(patch[[ARC]].to_numpy())
    base = surface.iloc[index].reset_index(drop=True)
    in_profile = (
        (distances <= 0.51)
        & (np.abs(offset - base["fit_lateral_m"]) <= 0.75)
        & (offset >= base["right_surface_support_m"])
        & (offset <= base["left_surface_support_m"])
        & patch["historical_elevation_m_dng"].notna()
    )
    patch["lidar_minus_dtm_patch_elevation_m"] = np.where(
        in_profile,
        base[APEX]
        + base[GRADE] / 100 * (patch[ARC] - base[ARC])
        + base[CROSSFALL] / 100 * (offset - base["fit_lateral_m"])
        - patch["historical_elevation_m_dng"],
        np.nan,
    )
    patch["lidar_minus_dtm_patch_grade_pct_points"] = (
        base[GRADE] - patch["along_grade_pct"]
    ).where(in_profile)
    patch["lidar_minus_dtm_patch_crossfall_pct_points"] = (
        base[CROSSFALL] - patch["across_grade_pct"]
    ).where(in_profile)
    return (
        z_source,
        patch,
        {
            "lidar_minus_sparse_service_dtm_m": describe(z_source["lidar_minus_dtm_m"]),
            "lidar_minus_sparse_service_dsm_m": describe(z_source["lidar_minus_dsm_m"]),
            "lidar_minus_prior_dtm_patch_elevation_m": describe(
                patch["lidar_minus_dtm_patch_elevation_m"]
            ),
            "lidar_minus_prior_dtm_patch_grade_pct_points": describe(
                patch["lidar_minus_dtm_patch_grade_pct_points"]
            ),
            "lidar_minus_prior_dtm_patch_crossfall_pct_points": describe(
                patch["lidar_minus_dtm_patch_crossfall_pct_points"]
            ),
            "comparison": "Nearby apex support only. Offset queries use local tangent-plane approximations within 1 m laterally and 0.51 m longitudinally of the fit centre.",
        },
    )


def check_paint_alignment(
    registered: pd.DataFrame,
    anchors: pd.DataFrame,
    boundaries: pd.DataFrame,
    current: dict,
    archived: dict,
) -> tuple[pd.DataFrame, dict]:
    sections = []
    for fid, group in anchors.groupby("feature_id"):
        side = "left" if fid.endswith("/left") else "right"
        sections.append(
            BoundarySection(
                fid,
                side,
                float(group[ARC].min()),
                float(group[ARC].max()),
                group.sort_values(ARC)[XY].to_numpy(),
            )
        )
    arc = registered[ARC].to_numpy()
    period = float(len(arc) * np.diff(arc).mean())
    rigid = HorizontalTransform(**current["diagnostic_transform"])
    xy = registered[XY].to_numpy()
    local_xy = rigid.inverse(xy)
    local_tangent = registered[TANGENT].to_numpy() @ rigid.matrix / rigid.scale**2
    tests = {
        "current_rigid": current["diagnostic_transform"],
        "july_osm_rigid": archived["diagnostic_transform"],
        "current_similarity": current["hypotheses"]["proper_similarity"]["transform"],
    }
    groups = {
        "original": ~boundaries["left_feature_id"]
        .fillna("")
        .str.startswith("extension_"),
        "new_visual_fragments": boundaries["left_feature_id"]
        .fillna("")
        .str.startswith("extension_"),
        "dispute": (arc >= DISPUTE[0]) & (arc <= DISPUTE[1]),
    }
    support = boundaries["white_line_to_white_line_m"].notna().to_numpy()
    table = pd.DataFrame({ARC: arc})
    result = {}
    for name, parameters in tests.items():
        transform = HorizontalTransform(**parameters)
        mapped = transform.apply(local_xy)
        hits = evaluate_cross_sections(
            mapped[support],
            transform.vectors(local_tangent[support]),
            arc[support],
            sections,
            period_m=period,
            max_offset_m=20,
        )
        left = np.full(len(arc), np.nan)
        right = left.copy()
        left[support] = [hit.left.offset_m for hit in hits]
        right[support] = [hit.right.offset_m for hit in hits]
        displacement = np.linalg.norm(mapped - xy, axis=1)
        clearance = np.minimum(left, -right)
        table[f"{name}_left_paint_offset_m"] = left
        table[f"{name}_right_paint_offset_m"] = right
        table[f"{name}_delta_xy_m"] = displacement
        result[name] = {
            "transform": parameters,
            **{
                label: {
                    "nominal_coverage_stations": int(np.sum(support & mask)),
                    "paired_clearance_m": describe(clearance[mask & support]),
                    "outside_beyond_0_6m": int(np.sum((clearance < -0.6) & mask)),
                    "xy_change_m": describe(displacement[mask & support]),
                }
                for label, mask in groups.items()
            },
        }
    return table, result


def compare_picc_surface(
    registered: pd.DataFrame, surface: pd.DataFrame, source: Path
) -> tuple[pd.DataFrame, dict]:
    """Compare XY positions against derived PICC road polygons with unresolved dates."""
    data = json.loads(source.read_bytes())
    if data["spatialReference"]["latestWkid"] != 3812:
        raise ValueError("PICC surfaces must use Lambert 2008 coordinates.")
    areas, object_ids = [], []
    for feature in data["features"]:
        rings = [
            shapely.make_valid(shapely.Polygon(np.asarray(ring)[:, :2]))
            for ring in feature["geometry"]["rings"]
        ]
        # ArcGIS stores all rings for a feature together. Symmetric difference
        # excludes holes while preserving disconnected exterior rings.
        areas.append(shapely.symmetric_difference_all(rings))
        object_ids.append(feature["attributes"]["OBJECTID"])
    tree = shapely.STRtree(areas)
    reference = shapely.points(registered[XY].to_numpy())
    supported = surface[APEX].notna()
    result = pd.DataFrame({ARC: registered[ARC]})
    for label, points, index in (
        ("reference", reference, result.index),
        (
            "lidar_apex",
            shapely.points(surface.loc[supported, XY].to_numpy()),
            result.index[supported],
        ),
    ):
        point_index, area_index = tree.query(points, predicate="intersects")
        object_id = pd.Series(
            np.array(object_ids)[area_index], index=index[point_index]
        )
        ids = object_id.groupby(level=0).agg(
            lambda values: "|".join(map(str, sorted(values)))
        )
        result[f"{label}_picc_surface_objectids"] = ids
    return result, {
        "derived_road_area_features": len(areas),
        "reference_inside_picc_road_area_on_lidar_support": int(
            result.loc[supported, "reference_picc_surface_objectids"].notna().sum()
        ),
        "historical_fit_apex_inside_picc_road_area": int(
            result["lidar_apex_picc_surface_objectids"].notna().sum()
        ),
        "historical_fit_apex_examined_count": int(supported.sum()),
        "limitations": "Derived PICC road-surface polygons may lack current track coverage and physical survey metadata. XY containment provides context for road topology.",
    }


def dispute_points(
    reference: pd.DataFrame, cache: Path
) -> tuple[pd.DataFrame, list[Path]]:
    arc = reference[ARC].to_numpy()
    nearby = (arc >= DISPUTE[0] - 24) & (arc <= DISPUTE[1] + 24)
    xy = reference.loc[nearby, XY].to_numpy()
    low, high = xy.min(axis=0) - 25, xy.max(axis=0) + 25
    tangent = reference.loc[nearby, TANGENT].to_numpy()
    local_tree = cKDTree(xy)
    station_grid = arc[nearby]
    blocks, used = [], []
    fields = (
        "z",
        "classification",
        "point_source_id",
        "intensity",
        "return_number",
        "number_of_returns",
        "withheld",
    )
    for path in sorted(cache.glob("*.npz")):
        with np.load(path) as cloud:
            points = cloud["xy"]
            keep = ((points >= low) & (points <= high)).all(axis=1)
            if not keep.any():
                continue
            points = points[keep]
            _, index = local_tree.query(points)
            delta = points - xy[index]
            u = np.einsum("ij,ij->i", delta, tangent[index, ::-1] * [-1, 1])
            ds = np.einsum("ij,ij->i", delta, tangent[index])
            blocks.append(
                pd.DataFrame(
                    {
                        ARC: station_grid[index] + ds,
                        "left_m": u,
                        "tile": path.stem,
                        **{field: cloud[field][keep] for field in fields},
                    }
                )
            )
            used.append(path)
    if not blocks:
        raise ValueError(
            f"No historical LiDAR corridor points near {DISPUTE} in {cache}."
        )
    table = pd.concat(blocks, ignore_index=True)
    table = table[table[ARC].between(DISPUTE[0] - 4, DISPUTE[1])].copy()
    return table, used


def dispute_profiles(points: pd.DataFrame, edge_rows: pd.DataFrame) -> pd.DataFrame:
    """Evaluate near-edge points against a fit to the visually identified deck interior."""
    chosen = edge_rows[edge_rows["feature_id"].eq("late_middle_sector_exit/left")]
    stations = chosen[ARC].to_numpy()
    edge = chosen["april_2022_asphalt_edge_offset_grid_m"].to_numpy()
    table = points[points["withheld"].eq(0)].copy()
    table["left_of_april_edge_m"] = table["left_m"] - np.interp(
        table[ARC], stations, edge
    )
    result = []
    for row in chosen.loc[chosen[ARC].between(*DISPUTE)].itertuples():
        s = row.arc_3d_m
        fragment = table[(table[ARC] - s).abs() <= 4].copy()
        ground = fragment["classification"] == 2
        interior = ground & fragment["left_of_april_edge_m"].between(-7, -2)
        design = np.c_[
            np.ones(len(fragment)),
            fragment[ARC] - s,
            fragment["left_m"] - row.april_2022_asphalt_edge_offset_grid_m,
        ]
        z = fragment["z"].to_numpy()
        inlier = interior.to_numpy()
        if inlier.sum() < 30:
            continue
        for _ in range(3):
            coeff = np.linalg.lstsq(design[inlier], z[inlier], rcond=None)[0]
            residual = z - design @ coeff
            med = np.median(residual[inlier])
            mad = np.median(np.abs(residual[inlier] - med))
            inlier = interior.to_numpy() & (
                np.abs(residual - med) <= max(0.06, 4.5 * mad)
            )
        fragment["residual_m"] = residual
        fragment["band_m"] = np.floor(fragment["left_of_april_edge_m"]).astype(int)
        fragment = fragment[fragment["band_m"].between(-6, 5)]
        for (source, band), group in fragment.groupby(["point_source_id", "band_m"]):
            ground = group[group["classification"] == 2]
            single = ground[
                (ground["number_of_returns"] == 1) & (ground["return_number"] == 1)
            ]
            result.append(
                {
                    ARC: s,
                    "point_source_id": int(source),
                    "april_edge_offset_m": row.april_2022_asphalt_edge_offset_grid_m,
                    "september_paint_offset_m": row.visual_left_offset_m,
                    "picc_road_edge_offset_m": (
                        row.visual_left_offset_m + row.picc_vob_minus_sept_lateral_m
                    ),
                    "band_start_left_of_april_edge_m": int(band),
                    "all_count": len(group),
                    "ground_count": len(ground),
                    "bridge_count": int(group["classification"].eq(10).sum()),
                    "ground_single_return_count": len(single),
                    "median_ground_plane_residual_m": ground["residual_m"].median()
                    if len(ground)
                    else np.nan,
                    "median_ground_single_return_intensity_raw": single[
                        "intensity"
                    ].median()
                    if len(single)
                    else np.nan,
                    "interior_fit_count": int(inlier.sum()),
                }
            )
    return pd.DataFrame(result)


def summarize_dispute(profiles: pd.DataFrame) -> dict:
    if profiles.empty:
        return {"anchor_count": 0}
    complete = profiles[profiles["ground_single_return_count"] >= 8]
    by_band = {
        str(band): describe(group["median_ground_plane_residual_m"])
        for band, group in complete.groupby("band_start_left_of_april_edge_m")
    }
    paired = complete.pivot(
        index=[ARC, "point_source_id"],
        columns="band_start_left_of_april_edge_m",
        values="median_ground_single_return_intensity_raw",
    ).reindex(columns=[-1, 0, 1])
    return {
        "anchor_count": profiles[ARC].nunique(),
        "point_source_ids": sorted(profiles["point_source_id"].unique().tolist()),
        "ground_residual_m_by_edge_relative_band": by_band,
        "same_source_intensity_band_0_to_1m_minus_inner_1m": describe(
            paired[0] - paired[-1]
        ),
        "same_source_intensity_band_1_to_2m_minus_inner_1m": describe(
            paired[1] - paired[-1]
        ),
        "interpretation": "Differences compare intensity within each raw source ID and up-to-eight-metre station window. Paired 301xx and 401xx observations can come from the same pass, so these contrasts are descriptive. The plane uses the April image-defined interior. Exterior residuals and intensity diagnose historical edge context without locating regulatory paint.",
    }


def assess_validity(
    surface: pd.DataFrame, paint: pd.DataFrame, works: dict
) -> tuple[pd.DataFrame, dict]:
    arc = surface[ARC].to_numpy()
    step = float(np.diff(arc).mean())
    table = pd.DataFrame({ARC: arc})
    table["historical_measurement_supported"] = surface[APEX].notna()
    table["historical_road_deck_unresolved"] = ~surface["identity_status"].eq(
        "april_2022_racing_pavement_candidate"
    )
    table["historical_candidate_without_supported_fit"] = (
        ~table["historical_road_deck_unresolved"]
        & ~table["historical_measurement_supported"]
    )
    table["registration_sensitive"] = surface["registration_sensitive"].eq(True)
    affected = np.zeros(len(arc), dtype=bool)
    for name, ranges in works["windows"].items():
        hit = np.zeros(len(arc), dtype=bool)
        for start, end, _ in ranges:
            a, b = arc >= start, arc <= end
            hit |= (a & b) if start <= end else (a | b)
        table[name] = hit
        affected |= hit
    lateral = surface["fit_lateral_m"]
    inside = (lateral <= paint["left_offset_m"] - 0.75) & (
        lateral >= paint["right_offset_m"] + 0.75
    )
    table["september_paint_bounds_include_lidar_apex"] = inside
    table["conditional_july_transfer_candidate"] = (
        table["historical_measurement_supported"]
        & surface["crossfall_sign_stable"].eq(True)
        & ~table["registration_sensitive"]
        & inside
        & ~affected
    )
    table["july_surface_supported"] = surface["valid_for_july_2024"].eq(True)
    table["july_surface_unsupported_or_incompatible"] = ~table["july_surface_supported"]
    return table, {
        "coverage": {
            name: {
                "stations": int(table[name].sum()),
                "approximate_station_arc_m": float(table[name].sum() * step),
            }
            for name in table.columns[1:]
        },
        "conditional_july_transfer_station_ranges_m": periodic_ranges(
            arc, table["conditional_july_transfer_candidate"].to_numpy(), step
        ),
        "interpretation": [
            "The road-deck unresolved flag identifies stations without a visually reviewed historical pavement candidate. The insufficient-fit flag identifies reviewed pavement lacking fit support.",
            "The conditional screen requires a historical fit with stable crossfall sign and registration, an apex inside September paint by 0.75 m, and no intersection with a broad published work window.",
            "A conditional candidate would require an explicit unverified assumption that its historical vertical surface transferred to July. The July support flag requires event-relevant physical evidence.",
            "Screening flags overlap. The works windows use approximate station brackets and do not certify unchanged geometry outside them.",
        ],
    }


def plot_alignment(
    registered: pd.DataFrame,
    table: pd.DataFrame,
    paint: pd.DataFrame,
    output: Path,
) -> None:
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MultipleLocator

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 9.5), layout="constrained")
    x, y = registered[XY].to_numpy().T
    s = registered[ARC].to_numpy()
    original = paint["left_feature_id"].fillna("").str.startswith("extension_")
    measured = paint["white_line_to_white_line_m"].notna()
    axes[0].plot(x, y, color="0.8", lw=1.2)
    for mask, label, color in (
        (measured & ~original, "Previous September picks", "#386cb0"),
        (measured & original, "Additional September picks", "#e68524"),
    ):
        axes[0].plot(
            np.where(mask, x, np.nan),
            np.where(mask, y, np.nan),
            lw=3,
            label=label,
            color=color,
        )
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    axes[0].set_aspect("equal")
    axes[0].set(
        xlabel="Lambert 2008 easting (m)",
        ylabel="Lambert 2008 northing (m)",
        title="Dated white-marking coverage",
    )
    axes[0].ticklabel_format(useOffset=False, style="plain")
    for key, label, color, style in (
        ("current_rigid", "Current OSM rigid", "#386cb0", "-"),
        ("july_osm_rigid", "July OSM snapshot rigid", "#2a7941", "--"),
        ("current_similarity", "Current OSM similarity", "#e68524", "-"),
    ):
        clearance = np.minimum(
            table[f"{key}_left_paint_offset_m"], -table[f"{key}_right_paint_offset_m"]
        )
        axes[1].plot(s / 1000, clearance, label=label, color=color, lw=1, ls=style)
    axes[1].axhline(-0.6, color="0.4", ls=":", lw=1, label="Picking allowance")
    axes[1].axvspan(DISPUTE[0] / 1000, DISPUTE[1] / 1000, alpha=0.25, color="0.4")
    axes[1].set(
        xlabel="Frozen reference station (km)",
        ylabel="Nearest inward clearance (m)",
        title="Provisional paths against fixed September 2024 white markings",
    )
    axes[1].xaxis.set_major_locator(MultipleLocator(1))
    axes[1].legend(ncol=2)
    fig.savefig(output, dpi=185)
    plt.close(fig)


def plot_dispute(profiles: pd.DataFrame, output: Path) -> None:
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), layout="constrained")
    row_by_station = profiles.drop_duplicates(ARC)
    for key, name, color in (
        ("april_edge_offset_m", "April 2022 visible asphalt edge", "#386cb0"),
        ("september_paint_offset_m", "September 2024 left white mark", "#e68524"),
        ("picc_road_edge_offset_m", "PICC VOB nearest road edge", "#4daf4a"),
    ):
        axes[0].plot(
            row_by_station[ARC], row_by_station[key], ".-", color=color, label=name
        )
    axes[0].axhline(0, color="0.25", ls=":", label="Registered frozen path")
    axes[0].set(xlabel="Frozen reference station (m)", ylabel="Left offset (m)")
    axes[0].legend(ncol=2)
    chosen = profiles[profiles["ground_single_return_count"] >= 8]
    lateral_bins = np.arange(-6, 6)
    for axis, column in (
        (axes[1], "median_ground_plane_residual_m"),
        (axes[2], "median_ground_single_return_intensity_raw"),
    ):
        series = chosen.pivot(
            index="band_start_left_of_april_edge_m",
            columns=[ARC, "point_source_id"],
            values=column,
        ).reindex(lateral_bins)
        axis.plot(lateral_bins + 0.5, series, ".-", lw=0.75, color="0.55", alpha=0.28)
        axis.plot(
            lateral_bins + 0.5,
            series.median(axis=1),
            "o-",
            lw=1.6,
            color="#386cb0",
            label="Median across source windows",
        )
        axis.axvline(0, color="0.25", ls=":")
        axis.set(xlabel="Distance left of April asphalt edge (m)")
    axes[2].legend()
    axes[1].axhline(0, color="0.25", ls=":")
    axes[1].set(ylabel="Median elevation residual (m)")
    axes[2].set(ylabel="Median raw intensity")
    fig.suptitle("Disputed corridor near station 5,000 m")
    fig.savefig(output, dpi=185)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface", type=Path, default=LIDAR / "surface/geometry.csv")
    parser.add_argument("--paint", type=Path, default=LIDAR / "september_boundaries")
    parser.add_argument("--point-cache", type=Path, default=CACHE / "lidar/corridor")
    parser.add_argument(
        "--works", type=Path, default=Path("configs/spa_lidar_works.json")
    )
    parser.add_argument("--output", type=Path, default=LIDAR / "validation")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(
        Path("outputs/reconstruction/final").resolve()
    ):
        parser.error("Use an output directory outside the frozen artifact directory.")

    paths = {
        "reference": ROOT / "registration/registered_reference.csv",
        "registration": ROOT / "registration/registration.json",
        "july_osm_registration": ROOT / "registration_osm_2024/registration.json",
        "dtm_at_reference": ROOT / "elevation/profile.csv",
        "prior_raster_patches": ROOT / "historical_surface/patches.csv",
        "service_dtm_dsm": ROOT / "relief_points/comparison_points.csv",
        "dispute_prior_evidence": ROOT / "boundary_conflict/source_comparison.csv",
        "fia_map": CACHE / "fia_2024_circuit_map_v2.pdf",
        "fia_notes": CACHE / "fia_2024_race_director_notes.pdf",
        "picc_road_surface_polygons": CACHE / "picc_road_surfaces.json",
        "paint_anchors": args.paint / "anchors.csv",
        "paint_stations": args.paint / "cross_sections.csv",
        "paint_summary": args.paint / "summary.json",
        "surface": args.surface,
        "works": args.works,
    }
    dtm_paths = sorted(CACHE.glob("spw_dtm_*.tif"))
    reference = pd.read_csv(paths["reference"])
    surface = pd.read_csv(args.surface)
    paint = pd.read_csv(paths["paint_stations"])
    dtm = pd.read_csv(paths["dtm_at_reference"])
    for name, data in (("surface", surface), ("paint", paint), ("DTM", dtm)):
        if len(data) != len(reference) or not np.allclose(
            reference[ARC], data[ARC], atol=1e-8, rtol=0
        ):
            raise ValueError(f"{name} must use the original registered station grid.")

    args.output.mkdir(exist_ok=True, parents=True)
    compared, elevation = compare_elevation(reference, surface, dtm_paths, dtm)
    sparse, patches, raster = compare_sparse(
        reference,
        surface,
        pd.read_csv(paths["service_dtm_dsm"]),
        pd.read_csv(paths["prior_raster_patches"]),
    )
    anchors = pd.read_csv(paths["paint_anchors"])
    alignment, transforms = check_paint_alignment(
        reference,
        anchors,
        paint,
        json.loads(paths["registration"].read_bytes()),
        json.loads(paths["july_osm_registration"].read_bytes()),
    )
    cloud, caches = dispute_points(reference, args.point_cache)
    dispute = dispute_profiles(cloud, pd.read_csv(paths["dispute_prior_evidence"]))
    validity, coverage = assess_validity(
        surface, paint, json.loads(args.works.read_bytes())
    )
    picc_areas, picc_report = compare_picc_surface(
        reference, surface, paths["picc_road_surface_polygons"]
    )
    near_anomaly = (reference[ARC] - 1031.135399).abs() <= 30
    anomaly = compared.loc[near_anomaly].copy()
    for name in ("bank_deg", "crossfall_pct", "fit_lateral_m", "surface_status"):
        anomaly[name] = surface.loc[near_anomaly, name]
    frames = {
        "elevation_comparison": compared,
        "sparse_service_comparison": sparse,
        "prior_dtm_patch_comparison": patches,
        "september_alignment_comparison": alignment,
        "dispute_lidar_profiles": dispute,
        "validity": validity,
        "picc_road_area_comparison": picc_areas,
        "anomaly_historical_surface": anomaly,
    }
    for name, frame in frames.items():
        frame.to_csv(args.output / f"{name}.csv", index=False)
    added = anchors["feature_id"].str.startswith("extension_")
    plot_alignment(reference, alignment, paint, args.output / "boundary_alignment.png")
    plot_dispute(dispute, args.output / "disputed_corridor.png")
    summary = {
        "inputs": {
            **{name: fingerprint(path) for name, path in paths.items()},
            "dtm_clips": [fingerprint(path) for path in dtm_paths],
            "corridor_cache_tiles": [fingerprint(path) for path in caches],
        },
        "comparative_elevation": elevation,
        "sparse_raster_and_patch_comparison": raster,
        "september_paint_alignment": transforms,
        "picc_road_area_comparison": picc_report,
        "september_extension_picc_checks": {
            "VOB_nearest_distance_m": describe(
                anchors.loc[added, "picc_VOB_nearest_distance_m"]
            ),
            "MLC_nearest_distance_m": describe(
                anchors.loc[added, "picc_MLC_nearest_distance_m"]
            ),
            "VOB_anchors_with_match_within_1m": int(
                anchors.loc[added, "picc_VOB_nearest_distance_m"].le(1).sum()
            ),
            "interpretation": "Nearest road lines can corroborate edge location. PICC identifies different features with survey epochs generally unresolved.",
        },
        "disputed_4970_to_5018_m_corridor": summarize_dispute(dispute),
        "anomaly_historical_surface": {
            "station_m": 1031.135399,
            "lidar_minus_dtm_at_reference_m_within_30m": describe(
                anomaly["lidar_minus_dtm_at_reference_m"]
            ),
            "lidar_minus_telemetry_within_30m_after_prior_offset_m": describe(
                anomaly["lidar_minus_telemetry_at_reference_m"] - 0.954
            ),
            "lidar_minus_telemetry_ref_20m_grade_pct_points": describe(
                anomaly["lidar_grade_20m_pct"] - anomaly["telemetry_grade_20m_pct"]
            ),
            "lidar_minus_telemetry_ref_20m_inclination_change_rad_per_m": describe(
                anomaly["lidar_inclination_change_20m_rad_per_m"]
                - anomaly["telemetry_inclination_change_20m_rad_per_m"]
            ),
            "interpretation": "Historical point measurements add vertical and cross-section comparisons at the provisional location. They do not measure the July racing line's horizontal turn or its speed pairing.",
        },
        "validity": coverage,
        "registration_decision": "Retain the original proper rigid OSM fit. Paint holdout comparisons are corridor checks with a different epoch, not common-target control observations. Historical surface measurements do not identify telemetry path correspondence.",
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(args.output / "summary.json")


if __name__ == "__main__":
    main()
