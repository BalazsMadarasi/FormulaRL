"""Reconstruct local historical road surfaces inside evidence-reviewed Spa pavement."""

import argparse
import json
import platform
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd

from formularl.geometry import FloatArray
from formularl.reference_path import ReferencePath
from formularl.spa_lidar_surface import (
    SurfaceFit,
    blocked_check,
    cell_medians,
    fit_patch,
    normal_enu,
    supported_lateral_interval,
)
from scripts.compare_spa_elevation import describe, fingerprint

ROOT = Path("outputs/independent/spa")
LIDAR = ROOT / "lidar"

ALONG_M = 5.0
MAX_HALF_WIDTH_M = 4.5
CELL_M = 0.75
ARC_LOOKUP_M = 11.0
CENTRE_QUALITY_RMSE_M = 0.10
CROSS_TRACK_SHIFT_M = 1.0
ALONG_TRACK_SHIFT_M = 1.5
REGISTRATION_SLOPE_THRESHOLD = 0.01

PATCH_COLUMNS = (
    "easting_m",
    "northing_m",
    "fit_lateral_m",
    "elevation_m",
    "reference_elevation_m",
    "reference_grade_pct",
    "reference_crossfall_pct",
    "grade_pct",
    "crossfall_pct",
    "bank_deg",
    "normal_e",
    "normal_n",
    "normal_up",
    "along_profile_curvature_m_inv",
    "lateral_profile_curvature_m_inv",
    "along_hessian_m_inv",
    "mixed_hessian_m_inv",
    "lateral_hessian_m_inv",
    "left_surface_support_m",
    "right_surface_support_m",
    "crossfall_min_variants_pct",
    "crossfall_max_variants_pct",
    "grade_min_variants_pct",
    "grade_max_variants_pct",
    "elevation_max_fixed_location_difference_m",
)


def _aperture(
    local: FloatArray,
    along: float,
    half: float,
    move_x: float = 0.0,
    move_y: float = 0.0,
) -> np.ndarray:
    return (np.abs(local[:, 0] - move_x) <= along) & (
        np.abs(local[:, 1] - move_y) <= half
    )


def _scenarios(
    patch: SurfaceFit,
    local: FloatArray,
    points: dict[str, np.ndarray],
    primary: np.ndarray,
    half: float,
    centre: float,
) -> list[dict]:
    result = []

    def try_fit(
        name: str,
        *,
        subset: np.ndarray = primary,
        along: float = ALONG_M,
        wide: float = half,
        move_x: float = 0.0,
        move_y: float = 0.0,
        cell_m: float = CELL_M,
        degree: int = patch.degree,
        huber: float = 1.5,
        kind: str = "method",
    ) -> None:
        selected = subset & _aperture(local, along, wide, move_x, move_y)
        values = local[selected] - [move_x, move_y, 0]
        fit = fit_patch(
            values, cell_medians(values, cell_m), degree=degree, huber=huber
        )
        item = {
            "scenario": name,
            "kind": kind,
            "along_shift_m": move_x,
            "lateral_shift_m": move_y,
            "along_half_window_m": along,
            "lateral_half_window_m": wide,
            "cell_m": cell_m,
            "degree": degree,
            "point_count": len(values),
            "evaluated": fit is not None,
        }
        if fit is not None:
            elevation, grade, crossfall = fit.evaluate(0, 0)
            # Compare at the unchanged apex only when it remains inside the
            # observed coordinate ranges of the shifted fit.
            low, high = values[:, :2].min(axis=0), values[:, :2].max(axis=0)
            same_site = np.all(low < [-move_x, -move_y]) and np.all(
                [-move_x, -move_y] < high
            )
            item.update(
                elevation_m=elevation,
                grade_pct=100 * grade,
                crossfall_pct=100 * crossfall,
                fixed_location_elevation_m=fit.evaluate(-move_x, -move_y)[0]
                if same_site
                else np.nan,
                cell_rmse_m=fit.cell_rmse_m,
            )
        item["fit_lateral_m"] = centre + move_y
        result.append(item)

    try_fit("along_3_5_m", along=3.5)
    try_fit("along_7_5_m", along=7.5)
    try_fit("narrower_cross_track", wide=0.8 * half)
    try_fit("cells_0_5_m", cell_m=0.5)
    try_fit("cells_1_m", cell_m=1.0)
    try_fit("raw_point_weights", cell_m=0.0)
    try_fit("no_huber_weights", huber=0.0)
    try_fit("opposite_model_degree", degree=3 - patch.degree, kind="complexity")
    for sign, side in ((-1, "negative"), (1, "positive")):
        try_fit(
            f"along_shift_{side}",
            move_x=sign * ALONG_TRACK_SHIFT_M,
            kind="registration",
        )
        try_fit(
            f"lateral_shift_{side}",
            move_y=sign * CROSS_TRACK_SHIFT_M,
            kind="registration",
        )

    core = _aperture(local, ALONG_M, half)
    alternate_class = points["classification"] == 0
    if np.any(core & alternate_class):
        try_fit(
            "include_screened_class_0", subset=primary | alternate_class, kind="filter"
        )
    single = points["number_of_returns"] == 1
    if np.any(core & primary & ~single) and np.any(core & primary & single):
        try_fit("single_returns_only", subset=primary & single, kind="filter")
    for name in ("strip_id", "epoch_id"):
        grouping = points[name]
        groups, counts = np.unique(grouping[core & primary], return_counts=True)
        options = groups[(groups > 0) & (counts >= 24)]
        if len(options) >= 2:
            for value in options:
                try_fit(
                    f"{name}_{value}",
                    subset=primary & (grouping == value),
                    kind=name,
                )
    return result


def _cross_section(
    station: float,
    local: FloatArray,
    patch: SurfaceFit,
    supported: tuple[float, float],
    centre: float,
) -> list[dict]:
    rows = []
    for y in np.arange(supported[0], supported[1] + 0.01, 0.5):
        near = local[(np.abs(local[:, 0]) <= 1.5) & (np.abs(local[:, 1] - y) <= 0.25)]
        elevation, grade, crossfall = patch.evaluate(0, y)
        _, _, _, hxx, hxy, _ = patch.coefficients
        adjusted = near[:, 2] - near[:, 0] * (
            patch.coefficients[1] + hxy * near[:, 1] + 0.5 * hxx * near[:, 0]
        )
        local_median = float(np.median(adjusted)) if len(near) else np.nan
        rows.append(
            {
                "arc_3d_m": station,
                "lateral_m": centre + y,
                "elevation_m": elevation,
                "grade_pct": 100 * grade,
                "crossfall_pct": 100 * crossfall,
                "local_point_count": len(near),
                "along_adjusted_point_median_m": local_median,
                "along_adjusted_point_mad_m": float(
                    np.median(np.abs(adjusted - local_median))
                )
                if len(near)
                else np.nan,
            }
        )
    return rows


def _fit_station(
    row: dict, points: dict[str, np.ndarray]
) -> tuple[dict, list[dict], list[dict]]:
    centre = (row["left_pavement_m"] + row["right_pavement_m"]) / 2
    half = min(MAX_HALF_WIDTH_M, (row["left_pavement_m"] - row["right_pavement_m"]) / 2)
    forward = np.array([row["unit_tangent_east"], row["unit_tangent_north"]])
    forward /= np.linalg.norm(forward)
    left = np.array([-forward[1], forward[0]])
    xy = np.array([row["reference_easting_m"], row["reference_northing_m"]])
    apex = xy + centre * left
    row["surface_status"] = "insufficient_point_or_spatial_support"
    if not np.isfinite(half) or half < 1.5:
        return row, [], []

    point_xy = np.column_stack((points["easting_m"], points["northing_m"]))
    local = np.column_stack(
        ((point_xy - apex) @ np.column_stack((forward, left)), points["elevation_m"])
    )
    primary = points["classification"] == 2
    chosen = primary & _aperture(local, ALONG_M, half)
    values = local[chosen]
    samples = cell_medians(values, CELL_M)
    row.update(
        examined_points=len(values),
        occupied_fit_cells=len(samples),
        along_half_aperture_m=ALONG_M,
        lateral_half_aperture_m=half,
        points_per_nominal_aperture_m2=len(values) / (4 * ALONG_M * half),
    )
    plane = fit_patch(values, samples, degree=1)
    if plane is None:
        return row, [], []
    interval = supported_lateral_interval(values, half)
    linear_check = blocked_check(samples, 1)
    if interval is None or linear_check is None:
        return row, [], []
    quadratic = fit_patch(values, samples, degree=2)
    quad_check = blocked_check(samples, 2) if quadratic is not None else None
    use_quad = (
        quad_check is not None
        and quad_check.rmse_m <= 0.8 * linear_check.rmse_m
        and linear_check.rmse_m - quad_check.rmse_m >= 0.005
        and quad_check.along_rmse_m <= linear_check.along_rmse_m
        and quad_check.lateral_rmse_m <= linear_check.lateral_rmse_m
    )
    patch, check = (quadratic, quad_check) if use_quad else (plane, linear_check)
    row.update(
        plane_blocked_rmse_m=linear_check.rmse_m,
        quadratic_blocked_rmse_m=quad_check.rmse_m if quad_check else np.nan,
        blocked_rmse_m=check.rmse_m,
        blocked_along_rmse_m=check.along_rmse_m,
        blocked_lateral_rmse_m=check.lateral_rmse_m,
        blocked_worst_strip_rmse_m=check.worst_strip_rmse_m,
        cell_rmse_m=patch.cell_rmse_m,
        point_rmse_m=patch.point_rmse_m,
        point_inlier_fraction_0_15m=patch.point_inlier_fraction,
    )
    if check.rmse_m > CENTRE_QUALITY_RMSE_M or patch.point_inlier_fraction < 0.85:
        row["surface_status"] = "failed_local_fit_quality"
        return row, [], []

    lo, hi = interval
    z, grade, crossfall = patch.evaluate(0, 0)
    normal = normal_enu(grade, crossfall, forward)
    headings = np.hypot(1, grade)
    _, _, _, hxx, hxy, hyy = patch.coefficients
    epoch_names = {0: "unknown", 1: "2022-02-28", 2: "2022-03-03"}
    row.update(
        surface_status="historical_local_surface",
        model_degree=patch.degree,
        easting_m=apex[0],
        northing_m=apex[1],
        fit_lateral_m=centre,
        elevation_m=z,
        grade_pct=100 * grade,
        crossfall_pct=100 * crossfall,
        bank_deg=np.degrees(np.arctan2(crossfall, headings)),
        normal_e=normal[0],
        normal_n=normal[1],
        normal_up=normal[2],
        right_surface_support_m=centre + lo,
        left_surface_support_m=centre + hi,
        source_tile_ids=",".join(map(str, np.unique(points["tile_id"][chosen]))),
        source_strip_ids=",".join(map(str, np.unique(points["strip_id"][chosen]))),
        point_epochs=",".join(
            epoch_names.get(int(value), "unknown")
            for value in np.unique(points["epoch_id"][chosen])
        ),
        along_hessian_m_inv=hxx,
        mixed_hessian_m_inv=hxy,
        lateral_hessian_m_inv=hyy,
        along_profile_curvature_m_inv=hxx / (1 + grade**2) ** 1.5
        if use_quad
        else np.nan,
        lateral_profile_curvature_m_inv=hyy / (1 + crossfall**2) ** 1.5
        if use_quad
        else np.nan,
    )
    if lo <= -centre <= hi:
        z_ref, g_ref, c_ref = patch.evaluate(0, -centre)
        row.update(
            reference_elevation_m=z_ref,
            reference_grade_pct=100 * g_ref,
            reference_crossfall_pct=100 * c_ref,
        )
    scenarios = _scenarios(patch, local, points, primary, half, centre)
    for scenario in scenarios:
        scenario["arc_3d_m"] = row["arc_3d_m"]
        scenario["pavement_id"] = row["pavement_id"]
    viable = [scenario for scenario in scenarios if scenario["evaluated"]]
    grades = [100 * grade, *[scenario["grade_pct"] for scenario in viable]]
    crossfalls = [
        100 * crossfall,
        *[100 * slope for slope in check.crossfall_deleted_range],
        *[scenario["crossfall_pct"] for scenario in viable],
    ]
    registration = [item for item in scenarios if item["kind"] == "registration"]
    sensitive = any(
        not item["evaluated"]
        or max(
            abs(item["grade_pct"] - 100 * grade),
            abs(item["crossfall_pct"] - 100 * crossfall),
        )
        > 100 * REGISTRATION_SLOPE_THRESHOLD
        for item in registration
    )
    required = [
        item for item in scenarios if item["kind"] in {"method", "registration"}
    ]
    fixed_location = np.asarray(
        [z, *[item["fixed_location_elevation_m"] for item in viable]]
    )
    row.update(
        grade_min_variants_pct=min(grades),
        grade_max_variants_pct=max(grades),
        crossfall_min_variants_pct=min(crossfalls),
        crossfall_max_variants_pct=max(crossfalls),
        crossfall_block_deleted_min_pct=100 * check.crossfall_deleted_range[0],
        crossfall_block_deleted_max_pct=100 * check.crossfall_deleted_range[1],
        crossfall_sign_stable=(
            all(item["evaluated"] for item in required)
            and (min(crossfalls) > 0 or max(crossfalls) < 0)
        ),
        elevation_max_fixed_location_difference_m=float(
            np.nanmax(np.abs(fixed_location - z))
        ),
        registration_sensitive=sensitive,
        evaluated_scenarios=len(viable),
        attempted_scenarios=len(scenarios),
        checked_source_strips=sum(item["kind"] == "strip_id" for item in viable),
        checked_epochs=sum(item["kind"] == "epoch_id" for item in viable),
    )
    profiles = _cross_section(row["arc_3d_m"], values, patch, interval, centre)
    return row, profiles, scenarios


def reconstruct(
    registered: pd.DataFrame,
    pavement: pd.DataFrame,
    points: dict[str, np.ndarray],
    period_m: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if len(registered) != len(pavement) or not np.allclose(
        registered["arc_3d_m"], pavement["arc_3d_m"], atol=1e-8, rtol=0
    ):
        raise ValueError("Pavement supports must use the registered station grid.")
    if not (
        pavement["pavement_id"].fillna(0).ge(0).all()
        and np.all(np.diff(registered["arc_3d_m"]) > 0)
        and registered["arc_3d_m"].iloc[-1] < period_m
        and np.isfinite(points["arc_3d_m"]).all()
    ):
        raise ValueError("Invalid pavement IDs or lap coordinates.")

    order = np.argsort(points["arc_3d_m"] % period_m, kind="stable")
    sorted_s = points["arc_3d_m"][order] % period_m
    wrap_low = int(np.searchsorted(sorted_s, ARC_LOOKUP_M))
    wrap_high = int(np.searchsorted(sorted_s, period_m - ARC_LOOKUP_M))
    all_s = np.r_[
        sorted_s[wrap_high:] - period_m, sorted_s, sorted_s[:wrap_low] + period_m
    ]
    all_order = np.r_[order[wrap_high:], order, order[:wrap_low]]
    table = registered.rename(
        columns={
            "easting_m": "reference_easting_m",
            "northing_m": "reference_northing_m",
            "z_m": "telemetry_elevation_local_m",
        }
    ).join(
        pavement.drop(columns=["arc_3d_m", "easting_m", "northing_m"], errors="ignore")
    )
    rows, profiles, scenarios = [], [], []
    for row in table.to_dict(orient="records"):
        row.update({name: np.nan for name in PATCH_COLUMNS})
        row.update(
            valid_for_july_2024=False,
            valid_for_simulation_surface=False,
            surface_status="outside_reviewed_pavement_support",
            crossfall_sign_stable=False,
            registration_sensitive=False,
        )
        patch_id = row["pavement_id"]
        if pd.notna(patch_id) and patch_id > 0:
            query = row["arc_3d_m"]
            low, high = np.searchsorted(
                all_s, [query - ARC_LOOKUP_M, query + ARC_LOOKUP_M]
            )
            index = all_order[low:high]
            use = index[points["pavement_id"][index] == patch_id]
            row, profile_rows, scenario_rows = _fit_station(
                row, {key: value[use] for key, value in points.items()}
            )
            profiles.extend(profile_rows)
            scenarios.extend(scenario_rows)
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(profiles), pd.DataFrame(scenarios)


def _coverage(mask: np.ndarray, table: pd.DataFrame, period_m: float) -> dict:
    stations = table["arc_3d_m"].to_numpy()
    pavement_id = table["pavement_id"].to_numpy()
    arc = np.diff(np.r_[stations, stations[0] + period_m])
    left = table["left_surface_support_m"].to_numpy()
    right = table["right_surface_support_m"].to_numpy()
    pair = (
        mask
        & np.roll(mask, -1)
        & (pavement_id == np.roll(pavement_id, -1))
        & (np.minimum(left, np.roll(left, -1)) > np.maximum(right, np.roll(right, -1)))
    )
    return {
        "station_count": int(mask.sum()),
        "station_grid_weighted_arc_m": float(np.sum(arc[mask])),
        "adjacent_station_arc_with_common_lateral_support_m": float(np.sum(arc[pair])),
    }


def _decimation(table: pd.DataFrame, stride: int) -> dict:
    """Compare coarse station sections against dense fits on the same observations."""
    stations = table["arc_3d_m"].to_numpy()
    good = table["surface_status"].eq("historical_local_surface").to_numpy()
    ids = table["pavement_id"].to_numpy()
    left = table["left_surface_support_m"].to_numpy()
    right = table["right_surface_support_m"].to_numpy()
    u = table["fit_lateral_m"].to_numpy()
    heights = table["elevation_m"].to_numpy()
    crossfall = table["crossfall_pct"].to_numpy() / 100
    hyy = table["lateral_hessian_m_inv"].to_numpy()
    height_errors, crossfall_errors = [], []
    for index in range(0, len(stations) - stride, stride):
        stop = index + stride
        interval = slice(index, stop + 1)
        if not good[interval].all() or np.any(ids[interval] != ids[index]):
            continue
        interior = np.arange(index + 1, stop)
        lateral = u[interior]
        common_low = max(right[index], right[stop])
        common_high = min(left[index], left[stop])
        include = (lateral >= common_low) & (lateral <= common_high)
        interior, lateral = interior[include], lateral[include]
        fraction = (stations[interior] - stations[index]) / (
            stations[stop] - stations[index]
        )
        ends = np.array([index, stop])
        weights = np.column_stack((1 - fraction, fraction))
        delta = lateral[:, None] - u[ends]
        z = heights[ends] + crossfall[ends] * delta + 0.5 * hyy[ends] * delta**2
        c = crossfall[ends] + hyy[ends] * delta
        height_errors.extend(np.sum(weights * z, axis=1) - heights[interior])
        crossfall_errors.extend(
            100 * (np.sum(weights * c, axis=1) - crossfall[interior])
        )
    return {
        "height_difference_m": describe(np.asarray(height_errors)),
        "crossfall_difference_pct_points": describe(np.asarray(crossfall_errors)),
    }


def _repeat_checks(scenarios: pd.DataFrame, kind: str) -> dict:
    if scenarios.empty:
        return {}
    source = scenarios.loc[scenarios["evaluated"] & scenarios["kind"].eq(kind)]
    columns = ["elevation_m", "grade_pct", "crossfall_pct"]
    repeated = source.reindex(columns=["arc_3d_m", *columns]).groupby("arc_3d_m")[
        columns
    ]
    spreads = (repeated.max() - repeated.min()).loc[repeated.size().ge(2)]
    return {
        f"{name.replace('_pct', '_pct_points')}_spread": describe(
            spreads[name].to_numpy()
        )
        for name in columns
    }


def main() -> None:
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registered",
        type=Path,
        default=ROOT / "registration/registered_reference.csv",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("outputs/reconstruction/final/reference_path.json"),
    )
    parser.add_argument("--points", type=Path, default=LIDAR / "candidates.npz")
    parser.add_argument(
        "--pavement", type=Path, default=LIDAR / "pavement_stations.csv"
    )
    parser.add_argument("--output", type=Path, default=LIDAR / "surface")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(
        Path("outputs/reconstruction/final").resolve()
    ):
        parser.error("Choose an output outside the frozen artifact directory.")

    period_m = ReferencePath.load(args.reference).length_m
    with np.load(args.points, allow_pickle=False) as archive:
        candidate = archive["candidate"].astype(bool)
        points = {
            key: archive[key][candidate]
            for key in (
                "arc_3d_m",
                "easting_m",
                "northing_m",
                "elevation_m",
                "classification",
                "pavement_id",
                "tile_id",
            )
        }
        for key in ("strip_id", "epoch_id", "number_of_returns"):
            points[key] = (
                archive[key][candidate]
                if key in archive
                else np.zeros(len(points["arc_3d_m"]), dtype=int)
            )
    geometry, profiles, scenarios = reconstruct(
        pd.read_csv(args.registered), pd.read_csv(args.pavement), points, period_m
    )
    supported = geometry["surface_status"].eq("historical_local_surface")
    fit = geometry.loc[supported]
    measures = {
        column: describe(fit[column].to_numpy())
        for column in (
            "elevation_m",
            "grade_pct",
            "crossfall_pct",
            "bank_deg",
            "points_per_nominal_aperture_m2",
            "blocked_rmse_m",
            "cell_rmse_m",
            "point_rmse_m",
            "elevation_max_fixed_location_difference_m",
            "along_profile_curvature_m_inv",
            "lateral_profile_curvature_m_inv",
        )
        if column in fit
    }
    if len(fit):
        measures["crossfall_sensitivity_range_pct_points"] = describe(
            (
                fit["crossfall_max_variants_pct"] - fit["crossfall_min_variants_pct"]
            ).to_numpy()
        )
    summary = {
        "status": "historical measurement-based local estimates inside reviewed pavement",
        "horizontal_crs": "EPSG:3812",
        "vertical_datum": "DNG/Ostend EPSG:5710 from SPW source metadata",
        "input_artifacts": {
            key: fingerprint(getattr(args, key))
            for key in ("registered", "reference", "points", "pavement")
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "thresholds": {
            "along_aperture_half_m": ALONG_M,
            "maximum_lateral_aperture_half_m": MAX_HALF_WIDTH_M,
            "cell_m": CELL_M,
            "huber_sigma_factor": 1.5,
            "huber_dispersion_floor_m": 0.012,
            "blocked_prediction_rmse_limit_m": CENTRE_QUALITY_RMSE_M,
            "min_raw_points_within_0_15_m_fraction": 0.85,
            "base_fit_class": 2,
            "minimum_cells_balanced_support": 18,
            "minimum_span_along_lateral_m": [4.0, 3.0],
            "minimum_cells_per_quadrant": 3,
            "lateral_profile_step_m": 0.5,
            "lateral_bin_bracketing_along_m": 2.0,
            "min_returns_per_along_side_in_profile_bin": 2,
            "min_quadratic_blocked_rmse_improvement_m": 0.005,
            "min_quadratic_blocked_rmse_improvement_fraction": 0.20,
            "lateral_shift_m": CROSS_TRACK_SHIFT_M,
            "along_track_shift_m": ALONG_TRACK_SHIFT_M,
            "registration_slope_change_threshold_pct_points": 100
            * REGISTRATION_SLOPE_THRESHOLD,
        },
        "coverage": {
            "by_status": geometry["surface_status"].value_counts().to_dict(),
            "measured_historical": _coverage(supported.to_numpy(), geometry, period_m),
            "historical_at_reference_offset_zero": _coverage(
                (supported & geometry["reference_elevation_m"].notna()).to_numpy(),
                geometry,
                period_m,
            ),
            "registration_sensitive": _coverage(
                (supported & geometry["registration_sensitive"]).to_numpy(),
                geometry,
                period_m,
            ),
            "stable_crossfall_sign": _coverage(
                (supported & geometry["crossfall_sign_stable"]).to_numpy(),
                geometry,
                period_m,
            ),
            "valid_for_july_2024": _coverage(
                geometry["valid_for_july_2024"].to_numpy(), geometry, period_m
            ),
            "with_multiple_evaluated_strip_ids": int(
                (fit.get("checked_source_strips", pd.Series(dtype=int)) >= 2).sum()
            ),
            "with_multiple_evaluated_epochs": int(
                (fit.get("checked_epochs", pd.Series(dtype=int)) >= 2).sum()
            ),
        },
        "models": fit["model_degree"].value_counts().to_dict() if len(fit) else {},
        "measurements": measures,
        "source_repeat_checks": {
            "probable_pass_groups": _repeat_checks(scenarios, "strip_id"),
            "flight_dates": _repeat_checks(scenarios, "epoch_id"),
        },
        "station_spacing_diagnostics": {
            f"each_{spacing}_stations": _decimation(geometry, spacing)
            if len(fit)
            else {}
            for spacing in (2, 5)
        },
        "interpretation": {
            "status": "surface fit quality and road-deck identity are separate fields",
            "grades": "percent rise per horizontal metre along the local forward or left axis",
            "bank": "degrees about forward tangent accounting for pitch",
            "lateral_support": "contiguous occupied half-metre bins near station, clipped at outer bin centres",
            "interval_coverage": "adjacent supported stations on same pavement with common lateral measurement support; no interpolant exported",
            "error": "spatial block prediction and fit residuals are local consistency, not absolute survey accuracy",
            "sensitivity": "ranges span only evaluated scenarios and blocked fits; see scenario table for missing fits",
            "strip_check": "compares separately refitted source groups, subject to identifying independent acquisition groups",
            "spacing_check": "comparison against overlapping dense patches, not an independent survey",
            "epoch": "no July 2024 validation or continuous simulated geometry",
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for name, frame in (
        ("geometry.csv", geometry),
        ("profiles.csv", profiles),
        ("sensitivity.csv", scenarios),
    ):
        path = args.output / name
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=args.output, delete=False
        ) as file:
            frame.to_csv(file, index=False)
        Path(file.name).replace(path)
        artifacts[name] = fingerprint(path)
    summary["artifacts"] = artifacts
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=args.output, delete=False
    ) as file:
        file.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    Path(file.name).replace(args.output / "surface_summary.json")
    print(
        f"{args.output}: {len(fit)} supported stations in {perf_counter() - started:.2f} s"
    )


if __name__ == "__main__":
    main()
