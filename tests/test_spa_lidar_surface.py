import numpy as np
import pandas as pd
import pytest

from formularl.spa_lidar_surface import (
    HistoricalCrossSections,
    blocked_check,
    cell_medians,
    fit_patch,
    normal_enu,
    supported_lateral_interval,
)


def test_robust_surface_recovers_curvature_and_improves_block_prediction():
    rng = np.random.default_rng(42)
    xy = rng.uniform([-5, -4], [5, 4], (1900, 2))
    x, y = xy.T
    z = 412.8 + 0.15 * x - 0.07 * y + 0.012 * x**2 + 0.003 * x * y - 0.015 * y**2
    values = np.c_[xy, z]
    values[::17, 2] += 0.5
    cells = cell_medians(values, 0.5)
    patch = fit_patch(values, cells, degree=2)
    assert patch is not None
    assert patch.evaluate(0, 0) == pytest.approx((412.8, 0.15, -0.07), abs=0.005)
    assert patch.coefficients[3:] == pytest.approx((0.024, 0.003, -0.03), abs=0.004)
    check_plane, check_quad = blocked_check(cells, 1), blocked_check(cells, 2)
    assert check_plane is not None and check_quad is not None
    assert check_quad.blocks == 8
    assert check_quad.rmse_m < 0.8 * check_plane.rmse_m
    normal = normal_enu(0.15, -0.07, np.array([0.0, 1.0]))
    assert np.linalg.norm(normal) == pytest.approx(1.0)
    assert normal[0] < 0 and normal[1] < 0 < normal[2]


def test_cross_section_visibility_requires_contiguous_bracketed_bins():
    x, y = np.meshgrid(np.arange(-1.75, 2, 0.25), np.arange(-3.9, 4, 0.1))
    points = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    assert supported_lateral_interval(points, 4) == (-3.75, 3.75)
    gap = (points[:, 1] > 0.5) & (points[:, 1] < 1.0)
    assert supported_lateral_interval(points[~gap], 4) == (-3.75, 0.25)
    assert supported_lateral_interval(points[points[:, 0] > 0], 4) is None


def test_historical_query_wraps_and_rejects_missing_station_and_lateral_support(
    tmp_path,
):
    output = tmp_path / "geometry.csv"
    pd.DataFrame(
        {
            "arc_3d_m": [0.0, 1.0],
            "unit_tangent_east": [1.0, 1.0],
            "unit_tangent_north": [0.0, 0.0],
            "elevation_m": [410.0, np.nan],
            "grade_pct": [4.0, np.nan],
            "crossfall_pct": [5.0, np.nan],
            "along_hessian_m_inv": [0.0, np.nan],
            "mixed_hessian_m_inv": [0.01, np.nan],
            "lateral_hessian_m_inv": [0.02, np.nan],
            "fit_lateral_m": [-4.0, np.nan],
            "right_surface_support_m": [-6.0, np.nan],
            "left_surface_support_m": [-2.0, np.nan],
            "surface_status": [
                "historical_local_surface",
                "outside_reviewed_pavement_support",
            ],
            "registration_sensitive": [True, False],
            "point_epochs": ["2022-02-28", ""],
        }
    ).to_csv(output, index=False)
    surface = HistoricalCrossSections.load(output, 100.0)
    query = surface.query(100.0, -3.0)
    assert query.elevation_m == pytest.approx(410.06)
    assert query.normal_enu == pytest.approx(
        normal_enu(0.05, 0.07, np.array([1.0, 0.0]))
    )
    assert not query.valid_for_july_2024
    assert query.point_epochs == "2022-02-28"
    assert surface.query(100.0, 0.0).status == "outside_measured_lateral_support"
    assert surface.query(101.0, -3.0).status == "outside_reviewed_pavement_support"
    assert surface.query(100.5, -3.0).status == "station_between_exported_sections"
