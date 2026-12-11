import numpy as np
import pytest

from formularl.regularized import FitSettings, fit_periodic
from formularl.spline import arc_map, differential_geometry, project_local


def circle():
    radius = 30
    period = 2 * np.pi * radius
    theta = np.linspace(0, 2 * np.pi, 137, endpoint=False)
    xyz = np.column_stack((radius * np.cos(theta), radius * np.sin(theta), theta * 0))
    return period, theta * radius, xyz


def test_joint_circle_geometry_and_weight_scale():
    period, q, xyz = circle()
    weights = np.linspace(1, 2, len(q))
    config = FitSettings(5, 0.1, 10)
    fit = fit_periodic(q, xyz, weights, period, config)
    changed = fit_periodic(q, xyz, 1e5 * weights, period, config)
    np.testing.assert_allclose(fit.controls_m, changed.controls_m, atol=1e-11)
    arc = arc_map(fit.curve)
    assert arc.length_m == pytest.approx(period, abs=0.012)
    s, sample_q = arc.uniform()
    np.testing.assert_allclose(arc.at_parameter(sample_q), s, atol=1e-8)
    geometry = differential_geometry(fit.curve(sample_q, 1), fit.curve(sample_q, 2))
    np.testing.assert_allclose(
        geometry["horizontal_curvature_inv_m"], 1 / 30, atol=8e-5
    )
    np.testing.assert_array_equal(geometry["vertical_curvature_inv_m"], 0)
    for order in range(3):
        np.testing.assert_allclose(
            fit.curve(0, order, extrapolate=False),
            fit.curve(period, order, extrapolate=False),
            atol=1e-12,
        )


def test_robust_independent_vertical_scale_and_ordered_reprojection():
    period, q, xyz = circle()
    xyz[31, 2] += 15
    weights = np.ones(len(q))
    ordinary = fit_periodic(q, xyz, weights, period, FitSettings(8, 2, 20))
    robust = fit_periodic(
        q + 0.35 * np.cos(q / 8),
        xyz,
        weights,
        period,
        FitSettings(8, 2, 20, huber_xy_m=0.5, huber_z_m=0.2, reproject=True),
        drivers=np.full(len(q), "synthetic"),
    )
    assert (
        np.abs(robust.curve(q)[:, 2]).max() < np.abs(ordinary.curve(q)[:, 2]).max() / 4
    )
    assert np.all(np.diff(np.r_[robust.q_m, robust.q_m[0] + period]) >= 0)
    assert np.all(np.diff([item.objective_m2 for item in robust.history]) <= 1e-10)
    assert robust.status in {"converged", "iteration_limit"}


def test_projection_preserves_winding_and_detects_boundary():
    period, q, xyz = circle()
    fit = fit_periodic(q, xyz, np.ones(len(q)), period, FitSettings(7, 0, 0))
    probes = np.array([3 * period - 0.5, -2 * period + 1.4, 17.0])
    expected = probes + [1.0, -1.0, 10.0]
    points = fit.curve(probes)
    result = project_local(fit.curve, points, expected, 3.0)
    np.testing.assert_allclose(result.q, probes + [0, 0, 7], atol=1e-9)
    np.testing.assert_array_equal(result.boundary, [False, False, True])
    assert not result.ambiguous.any()


def test_rank_deficiency_is_explicit():
    period, q, xyz = circle()
    with pytest.raises(ValueError, match="rank deficient"):
        fit_periodic(q[:10], xyz[:10], np.ones(10), period, FitSettings(5, 0, 0))
