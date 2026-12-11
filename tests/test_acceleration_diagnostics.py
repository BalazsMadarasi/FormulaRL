import numpy as np
import pandas as pd

from formularl.reference_path import ReferencePath
from formularl.spline import periodic_spline
from scripts.investigate_acceleration import (
    chord_heading_change,
    normal_geometry,
    speed_brackets,
)


def test_normal_acceleration_of_tilted_circle() -> None:
    radius = 30.0
    angles = np.linspace(0, 2 * np.pi, 960, endpoint=False)
    xyz = radius * np.column_stack(
        (np.cos(angles), 0.8 * np.sin(angles), 0.6 * np.sin(angles))
    )
    curve = periodic_spline(angles * radius, xyz, 2 * np.pi * radius)
    path = ReferencePath.from_curve(curve)
    report = normal_geometry(path, np.array([0, np.pi * radius / 2]), 60.0)
    np.testing.assert_allclose(
        report["horizontal_curvature_inv_m"],
        [1 / (0.8**2 * radius), 0.8 / radius],
        rtol=1e-5,
    )
    np.testing.assert_allclose(report["spatial_curvature_inv_m"], 1 / radius, rtol=1e-5)
    np.testing.assert_allclose(report["heading_normal_mps2"], [120, 96], rtol=1e-5)
    np.testing.assert_allclose(report["inclination_normal_mps2"], [0, -72], atol=3e-4)
    np.testing.assert_allclose(report["spatial_normal_mps2"], 120, rtol=1e-5)


def test_speed_brackets_exclude_duplicates_and_extrapolation() -> None:
    car = pd.DataFrame(
        {"session_time_s": [0, 1, 2, 2, 3], "speed_mps": [20, 30, 30, 40, 50]}
    )
    brackets = speed_brackets(car, np.array([-0.5, 0.75, 1.5, 2.5, 3.5]))
    np.testing.assert_allclose(
        brackets["car_linear_speed_mps"], [np.nan, 27.5, np.nan, np.nan, np.nan]
    )
    assert brackets.loc[1, "car_nearest_speed_mps"] == 30
    assert brackets.loc[1, "car_bracket_gap_s"] == 1


def test_chord_heading_change_respects_handedness() -> None:
    xy = np.array([[0, 0], [1, 0], [2, 1], [2, 3]], dtype=float)
    np.testing.assert_allclose(chord_heading_change(xy + [90, 50]), np.pi / 2)
    np.testing.assert_allclose(chord_heading_change(xy * [1, -1]), -np.pi / 2)
