import numpy as np
import pandas as pd
import pytest

from formularl.calibration_data import CalibrationLap
from formularl.calibration_lateral import (
    analyze_lap_geometry,
    evaluate_lateral,
    lateral_demand_at_car,
)
from formularl.vehicle_dynamics import PointMassModel
from formularl.vehicle_forces import VehicleParameters


@pytest.fixture
def circular_lap() -> CalibrationLap:
    time = np.linspace(0.0, 20.0, 101)
    speed, grade, radius = 60.0, 0.1, 300.0
    advance = speed * np.cos(grade) * time / radius
    car = pd.DataFrame(
        {
            "session_time_s": time + 0.05,
            "speed_mps": speed,
            "acceleration_mps2": 0.0,
            "drs_open": False,
            "brake": False,
        }
    )
    position = pd.DataFrame(
        {
            "session_time_s": time,
            "lap_time_s": time,
            "x_m": radius * np.sin(advance),
            "y_m": radius * (1.0 - np.cos(advance)),
            "z_m": speed * np.sin(grade) * time,
            "raw_status": "OnTrack",
            "within_recorded_lap": True,
        }
    )
    return CalibrationLap("synthetic", {}, car, position)


def test_native_lateral_fit_uses_reported_speed(circular_lap):
    geometry = analyze_lap_geometry(circular_lap, None)
    midpoint = geometry.iloc[len(geometry) // 2]
    assert midpoint["curvature_inv_m"] == pytest.approx(1.0 / 300.0, rel=0.01)
    assert midpoint["grade_rad"] == pytest.approx(0.1, rel=0.01)
    assert midpoint["lateral_acceleration_mps2"] == pytest.approx(
        60**2 * np.cos(0.1) ** 2 / 300, rel=0.01
    )
    assert midpoint["lateral_regime"] == "steady_corner"
    assert midpoint["lateral_clock_spread_mps2"] == 0.0


def test_curvature_and_sync_windows_do_not_bridge_native_gap(circular_lap):
    position = circular_lap.position.drop(index=range(48, 53)).reset_index(drop=True)
    lap = CalibrationLap("gap", {}, circular_lap.car, position)
    geometry = analyze_lap_geometry(lap, None)
    assert geometry.loc[47:48, "curvature_inv_m"].isna().all()
    assert geometry.loc[47:48, "position_minus_car_2s_m"].isna().all()
    lateral = lateral_demand_at_car(geometry, lap.car)
    assert np.isnan(lateral[50])
    assert np.isfinite(lateral[60])


def test_missing_position_status_is_explicit(circular_lap):
    position = circular_lap.position.drop(columns="raw_status")
    lap = CalibrationLap("without_status", {}, circular_lap.car, position)
    midpoint = analyze_lap_geometry(lap, None).iloc[len(position) // 2]
    assert midpoint["unknown_position_status"]
    assert not midpoint["on_track"]
    assert midpoint["eligible"]


def test_inverse_fixed_split_matches_forward_steady_corner_envelope():
    parameters = VehicleParameters()
    speed = 52.0
    limit = PointMassModel(parameters).cornering_envelope(speed).max_curvature_m_inv
    assert limit is not None
    geometry = pd.DataFrame(
        {
            "eligible": [True, True],
            "curvature_inv_m": [limit, 0.6 * limit],
            "grade_rad": 0.0,
            "speed_mps": speed,
            "acceleration_mps2": [0.0, -25.0],
            "drs_open": False,
        }
    )
    evaluated = evaluate_lateral(geometry, parameters)
    assert evaluated.loc[0, "fixed_split_combined_utilization"] == pytest.approx(1.0)
    assert evaluated.loc[0, "curvature_capacity_inv_m"] == pytest.approx(limit)
    assert evaluated["contact_valid"].all()
    assert (
        evaluated["optimistic_combined_utilization"]
        <= evaluated["fixed_split_combined_utilization"]
    ).all()
    assert (
        evaluated["fixed_split_combined_utilization"]
        <= evaluated["steady_yaw_combined_utilization"]
    ).all()
    assert evaluated.loc[1, "front_normal_n"] > evaluated.loc[0, "front_normal_n"]
    favorable_bank = evaluate_lateral(geometry, parameters, bank_rad=np.deg2rad(-2.0))
    assert (
        favorable_bank.loc[0, "lateral_demand_n"] < evaluated.loc[0, "lateral_demand_n"]
    )
