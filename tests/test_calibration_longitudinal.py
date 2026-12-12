from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from formularl.calibration_data import CalibrationLap
from formularl.calibration_longitudinal import (
    RHO_KG_M3,
    evaluate_longitudinal,
    fit_longitudinal,
    prepare_longitudinal,
)
from formularl.vehicle_dynamics import Control, PointMassModel, PointMassState
from formularl.vehicle_forces import RoadPlane, VehicleParameters


def _lap(key: str, vehicle: VehicleParameters) -> CalibrationLap:
    time = np.arange(60) * 0.2
    time[29:] += 1.0
    speed = np.linspace(61, 93, len(time))
    opened = time > 7.0
    model = PointMassModel(vehicle)
    acceleration = [
        model.evaluate(
            PointMassState(speed_mps=v),
            Control(throttle=1.0, drs_open=bool(drs)),
            RoadPlane(air_density_kg_m3=RHO_KG_M3),
        )[0].speed_mps
        for v, drs in zip(speed, opened, strict=True)
    ]
    frame = pd.DataFrame(
        {
            "lap_time_s": time,
            "speed_mps": speed,
            "drs_open": opened,
            "gear": 7,
            "throttle_pct": 100,
            "brake": False,
            "within_recorded_lap": True,
            "acceleration_mps2": acceleration,
            "acceleration_window_delta_mps2": 0.0,
            "grade": 0.0,
            "grade_window_delta": 0.0,
        }
    )
    return CalibrationLap(key, {}, frame, pd.DataFrame())


def test_fits_the_power_branch_and_preserves_envelope_evaluation():
    nominal = VehicleParameters()
    actual = replace(
        nominal,
        max_wheel_power_w=665_000.0,
        aero_closed=replace(nominal.aero_closed, drag_area_m2=1.4 * 0.93),
        aero_open=replace(nominal.aero_open, drag_area_m2=1.1 * 0.93),
    )
    laps = [_lap(key, actual) for key in ("N1", "N2", "N3")]
    data = prepare_longitudinal(laps, {lap.key: np.zeros(len(lap.car)) for lap in laps})
    fitted = fit_longitudinal(data, nominal, bootstrap_replicates=2)
    calibrated = fitted.candidates["power_shared_drag"]
    assert calibrated.max_wheel_power_w == pytest.approx(
        actual.max_wheel_power_w, abs=1
    )
    assert calibrated.aero_open.drag_area_m2 == pytest.approx(
        actual.aero_open.drag_area_m2, abs=1e-5
    )
    assert calibrated.aero_closed.drag_area_m2 == pytest.approx(
        actual.aero_closed.drag_area_m2, abs=1e-5
    )
    result = evaluate_longitudinal(data, calibrated)
    assert result.summary["fit_score_mps2"] < 1e-5
    assert result.summary["speed_traces"]["traces"] > 0
    assert (
        result.traces.loc[result.traces["elapsed_s"] == 0, "speed_residual_kmh"] == 0
    ).all()
    assert fitted.summary["blocked_refits"]["unit"] == "whole lap"


def test_window_masks_exclude_native_gaps_and_unavailable_lateral_support():
    lap = _lap("N1", VehicleParameters())
    data = prepare_longitudinal([lap], {lap.key: np.zeros(len(lap.car))})
    around_gap = data.samples["lap_time_s"].between(5.4, 7.0)
    assert around_gap.any()
    assert not data.samples.loc[around_gap, "fit_eligible"].any()
    no_lateral = prepare_longitudinal([lap])
    assert not no_lateral.samples["fit_eligible"].any()
