import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from formularl.vehicle_dynamics import (
    BicycleModel,
    Control,
    PointMassModel,
    PointMassState,
    RoadPlane,
    VehicleParameters,
    VehicleState,
)

GRAVITY_MPS2 = 9.80665
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "formula_vehicle.toml"


@pytest.fixture(scope="module")
def parameters() -> VehicleParameters:
    return VehicleParameters.load(CONFIG)


@pytest.fixture
def resistance_free(parameters: VehicleParameters) -> VehicleParameters:
    aero = replace(parameters.aero_closed, drag_area_m2=0.0, downforce_area_m2=0.0)
    return replace(
        parameters,
        aero_closed=aero,
        aero_open=aero,
        rolling_resistance_coefficient=0.0,
    )


def test_drag_rollout_matches_closed_form_and_euler_converges(
    parameters: VehicleParameters,
) -> None:
    p = replace(parameters, rolling_resistance_coefficient=0.0)
    model = BicycleModel(p)
    density = 1.18
    road = RoadPlane(air_density_kg_m3=density)
    duration = 2.0
    speed = 80.0
    k = density * p.aero_closed.drag_area_m2 / (2 * p.mass_kg)
    expected_u = speed / (1 + k * speed * duration)
    expected_x = math.log1p(k * speed * duration) / k

    def run(dt: float, method: str) -> VehicleState:
        state = VehicleState(u_mps=speed)
        for _ in range(round(duration / dt)):
            step = model.step(state, Control(), road, dt=dt, method=method)
            assert step.elapsed_s == dt
            state = step.state
        return state

    accurate = run(0.02, "rk4")
    assert accurate.u_mps == pytest.approx(expected_u, abs=1e-7)
    assert accurate.x_m == pytest.approx(expected_x, abs=1e-7)
    assert (accurate.v_mps, accurate.yaw_rate_rad_s) == (0.0, 0.0)
    coarse, fine = (abs(run(dt, "euler").u_mps - expected_u) for dt in (0.02, 0.01))
    assert coarse / fine == pytest.approx(2, rel=0.02)


def test_aero_drs_matches_dynamic_pressure(parameters: VehicleParameters) -> None:
    model = BicycleModel(parameters)
    road = RoadPlane(air_density_kg_m3=1.18)
    state = VehicleState(u_mps=73.0)
    q_pa = 0.5 * road.air_density_kg_m3 * state.u_mps**2
    _, closed = model.evaluate(state, Control(), road)
    _, opened = model.evaluate(state, Control(drs_open=True), road)
    for aero, force in (
        (parameters.aero_closed, closed),
        (parameters.aero_open, opened),
    ):
        assert force.drag_x_n == pytest.approx(-q_pa * aero.drag_area_m2)
        assert force.drag_y_n == 0.0
        assert force.downforce_n == pytest.approx(q_pa * aero.downforce_area_m2)
        assert force.front.normal_load_n + force.rear.normal_load_n == pytest.approx(
            parameters.mass_kg * GRAVITY_MPS2 + force.downforce_n
        )
        expected_front = (
            parameters.static_front_fraction * parameters.mass_kg * GRAVITY_MPS2
            + aero.front_fraction * force.downforce_n
            - parameters.cg_height_m / parameters.wheelbase_m * force.rolling_x_n
        )
        assert force.front.normal_load_n == pytest.approx(expected_front, abs=1e-4)
    assert closed.drag_x_n < opened.drag_x_n < 0
    assert closed.downforce_n > opened.downforce_n > 0


def test_rear_drive_switches_between_force_power_and_grip(
    resistance_free: VehicleParameters,
) -> None:
    p = resistance_free
    model = BicycleModel(p)
    control = Control(throttle=1.0)
    sticky = RoadPlane(grip=3.0)
    _, launch = model.evaluate(VehicleState(), control, sticky)
    assert launch.front.fx_n == 0.0
    assert launch.rear.fx_n == pytest.approx(p.max_drive_force_n)
    _, fast = model.evaluate(VehicleState(u_mps=100.0), control, sticky)
    assert fast.front.fx_n == 0.0
    assert fast.rear.fx_n * 100.0 == pytest.approx(p.max_wheel_power_w)
    _, slippery = model.evaluate(VehicleState(u_mps=20.0), control, RoadPlane(grip=0.4))
    assert slippery.front.fx_n == 0.0
    assert 0 < slippery.rear.fx_n < slippery.rear.requested_fx_n
    assert slippery.rear.utilization == pytest.approx(1.0)
    assert slippery.rear.saturated


def test_signed_gravity_and_bank_with_zero_lateral_tyre_force(
    resistance_free: VehicleParameters,
) -> None:
    p = resistance_free
    model = BicycleModel(p)
    grade, bank = 0.09, 0.16
    gx = -GRAVITY_MPS2 * math.sin(grade)
    gy = -GRAVITY_MPS2 * math.cos(grade) * math.sin(bank)
    normal = p.mass_kg * GRAVITY_MPS2 * math.cos(grade) * math.cos(bank)
    road = RoadPlane(grade_rad=grade, bank_rad=bank)

    derivative, force = model.evaluate(VehicleState(u_mps=30.0), Control(), road)
    assert force.tyre_body_fx_n == force.tyre_body_fy_n == 0.0
    assert derivative.u_mps == pytest.approx(gx)
    assert derivative.v_mps == pytest.approx(gy)
    assert force.front.normal_load_n == pytest.approx(p.static_front_fraction * normal)
    assert force.front.normal_load_n + force.rear.normal_load_n == pytest.approx(normal)

    across, _ = model.evaluate(
        VehicleState(u_mps=30.0, heading_rad=math.pi / 2), Control(), road
    )
    assert across.u_mps == pytest.approx(gy)
    assert across.v_mps == pytest.approx(-gx)
    downhill, _ = model.evaluate(
        VehicleState(u_mps=30.0), Control(), RoadPlane(grade_rad=-grade, bank_rad=-bank)
    )
    assert downhill.u_mps == pytest.approx(-gx)
    assert downhill.v_mps == pytest.approx(-gy)


def test_steered_axle_projects_force_and_yaw_moment(
    resistance_free: VehicleParameters,
) -> None:
    p = resistance_free
    model = BicycleModel(p)
    steer = 0.04
    state = VehicleState(u_mps=45.0, steering_rad=steer)
    derivative, force = model.evaluate(state, Control(steering_rad=steer))

    assert force.rear.fy_n == 0.0
    assert force.front.fy_n > 0
    assert abs(force.front.slip_angle_rad) == pytest.approx(steer)
    assert derivative.u_mps == pytest.approx(
        -force.front.fy_n * math.sin(steer) / p.mass_kg
    )
    assert derivative.v_mps == pytest.approx(
        force.front.fy_n * math.cos(steer) / p.mass_kg
    )
    assert derivative.yaw_rate_rad_s == pytest.approx(
        derivative.v_mps * p.mass_kg * p.front_axle_distance_m / p.yaw_inertia_kg_m2
    )
    static_front = p.static_front_fraction * p.mass_kg * GRAVITY_MPS2
    assert force.front.normal_load_n == pytest.approx(
        static_front - p.cg_height_m * p.mass_kg * derivative.u_mps / p.wheelbase_m,
        abs=0.02,
    )
    # At zero body sideslip, the steered lateral force dissipates energy.
    assert p.mass_kg * state.u_mps * derivative.u_mps < 0


def test_combined_force_limits_each_axle_and_reduces_lateral_force(
    resistance_free: VehicleParameters,
) -> None:
    p = replace(resistance_free, cg_height_m=0.0)
    model = BicycleModel(p)
    state = VehicleState(u_mps=40.0, v_mps=-2.0, steering_rad=0.12)
    road = RoadPlane(grip=0.9)
    _, lateral = model.evaluate(state, Control(steering_rad=0.12), road)
    _, braking = model.evaluate(state, Control(brake=1, steering_rad=0.12), road)
    for tyre, free, braked in (
        (p.front_tyre, lateral.front, braking.front),
        (p.rear_tyre, lateral.rear, braking.rear),
    ):
        peak = (
            road.grip
            * tyre.friction_coefficient
            * braked.normal_load_n
            * (braked.normal_load_n / tyre.reference_load_n) ** (-tyre.load_sensitivity)
        )
        utilization = math.hypot(
            braked.fx_n / (peak * tyre.longitudinal_grip_ratio), braked.fy_n / peak
        )
        assert braked.requested_fx_n < 0
        assert braked.fx_n < 0
        assert abs(braked.fy_n) < abs(free.fy_n)
        assert utilization == pytest.approx(braked.utilization)
        assert utilization <= 1 + 1e-12


def test_point_mass_bank_shifts_signed_cornering_envelope(
    resistance_free: VehicleParameters,
) -> None:
    p = replace(
        resistance_free,
        front_tyre=replace(resistance_free.front_tyre, load_sensitivity=0.0),
        rear_tyre=replace(resistance_free.rear_tyre, load_sensitivity=0.0),
    )
    model = PointMassModel(p)
    bank = -0.18
    road = RoadPlane(bank_rad=bank, grip=0.8)
    speed = 32.0
    envelope = model.cornering_envelope(speed, road)
    normal = p.mass_kg * GRAVITY_MPS2 * math.cos(bank)
    mu = (
        p.static_front_fraction * p.front_tyre.friction_coefficient
        + (1 - p.static_front_fraction) * p.rear_tyre.friction_coefficient
    )
    capacity = road.grip * mu * normal
    gravity_y = -p.mass_kg * GRAVITY_MPS2 * math.sin(bank)
    assert envelope.lateral_capacity_n == pytest.approx(capacity)
    assert envelope.min_curvature_m_inv == pytest.approx(
        (gravity_y - capacity) / (p.mass_kg * speed**2)
    )
    assert envelope.max_curvature_m_inv == pytest.approx(
        (gravity_y + capacity) / (p.mass_kg * speed**2)
    )


def test_downhill_trim_accounts_for_saturated_brake_axle(
    resistance_free: VehicleParameters,
) -> None:
    p = replace(resistance_free, front_brake_fraction=0.95)
    grade, grip = -0.58, 0.65
    road = RoadPlane(grade_rad=grade, grip=grip)
    envelope = PointMassModel(p).cornering_envelope(20.0, road)
    weight = p.mass_kg * GRAVITY_MPS2
    braking = -weight * math.sin(grade)
    normal = weight * math.cos(grade)
    front_load = (
        p.static_front_fraction * normal + braking * p.cg_height_m / p.wheelbase_m
    )
    rear_load = normal - front_load
    front, rear = p.front_tyre, p.rear_tyre
    front_cap = (
        grip
        * front.friction_coefficient
        * front_load
        * (front_load / front.reference_load_n) ** (-front.load_sensitivity)
        * front.longitudinal_grip_ratio
    )
    rear_lateral_peak = (
        grip
        * rear.friction_coefficient
        * rear_load
        * (rear_load / rear.reference_load_n) ** (-rear.load_sensitivity)
    )
    assert front_cap < braking * p.front_brake_fraction
    rear_fraction = (braking - front_cap) / (
        rear_lateral_peak * rear.longitudinal_grip_ratio
    )
    assert envelope.status == "ok"
    assert envelope.lateral_capacity_n == pytest.approx(
        rear_lateral_peak * math.sqrt(1 - rear_fraction**2)
    )


def test_constant_force_braking_to_rest_and_standstill(
    resistance_free: VehicleParameters,
) -> None:
    p = replace(resistance_free, max_brake_force_n=4000.0)
    bike, point = BicycleModel(p), PointMassModel(p)
    initial_speed = 10.1
    expected_stop = p.mass_kg * initial_speed**2 / (2 * p.max_brake_force_n)
    expected_time = p.mass_kg * initial_speed / p.max_brake_force_n
    body = VehicleState(u_mps=initial_speed)
    mass = PointMassState(speed_mps=initial_speed)
    brake = Control(brake=1.0)
    dt = 0.01
    for _ in range(math.ceil(expected_time / dt) + 10):
        body = bike.step(body, brake, dt=dt).state
        mass = point.step(mass, brake, dt=dt).state
        assert body.u_mps >= 0
        assert mass.speed_mps >= 0
    assert body.u_mps == mass.speed_mps == 0.0
    assert body.x_m == pytest.approx(expected_stop, abs=1e-4)
    assert mass.distance_m == pytest.approx(expected_stop, abs=1e-4)
    assert bike.step(body, brake, dt=dt, diagnostics=True).state == body
    assert point.step(mass, brake, dt=dt, diagnostics=True).state == mass


def test_parked_grade_requires_steered_contact_to_balance(
    resistance_free: VehicleParameters,
) -> None:
    model = BicycleModel(resistance_free)
    road = RoadPlane(grade_rad=0.10)
    hold = Control(brake=1.0)
    still, forces = model.evaluate(VehicleState(), hold, road)
    assert forces.status == "stationary"
    assert (still.u_mps, still.v_mps, still.yaw_rate_rad_s) == (0.0, 0.0, 0.0)
    state = VehicleState(steering_rad=0.15)
    step = model.step(
        state, Control(brake=1.0, steering_rad=0.15), road, diagnostics=True
    )
    assert step.status == "unsupported_low_speed"
    assert step.elapsed_s == 0.0
    assert step.state == state
    assert step.diagnostics is not None
    assert step.diagnostics.net_body_fy_n != 0.0
    assert step.diagnostics.yaw_moment_nm != 0.0


def test_steering_limits_and_mirrored_rollout(parameters: VehicleParameters) -> None:
    model = BicycleModel(parameters)
    left = right = VehicleState(u_mps=65.0)
    steering = parameters.max_steering_angle_rad
    dt = 0.01
    for index in range(75):
        target = steering if index < 40 else -steering
        left_step = model.step(left, Control(steering_rad=target), dt=dt)
        right_step = model.step(right, Control(steering_rad=-target), dt=dt)
        assert left_step.elapsed_s == right_step.elapsed_s == dt
        change = abs(left_step.state.steering_rad - left.steering_rad)
        assert change <= parameters.max_steering_rate_rad_s * dt + 1e-14
        left, right = left_step.state, right_step.state
        assert abs(left.steering_rad) <= steering
        assert np.isfinite((left.x_m, left.y_m, left.u_mps, left.v_mps)).all()
        assert (left.x_m, left.u_mps) == pytest.approx((right.x_m, right.u_mps))
        assert (left.y_m, left.v_mps, left.heading_rad, left.yaw_rate_rad_s) == (
            pytest.approx(
                (-right.y_m, -right.v_mps, -right.heading_rad, -right.yaw_rate_rad_s)
            )
        )


def test_loss_of_contact_reports_nonnegative_loads(
    resistance_free: VehicleParameters,
) -> None:
    model = BicycleModel(replace(resistance_free, cg_height_m=3.0))
    state = VehicleState(u_mps=12.0)
    control = Control(throttle=1.0)
    _, forces = model.evaluate(state, control)
    assert forces.front.normal_load_n == 0.0
    assert forces.front.fx_n == forces.front.fy_n == 0.0
    assert forces.rear.normal_load_n >= 0.0
    result = model.step(state, control, diagnostics=True)
    assert "contact" in result.status
    assert result.elapsed_s == 0.0
    assert result.state == state


def test_invalid_inputs_and_unsupported_motion_are_explicit(
    parameters: VehicleParameters,
) -> None:
    model = BicycleModel(parameters)
    with pytest.raises(ValueError):
        replace(parameters, mass_kg=float("nan"))
    with pytest.raises(ValueError):
        replace(parameters, wheelbase_m=0.0)
    with pytest.raises(ValueError):
        model.step(VehicleState(), Control(throttle=-0.01))
    with pytest.raises(ValueError):
        model.step(VehicleState(), Control(brake=1.01))
    with pytest.raises(ValueError):
        model.step(VehicleState(), Control(), dt=0.0)
    with pytest.raises(ValueError):
        model.step(VehicleState(u_mps=float("inf")), Control())

    reverse = VehicleState(u_mps=-1.0)
    turning = VehicleState(u_mps=1.0, steering_rad=0.05)
    for state, expected in ((reverse, "reverse"), (turning, "speed")):
        result = model.step(state, Control())
        assert expected in result.status
        assert result.elapsed_s == 0.0
        assert result.state == state
