"""Independent force balances and integration checks for the height-graph model."""

from dataclasses import replace
from math import cos, hypot, sin

import numpy as np
import pytest

from formularl.vehicle_dynamics import (
    BicycleModel,
    Control,
    RoadPlane,
    VehicleParameters,
    VehicleState,
    surface_motion,
)

G = 9.80665
FLAT = (0.0, 0.0, 0.0, 0.0, 0.0)


@pytest.fixture(scope="module")
def ideal() -> VehicleParameters:
    nominal = VehicleParameters()
    air = replace(nominal.aero_closed, drag_area_m2=0.0, downforce_area_m2=0.0)
    return replace(nominal, aero_closed=air, rolling_resistance_coefficient=0.0)


def test_flat_height_graph_reproduces_legacy_motion():
    model = BicycleModel(VehicleParameters())
    initial = VehicleState(8.0, -3.0, 0.32, 32.0, -0.5, 0.3, 0.02)
    control = Control(throttle=0.2, steering_rad=-0.05)
    legacy = model.step(initial, control, diagnostics=True)
    surface = model.step(initial, control, diagnostics=True, surface_at=lambda _: FLAT)
    assert legacy == surface


@pytest.mark.parametrize("grade,bank", [(0.12, 0), (-0.12, 0), (0, 0.18), (0.12, 0.18)])
def test_plane_gravity_matches_independent_tilt(ideal, grade, bank):
    # Rotate first about Y into an uphill X axis, then roll about that X axis.
    forward = (cos(grade), 0.0, sin(grade))
    left = (-sin(grade) * sin(bank), cos(bank), cos(grade) * sin(bank))
    normal = np.cross(forward, left)
    graph = (-normal[0] / normal[2], -normal[1] / normal[2], *FLAT[2:])
    state = VehicleState(u_mps=27.0, yaw_rate_rad_s=0.0)
    derivative, force = BicycleModel(ideal).evaluate(
        state, Control(), height_derivatives=graph
    )
    assert derivative[:2] == pytest.approx((state.u_mps * forward[0], 0))
    assert derivative.u_mps == pytest.approx(-G * forward[2])
    assert derivative.v_mps == pytest.approx(-G * left[2])
    required = ideal.mass_kg * G * normal[2]
    assert force.required_normal_load_n == pytest.approx(required)
    assert force.front.normal_load_n == pytest.approx(
        ideal.static_front_fraction * required
    )
    assert force.rear.normal_load_n == pytest.approx(
        (1 - ideal.static_front_fraction) * required
    )


@pytest.mark.parametrize("curvature", [-0.008, 0.008])
def test_crest_and_compression_balance_aero_and_axle_loads(curvature):
    p = VehicleParameters()
    road = RoadPlane(air_density_kg_m3=1.14)
    model = BicycleModel(p)
    state = VehicleState(u_mps=31.0)
    _, force = model.evaluate(
        state, Control(throttle=0.18), road, height_derivatives=(0, 0, curvature, 0, 0)
    )
    expected_an = curvature * state.u_mps**2
    expected_aero = (
        0.5
        * road.air_density_kg_m3
        * p.aero_closed.downforce_area_m2
        * (state.u_mps**2)
    )
    body = p.mass_kg * (G + expected_an)
    expected_front = (
        p.static_front_fraction * body
        + p.aero_closed.front_fraction * expected_aero
        - p.cg_height_m / p.wheelbase_m * (force.tyre_body_fx_n + force.rolling_x_n)
    )
    assert force.normal_acceleration_mps2 == pytest.approx(expected_an)
    assert force.front.normal_load_n == pytest.approx(expected_front, abs=1e-5)
    assert force.front.normal_load_n + force.rear.normal_load_n == pytest.approx(
        body + expected_aero
    )
    assert force.status == "ok"
    assert max(force.front.utilization, force.rear.utilization) <= 1 + 1e-12


def test_off_axis_normal_acceleration_and_connection_match_finite_differences():
    def graph(x, y):
        return (
            0.21 + 0.018 * x + 0.015 * y,
            -0.12 + 0.015 * x - 0.02 * y,
            0.018,
            0.015,
            -0.02,
        )

    def height(x, y):
        return 0.21 * x - 0.12 * y + 0.009 * x**2 + 0.015 * x * y - 0.01 * y**2

    state = VehicleState(2.0, -1.0, 0.61, 21.0, -2.0, 0.35)
    motion = surface_motion(state, graph(*state[:2]))
    forward, left, normal = np.array([motion.forward, motion.left, motion.normal])
    assert np.cross(forward, left) == pytest.approx(normal)
    assert np.linalg.norm(motion.velocity_xyz) == pytest.approx(
        hypot(state.u_mps, state.v_mps)
    )
    assert np.dot(motion.velocity_xyz, normal) == pytest.approx(0, abs=1e-13)

    def after(dt):
        x = state.x_m + dt * motion.velocity_xyz[0]
        y = state.y_m + dt * motion.velocity_xyz[1]
        heading = state.heading_rad + motion.heading_rate_rad_s * dt
        zx, zy, *_ = graph(x, y)
        lifted = np.array(
            [cos(heading), sin(heading), zx * cos(heading) + zy * sin(heading)]
        )
        return height(x, y), lifted / np.linalg.norm(lifted)

    dt = 1e-4
    up, fwd = after(dt)
    down, back = after(-dt)
    curvature = (up + down - 2 * height(*state[:2])) / dt**2 * normal[2]
    spin = np.dot(left, (fwd - back) / (2 * dt))
    assert curvature == pytest.approx(motion.normal_acceleration_mps2, abs=2e-8)
    assert spin == pytest.approx(state.yaw_rate_rad_s, abs=1e-8)


def test_mirrored_banked_turns_and_low_speed_domain(ideal):
    model = BicycleModel(ideal)

    def run(sign):
        state = VehicleState(heading_rad=sign * 0.1, u_mps=20, v_mps=sign * 0.4)
        control = Control(throttle=0.13, steering_rad=sign * 0.05)

        def surface(trial):
            return (0.12 + 0.003 * trial.x_m, sign * 0.1, 0.003, 0.0, 0.0)

        for _ in range(50):
            step = model.step(state, control, surface_at=surface)
            assert step.status == "ok"
            state = step.state
        return state

    left, right = run(1.0), run(-1.0)
    assert left == pytest.approx(
        tuple(v * sign for v, sign in zip(right, (1, -1, -1, 1, -1, -1, -1)))
    )
    below_floor = model.step(
        VehicleState(u_mps=7.9), Control(), surface_at=lambda _: FLAT
    )
    assert below_floor.status == "unsupported_low_speed"
    assert below_floor.elapsed_s == 0


def test_contact_loss_and_projection_failure_rollback_at_internal_stages(ideal):
    model = BicycleModel(ideal)
    initial = VehicleState(u_mps=40.0)
    tried = []

    def crest(state):
        tried.append(state.x_m)
        k = -0.05
        # A smooth crest well inside the first 10 ms step.
        x = max(0.0, state.x_m - 0.05)
        return (k * x**2, 0.0, 2 * k * x, 0.0, 0.0)

    unloaded = model.step(initial, Control(), surface_at=crest, diagnostics=True)
    assert len(tried) == 2 and tried[-1] > 0
    assert unloaded.status == "loss_of_contact"
    assert unloaded.state == initial and unloaded.elapsed_s == 0
    assert unloaded.diagnostics.required_normal_load_n < 0
    assert unloaded.diagnostics.front.normal_load_n == 0
    assert unloaded.diagnostics.rear.normal_load_n == 0

    missing = model.step(
        initial, Control(), surface_at=lambda s: FLAT if s == initial else None
    )
    assert missing.status == "surface_query_failed"
    assert missing.state == initial and missing.elapsed_s == 0


def test_crest_can_unload_an_axle_with_positive_total_support(ideal):
    aero = replace(VehicleParameters().aero_closed, front_fraction=0.1)
    model = BicycleModel(replace(ideal, aero_closed=aero))
    initial = VehicleState(u_mps=55.0, steering_rad=0.02)
    step = model.step(
        initial,
        Control(steering_rad=0.02),
        surface_at=lambda _: (0.0, 0.0, -0.0056, 0.0, 0.0),
        diagnostics=True,
    )
    assert step.status == "loss_of_contact"
    assert step.state == initial and step.elapsed_s == 0
    assert step.diagnostics.required_normal_load_n > 0
    assert step.diagnostics.front.normal_load_n == 0
    assert step.diagnostics.rear.normal_load_n == pytest.approx(
        step.diagnostics.required_normal_load_n
    )


def test_rk_stage_queries_converge_and_preserve_mechanical_energy(ideal):
    model = BicycleModel(ideal)
    scale, frequency = 1.8, 0.065

    def graph(state):
        argument = frequency * state.x_m
        return (
            scale * frequency * cos(argument),
            0.0,
            -scale * frequency**2 * sin(argument),
            0.0,
            0.0,
        )

    def energy(state):
        return (state.u_mps**2 + state.v_mps**2) / 2 + G * scale * sin(
            frequency * state.x_m
        )

    initial = VehicleState(x_m=-7.0, u_mps=22.0)

    def run(dt, *, frozen=False):
        state = initial
        max_drift = 0.0
        for _ in range(round(2.0 / dt)):
            snapshot = graph(state)
            step = model.step(
                state,
                Control(),
                dt=dt,
                surface_at=(lambda _, sample=snapshot: sample) if frozen else graph,
            )
            assert step.status == "ok"
            state = step.state
            max_drift = max(max_drift, abs(energy(state) - energy(initial)))
        return state, max_drift

    exact, _ = run(0.001)
    coarse, _ = run(0.05)
    fine, _ = run(0.025)
    default, stage_energy = run(0.01)
    frozen, frozen_energy = run(0.01, frozen=True)
    assert abs(coarse.x_m - exact.x_m) > 10 * abs(fine.x_m - exact.x_m)
    assert abs(default.x_m - exact.x_m) < 1e-8
    assert stage_energy < 1e-7
    assert abs(frozen.x_m - exact.x_m) > 1e-3
    assert frozen_energy > 0.1
