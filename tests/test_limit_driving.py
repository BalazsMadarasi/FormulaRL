"""Vectorized physics, minimum-time planning and control on an undulating oval."""

from copy import copy
from dataclasses import replace
from math import pi

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from formularl.batch_env import OUTCOMES, BatchSpaEnv
from formularl.driving_env import FormulaDrivingEnv
from formularl.limit_controller import LimitController
from formularl.spa_minimum_time import (
    MinimumTimeSettings,
    envelope_limits,
    minimum_time_plan,
)
from formularl.spa_racing_line import Footprint, StationGrid
from formularl.spa_speed_profile import profile_report, solve_profile, track_envelope
from formularl.spa_track import SpaTrack
from formularl.training import run_metadata
from formularl.training_config import PROFILE_FILES, TrainingConfig, profile_path
from formularl.vehicle_forces import VehicleParameters


@pytest.fixture(
    scope="module", params=[(), ((0.15, 0.35), (0.95, 0.03))], ids=["closed", "drs"]
)
def track(request):
    angle = np.linspace(0, 2 * pi, 4001)
    x, y = 260 * np.cos(angle), 110 * np.sin(angle)
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    station = np.linspace(0, arc[-1], 401)
    angle = np.interp(station, arc, angle)
    positions = np.c_[
        260 * np.cos(angle), 110 * np.sin(angle), 3 * np.sin(angle) + np.cos(3 * angle)
    ]
    profiles = np.c_[6 + np.cos(angle), -6 + 0.5 * np.sin(angle), 0 * angle]
    positions[-1], profiles[-1] = positions[0], profiles[0]
    coefficients = CubicSpline(station, positions, bc_type="periodic").c
    track = SpaTrack(
        {
            "xyz_coefficients": np.pad(
                coefficients.transpose(1, 2, 0), ((0, 0), (0, 0), (2, 0))
            ),
            "profile_coefficients": CubicSpline(
                station, profiles, bc_type="periodic"
            ).c.transpose(1, 2, 0),
            "reference_station_m": station,
            "evidence_reference_station_m": np.array([0.0]),
            "evidence_codes": np.array([[1, 0, 0]], dtype=np.uint8),
        },
        {
            "geometry_sha256": "undulating oval",
            "simulation_horizontal_length_m": station[-1],
            "reference_3d_length_m": station[-1],
            "max_projection_curvature_inv_m": 0.03,
            "min_centerline_station_metric": 0.9,
        },
        historical_bank=False,
    )
    track.drs_zones = tuple(
        (opens * track.length_m, closes * track.length_m)
        for opens, closes in request.param
    )
    return track


@pytest.fixture(scope="module")
def plan(track, tmp_path_factory):
    env = FormulaDrivingEnv(track)
    return minimum_time_plan(
        track,
        env.parameters,
        env.road,
        0.93,
        tmp_path_factory.mktemp("plan"),
        settings=MinimumTimeSettings(iterations=12),
    )


def test_vectorized_transitions_match_the_scalar_environment(track, plan):
    scalar = FormulaDrivingEnv(track, racing_plan=plan, reward_mode="progress-v1")
    rng = np.random.default_rng(5)
    count, section = 8, 250.0
    noise = np.linspace(0, 1, count)
    starts = np.column_stack(
        (
            rng.uniform(0, track.length_m, count),
            rng.uniform(-1, 1, count),
            rng.uniform(-0.04, 0.04, count),
            rng.uniform(12, 30, count),
        )
    )
    batch = BatchSpaEnv(
        track,
        scalar.parameters,
        scalar.road,
        count,
        plan=plan,
        section_length_m=section,
    )
    batch.place(np.arange(count), *starts.T)
    driver = LimitController(batch.dynamics, plan)
    first = batch.observe()
    actions, observations, rewards, states = [], [], [], []
    outcome, finish = np.zeros(count, dtype=int), np.full(count, np.nan)
    while (outcome == 0).any() and len(actions) < 600:
        action = driver.act(batch.state, batch.point)
        action = np.clip(
            action + noise[:, None] * rng.uniform(-1, 1, (count, 2)), -1, 1
        )
        actions.append(action.astype(np.float32))
        reward, ended, times = batch.advance(actions[-1])
        new = (outcome == 0) & (ended > 0)
        outcome[new], finish[new] = ended[new], times[new]
        observations.append(batch.observe())
        rewards.append(reward)
        states.append(batch.state.copy())
    reached = set()
    for car, (station, lateral, heading, speed) in enumerate(starts):
        observation, _ = scalar.reset(
            options={
                "start_station_m": station,
                "lateral_offset_m": lateral,
                "heading_error_rad": heading,
                "speed_mps": speed,
                "section_length_m": section,
            }
        )
        np.testing.assert_allclose(first[car], observation, atol=2e-6)
        for step, action in enumerate(actions):
            observation, reward, terminated, _, info = scalar.step(action[car])
            np.testing.assert_allclose(states[step][:, car], info["state"], atol=1e-7)
            np.testing.assert_allclose(observations[step][car], observation, atol=2e-6)
            assert rewards[step][car] == pytest.approx(reward, abs=1e-6)
            if terminated:
                break
        assert OUTCOMES[outcome[car]] == info["outcome"]
        if info["section_time_s"] is not None:
            assert finish[car] == pytest.approx(info["section_time_s"], abs=1e-8)
        reached.add(info["outcome"])
    # The noise sweep must exercise both successful and failed terminations.
    assert "section_complete" in reached and len(reached) > 1


def test_wing_opens_only_in_zones_and_closes_for_braking(track, plan):
    s = track.length_m * np.array([0.14, 0.2, 0.36, 0.96, 0.02, 1.02, 0.04])
    inside = np.array([0, 1, 0, 1, 1, 1, 0], dtype=bool) & bool(track.drs_zones)
    np.testing.assert_array_equal(track.in_drs_zone(s), inside)
    env = FormulaDrivingEnv(track)
    dynamics = BatchSpaEnv(track, env.parameters, env.road, 1).dynamics
    np.testing.assert_array_equal(dynamics.wing_open(s, 0 * s), inside)
    assert not dynamics.wing_open(s, 0 * s - 0.1).any()
    # A plan is only valid for the wing states it was certified with.
    other = copy(track)
    other.drs_zones = () if track.drs_zones else ((0.0, 50.0),)
    with pytest.raises(ValueError, match="racing plan"):
        FormulaDrivingEnv(other, racing_plan=plan)


def test_plans_may_climb_faster_than_the_engine_can_hold(track):
    env = FormulaDrivingEnv(track)
    weak = replace(env.parameters, max_wheel_power_w=250_000.0)
    limits, envelope = envelope_limits(0.9), track_envelope(track)

    def hill(count):
        line = StationGrid(track, count, 40, Footprint()).line(np.zeros(40))
        tangent = line.tangent.copy()
        along = line.station / track.length_m
        tangent[:, 2] = 0.4 * np.exp(-(((along - 0.25) / 0.04) ** 2))
        return replace(line, tangent=tangent)

    held, free = (
        solve_profile(
            hill(400),
            weak,
            env.road,
            limits,
            None,
            0.5,
            local=True,
            envelope_type=envelope,
            slowing=slowing,
        )
        for slowing in (False, True)
    )
    assert free.time_s < held.time_s - 0.1
    # On the climb the car is slowing down with the engine at full power.
    climb = slice(96, 108)
    assert (free.speed[climb] > held.speed[climb] + 1).all()
    assert (free.acceleration[climb] < 0).any()
    report = profile_report(
        free, hill(400), hill(1600), weak, env.road, limits, envelope
    )
    assert max(report["peak_front_utilization"], report["peak_rear_utilization"]) < 0.91


def test_limit_controller_drives_the_optimized_plan(track, plan):
    history = plan.metadata["merit_history_s"]
    assert history[-1] < history[0]
    assert plan.metadata["profile"]["force_feasible"]
    env = FormulaDrivingEnv(track, racing_plan=plan)
    batch = BatchSpaEnv(track, env.parameters, env.road, 1, plan=plan)
    driver = LimitController(batch.dynamics, plan)
    _, info = env.reset()
    done, worst, peak = False, 0.0, 0.0
    while not done:
        _, _, terminated, truncated, info = env.step(driver.action(info))
        done = terminated or truncated
        peak = max(peak, info["peak_rear_utilization"])
        if info["elapsed_s"] > 6 and info["projection_valid"]:
            offset = plan.course(info["station_m"])[0]
            worst = max(worst, abs(info["lateral_m"] - offset))
    assert info["outcome"] == "lap_complete"
    # The launch starts five metres off the line; tracking is judged after the merge.
    assert worst < 0.25
    assert peak > 0.93
    # The only allowance over the flying plan is the 15 m/s launch.
    assert info["lap_time_s"] < plan.cumulative_time[-1] + 3.0


def test_vectorized_environment_resets_finished_cars(track):
    env = FormulaDrivingEnv(track)
    batch = BatchSpaEnv(track, env.parameters, env.road, 16, time_limit_s=0.5)
    batch.seed(3)
    batch.reset()
    for _ in range(10):
        observation, _, done, infos = batch.step(np.zeros((16, 2)))
    assert done.all()
    assert all(info["TimeLimit.truncated"] for info in infos)
    assert not np.array_equal(infos[0]["terminal_observation"], observation[0])
    np.testing.assert_array_equal(batch.elapsed, 0)


def test_vectorized_training_requires_its_supported_task():
    with pytest.raises(ValueError, match="vectorized simulator"):
        TrainingConfig(vec_env="batch")
    with pytest.raises(ValueError, match="Planned starts"):
        TrainingConfig(circuit="spa", plan_start_fraction=0.5)


def test_every_vehicle_profile_loads_and_is_fingerprinted():
    hashes = run_metadata(TrainingConfig(), "cpu")["source_sha256"]
    for profile, filename in PROFILE_FILES.items():
        VehicleParameters.load(profile_path(profile))
        assert f"configs/{filename}" in hashes
