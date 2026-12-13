from math import pi

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from gymnasium.error import ResetNeeded
from gymnasium.wrappers import TimeLimit

from formularl.analytical_track import AnalyticalTrack
from formularl.driving_env import CONTROL_DT_S, OBSERVATION_FIELDS, FormulaDrivingEnv
from formularl.track_controller import TrackController
from formularl.vehicle_dynamics import StepResult


def test_seeded_reset_steps_and_action_contract():
    env = FormulaDrivingEnv()
    observation, first = env.reset(seed=3, options={"randomize": True})
    assert observation.shape == (len(OBSERVATION_FIELDS),)
    assert observation.dtype == np.float32
    assert env.observation_space.contains(observation)
    assert env.parameters.max_wheel_power_w == 600_000
    assert env.control_for(np.array([1.0, -0.5], dtype=np.float32)).brake == 0.5
    assert env.control_for(np.array([1.0, -0.5], dtype=np.float32)).throttle == 0
    assert (
        env.control_for(np.array([-1.0, 0.5], dtype=np.float32)).steering_rad
        == -env.parameters.max_steering_angle_rad
    )
    assert not env.control_for(np.zeros(2, dtype=np.float32)).drs_open
    with pytest.raises(ValueError, match="normalized actions"):
        env.step(np.array([0.0, np.nan], dtype=np.float32))

    action = np.array([0.005, 0.3], dtype=np.float32)
    expected, reward, terminated, truncated, info = env.step(action)
    assert not terminated and not truncated
    assert info["physics_substeps"] == 5
    assert info["step_elapsed_s"] == pytest.approx(CONTROL_DT_S)
    assert reward == sum(info["reward_components"].values())
    assert not np.shares_memory(observation, expected)
    again, first_again = env.reset(seed=3, options={"randomize": True})
    actual, reward_again, _, _, info_again = env.step(action)
    np.testing.assert_array_equal(observation, again)
    np.testing.assert_array_equal(expected, actual)
    assert first == first_again
    assert reward == reward_again and info == info_again


def test_offtrack_and_low_speed_stop_substeps():
    env = FormulaDrivingEnv()
    env.reset(options={"lateral_offset_m": 5.95, "heading_error_rad": 0.30})
    observation, reward, terminated, truncated, info = env.step(
        np.zeros(2, dtype=np.float32)
    )
    assert terminated and not truncated
    assert info["outcome"] == "off_track"
    assert 0 < info["step_elapsed_s"] < CONTROL_DT_S
    assert info["left_clearance_m"] < 0
    assert info["progress_m"] < info["unwrapped_station_m"]
    assert info["lap_count"] == 0 and reward < 0
    assert env.observation_space.contains(observation)
    with pytest.raises(ResetNeeded):
        env.step(np.zeros(2, dtype=np.float32))

    env.reset(options={"speed_mps": 8.05})
    observation, _, terminated, truncated, info = env.step(
        np.array([0.0, -1.0], dtype=np.float32)
    )
    assert terminated and not truncated
    assert info["physics_status"] == "unsupported_low_speed"
    assert info["state"].u_mps < 8.0
    assert info["physics_substeps"] == 1
    assert info["step_elapsed_s"] == pytest.approx(0.01)
    assert env.observation_space.contains(observation)


def test_backward_reward_and_timeout_are_separate_from_driving_failure():
    env = FormulaDrivingEnv(time_limit_s=0.023)
    env.reset(options={"heading_error_rad": pi})
    _, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
    assert not terminated and truncated
    assert info["outcome"] == "time_limit" and info["physics_substeps"] == 3
    assert info["step_elapsed_s"] == pytest.approx(0.023)
    assert info["station_m"] > env.track.length_m - 1
    assert info["progress_m"] < 0 and info["reward_components"]["progress"] < 0
    assert reward < 0 and info["reward_components"]["failure"] == 0

    env.reset(options={"speed_mps": 8.05})
    _, failed_reward, terminated, _, info = env.step(
        np.array([0.0, -1.0], dtype=np.float32)
    )
    assert terminated and info["outcome"] == "physics_domain"
    assert failed_reward < reward

    with TimeLimit(FormulaDrivingEnv(), max_episode_steps=1) as wrapped:
        wrapped.reset()
        _, _, terminated, truncated, info = wrapped.step(np.zeros(2, dtype=np.float32))
        assert not terminated and truncated
        assert info["outcome"] is None and info["elapsed_s"] == pytest.approx(
            CONTROL_DT_S
        )


def test_progress_reward_changes_only_reward_at_task_boundaries():
    cases = (
        ({"section_length_m": 0.1}, 0.05, 0.0, "section_complete", 0.0, 5.0),
        ({"speed_mps": 8.05}, 0.05, -1.0, "physics_domain", -5.0, 0.0),
        ({"heading_error_rad": pi}, 0.05, 0.0, "time_limit", 0.0, 0.0),
    )
    for options, limit, pedal, outcome, failure, completion in cases:
        action = np.array([0.0, pedal], dtype=np.float32)
        with FormulaDrivingEnv(time_limit_s=limit) as legacy:
            legacy.reset(options=options)
            original, _, original_terminal, original_truncated, original_info = (
                legacy.step(action)
            )
        with FormulaDrivingEnv(time_limit_s=limit, reward_mode="progress-v1") as env:
            env.reset(options=options)
            obs, reward, terminated, truncated, info = env.step(action)
        np.testing.assert_array_equal(obs, original)
        assert (terminated, truncated) == (original_terminal, original_truncated)
        assert info["outcome"] == original_info["outcome"] == outcome
        components = info["reward_components"]
        assert components == pytest.approx(
            {
                "progress": 0.1 * info["progress_m"],
                "time": -0.5 * info["step_elapsed_s"],
                "failure": failure,
                "completion": completion,
            }
        )
        assert reward == pytest.approx(sum(components.values()))


def test_unexpected_integrator_failure_stays_visible(monkeypatch):
    env = FormulaDrivingEnv()
    env.reset()
    monkeypatch.setattr(
        env.model,
        "step",
        lambda state, *_a, **_kw: StepResult(state, "nonfinite_state", 0.0),
    )
    with pytest.raises(RuntimeError, match="nonfinite_state"):
        env.step(np.zeros(2, dtype=np.float32))
    with pytest.raises(ResetNeeded):
        env.step(np.zeros(2, dtype=np.float32))


def test_controller_finishes_a_valid_one_lap_episode_with_a_partial_last_action():
    env = FormulaDrivingEnv(AnalyticalTrack.circle())
    controller = TrackController(env.track, env.parameters, env.road)
    _, info = env.reset()
    for _ in range(1200):
        _, _, terminated, truncated, info = env.step(controller.action(info))
        assert info["min_front_normal_n"] > 0 and info["min_rear_normal_n"] > 0
        assert (
            max(info["peak_front_utilization"], info["peak_rear_utilization"])
            <= 1 + 1e-10
        )
        if terminated or truncated:
            break
    assert terminated and not truncated
    assert info["outcome"] == "lap_complete" and info["lap_count"] == 1
    assert info["progress_m"] == env.track.length_m
    assert 0 < info["lap_time_s"] <= info["elapsed_s"]
    assert info["elapsed_s"] - info["lap_time_s"] < 0.01
    assert info["physics_substeps"] < 5
