import json
import sys

import numpy as np
import pytest

from formularl.demonstrations import DemonstrationCase, ExpertNoise, collect_episode
from formularl.driving_env import FormulaDrivingEnv
from formularl.spa_controller import SpaController
from formularl.spa_track import DEFAULT_SPA_GEOMETRY, SpaTrack
from scripts.generate_demonstrations import main as generate_demonstrations


@pytest.fixture(scope="module")
def spa():
    if not DEFAULT_SPA_GEOMETRY.is_file():
        pytest.skip("The generated Spa simulation geometry is unavailable.")
    env = FormulaDrivingEnv(SpaTrack.load(), time_limit_s=0.15)
    controller = SpaController(env.track, env.parameters, env.road)
    yield env, controller
    env.close()


def test_expert_pairs_pre_step_observations_and_holds_out_complete_episode(spa):
    env, expert = spa
    case = DemonstrationCase("held-out", 17, "validation", {"section_length_m": 1})
    summary, rows = collect_episode(env, expert, case)

    assert summary["outcome"] == "section_complete"
    assert rows["observations"].dtype == np.float32
    assert rows["observations"].shape == (summary["decisions"], 38)
    assert rows["validation_mask"].all() and not rows["train_mask"].any()
    assert rows["expert_executed"].all()
    np.testing.assert_array_equal(rows["expert_actions"], rows["executed_actions"])

    observation, info = env.reset(seed=case.seed, options=case.reset_options)
    for i, action in enumerate(rows["executed_actions"]):
        np.testing.assert_array_equal(rows["observations"][i], observation)
        np.testing.assert_array_equal(action, expert.action(info))
        assert rows["step_index"][i] == i
        assert rows["time_s"][i] == info["elapsed_s"]
        observation, _, _, _, info = env.step(action)


def test_failed_expert_is_retained_and_corrective_labels_are_separate(spa):
    env, expert = spa
    case = DemonstrationCase("short horizon", 18, "train", {})
    summary, rows = collect_episode(env, expert, case)
    assert summary["outcome"] == "time_limit"
    assert len(rows["observations"]) == summary["decisions"] > 0
    assert not rows["train_mask"].any()

    def learner(observation):
        return np.zeros(2, dtype=np.float32)

    summary, rows = collect_episode(env, expert, case, learner=learner)
    assert summary["outcome"] == "time_limit"
    assert rows["train_mask"].all() and not rows["validation_mask"].any()
    assert not rows["expert_executed"].any()
    assert not rows["executed_actions"].any()
    assert rows["expert_actions"].any()


def test_noise_perturbs_execution_and_is_held_across_decisions(spa):
    env, expert = spa
    case = DemonstrationCase("noisy expert", 19, "train", {})
    _, rows = collect_episode(env, expert, case, noise=ExpertNoise(0.02, 0.15))
    noise = rows["sampled_action_noise"]
    assert len(noise) == 3
    np.testing.assert_array_equal(noise, np.broadcast_to(noise[0], noise.shape))
    np.testing.assert_array_equal(
        rows["executed_actions"], np.clip(rows["expert_actions"] + noise, -1, 1)
    )
    assert not rows["expert_executed"].any()


def test_yaw_takeover_labels_learner_states_before_intervening(spa):
    env, expert = spa
    case = DemonstrationCase("yaw recovery", 20, "train", {})

    def learner(observation):
        return np.array([-0.8, 0.1], dtype=np.float32)

    summary, rows = collect_episode(
        env,
        expert,
        case,
        learner=learner,
        takeover_yaw_rate_rad_s=0.1,
        takeover_steps=2,
    )
    event = summary["takeovers"][0]
    assert event["step"] == 1
    assert event["high_yaw"] and event["yaw_rate_rad_s"] < -0.1
    np.testing.assert_array_equal(rows["expert_executed"], [False, True, True])
    np.testing.assert_array_equal(rows["executed_actions"][0], learner(None))
    np.testing.assert_array_equal(
        rows["executed_actions"][1:], rows["expert_actions"][1:]
    )


def test_named_collection_records_the_protocol_and_exact_reset(
    spa, tmp_path, monkeypatch
):
    protocol = tmp_path / "starts.toml"
    protocol.write_text(
        'protocol = "named-start-smoke"\n'
        "time_limit_s = 0.1\n"
        "[[scenario]]\n"
        'name = "slow"\n'
        "seed = 42\n"
        "options = { start_station_m = 260.0, speed_mps = 12.0, section_length_m = 1.0 }\n",
        encoding="utf-8",
    )
    output = tmp_path / "collection"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_demonstrations",
            "--scenarios",
            str(protocol),
            "--output-dir",
            str(output),
            "--workers",
            "1",
        ],
    )
    generate_demonstrations()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["time_limit_s"] == 0.1
    assert manifest["scenario_protocol"]["protocol"] == "named-start-smoke"
    assert str(protocol) in manifest["regeneration_arguments"]
    (episode,) = manifest["episodes"]
    assert episode["split"] == "train"
    assert episode["spawn_station_m"] == 260.0
    assert episode["initial_speed_mps"] == 12.0
    assert episode["outcome"] == "section_complete"
