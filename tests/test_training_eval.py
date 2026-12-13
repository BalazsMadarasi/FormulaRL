import csv
import json

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from formularl.training_config import TrainingConfig, make_driving_env
from formularl.training_eval import (
    EvaluationScenario,
    checkpoint_score,
    evaluate_policy,
    load_evaluation_protocol,
)


def test_seeded_random_evaluation_exports_raw_complete_episode(tmp_path):
    config = TrainingConfig(time_limit_s=0.11)
    result = evaluate_policy(
        config, baseline="random", seeds=(31,), output_dir=tmp_path
    )
    repeat = evaluate_policy(config, baseline="random", seeds=(31,))
    assert result["summary"] == repeat["summary"]
    assert result["summary"]["episodes"] == 1
    assert result["summary"]["completion_rate"] == 0
    assert result["summary"]["valid_lap_times_s"] == []
    episode = result["episodes"][0]
    assert episode["lap_time_s"] is None
    assert episode["elapsed_s"] == pytest.approx(config.time_limit_s)
    assert episode["outcome"] == "time_limit"
    with (tmp_path / episode["trajectory_csv"]).open(newline="") as stream:
        steps = list(csv.DictReader(stream))
    assert len(steps) == episode["steps"] + 1
    assert steps[0]["steering_action"] == ""
    assert steps[-1]["outcome"] == "time_limit"
    assert sum(float(step["reward"]) for step in steps) == pytest.approx(
        episode["return"]
    )
    assert (tmp_path / "track.csv").is_file()
    assert json.loads((tmp_path / "evaluation.json").read_text()) == result


def test_policy_inference_freezes_normalization_and_completion_ranks_first():
    config = TrainingConfig(normalize_observations=True, normalize_rewards=True)
    seed = 321
    norm = VecNormalize(DummyVecEnv([lambda: make_driving_env(config)]))
    norm.seed(seed)
    norm.reset()
    mean = norm.obs_rms.mean.copy()
    counts = norm.obs_rms.count, norm.ret_rms.count
    with make_driving_env(config) as env:
        initial, _ = env.reset(seed=seed, options={"randomize": True})
    seen = []

    class BrakePolicy:
        def predict(self, observation, *, deterministic):
            assert deterministic
            seen.append(observation)
            return np.array([0.0, -1.0], dtype=np.float32), None

    try:
        result = evaluate_policy(
            config, model=BrakePolicy(), normalization=norm, seeds=(seed,)
        )
        np.testing.assert_array_equal(seen[0], norm.normalize_obs(initial))
        np.testing.assert_array_equal(norm.obs_rms.mean, mean)
        assert (norm.obs_rms.count, norm.ret_rms.count) == counts
    finally:
        norm.close()
    raw = evaluate_policy(config, model=BrakePolicy(), seeds=(seed,))
    assert result["summary"] == raw["summary"]
    assert result["summary"]["low_speed_exit_rate"] == 1.0
    assert result["summary"]["median_lap_time_s"] is None
    controller = evaluate_policy(config, baseline="controller", seeds=(seed,))
    assert controller["summary"]["completion_rate"] == 1.0
    assert controller["summary"]["median_lap_time_s"] > 0
    assert checkpoint_score(controller) > checkpoint_score(result)


def test_protocol_preserves_reset_options_and_separates_section_completions(tmp_path):
    protocol = tmp_path / "scenarios.toml"
    protocol.write_text(
        'protocol = "test-v1"\n'
        "time_limit_s = 0.1\n"
        '[[scenario]]\nname = "lap"\nseed = 32\n'
        '[[scenario]]\nname = "section"\nseed = 33\n'
        "options = { start_station_m = 10.0, section_length_m = 1.0, speed_mps = 20.0 }\n",
        encoding="utf-8",
    )
    name, horizon, scenarios = load_evaluation_protocol(protocol)
    assert name == "test-v1"
    assert scenarios[0] == EvaluationScenario("lap", 32)
    result = evaluate_policy(
        TrainingConfig(time_limit_s=horizon), baseline="controller", scenarios=scenarios
    )
    assert result["summary"]["episodes"] == 1
    assert result["summary"]["outcome_counts"] == {"time_limit": 1}
    assert result["section_summary"]["completions"] == 1
    section = result["episodes"][1]
    assert section["start_station_m"] == 10.0
    assert section["initial_speed_mps"] == 20.0
    assert section["section_time_s"] > 0
    assert section["goal_progress_fraction"] == pytest.approx(1.0)
    assert section["lap_time_s"] is None
