import csv
import json

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from formularl.training_config import TrainingConfig, make_driving_env
from formularl.training_eval import checkpoint_score, evaluate_policy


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
