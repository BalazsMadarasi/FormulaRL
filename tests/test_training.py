import json
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("stable_baselines3")

from formularl.training import load_policy, read_checkpoint, train
from formularl.training_config import PPOConfig, TrainingConfig


def test_ppo_normalization_checkpoint_and_resume(tmp_path):
    config = TrainingConfig(
        timesteps=17,
        time_limit_s=0.25,
        output_dir=str(tmp_path / "initial"),
        evaluation_seeds=(2101,),
        network_arch=(8,),
        normalize_observations=True,
        normalize_rewards=True,
        eval_every=0,
        checkpoint_every=0,
        ppo=PPOConfig(n_steps=8, batch_size=4, n_epochs=1),
    )
    initial = train(config)
    checkpoint = tmp_path / "initial" / initial["final_checkpoint"]
    assert initial["timesteps"] == 24
    assert initial["optimization_updates"] == 3
    assert initial["optimizer_steps_per_network"] == 6
    model, normalization, manifest = load_policy(checkpoint)
    try:
        assert model.policy.optimizer.state
        assert manifest["files"]["normalization.pkl"] > 0
        assert normalization.training is False
        assert normalization.norm_reward is False
        initial_count = normalization.obs_rms.count
    finally:
        normalization.close()

    resumed_config = replace(config, timesteps=32, output_dir=str(tmp_path / "resumed"))
    resumed = train(resumed_config, resume=checkpoint)
    assert resumed["initial_timesteps"] == 24
    assert resumed["timesteps"] == 32
    assert resumed["optimization_updates_this_invocation"] == 1
    final = tmp_path / "resumed" / resumed["final_checkpoint"]
    final_model, final_normalization, payload = load_policy(final)
    try:
        assert final_model.policy.optimizer.state
        assert final_normalization.obs_rms.count > initial_count
        assert [row["timesteps"] for row in payload["evaluation_history"]] == [
            0,
            24,
            32,
        ]
    finally:
        final_normalization.close()

    (final / "normalization.pkl").write_bytes(b"partial")
    with pytest.raises(ValueError, match="incomplete normalization"):
        read_checkpoint(final)
    assert json.loads((checkpoint / "manifest.json").read_text())["timesteps"] == 24


def test_fresh_ppo_actor_initialization_keeps_observation_transform(tmp_path):
    config = TrainingConfig(
        timesteps=8,
        time_limit_s=0.25,
        output_dir=str(tmp_path / "source"),
        evaluation_seeds=(2101,),
        network_arch=(8,),
        normalize_observations=True,
        eval_every=0,
        checkpoint_every=8,
        ppo=PPOConfig(n_steps=8, batch_size=4, n_epochs=1),
    )
    source_result = train(config)
    source = Path(config.output_dir) / source_result["final_checkpoint"]
    branch = replace(
        config,
        output_dir=str(tmp_path / "branch"),
        seed=1223,
        ppo=replace(config.ppo, policy_std=0.015),
    )
    result = train(branch, initialize_actor=source)
    final = Path(branch.output_dir) / result["final_checkpoint"]
    model, normalization, manifest = load_policy(final)
    try:
        initialization = manifest["run_metadata"]["actor_initialization"]
        assert result["initial_timesteps"] == 0
        assert result["timesteps_this_invocation"] == 8
        assert result["optimization_updates_this_invocation"] == 1
        assert initialization["deterministic_action_max_error"] <= 1e-6
        assert initialization["initial_policy_std_by_action"] == pytest.approx(
            [branch.ppo.policy_std, branch.ppo.policy_std]
        )
        assert initialization["source_policy_std_by_action"] != pytest.approx(
            initialization["initial_policy_std_by_action"]
        )
        assert initialization["initial_optimizer_learning_rates"] == [
            branch.learning_rate
        ]
        assert initialization["initial_learning_rate_schedule"] == branch.learning_rate
        assert normalization.training is False
        assert normalization.obs_rms.count == initialization["observation_count"]
        assert model.policy.optimizer.state
    finally:
        normalization.close()
