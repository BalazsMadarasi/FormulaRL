import json
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

pytest.importorskip("stable_baselines3")

from formularl import training
from formularl.training import TrainingCallback, load_policy, read_checkpoint, train
from formularl.training_config import PPOConfig, TrainingConfig
from formularl.training_observability import OperationalMonitor


def test_moving_starts_require_randomized_sections_and_do_not_enable_resume():
    config = TrainingConfig(
        circuit="spa", spa_plan_path="original.npz", section_length_m=2500
    )
    with pytest.raises(ValueError, match="Moving starts"):
        replace(config, moving_start_probability=0.25)
    pilot = replace(
        config,
        spa_plan_path="new.npz",
        randomize_start_station=True,
        moving_start_probability=0.25,
    )
    with pytest.raises(ValueError, match="evaluation only"):
        training.validate_resume(config, {"config": asdict(pilot)})
    with pytest.raises(ValueError, match="no longer supported"):
        train(pilot, resume=Path("parent"))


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
    result = train(branch, initialize_actor=source, initialize_critic=source)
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
        assert (
            manifest["run_metadata"]["critic_initialization"]["source_timesteps"] == 8
        )
        assert normalization.training is False
        assert normalization.obs_rms.count == initialization["observation_count"]
        assert model.policy.optimizer.state
    finally:
        normalization.close()

    with ExitStack() as stack:
        step_zero, step_zero_norm, _ = load_policy(
            Path(branch.output_dir) / "checkpoints/periodic-000000000000"
        )
        stack.callback(step_zero_norm.close)
        donor, donor_norm, _ = load_policy(source)
        stack.callback(donor_norm.close)
        assert not step_zero.policy.optimizer.state
        torch.testing.assert_close(
            step_zero.policy.mlp_extractor.value_net.state_dict(),
            donor.policy.mlp_extractor.value_net.state_dict(),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            step_zero.policy.value_net.state_dict(),
            donor.policy.value_net.state_dict(),
            rtol=0,
            atol=0,
        )


def test_terminal_progress_uses_invocation_rates_on_resume(monkeypatch, capsys):
    times = iter((0.0, 0.0, 19.0, 20.0, 40.0))
    monkeypatch.setattr(training, "perf_counter", lambda: next(times))
    config = TrainingConfig(timesteps=3000, section_length_m=50, eval_every=0)
    checkpoint = Path("prior/checkpoints/final-000000001000")
    callback = TrainingCallback(
        config, Path("new"), {}, [], OperationalMonitor(None), 1000, checkpoint
    )
    callback.num_timesteps = 1000
    callback.report_progress(force=True)
    assert "1,000/3,000 steps (33.3%)" in capsys.readouterr().out

    callback.num_timesteps = 1190
    callback.report_progress()
    assert not capsys.readouterr().out

    callback.episodes.extend(
        [
            {"outcome": "section_complete", "progress_fraction": 1.0},
            {"outcome": "off_track", "progress_fraction": 0.5},
        ]
    )
    callback.num_timesteps = 1200
    callback.report_progress()
    output = capsys.readouterr().out
    assert "1,200/3,000 steps (40.0%)" in output
    assert "10.0 recent, 10.0 overall steps/s | ETA estimate 180s" in output
    assert "checkpoint final-000000001000" in output
    assert "recent sections 1/2 complete (50%), mean progress 75%" in output

    callback.num_timesteps = 1600
    callback.report_progress()
    assert "20.0 recent, 15.0 overall steps/s" in capsys.readouterr().out
