"""Online DAgger from the limit controller on the vectorized simulator.

Every decision is labelled by the controller, whoever is driving. The learner
takes over a growing share of cars, so its own mistakes enter the data with the
corrections that a driver at the limit would make.
"""

from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from formularl.batch_env import OUTCOMES, BatchSpaEnv
from formularl.driving_env import SPA_OBSERVATION_FIELDS
from formularl.limit_controller import LimitController
from formularl.training import (
    _json_write,
    configure_torch,
    make_model,
    make_vec_env,
    run_metadata,
    save_checkpoint,
)
from formularl.training_config import TrainingConfig

# Episode bookkeeping carries no driving information.
MASKED = [
    SPA_OBSERVATION_FIELDS.index(name) for name in ("lap_progress", "time_remaining")
]
STD_FLOOR = 0.02
# Errors that cost the same in the loss, in normalized steering and pedal units.
ACTION_SCALE = (0.02, 0.15)


def distill(
    config: TrainingConfig,
    *,
    iterations: int = 60,
    steps: int = 64,
    updates: int = 200,
    batch_size: int = 4096,
    warmup: int = 6,
    capacity: int = 4_000_000,
) -> dict:
    """Fit the PPO actor and write a bundle usable for evaluation and fine-tuning."""
    if (
        config.vec_env != "batch"
        or config.spa_plan_path is None
        or not config.normalize_observations
        or config.normalize_rewards
    ):
        raise ValueError(
            "Distillation requires vec_env='batch', a Spa plan and observation-only "
            "normalization."
        )
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Use a new empty run directory: {output}")
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    (output / "checkpoints").mkdir()
    device = configure_torch(config)
    config = replace(config, device=device)
    metadata = run_metadata(config, device)
    vector = make_vec_env(config)
    env = vector.venv
    assert isinstance(env, BatchSpaEnv)
    vector.norm_reward = False
    model = make_model(config, vector)
    policy = model.policy
    controller = LimitController(env.dynamics, env.plan)
    rng = np.random.default_rng(config.seed)
    metadata["limit_imitation"] = {
        "teacher": "formularl.limit_controller.LimitController",
        "teacher_tyre_fraction": controller.fraction,
        "iterations": iterations,
        "steps": steps,
        "updates": updates,
        "batch_size": batch_size,
        "warmup": warmup,
    }

    count, width = env.num_envs, env.observation_space.shape[0]
    capacity = min(capacity, iterations * steps * count)
    inputs = torch.empty((capacity, width), dtype=torch.float32)
    labels = torch.empty((capacity, 2), dtype=torch.float32)
    filled = written = 0
    total = iterations * updates
    scale = torch.tensor(ACTION_SCALE, device=device)
    with torch.no_grad():
        policy.mlp_extractor.policy_net[0].weight[:, MASKED] = 0
    actor = [
        *policy.mlp_extractor.policy_net.parameters(),
        *policy.action_net.parameters(),
    ]
    optimizer = torch.optim.Adam(actor, lr=config.learning_rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total, 1e-5)
    observation = env.reset()
    held = np.zeros((count, 2))
    history, started = [], perf_counter()
    for iteration in range(iterations):
        learners = (
            0.0 if iteration < warmup else min(0.9, 0.15 * (iteration - warmup + 1))
        )
        driving = rng.random(count) < learners
        noisy = ~driving & (rng.random(count) < 0.7)
        raw, target, outcomes = [], [], []
        for step in range(steps):
            label = controller.act(env.state, env.point)
            raw.append(observation)
            target.append(label)
            action = label.astype(np.float64)
            if learners:
                with torch.no_grad():
                    normalized = vector.normalize_obs(observation)
                    normalized[:, MASKED] = 0
                    mean = policy.get_distribution(
                        torch.as_tensor(normalized, device=device)
                    ).mode()
                action[driving] = mean.cpu().numpy()[driving]
            if step % 6 == 0:
                # Held disturbances push the expert off its own trajectory.
                held = rng.normal(0, (0.06, 0.25), (count, 2)) * noisy[:, None]
            env.step_async(action + held)
            observation, _, done, infos = env.step_wait()
            outcomes += [
                (driving[i], infos[i]["outcome"] == OUTCOMES[1])
                for i in np.flatnonzero(done)
            ]
        raw, target = np.concatenate(raw), np.concatenate(target)
        if iteration < warmup:
            vector.obs_rms.update(raw)
            vector.obs_rms.var = np.maximum(vector.obs_rms.var, STD_FLOOR**2)
        where = (written + np.arange(len(raw))) % capacity
        inputs[where], labels[where] = torch.from_numpy(raw), torch.from_numpy(target)
        written += len(raw)
        filled = min(capacity, written)
        # Normalization is fixed after warmup, so raw observations are stored.
        mean = torch.as_tensor(vector.obs_rms.mean, dtype=torch.float32, device=device)
        std = torch.as_tensor(
            np.sqrt(vector.obs_rms.var + vector.epsilon),
            dtype=torch.float32,
            device=device,
        )
        losses = 0.0
        for _ in range(updates):
            pick = torch.randint(filled, (batch_size,))
            x = ((inputs[pick].to(device) - mean) / std).clamp(
                -vector.clip_obs, vector.clip_obs
            )
            x[:, MASKED] = 0
            error = (
                policy.get_distribution(x).mode() - labels[pick].to(device)
            ) / scale
            loss = torch.nn.functional.smooth_l1_loss(error, torch.zeros_like(error))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            losses += float(loss.detach())
        finished = [success for learned, success in outcomes if learned]
        row = {
            "iteration": iteration + 1,
            "learner_share": learners,
            "decisions": written,
            "loss": losses / updates,
            "learner_sections": len(finished),
            "learner_completion": float(np.mean(finished)) if finished else None,
            "wall_s": perf_counter() - started,
        }
        history.append(row)
        if iteration % 5 == 4 or iteration + 1 == iterations:
            completion = row["learner_completion"]
            print(
                f"{written:>9,} decisions | loss {row['loss']:.4f} | learner sections "
                f"{'pending' if completion is None else f'{completion:.0%}'}"
                f" of {len(finished)} | {row['wall_s']:.0f}s",
                flush=True,
            )
    vector.training = False
    final = output / "checkpoints" / "distilled"
    save_checkpoint(final, model, config, metadata, [], kind="limit-imitation")
    _json_write(output / "metadata.json", metadata)
    _json_write(output / "learning_curve.json", history)
    vector.close()
    return {"checkpoint": final, "history": history}
