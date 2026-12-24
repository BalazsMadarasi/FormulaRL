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
from formularl.driving_env import SPA_OBSERVATION_FIELDS, SPA_PLAN_OBSERVATION_FIELDS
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


def mirror_map() -> tuple[np.ndarray, np.ndarray]:
    """Column order and signs that turn an observation into its left-right mirror."""
    odd = (
        "lateral_speed",
        "yaw_rate",
        "steering",
        "lateral_offset",
        "heading_error_sin",
        "curvature_",
        "crossfall_slope",
        "left_limit",
        "right_limit",
        "plan_offset",
        "line_lateral_error",
        "line_heading_error_sin",
        "plan_curvature",
        "plan_heading_delta_sin",
    )
    fields, order, signs = SPA_PLAN_OBSERVATION_FIELDS, [], []
    for name in fields:
        other = name.replace("left_", "right_")
        if other == name:
            other = name.replace("right_", "left_")
        order.append(fields.index(other))
        signs.append(-1.0 if name.startswith(odd) else 1.0)
    return np.array(order), np.array(signs, dtype=np.float32)


class Fleet:
    """Cars on one or more circuits, each labelled by the controller for its plan."""

    def __init__(self, envs: list[BatchSpaEnv]):
        self.envs = envs
        self.controllers = [LimitController(env.dynamics, env.plan) for env in envs]
        ends = np.cumsum([env.num_envs for env in envs])
        self.count = int(ends[-1])
        self.parts = [
            slice(end - env.num_envs, end) for env, end in zip(envs, ends, strict=True)
        ]

    def reset(self) -> np.ndarray:
        return np.concatenate([env.reset() for env in self.envs])

    def labels(self) -> np.ndarray:
        return np.concatenate(
            [c.act(e.state, e.point) for c, e in zip(self.controllers, self.envs)]
        )

    def step(self, actions: np.ndarray):
        done, infos, observations = [], [], []
        for env, part in zip(self.envs, self.parts):
            env.step_async(actions[part])
            observation, _, ended, info = env.step_wait()
            observations.append(observation)
            done.append(ended)
            infos += info
        return np.concatenate(observations), np.concatenate(done), infos


def distill(
    config: TrainingConfig,
    *,
    iterations: int = 60,
    steps: int = 64,
    updates: int = 200,
    batch_size: int = 4096,
    warmup: int = 6,
    capacity: int = 4_000_000,
    start_speed_max: float | None = None,
    circuits: list[tuple[str, str]] | None = None,
    mirror: bool = False,
) -> dict:
    """Fit the PPO actor and write a bundle usable for evaluation and fine-tuning.

    ``start_speed_max`` widens the starts away from the plan, so that the learner
    also sees cars that arrive at a corner too fast or far from the racing line.
    ``circuits`` adds geometry and plan files, each driven by ``config.n_envs`` cars.
    ``mirror`` also learns every decision reflected, since car and rules are symmetric
    but a circuit may have its tight corners on one side only.
    """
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
    fleet = Fleet(
        [env]
        + [
            make_vec_env(
                replace(config, spa_geometry_path=track, spa_plan_path=plan)
            ).venv
            for track, plan in circuits or []
        ]
    )
    if start_speed_max is not None:
        for member in fleet.envs:
            member.start_speeds = (member.start_speeds[0], start_speed_max)
    rng = np.random.default_rng(config.seed)
    metadata["limit_imitation"] = {
        "teacher": "formularl.limit_controller.LimitController",
        "teacher_tyre_fraction": fleet.controllers[0].fraction,
        "circuits": [
            {
                "geometry_sha256": member.track.geometry_sha256,
                "plan": member.plan.metadata["plan_sha256"],
            }
            for member in fleet.envs
        ],
        "iterations": iterations,
        "steps": steps,
        "updates": updates,
        "batch_size": batch_size,
        "warmup": warmup,
        "start_speeds_mps": env.start_speeds,
        "mirror": mirror,
    }

    count, width = fleet.count, env.observation_space.shape[0]
    capacity = min(capacity, iterations * steps * count)
    inputs = torch.empty((capacity, width), dtype=torch.float32)
    labels = torch.empty((capacity, 2), dtype=torch.float32)
    filled = written = 0
    order, signs = mirror_map()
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
    observation = fleet.reset()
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
            label = fleet.labels()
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
            observation, done, infos = fleet.step(action + held)
            outcomes += [
                (driving[i], infos[i]["outcome"] == OUTCOMES[1])
                for i in np.flatnonzero(done)
            ]
        raw, target = np.concatenate(raw), np.concatenate(target)
        if iteration < warmup:
            vector.obs_rms.update(raw)
            if mirror:
                vector.obs_rms.update(raw[:, order] * signs)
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
            seen, wanted = inputs[pick], labels[pick]
            if mirror:
                half = batch_size // 2
                seen[:half] = seen[:half][:, order] * signs
                wanted[:half, 0] *= -1
            x = ((seen.to(device) - mean) / std).clamp(
                -vector.clip_obs, vector.clip_obs
            )
            x[:, MASKED] = 0
            error = (policy.get_distribution(x).mode() - wanted.to(device)) / scale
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
