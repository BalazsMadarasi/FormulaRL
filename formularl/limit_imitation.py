"""Online DAgger from the limit controller on the vectorized simulator.

Every decision is labelled by the controller, whoever is driving. The learner
takes over a growing share of cars, so its own mistakes enter the data with the
corrections that a driver at the limit would make.

Cars may also drive on roads with hidden grip. Then the teacher slows down for the grip
that a driver could know, and the learner reads the same target speeds.
"""

from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from formularl.adaptive_driver import (
    NODE_M,
    SHARES,
    ScheduledController,
    load_library,
)
from formularl.batch_env import OUTCOMES, BatchSpaEnv
from formularl.driving_env import SPA_OBSERVATION_FIELDS, SPA_PLAN_OBSERVATION_FIELDS
from formularl.limit_controller import LimitController
from formularl.spa_racing_plan import RacingPlan
from formularl.training import (
    _json_write,
    configure_torch,
    load_policy,
    make_model,
    make_vec_env,
    run_metadata,
    save_checkpoint,
)
from formularl.training_config import TrainingConfig

Array = np.ndarray
# Episode bookkeeping carries no driving information.
MASKED = [
    SPA_OBSERVATION_FIELDS.index(name) for name in ("lap_progress", "time_remaining")
]
STD_FLOOR = 0.02
# Errors that cost the same in the loss, in normalized steering and pedal units.
ACTION_SCALE = (0.02, 0.15)
# Hidden roads: share of cars with the planned grip everywhere, lowest grip of a whole
# road, slippery stretches per car with their lengths (m) and grip, share of them that
# the driver knows beforehand, distance (m) until it notices the others, and the error
# of the grip it believes.
PLANNED, POOREST, STRETCHES, STRETCH_M = 0.25, 0.74, 4, (60.0, 500.0)
STRETCH_GRIP, KNOWN, NOTICE_M = (0.75, 0.97), 0.6, (5.0, 40.0)
BELIEF_ERROR = (-0.06, 0.02)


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


class HiddenRoads:
    """A road for every car whose grip differs from the plan, and its driver's belief."""

    def __init__(self, env: BatchSpaEnv, library: tuple, seed: int):
        self.controller = ScheduledController(env.dynamics, env.plan, library)
        self.env, self.rng = env, np.random.default_rng(seed)
        size = STRETCHES, env.num_envs
        self.begin, self.length, self.factor, self.late = np.zeros((4, *size))
        self.known, self.error = np.zeros(size, dtype=bool), np.zeros(size[1])
        env.grip_at = self.grip

    def draw(self, cars: Array) -> None:
        """New roads for some cars, which start at a speed that their driver chose."""
        rng, size = self.rng, (STRETCHES, len(cars))
        usual = rng.random(len(cars)) < PLANNED
        poor = rng.uniform(POOREST, 1, len(cars)) * (rng.random(len(cars)) < 0.6)
        self.env.grip[cars] = np.where(usual | (poor == 0), 1.0, poor)
        self.begin[:, cars] = rng.uniform(0, self.env.track.length_m, size)
        self.length[:, cars] = rng.uniform(*STRETCH_M, size)
        there = (rng.random(size) < 0.6) & ~usual
        self.factor[:, cars] = np.where(there, rng.uniform(*STRETCH_GRIP, size), 1.0)
        self.known[:, cars] = rng.random(size) < KNOWN
        self.late[:, cars] = rng.uniform(*NOTICE_M, size) * ~self.known[:, cars]
        self.error[cars] = np.where(usual, 0.0, rng.uniform(*BELIEF_ERROR, len(cars)))
        self.expect()
        target = self.controller._target(self.env.point.station)[0][cars]
        target *= rng.uniform(0.75, 1.02, len(cars))
        speed = self.env.state[3, cars]
        self.env.state[3, cars] = np.maximum(np.minimum(speed, target), 10.0)

    def _within(self, station: Array, late: Array | float = 0.0) -> Array:
        length = self.env.track.length_m
        return np.mod(station - self.begin - late, length) < self.length

    def grip(self, station: Array) -> Array:
        return np.where(self._within(station), self.factor, 1.0).min(axis=0)

    def expect(self) -> None:
        """Tell the controller what the drivers believe about the road ahead."""
        station = self.env.point.station
        seen = self.known | self._within(station, self.late)
        shares = [
            np.where(seen & self._within(station + ahead, self.late), self.factor, 1.0)
            for ahead in NODE_M * np.arange(self.controller.nodes)
        ]
        shares = np.min(shares, axis=1).T * self.env.grip[:, None]
        shares = np.clip(shares + self.error[:, None], SHARES[0], 1.0)
        self.controller.expect(station, shares)
        self.controller.adopt(station)

    def observe(self) -> Array:
        self.expect()
        return self.controller.retarget(self.env.observe(), self.env.point)


class Fleet:
    """Cars on one or more circuits, each labelled by the controller for its plan."""

    def __init__(self, envs: list[BatchSpaEnv], roads: list[HiddenRoads] | None = None):
        self.envs, self.roads = envs, roads
        self.controllers = [
            road.controller if roads else LimitController(env.dynamics, env.plan)
            for env, road in zip(envs, roads or envs, strict=True)
        ]
        ends = np.cumsum([env.num_envs for env in envs])
        self.count = int(ends[-1])
        self.parts = [
            slice(end - env.num_envs, end) for env, end in zip(envs, ends, strict=True)
        ]

    def reset(self) -> np.ndarray:
        observations = [env.reset() for env in self.envs]
        for i, road in enumerate(self.roads or []):
            road.draw(np.arange(self.envs[i].num_envs))
            observations[i] = road.observe()
        return np.concatenate(observations)

    def labels(self) -> np.ndarray:
        return np.concatenate(
            [c.act(e.state, e.point) for c, e in zip(self.controllers, self.envs)]
        )

    def step(self, actions: np.ndarray):
        done, infos, observations = [], [], []
        for i, (env, part) in enumerate(zip(self.envs, self.parts, strict=True)):
            env.step_async(actions[part])
            observation, _, ended, info = env.step_wait()
            if self.roads:
                if ended.any():
                    self.roads[i].draw(np.flatnonzero(ended))
                observation = self.roads[i].observe()
            observations.append(observation)
            done.append(ended)
            infos += info
        return np.concatenate(observations), np.concatenate(done), infos


def _circuit_env(config: TrainingConfig, start_speed_max: float | None):
    env = make_vec_env(config).venv
    if start_speed_max is not None:
        env.start_speeds = (env.start_speeds[0], start_speed_max)
    return env


def _library(env: BatchSpaEnv, config: TrainingConfig) -> tuple:
    return load_library(Path(config.spa_plan_path), env.plan, env.dynamics)


def _serve(pipe, configs: list[TrainingConfig], start_speed_max, hidden) -> None:
    """Drive some circuits of a fleet in a process of their own."""
    torch.set_num_threads(1)
    envs = [_circuit_env(config, start_speed_max) for config in configs]
    roads = None
    if hidden:
        roads = [
            HiddenRoads(env, _library(env, config), config.seed)
            for env, config in zip(envs, configs, strict=True)
        ]
    fleet = Fleet(envs, roads)
    pipe.send([controller.fraction for controller in fleet.controllers])
    while (request := pipe.recv()) is not None:
        name, *arguments = request
        pipe.send(getattr(fleet, name)(*arguments))
    pipe.close()


class ParallelFleet:
    """A ``Fleet`` whose circuits are spread over processes. Cars keep their order."""

    def __init__(
        self, configs: list[TrainingConfig], start_speed_max, workers: int, hidden=False
    ):
        context = get_context("spawn")
        shares = np.array_split(np.arange(len(configs)), min(workers, len(configs)))
        ends = np.cumsum([sum(configs[i].n_envs for i in share) for share in shares])
        self.count = int(ends[-1])
        self.parts = [slice(a, b) for a, b in zip([0, *ends[:-1]], ends, strict=True)]
        self.pipes, self.workers = [], []
        for share in shares:
            here, there = context.Pipe()
            chosen = [configs[i] for i in share]
            worker = context.Process(
                target=_serve,
                args=(there, chosen, start_speed_max, hidden),
                daemon=True,
            )
            worker.start()
            there.close()
            self.pipes.append(here)
            self.workers.append(worker)
        self.fractions = [f for pipe in self.pipes for f in pipe.recv()]

    def _ask(self, name: str, *arguments) -> list:
        for pipe, *mine in zip(self.pipes, *arguments, strict=True):
            pipe.send((name, *mine))
        return [pipe.recv() for pipe in self.pipes]

    def reset(self) -> np.ndarray:
        return np.concatenate(self._ask("reset"))

    def labels(self) -> np.ndarray:
        return np.concatenate(self._ask("labels"))

    def step(self, actions: np.ndarray):
        replies = self._ask("step", [actions[part] for part in self.parts])
        observations, done, infos = zip(*replies, strict=True)
        infos = [info for part in infos for info in part]
        return np.concatenate(observations), np.concatenate(done), infos

    def close(self) -> None:
        for pipe, worker in zip(self.pipes, self.workers, strict=True):
            pipe.send(None)
            worker.join()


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
    workers: int = 6,
    hidden_grip: bool = False,
    start: Path | None = None,
) -> dict:
    """Fit the PPO actor and write a bundle usable for evaluation and fine-tuning.

    ``start_speed_max`` widens the starts away from the plan, so that the learner
    also sees cars that arrive at a corner too fast or far from the racing line.
    ``circuits`` adds geometry and plan files, each driven by ``config.n_envs`` cars.
    ``mirror`` also learns every decision reflected, since car and rules are symmetric
    but a circuit may have its tight corners on one side only.
    ``workers`` processes share the circuits.
    ``hidden_grip`` drives on roads that differ from the plan, see ``HiddenRoads``.
    ``start`` continues from the actor and normalization of another checkpoint.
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
    # Only for shapes and normalization. The fleet has its own environments.
    env = vector.venv
    assert isinstance(env, BatchSpaEnv)
    vector.norm_reward = False
    model = make_model(config, vector)
    policy = model.policy
    if start is not None:
        learned, normalization, _ = load_policy(start, device)
        policy.load_state_dict(learned.policy.state_dict())
        vector.obs_rms = normalization.obs_rms
        normalization.close()
    configs = [config] + [
        # Each circuit draws its own starts.
        replace(
            config,
            spa_geometry_path=track,
            spa_plan_path=plan,
            seed=config.seed + 1000 * number,
        )
        for number, (track, plan) in enumerate(circuits or [], start=1)
    ]
    if hidden_grip:
        # The workers cannot start processes of their own to solve missing libraries.
        for member in configs:
            _library(_circuit_env(member, None), member)
    fleet = ParallelFleet(configs, start_speed_max, workers, hidden_grip)
    rng = np.random.default_rng(config.seed)
    metadata["limit_imitation"] = {
        "teacher": "formularl.adaptive_driver.ScheduledController"
        if hidden_grip
        else "formularl.limit_controller.LimitController",
        "teacher_tyre_fraction": fleet.fractions[0],
        "circuits": [
            {
                "geometry": str(member.spa_geometry_path),
                "plan": RacingPlan.load(Path(member.spa_plan_path)).metadata[
                    "plan_sha256"
                ],
            }
            for member in configs
        ],
        "iterations": iterations,
        "steps": steps,
        "updates": updates,
        "batch_size": batch_size,
        "warmup": warmup,
        "start_speeds_mps": (
            env.start_speeds[0],
            start_speed_max or env.start_speeds[1],
        ),
        "mirror": mirror,
        "hidden_grip": hidden_grip,
        "start": start and str(start),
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
        if iteration < warmup and start is None:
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
    fleet.close()
    vector.close()
    return {"checkpoint": final, "history": history}
