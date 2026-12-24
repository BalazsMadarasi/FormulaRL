"""Drive many random starts at once in the vectorized simulator, on any circuit.

The driver is a checkpoint, or the numerical controller with the vehicle and settings
of that checkpoint. ``--geometry`` and ``--spa-plan`` move it to another circuit.
Equal seeds give every driver the same starts. This measures robustness and transfer.
Qualification uses the scalar simulator through ``scripts.evaluate_agent``.
"""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from formularl.batch_env import BatchSpaEnv
from formularl.limit_controller import LimitController
from formularl.training import load_policy, read_checkpoint
from formularl.training_config import config_from_dict


def drive(env: BatchSpaEnv, policy, seed: int) -> dict:
    """Outcome of the first episode of every car."""
    env.seed(seed)
    observation = env.reset()
    count = env.num_envs
    start, done = env.start.copy(), np.zeros(count, dtype=bool)
    outcomes, times = [""] * count, np.full(count, np.nan)
    while not done.all():
        env.step_async(policy(env, observation))
        observation, _, ended, infos = env.step_wait()
        for i in np.flatnonzero(ended & ~done):
            outcomes[i] = infos[i]["outcome"]
            times[i] = infos[i]["finish_time_s"] or np.nan
        done |= ended
    finished = np.array([outcome.endswith("complete") for outcome in outcomes])
    return {
        "starts": count,
        "completed": int(finished.sum()),
        "outcomes": dict(Counter(outcomes)),
        "median_time_s": float(np.median(times[finished])) if finished.any() else None,
        "failed_start_stations_m": np.round(start[~finished], 1).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--controller", action="store_true", help="Drive the numerical controller"
    )
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--spa-plan", type=Path)
    parser.add_argument("--sections", type=int, default=2048)
    parser.add_argument("--section-length", type=float, default=500.0)
    parser.add_argument("--laps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--kerb-grip", type=float, help="Relative to asphalt")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.geometry is None) != (args.spa_plan is None):
        parser.error("--geometry and --spa-plan belong together")
    config = replace(
        config_from_dict(read_checkpoint(args.checkpoint)["config"]), device="cpu"
    )
    if args.geometry is not None:
        config = replace(
            config,
            spa_geometry_path=str(args.geometry),
            spa_plan_path=str(args.spa_plan),
        )
    if args.controller:
        driver = {}

        def policy(env, observation):
            if env not in driver:
                driver[env] = LimitController(env.dynamics, env.plan)
            return driver[env].act(env.state, env.point)
    else:
        model, normalizer = load_policy(args.checkpoint, device="cpu")[:2]

        def policy(env, observation):
            normal = normalizer.normalize_obs(observation)
            return model.predict(normal, deterministic=True)[0]

    torch.set_num_threads(2)
    report = {
        "checkpoint": args.checkpoint.as_posix(),
        "driver": "controller" if args.controller else "policy",
        "seed": args.seed,
        "kerb_grip": args.kerb_grip,
    }
    for kind, count, length in (
        ("sections", args.sections, args.section_length),
        ("laps", args.laps, None),
    ):
        if not count:
            continue
        env = BatchSpaEnv.from_config(
            replace(
                config,
                # Clear of the seeds reserved for validation. ``drive`` sets the starts.
                seed=500_000_000,
                n_envs=count,
                section_length_m=length,
                ppo=replace(config.ppo, batch_size=count),
            )
        )
        if args.kerb_grip is not None:
            env.track.kerb_grip = args.kerb_grip
        report["geometry_sha256"] = env.track.geometry_sha256
        report["plan_sha256"] = env.plan.metadata["plan_sha256"]
        report[kind] = drive(env, policy, args.seed)
        print(kind, {k: v for k, v in report[kind].items() if "stations" not in k})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
