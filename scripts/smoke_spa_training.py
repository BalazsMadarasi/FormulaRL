"""Verify PPO and SAC can act on Spa through the training pipeline without learning."""

import argparse
import json
from dataclasses import replace
from multiprocessing import freeze_support
from pathlib import Path

import numpy as np

from formularl.training import (
    configure_torch,
    load_policy,
    make_model,
    make_vec_env,
)
from formularl.training_config import TrainingConfig, config_from_dict, make_driving_env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/spa_simulation/training_smoke.json"),
    )
    args = parser.parse_args()
    base = TrainingConfig(
        circuit="spa",
        spa_geometry_path=None if args.geometry is None else str(args.geometry),
        n_envs=args.n_envs,
        vec_env="dummy" if args.n_envs == 1 else "subproc",
    )
    result = {}
    for algorithm in ("ppo", "sac"):
        config = replace(base, algorithm=algorithm)
        configure_torch(config)
        vector = make_vec_env(config)
        try:
            policy = make_model(config, vector)
            observation = vector.reset()
            shape = list(observation.shape)
            for _ in range(8):
                actions, _ = policy.predict(observation, deterministic=True)
                observation, reward, _, _ = vector.step(actions)
                if not np.isfinite(observation).all() or not np.isfinite(reward).all():
                    raise RuntimeError(f"Nonfinite {algorithm.upper()} transition.")
            result[algorithm] = {
                "observation_shape": shape,
                "forward_steps_per_worker": 8,
                "optimization_updates": policy._n_updates,
                "training_timesteps": policy.num_timesteps,
            }
        finally:
            vector.close()
    result["legacy_checkpoints"] = []
    for checkpoint in args.checkpoint:
        policy, normalization, manifest = load_policy(checkpoint)
        try:
            config = config_from_dict(manifest["config"])
            with make_driving_env(config, evaluation=True) as env:
                observation, _ = env.reset(seed=config.seed)
                if normalization is not None and normalization.norm_obs:
                    observation = normalization.normalize_obs(observation)
                action, _ = policy.predict(observation, deterministic=True)
                _, reward, _, _, _ = env.step(action)
                result["legacy_checkpoints"].append(
                    {
                        "path": checkpoint.as_posix(),
                        "algorithm": config.algorithm,
                        "observation_schema": env.observation_schema,
                        "reward_on_first_step": reward,
                    }
                )
        finally:
            if normalization is not None:
                normalization.close()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    freeze_support()
    main()
