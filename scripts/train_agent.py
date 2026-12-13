"""Train or resume a FormulaRL PPO or SAC policy."""

import argparse
from dataclasses import replace
from multiprocessing import freeze_support
from pathlib import Path

from formularl.training import read_checkpoint, train
from formularl.training_config import TrainingConfig, config_from_dict, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--algorithm", choices=("ppo", "sac"))
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"))
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--timesteps",
        type=int,
        help="Cumulative target, including steps in a resumed checkpoint.",
    )
    parser.add_argument("--n-envs", type=int)
    parser.add_argument("--vec-env", choices=("dummy", "subproc"))
    parser.add_argument("--circuit", choices=("circle", "representative", "spa"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path, help="Resume a training checkpoint.")
    source.add_argument(
        "--initialize-actor",
        type=Path,
        help="Seed a fresh PPO run from a normalized PPO actor.",
    )
    parser.add_argument("--output-dir")
    parser.add_argument("--sentry", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args()
    try:
        if args.config:
            config = load_config(args.config)
        elif args.resume:
            manifest = read_checkpoint(args.resume)
            config = config_from_dict(manifest["config"])
            config = replace(
                config, output_dir=f"{config.output_dir}-resume-{manifest['timesteps']}"
            )
        else:
            config = TrainingConfig(circuit=args.circuit or "circle")
        overrides = {
            key: value
            for key, value in vars(args).items()
            if key not in {"config", "resume", "initialize_actor"} and value is not None
        }
        config = replace(config, **overrides)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))

    result = train(config, resume=args.resume, initialize_actor=args.initialize_actor)
    print(
        f"Finished at {result['timesteps']:,} steps and {result['optimization_updates']:,} updates. "
        f"Final checkpoint: {Path(config.output_dir) / result['final_checkpoint']}",
        flush=True,
    )


if __name__ == "__main__":
    freeze_support()
    main()
