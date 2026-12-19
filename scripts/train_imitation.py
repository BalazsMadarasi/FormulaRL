"""Fit a supervised Spa PPO actor from expert or corrective demonstrations."""

import argparse
from dataclasses import replace
from pathlib import Path

from formularl.imitation import fit_actor
from formularl.training_config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/training/spa_initial.toml")
    )
    parser.add_argument(
        "--spa-plan", type=Path, help="Enable spa-plan-v1 with this frozen plan."
    )
    parser.add_argument(
        "--experimental-teacher",
        action="store_true",
        help="Explicitly fit datasets from an unqualified experimental teacher.",
    )
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--seed", type=int, default=1171)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--initialize-actor", type=Path)
    parser.add_argument("--corrective-weight", type=float, default=1)
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument(
        "--steering-sequence-weight",
        type=float,
        default=0.0,
        help="Match expert steering second differences on consecutive fast straight decisions.",
    )
    parser.add_argument(
        "--retain-parent-fraction",
        type=float,
        default=0.0,
        help=(
            "Blend initialized actor actions into earlier training labels. "
            "The final corrective dataset and validation labels keep their original targets."
        ),
    )
    parser.add_argument(
        "--recovery-normalization",
        action="store_true",
        help="Fit statistics on all training sets with variance floors for recovery states.",
    )
    args = parser.parse_args()
    config = replace(
        load_config(args.config),
        output_dir=args.output_dir,
        device=args.device,
        seed=args.seed,
        deterministic=True,
    )
    if args.spa_plan is not None:
        config = replace(config, spa_plan_path=str(args.spa_plan))
    result = fit_actor(
        config,
        args.data,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        initialize_actor=args.initialize_actor,
        corrective_weight=args.corrective_weight,
        recovery_normalization=args.recovery_normalization,
        checkpoint_every=args.checkpoint_every,
        retain_parent_fraction=args.retain_parent_fraction,
        steering_sequence_weight=args.steering_sequence_weight,
        experimental_teacher=args.experimental_teacher,
    )
    print(
        f"Best validation actor {Path(config.output_dir) / result['best_checkpoint']}"
    )


if __name__ == "__main__":
    main()
