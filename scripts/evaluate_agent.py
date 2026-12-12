"""Evaluate a saved FormulaRL policy or baseline on fixed driving scenarios."""

import argparse
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import torch

from formularl.training_config import config_from_dict, load_config
from formularl.training_eval import BASELINES, evaluate_policy
from formularl.training_observability import operational_monitor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="Saved checkpoint directory")
    source.add_argument("--config", type=Path, help="TOML scenario for a baseline")
    parser.add_argument("--baseline", choices=BASELINES)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument(
        "--split", choices=("development", "holdout"), default="holdout"
    )
    parser.add_argument("--seeds", type=int, nargs="+", help="Override the seed split")
    parser.add_argument("--randomize", action=argparse.BooleanOptionalAction)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.config is not None and args.baseline is None:
        parser.error("--config requires --baseline.")

    provenance = {"split": "custom" if args.seeds is not None else args.split}
    if args.checkpoint is not None:
        from formularl.training import read_checkpoint

        manifest = read_checkpoint(args.checkpoint)
        config = config_from_dict(manifest["config"])
        provenance.update(
            checkpoint=str(args.checkpoint.resolve()),
            checkpoint_timesteps=manifest["timesteps"],
            checkpoint_optimization_updates=manifest["optimization_updates"],
        )
    else:
        config = load_config(args.config)
        provenance["config"] = str(args.config.resolve())
    config = replace(config, device=args.device)
    seeds = args.seeds
    if seeds is None:
        seeds = (
            config.holdout_seeds if args.split == "holdout" else config.evaluation_seeds
        )
    output = args.output_dir
    if output is None:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        name = f"{args.baseline or config.algorithm}-{timestamp}-{uuid4().hex[:8]}"
        output = Path("outputs/training/evaluation") / name

    model = normalization = None
    with operational_monitor(config.sentry) as monitor:
        if args.baseline in (None, "untrained"):
            torch.set_num_threads(config.torch_threads)
        try:
            if args.checkpoint is not None and args.baseline in (None, "untrained"):
                from formularl.training import load_policy

                with monitor.operation("checkpoint_load"):
                    model, normalization, _ = load_policy(
                        args.checkpoint, device=args.device
                    )
                provenance["checkpoint_load_device"] = str(model.device)
            with monitor.operation("evaluation"):
                result = evaluate_policy(
                    config,
                    model=model if args.baseline is None else None,
                    normalization=normalization,
                    baseline=args.baseline,
                    seeds=seeds,
                    randomize=args.randomize,
                    output_dir=output,
                    artifact_metadata=provenance,
                )
        finally:
            if normalization is not None:
                normalization.close()

    summary = result["summary"]
    print(
        f"{result['policy']} on {result['circuit']}: "
        f"{summary['completions']}/{summary['episodes']} completed, "
        f"median progress {summary['median_progress_fraction']:.1%}, "
        f"mean return {summary['mean_return']:.2f}"
    )
    print(output / "evaluation.json")


if __name__ == "__main__":
    main()
