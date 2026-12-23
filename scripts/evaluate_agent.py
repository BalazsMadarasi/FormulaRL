"""Evaluate a saved FormulaRL policy or baseline on fixed driving scenarios."""

import argparse
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import torch

from formularl.training_config import config_from_dict, load_config, transfer_plan
from formularl.training_eval import BASELINES, evaluate_policy, load_evaluation_protocol
from formularl.training_observability import operational_monitor
from scripts.benchmark_driving_env import peak_working_set_mib


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="Saved checkpoint directory")
    source.add_argument("--config", type=Path, help="TOML scenario for a baseline")
    parser.add_argument("--baseline", choices=BASELINES)
    parser.add_argument("--expert-settings", type=Path)
    parser.add_argument("--spa-plan", type=Path)
    parser.add_argument(
        "--transfer-plan",
        type=Path,
        help="Explicit frozen-line PPO evaluation profile override",
    )
    parser.add_argument("--spa-traction-reserve", action="store_true")
    parser.add_argument(
        "--smooth-preview",
        action="store_true",
        help="Average the numerical teacher's high-speed curvature preview",
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--split", choices=("development", "holdout"))
    parser.add_argument("--seeds", type=int, nargs="+", help="Override the seed split")
    parser.add_argument("--randomize", action=argparse.BooleanOptionalAction)
    parser.add_argument("--scenarios", type=Path, help="TOML evaluation protocol")
    parser.add_argument("--scenario", nargs="+", help="Named subset of the protocol")
    parser.add_argument(
        "--time-limit", type=float, help="Override episode horizon in seconds"
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.transfer_plan and (
        not args.checkpoint or args.baseline or not args.scenarios
    ):
        parser.error(
            "--transfer-plan requires --checkpoint and explicit --scenarios without --baseline"
        )
    if args.config is not None and args.baseline is None:
        parser.error("--config requires --baseline.")
    if args.scenarios is not None and any(
        option is not None for option in (args.split, args.seeds, args.randomize)
    ):
        parser.error("--scenarios replaces --split, --seeds and --randomize.")
    if args.scenario is not None and args.scenarios is None:
        parser.error("--scenario requires --scenarios.")
    if (args.expert_settings or args.spa_plan) and (
        args.config is None or args.baseline != "controller"
    ):
        parser.error(
            "Expert settings and plans require --config and --baseline controller."
        )
    if args.spa_plan and not args.expert_settings:
        parser.error("--spa-plan requires the matching --expert-settings.")
    if args.spa_traction_reserve and not args.spa_plan:
        parser.error("--spa-traction-reserve requires --spa-plan.")
    if args.smooth_preview and not args.spa_plan:
        parser.error(
            "--smooth-preview requires a numerical controller with --spa-plan."
        )

    split = args.split or "holdout"
    provenance = {"split": "custom" if args.seeds is not None else split}
    if args.checkpoint is not None:
        from formularl.training import read_checkpoint

        manifest = read_checkpoint(args.checkpoint)
        config = config_from_dict(manifest["config"])
        if config.spa_plan_path:
            provenance["racing_plan"] = str(Path(config.spa_plan_path).resolve())
            provenance["racing_plan_sha256"] = manifest["run_metadata"]["racing_plan"][
                "sha256"
            ]
        provenance.update(
            checkpoint=str(args.checkpoint.resolve()),
            checkpoint_timesteps=manifest["timesteps"],
            checkpoint_optimization_updates=manifest["optimization_updates"],
            model_sha256=sha256(
                (args.checkpoint / "model.zip").read_bytes()
            ).hexdigest(),
        )
    else:
        config = load_config(args.config)
        provenance["config"] = str(args.config.resolve())
    controller_options = None
    if args.expert_settings:
        from formularl.spa_controller import load_expert_settings

        if config.circuit != "spa":
            parser.error("--expert-settings requires a Spa config.")
        controller_options = load_expert_settings(args.expert_settings)
        provenance["expert_settings_sha256"] = sha256(
            args.expert_settings.read_bytes()
        ).hexdigest()
    if args.spa_plan:
        from formularl.spa_racing_plan import RacingPlan

        plan = RacingPlan.load(args.spa_plan)
        assert controller_options is not None
        controller_options["racing_plan"] = plan
        if args.smooth_preview:
            controller_options["smooth_preview"] = True
            provenance["smooth_preview"] = True
        if args.spa_traction_reserve:
            controller_options["traction_reserve"] = True
            provenance["spa_traction_reserve"] = True
        provenance["racing_plan"] = str(args.spa_plan.resolve())
        provenance["racing_plan_sha256"] = plan.metadata["plan_sha256"]
        provenance["estimated_flying_lap_time_s"] = plan.metadata["profile"][
            "estimated_lap_time_s"
        ]
    scenarios = None
    requested_horizon = args.time_limit
    seeds = args.seeds
    if args.scenarios is not None:
        protocol, horizon, scenarios = load_evaluation_protocol(args.scenarios)
        if args.scenario is not None:
            missing = set(args.scenario) - {scenario.name for scenario in scenarios}
            if missing:
                parser.error(f"Unknown scenario(s): {', '.join(sorted(missing))}")
            scenarios = tuple(case for case in scenarios if case.name in args.scenario)
        if requested_horizon is None:
            requested_horizon = horizon
        provenance.update(
            split=protocol,
            protocol_file=str(args.scenarios.resolve()),
            protocol_sha256=sha256(args.scenarios.read_bytes()).hexdigest(),
            protocol_time_limit_s=horizon,
        )
    elif seeds is None:
        seeds = config.holdout_seeds if split == "holdout" else config.evaluation_seeds
    config = replace(
        config,
        device=args.device,
        time_limit_s=config.time_limit_s
        if requested_horizon is None
        else requested_horizon,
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
                if normalization is not None:
                    provenance.update(
                        normalization_sha256=sha256(
                            (args.checkpoint / "normalization.pkl").read_bytes()
                        ).hexdigest(),
                        normalization_training=normalization.training,
                        normalization_rewards=normalization.norm_reward,
                        normalization_observation_count=float(
                            normalization.obs_rms.count
                        )
                        if normalization.norm_obs
                        else None,
                    )
                if args.transfer_plan:
                    config = transfer_plan(
                        config, args.transfer_plan, normalization, provenance
                    )
            with monitor.operation("evaluation"):
                result = evaluate_policy(
                    config,
                    model=model if args.baseline is None else None,
                    normalization=normalization,
                    baseline=args.baseline,
                    controller_options=controller_options,
                    seeds=seeds,
                    randomize=args.randomize,
                    scenarios=scenarios,
                    output_dir=output,
                    artifact_metadata=provenance,
                )
        finally:
            if normalization is not None:
                normalization.close()

    summary = result["summary"]
    if summary is not None:
        print(
            f"{result['policy']} on {result['circuit']}: "
            f"{summary['completions']}/{summary['episodes']} laps completed, "
            f"median progress {summary['median_progress_fraction']:.1%}, "
            f"mean return {summary['mean_return']:.2f}"
        )
    if (sections := result["section_summary"]) is not None:
        print(f"{sections['completions']}/{sections['episodes']} sections completed")
    if (peak := peak_working_set_mib()) is not None:
        print(f"Peak evaluator working set {peak:.1f} MiB")
    print(output / "evaluation.json")


if __name__ == "__main__":
    main()
