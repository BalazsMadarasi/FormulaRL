"""Fit and certify numerical racing plans on the frozen Spa simulation surface."""

import argparse
import tomllib
from pathlib import Path

from formularl.spa_controller import load_expert_settings
from formularl.spa_racing_line import Footprint
from formularl.spa_racing_plan import PlannerSettings, optimize_plans, reprofile_plans
from formularl.training_config import load_config, make_driving_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--expert-settings", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--planner-settings", type=Path)
    mode.add_argument("--source-plan", type=Path)
    parser.add_argument(
        "--pace-ceilings-kmh",
        nargs="+",
        help="Fixed-line profiles such as 280 300 unpaced",
    )
    parser.add_argument("--curvature-iterations", type=int)
    parser.add_argument("--time-trials", type=int)
    parser.add_argument(
        "--braking-mps2",
        type=float,
        help="Override the deceleration pacing limit for fixed-line profiles",
    )
    parser.add_argument(
        "--acceleration-mps2", type=float, help="Fixed-line acceleration ceiling"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.acceleration_mps2 is not None and (
        not args.source_plan or args.braking_mps2 is not None
    ):
        parser.error(
            "Acceleration experiments require a frozen line and unchanged braking"
        )
    config = load_config(args.config)
    if config.circuit != "spa":
        parser.error("Spa racing plans require a Spa config")
    if args.source_plan:
        if (
            not args.pace_ceilings_kmh
            or args.curvature_iterations is not None
            or args.time_trials is not None
        ):
            parser.error(
                "--source-plan requires --pace-ceilings-kmh and uses the frozen geometry"
            )
        try:
            ceilings = [
                None if value == "unpaced" else float(value)
                for value in args.pace_ceilings_kmh
            ]
        except ValueError:
            parser.error("--pace-ceilings-kmh requires numbers in km/h or 'unpaced'")
    elif args.pace_ceilings_kmh or args.braking_mps2 is not None:
        parser.error("--pace-ceilings-kmh and --braking-mps2 require --source-plan")
    expert = load_expert_settings(args.expert_settings)
    with make_driving_env(config) as env:
        if args.source_plan:
            report = reprofile_plans(
                env.track,
                env.parameters,
                env.road,
                expert["limits"],
                args.source_plan,
                ceilings,
                args.output_dir,
                braking_mps2=args.braking_mps2,
                acceleration_mps2=args.acceleration_mps2,
            )
        else:
            with args.planner_settings.open("rb") as stream:
                values = tomllib.load(stream)
            settings = values.get("planner", {})
            for key in ("curvature_iterations", "time_trials"):
                if (value := getattr(args, key)) is not None:
                    settings[key] = value
            report = optimize_plans(
                env.track,
                env.parameters,
                env.road,
                expert["limits"],
                expert["speed_ceiling_mps"],
                PlannerSettings(**settings),
                Footprint(**values.get("footprint", {})),
                args.output_dir,
            )
    for name, result in report["plans"].items():
        print(f"{name}: {result['profile']['estimated_lap_time_s']:.3f} s predicted")
    print(args.output_dir / "optimization-report.json")


if __name__ == "__main__":
    main()
