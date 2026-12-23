"""Plan, drive and learn Spa laps at the tyre limit of the simulated vehicle.

``plan`` optimizes and certifies a minimum-time line. ``evaluate`` drives it with
the limit controller in the scalar reference environment on a frozen protocol.
``distill`` fits a learned policy to the controller on the vectorized simulator.
Learned checkpoints are evaluated with ``scripts.evaluate_agent``.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from formularl.batch_env import BatchDynamics
from formularl.limit_controller import LimitController
from formularl.spa_minimum_time import MinimumTimeSettings, minimum_time_plan
from formularl.training_config import ROOT, load_config, make_driving_env
from formularl.training_eval import _episode, _summary, load_evaluation_protocol

DEFAULT_CONFIG = ROOT / "configs/training/spa_limit.toml"
_driver = None


def _start_worker(config, horizon, output):
    global _driver
    env = make_driving_env(replace(config, time_limit_s=horizon), evaluation=True)
    dynamics = BatchDynamics(env.track, env.parameters, env.road)
    _driver = env, LimitController(dynamics, env.racing_plan), config.gamma, output


def _drive(scenario):
    env, controller, gamma, output = _driver
    return _episode(
        env,
        lambda _, info: controller.action(info),
        scenario,
        output / f"seed_{scenario.seed}.csv",
        gamma,
        env.racing_plan,
    )


def evaluate(config, protocol_path, output, workers, reference=None):
    protocol, horizon, scenarios = load_evaluation_protocol(protocol_path)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Use a new empty evaluation directory: {output}")
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    with ProcessPoolExecutor(
        workers, initializer=_start_worker, initargs=(config, horizon, output)
    ) as pool:
        episodes = list(pool.map(_drive, scenarios))
    laps = [e for e in episodes if e["episode_kind"] == "full_lap"]
    sections = [e for e in episodes if e["episode_kind"] == "section"]
    paths = [Path(config.spa_plan_path), protocol_path] + [
        ROOT / f"formularl/{name}.py"
        for name in ("limit_controller", "batch_env", "driving_env", "vehicle_dynamics")
    ]
    result = {
        "policy": "limit-controller",
        "time_limit_s": horizon,
        "summary": _summary(laps) if laps else None,
        "section_summary": dict(Counter(e["outcome"] for e in sections)),
        "episodes": episodes,
        "provenance": {
            "split": protocol,
            "racing_plan": str(Path(config.spa_plan_path).resolve()),
            "sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in paths},
        },
    }
    (output / "evaluation.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    previous = {}
    if reference is not None:
        rows = json.loads(reference.read_text(encoding="utf-8"))["episodes"]
        previous = {(e["seed"], json.dumps(e["reset_options"])): e for e in rows}
    for e in episodes:
        time = e["lap_time_s"] or e["section_time_s"]
        text = f"{e['scenario']:32}{e['outcome']:18}"
        text += "" if time is None else f"{time:9.3f} s"
        old = previous.get((e["seed"], json.dumps(e["reset_options"])))
        old = old and (old["lap_time_s"] or old["section_time_s"])
        if time and old:
            text += f"  {time - old:+8.3f} s"
        print(f"{text}  clearance {e['min_boundary_clearance_m']:.2f} m")
    done = Counter(e["outcome"] for e in episodes)
    print(
        f"{done['lap_complete']}/{len(laps)} laps, "
        f"{done['section_complete']}/{len(sections)} sections completed"
    )
    if laps and result["summary"]["median_lap_time_s"]:
        print(f"Median lap {result['summary']['median_lap_time_s']:.3f} s")
    print(output / "evaluation.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--tyre-fraction", type=float, default=0.95)
    plan.add_argument("--iterations", type=int, default=MinimumTimeSettings.iterations)
    drive = commands.add_parser("evaluate")
    drive.add_argument("--scenarios", type=Path, required=True)
    drive.add_argument("--reference", type=Path, help="evaluation.json to compare")
    drive.add_argument("--workers", type=int, default=6)
    learn = commands.add_parser("distill")
    learn.add_argument("--iterations", type=int, default=60)
    learn.add_argument("--learning-rate", type=float, default=0.001)
    learn.add_argument("--n-envs", type=int)
    learn.add_argument("--device", choices=("cpu", "cuda", "auto"))
    for command in (plan, drive, learn):
        command.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--drs", action="store_true", help="Open the rear wing")
    for command in (drive, learn):
        command.add_argument("--spa-plan", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.drs:
        config = replace(config, drs=True)
    if args.command == "plan":
        with make_driving_env(
            replace(
                config, spa_plan_path=None, vec_env="dummy", plan_start_fraction=0.0
            )
        ) as env:
            result = minimum_time_plan(
                env.track,
                env.parameters,
                env.road,
                args.tyre_fraction,
                args.output_dir,
                settings=MinimumTimeSettings(iterations=args.iterations),
            )
        print(f"Certified flying lap {result.cumulative_time[-1]:.3f} s")
        return
    if args.spa_plan is not None:
        config = replace(config, spa_plan_path=str(args.spa_plan))
    if args.command == "evaluate":
        evaluate(config, args.scenarios, args.output_dir, args.workers, args.reference)
        return
    from formularl.limit_imitation import distill

    overrides = {"n_envs": args.n_envs, "device": args.device}
    config = replace(
        config,
        output_dir=str(args.output_dir),
        learning_rate=args.learning_rate,
        **{key: value for key, value in overrides.items() if value is not None},
    )
    result = distill(config, iterations=args.iterations)
    print(result["checkpoint"])


if __name__ == "__main__":
    main()
