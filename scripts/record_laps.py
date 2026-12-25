"""Record one flying lap per driver on circuits of ``configs/circuits.toml``.

Laps start on the racing plan at the timing line and go to ``outputs/laps``, where
``scripts.export_viewer`` finds them. The scalar reference simulator drives them.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

from formularl.circuits import (
    flying_start,
    load_circuit,
    load_drivers,
    make_env,
    make_policy,
)


def record(job) -> str:
    import torch

    from formularl.training_eval import EvaluationScenario, _episode

    torch.set_num_threads(1)
    circuit, driver = load_circuit(job[0]), load_drivers()[job[1]]
    output = circuit.recorded / driver.id
    output.mkdir(parents=True, exist_ok=True)
    (circuit.recorded / ".gitignore").write_text("*\n", encoding="utf-8")
    with make_env(circuit) as env:
        policy = make_policy(driver, circuit, env)
        scenario = EvaluationScenario(
            "flying-lap", 0, flying_start(env, circuit.start_m)
        )
        episode = _episode(
            env, policy, scenario, output / "lap.csv", 1.0, env.racing_plan
        )
    result = {
        "driver": driver.id,
        "checkpoint": driver.checkpoint and driver.checkpoint.as_posix(),
        "episodes": [episode],
        "provenance": {"racing_plan": str(circuit.plan)},
        "driven_plan": str((driver.adaptive and circuit.fast_plan) or circuit.plan),
    }
    (output / "evaluation.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return (
        f"{circuit.name}, {driver.name}: {episode['outcome']} {episode['lap_time_s']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("circuits", nargs="+", help="Registry keys")
    parser.add_argument(
        "--driver",
        action="append",
        help="Default: every driver that supports the circuit",
    )
    args = parser.parse_args()
    drivers = load_drivers()
    if unknown := set(args.driver or ()) - drivers.keys():
        parser.error(f"unknown drivers {sorted(unknown)}, listed: {', '.join(drivers)}")
    jobs = [
        (circuit, driver)
        for circuit in args.circuits
        for driver in args.driver or drivers
        if drivers[driver].drives(load_circuit(circuit))
    ]
    if not jobs:
        parser.error("no chosen driver supports these circuits")
    with ProcessPoolExecutor(min(4, len(jobs))) as pool:
        for line in pool.map(record, jobs):
            print(line)


if __name__ == "__main__":
    main()
