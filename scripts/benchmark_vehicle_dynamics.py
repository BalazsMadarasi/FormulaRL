"""Time deterministic vehicle physics workloads in a single Python process."""

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import time
from collections.abc import Callable
from pathlib import Path

from formularl.vehicle_dynamics import (
    BicycleModel,
    Control,
    Method,
    VehicleParameters,
    VehicleState,
)

DT_S = 0.01
CONTROL_INTERVAL_S = 0.05
INTEGRATORS: tuple[Method, ...] = ("euler", "rk4")
INITIAL_STATE = VehicleState(u_mps=35.0)
SINGLE_ACTION = Control(throttle=0.65, steering_rad=0.022)


def cpu_name() -> str:
    if os.name == "nt":
        import winreg

        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    elif Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            name, _, value = line.partition(":")
            if name.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def rollout_controls(steps: int) -> tuple[Control, ...]:
    """Precompute a repeating acceleration, turn, coast and brake sequence."""
    controls = []
    for index in range(steps):
        phase = index * DT_S % 10.0
        throttle = 0.65 if phase < 4.0 else 0.0
        brake = 0.18 if phase >= 8.0 else 0.0
        steering = 0.018 * math.sin(phase * math.tau / 10.0)
        controls.append(
            Control(
                throttle=throttle,
                brake=brake,
                steering_rad=steering,
                drs_open=phase < 3.0,
            )
        )
    return tuple(controls)


def timed(
    workload: Callable[[], VehicleState], count: int, repeats: int
) -> tuple[dict[str, float], VehicleState]:
    """Time one warm process and reject nondeterministic outcomes."""
    samples = []
    expected = workload()
    for _ in range(repeats):
        started = time.perf_counter_ns()
        final = workload()
        elapsed = time.perf_counter_ns() - started
        if final != expected:
            raise RuntimeError("Identical benchmark inputs produced different states.")
        samples.append(elapsed / count / 1e3)
    median_us = statistics.median(samples)
    return {
        "median_us_per_step": median_us,
        "min_us_per_step": min(samples),
        "max_us_per_step": max(samples),
        "steps_per_wall_second": 1e6 / median_us,
        "sim_seconds_per_wall_second": DT_S * 1e6 / median_us,
    }, expected


def measure(
    model: BicycleModel,
    method: Method,
    diagnostics: bool,
    batch_steps: int,
    controls: tuple[Control, ...],
    repeats: int,
) -> dict:
    def single() -> VehicleState:
        for _ in range(batch_steps):
            result = model.step(
                INITIAL_STATE,
                SINGLE_ACTION,
                dt=DT_S,
                method=method,
                diagnostics=diagnostics,
            )
        if result.elapsed_s != DT_S:
            raise RuntimeError(
                f"Single-step workload could not advance: {result.status}"
            )
        return result.state

    def rollout() -> VehicleState:
        state = INITIAL_STATE
        for control in controls:
            result = model.step(
                state, control, dt=DT_S, method=method, diagnostics=diagnostics
            )
            if result.elapsed_s != DT_S:
                raise RuntimeError(f"Rollout could not advance: {result.status}")
            state = result.state
        return state

    latency, _ = timed(single, batch_steps, repeats)
    sustained, endpoint = timed(rollout, len(controls), repeats)
    # Physics-only cost on this process, excluding the environment and learner.
    steps_per_control = round(CONTROL_INTERVAL_S / DT_S)
    return {
        "integrator": method,
        "diagnostics": diagnostics,
        "isolated_step": latency,
        "sustained_rollout": sustained,
        "rollout_end_state": endpoint._asdict(),
        "wall_seconds_per_million_control_intervals": (
            steps_per_control * sustained["median_us_per_step"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/formula_vehicle.toml")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/vehicle_dynamics/benchmark.json"),
    )
    parser.add_argument("--single-steps", type=int, default=1500)
    parser.add_argument("--rollout-steps", type=int, default=10000)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.single_steps, args.rollout_steps, args.repeats) < 1:
        parser.error("Step counts and repeat count must be positive.")

    model = BicycleModel(VehicleParameters.load(args.config))
    controls = rollout_controls(args.rollout_steps)
    results = [
        measure(model, method, diagnostics, args.single_steps, controls, args.repeats)
        for method in INTEGRATORS
        for diagnostics in (False, True)
    ]
    diagnostic_cost = {}
    for without, with_ in zip(results[::2], results[1::2], strict=True):
        if without["rollout_end_state"] != with_["rollout_end_state"]:
            raise RuntimeError("Force diagnostics changed the simulation result.")
        diagnostic_cost[without["integrator"]] = {
            workload: with_[workload]["median_us_per_step"]
            - without[workload]["median_us_per_step"]
            for workload in ("isolated_step", "sustained_rollout")
        }
    report = {
        "hardware": {
            "cpu_name": cpu_name(),
            "logical_cpus": os.cpu_count(),
            "machine": platform.machine(),
        },
        "software": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
        },
        "configuration": {
            "parameter_file": str(args.config),
            "parameter_file_sha256": hashlib.sha256(
                args.config.read_bytes()
            ).hexdigest(),
            "physics_step_s": DT_S,
            "projected_control_interval_s": CONTROL_INTERVAL_S,
            "isolated_batch_steps": args.single_steps,
            "rollout_steps": len(controls),
            "rollout_duration_s": len(controls) * DT_S,
            "repeats_per_method_and_diagnostic_setting": args.repeats,
            "warmup_batches_per_setting": 1,
        },
        "results": results,
        "additional_diagnostic_us_per_step": diagnostic_cost,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for row in results:
        print(
            f"{row['integrator']} diagnostics={row['diagnostics']}  "
            f"{row['isolated_step']['median_us_per_step']:.2f} us isolated  "
            f"{row['sustained_rollout']['steps_per_wall_second']:.0f} steps/s rollout"
        )
    print(args.output)


if __name__ == "__main__":
    main()
