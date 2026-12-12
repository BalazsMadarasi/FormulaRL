"""Measure CPU throughput for sustained public driving episodes."""

import argparse
import ctypes
import json
import os
import platform
from collections.abc import Callable
from pathlib import Path
from statistics import median
from time import perf_counter

import gymnasium
import numpy as np

from formularl.driving_env import CONTROL_DT_S, PHYSICS_DT_S, FormulaDrivingEnv
from formularl.track_controller import TrackController

OUTPUT = Path("outputs/environment/benchmark.json")
PREVIOUS_PHYSICS_SUBSTEPS_PER_S = 3329


def peak_working_set_mib() -> float | None:
    if platform.system() != "Windows":
        return None

    class ProcessMemory(ctypes.Structure):
        _fields_ = [
            ("size", ctypes.c_uint32),
            ("page_fault_count", ctypes.c_uint32),
            ("peak_working_set", ctypes.c_size_t),
            ("working_set", ctypes.c_size_t),
            ("peak_paged_pool", ctypes.c_size_t),
            ("paged_pool", ctypes.c_size_t),
            ("peak_nonpaged_pool", ctypes.c_size_t),
            ("nonpaged_pool", ctypes.c_size_t),
            ("pagefile", ctypes.c_size_t),
            ("peak_pagefile", ctypes.c_size_t),
        ]

    kernel, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(ProcessMemory),
        ctypes.c_uint32,
    )
    result = ProcessMemory()
    result.size = ctypes.sizeof(result)
    if psapi.GetProcessMemoryInfo(
        kernel.GetCurrentProcess(), ctypes.byref(result), result.size
    ):
        return result.peak_working_set / 1024**2
    return None


def microbenchmark(
    operation: Callable[[int], object], calls: int, repeats: int
) -> dict:
    for i in range(256):
        operation(i)
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        for i in range(calls):
            operation(i)
        samples.append((perf_counter() - start) * 1e6 / calls)
    return {"median_us": median(samples), "all_us": samples, "calls_per_repeat": calls}


def benchmark(episodes: int, repeats: int) -> dict:
    env = FormulaDrivingEnv()
    track = env.track
    controller = TrackController(track, env.parameters, env.road)
    _, info = env.reset(seed=1171)
    initial_state = info["state"]
    actions, contexts, physics_controls = [], [], []
    while True:
        contexts.append(info)
        action = controller.action(info)
        actions.append(action)
        _, _, end, cutoff, info = env.step(action)
        physics_controls.extend([env.control_for(action)] * info["physics_substeps"])
        if end or cutoff:
            break
    if info["outcome"] != "lap_complete":
        raise RuntimeError(f"Benchmark warmup did not complete: {info['outcome']}")
    expected_state = info["state"]

    results = {}
    for run_controller in (False, True):
        repetitions = []
        for _ in range(repeats):
            env_steps = substeps = 0
            start = perf_counter()
            for _ in range(episodes):
                _, info = env.reset(seed=1171)
                for recorded in actions:
                    action = controller.action(info) if run_controller else recorded
                    _, _, end, cutoff, info = env.step(action)
                    env_steps += 1
                    substeps += info["physics_substeps"]
                    if end or cutoff:
                        break
                if info["outcome"] != "lap_complete":
                    raise RuntimeError(
                        f"Sustained episode did not complete: {info['outcome']}"
                    )
            wall = perf_counter() - start
            repetitions.append(
                {
                    "wall_s": wall,
                    "completed_episodes": episodes,
                    "environment_steps": env_steps,
                    "physics_substeps": substeps,
                    "environment_steps_per_s": env_steps / wall,
                    "physics_substeps_per_s": substeps / wall,
                }
            )
        median_env = median(r["environment_steps_per_s"] for r in repetitions)
        median_physics = median(r["physics_substeps_per_s"] for r in repetitions)
        results[
            "controller_and_env" if run_controller else "replayed_actions_and_env"
        ] = {
            "runs": repetitions,
            "median_environment_steps_per_s": median_env,
            "median_physics_substeps_per_s": median_physics,
            "fraction_of_previous_physics_only_rate": median_physics
            / PREVIOUS_PHYSICS_SUBSTEPS_PER_S,
        }

    physics_rates = []
    for _ in range(repeats):
        start = perf_counter()
        for _ in range(episodes):
            state = initial_state
            for control in physics_controls:
                state = env.model.step(
                    state, control, env.road, dt=PHYSICS_DT_S, diagnostics=True
                ).state
            if state != expected_state:
                raise RuntimeError(
                    "The physics-only replay did not match the environment endpoint."
                )
        physics_rates.append(
            episodes * len(physics_controls) / (perf_counter() - start)
        )

    stations = tuple(
        float(s) for s in np.linspace(0, track.length_m, 256, endpoint=False)
    )
    poses = []
    for s in stations:
        f = track.frame(s)
        poses.append((*f.offset_xy(0.5), f.heading_rad, s - 0.3))

    def local_projection(i: int):
        x, y, heading, previous = poses[i % len(poses)]
        return track.project(
            x, y, heading, previous_station_m=previous, max_station_change_m=0.6
        )

    if not all(local_projection(i).valid for i in range(len(poses))):
        raise RuntimeError("The projection microbenchmark contains an invalid pose.")
    measurements = {
        label: microbenchmark(operation, 20000, repeats)
        for label, operation in (
            ("track_frame", lambda i: track.frame(stations[i % len(stations)])),
            ("local_projection", local_projection),
            ("observation", lambda _: env._observation()),
            (
                "reward_components",
                lambda _: env._reward_components(1.0, CONTROL_DT_S, False),
            ),
            (
                "controller_action",
                lambda i: controller.action(contexts[i % len(contexts)]),
            ),
        )
    }
    env.close()
    return {
        "hardware": {
            "machine": platform.machine(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "platform": platform.platform(),
        },
        "software": {
            "python": platform.python_version(),
            "gymnasium": gymnasium.__version__,
            "numpy": np.__version__,
        },
        "physics_dt_s": PHYSICS_DT_S,
        "control_interval_s": CONTROL_DT_S,
        "previous_physics_only_substeps_per_s": PREVIOUS_PHYSICS_SUBSTEPS_PER_S,
        "episodes_per_repeat": episodes,
        "repeats": repeats,
        "sustained": results,
        "same_trace_physics_only": {
            "all_substeps_per_s": physics_rates,
            "median_substeps_per_s": median(physics_rates),
            "endpoint_matches": True,
        },
        "microbenchmarks": measurements,
        "peak_process_working_set_mib": peak_working_set_mib(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.episodes < 1 or args.repeats < 1:
        parser.error("Use positive episode and repeat counts.")
    result = benchmark(args.episodes, args.repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for mode, timing in result["sustained"].items():
        print(
            f"{mode}: {timing['median_environment_steps_per_s']:.0f} env steps/s, "
            f"{timing['median_physics_substeps_per_s']:.0f} physics substeps/s"
        )
    print(args.output)


if __name__ == "__main__":
    main()
