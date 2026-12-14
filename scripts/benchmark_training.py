"""Measure bounded RL workloads in fresh processes on CPU and CUDA."""

import argparse
import ctypes
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from typing import Any

CASES = {
    "ppo-cpu-1-dummy": ("ppo", "cpu", 1, "dummy"),
    "ppo-cpu-2-dummy": ("ppo", "cpu", 2, "dummy"),
    "ppo-cpu-4-dummy": ("ppo", "cpu", 4, "dummy"),
    "ppo-cpu-2-subproc": ("ppo", "cpu", 2, "subproc"),
    "ppo-cpu-4-subproc": ("ppo", "cpu", 4, "subproc"),
    "ppo-cuda-1-dummy": ("ppo", "cuda", 1, "dummy"),
    "sac-cpu-1-dummy": ("sac", "cpu", 1, "dummy"),
    "sac-cuda-1-dummy": ("sac", "cuda", 1, "dummy"),
}
ROLLOUT_SIZE = 1024
OUTPUT = Path("outputs/training/benchmark.json")


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", "utf-8")
    temporary.replace(path)


def process_memory_mib(pid: int) -> tuple[float, float] | None:
    """Return current and peak resident memory for a live process."""
    if sys.platform == "linux":
        try:
            fields = {
                key: int(line.split()[1]) / 1024
                for line in Path(f"/proc/{pid}/status").read_text().splitlines()
                if (key := line.partition(":")[0]) in {"VmRSS", "VmHWM"}
            }
            return fields["VmRSS"], fields["VmHWM"]
        except (OSError, KeyError):
            return None
    if sys.platform != "win32":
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
    kernel.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
    psapi.GetProcessMemoryInfo.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(ProcessMemory),
        ctypes.c_uint32,
    )
    handle = kernel.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        result = ProcessMemory()
        result.size = ctypes.sizeof(result)
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(result), result.size):
            return result.working_set / 1024**2, result.peak_working_set / 1024**2
    finally:
        kernel.CloseHandle(handle)
    return None


def benchmark_case(case: str, timesteps: int, env_steps: int) -> dict[str, Any]:
    import numpy as np
    import stable_baselines3
    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import VecEnvWrapper

    from formularl.training import configure_torch, make_model, make_vec_env
    from formularl.training_config import PPOConfig, SACConfig, TrainingConfig
    from formularl.training_eval import evaluate_policy

    algorithm, device, n_envs, vector = CASES[case]
    if device == "cuda" and not torch.cuda.is_available():
        return {"case": case, "status": "cuda_unavailable"}

    class TimedEnv(VecEnvWrapper):
        step_wall_s = 0.0
        transitions = 0

        def reset(self):
            return self.venv.reset()

        def step_async(self, actions):
            started = perf_counter()
            self.venv.step_async(actions)
            self.step_wall_s += perf_counter() - started

        def step_wait(self):
            started = perf_counter()
            result = self.venv.step_wait()
            self.step_wall_s += perf_counter() - started
            self.transitions += self.num_envs
            return result

    class RolloutTimer(BaseCallback):
        wall_s = 0.0
        first_s: float | None = None

        def _on_rollout_start(self) -> None:
            self.started = perf_counter()

        def _on_step(self) -> bool:
            return True

        def _on_rollout_end(self) -> None:
            duration = perf_counter() - self.started
            if self.first_s is None:
                self.first_s = duration
            self.wall_s += duration

    config = replace(
        TrainingConfig(),
        algorithm=algorithm,
        timesteps=timesteps,
        device=device,
        n_envs=n_envs,
        vec_env=vector,
        torch_threads=1,
        ppo=PPOConfig(n_steps=ROLLOUT_SIZE // n_envs, batch_size=128, n_epochs=5),
        sac=SACConfig(buffer_size=10_000, learning_starts=256),
    )
    started = perf_counter()
    configure_torch(config)
    env = make_vec_env(config)
    try:

        def synchronize() -> None:
            if device == "cuda":
                torch.cuda.synchronize()

        env_init_s = perf_counter() - started
        rng = np.random.default_rng(config.seed)
        actions = rng.uniform(-1, 1, size=(env_steps // n_envs, n_envs, 2)).astype(
            np.float32
        )
        env.reset()
        started = perf_counter()
        for action in actions[: 128 // n_envs]:
            env.step(action)
        warmup_s = perf_counter() - started
        env.seed(config.seed)
        env.reset()
        started = perf_counter()
        for action in actions:
            env.step(action)
        bare_s = perf_counter() - started

        timed = TimedEnv(env)
        started = perf_counter()
        model = make_model(config, timed)
        synchronize()
        model_init_s = perf_counter() - started
        optimization_host_s = 0.0
        first_optimization_host_s = None
        train = model.train

        def timed_train(*args, **kwargs):
            nonlocal optimization_host_s, first_optimization_host_s
            start = perf_counter()
            train(*args, **kwargs)
            duration = perf_counter() - start
            if first_optimization_host_s is None:
                first_optimization_host_s = duration
            optimization_host_s += duration

        model.train = timed_train
        rollouts = RolloutTimer()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        model.learn(timesteps, callback=rollouts)
        synchronize()
        training_s = perf_counter() - started
        gpu_memory = (
            {
                "allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
                "reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
            }
            if device == "cuda"
            else None
        )
        started = perf_counter()
        evaluation = evaluate_policy(config, model=model, seeds=(701, 702, 703))
        synchronize()
        evaluation_s = perf_counter() - started
        processes = [os.getpid(), *(p.pid for p in getattr(env, "processes", ()))]
        memory = [process_memory_mib(pid) for pid in processes]
        updates = model._n_updates
        return {
            "case": case,
            "status": "ok",
            "algorithm": algorithm,
            "device": device,
            "n_envs": n_envs,
            "vec_env": vector,
            "config": asdict(config),
            "software": {
                "python": platform.python_version(),
                "sb3": stable_baselines3.__version__,
                "torch": torch.__version__,
            },
            "cpu": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
            "torch_threads": torch.get_num_threads(),
            "env_init_s": env_init_s,
            "model_init_s": model_init_s,
            "bare_warmup_steps": 128,
            "bare_warmup_s": warmup_s,
            "bare_environment_steps": env_steps,
            "bare_environment_steps_per_s": env_steps / bare_s,
            "training_wall_s": training_s,
            "actual_training_timesteps": model.num_timesteps,
            "training_timesteps_per_s": model.num_timesteps / training_s,
            "training_environment_step_s": timed.step_wall_s,
            "training_environment_steps_per_s": timed.transitions / timed.step_wall_s,
            "rollout_collection_s": rollouts.wall_s,
            "first_rollout_s": rollouts.first_s,
            "collection_minus_environment_s": rollouts.wall_s - timed.step_wall_s,
            "optimization_host_s": optimization_host_s,
            "first_optimization_host_s": first_optimization_host_s,
            "sb3_n_updates": updates,
            "optimization_minibatches": (
                updates * ROLLOUT_SIZE // config.ppo.batch_size
                if algorithm == "ppo"
                else updates
            ),
            "evaluation_episodes": 3,
            "evaluation_steps": sum(row["steps"] for row in evaluation["episodes"]),
            "evaluation_s": evaluation_s,
            "processes": len(processes),
            "resident_mib_after_evaluation": (
                sum(pair[0] for pair in memory) if None not in memory else None
            ),
            "sum_process_resident_peaks_mib": (
                sum(pair[1] for pair in memory) if None not in memory else None
            ),
            "torch_cuda_allocator_peak_mib": gpu_memory,
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--timesteps", type=int, default=4096)
    parser.add_argument("--env-steps", type=int, default=1024)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.timesteps <= 256 or args.timesteps % ROLLOUT_SIZE:
        parser.error(f"--timesteps must be a positive multiple of {ROLLOUT_SIZE}.")
    if args.env_steps < 128 or args.env_steps % 4:
        parser.error("--env-steps must be a multiple of four and at least 128.")
    if args.worker:
        write_json(
            args.output, benchmark_case(args.worker, args.timesteps, args.env_steps)
        )
        return

    results = {"requested_timesteps": args.timesteps, "runs": []}
    for case in args.cases:
        path = args.output.with_name(f"{args.output.stem}-{case}.json")
        started = perf_counter()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.benchmark_training",
                "--worker",
                case,
                "--output",
                str(path),
                "--timesteps",
                str(args.timesteps),
                "--env-steps",
                str(args.env_steps),
            ],
            check=True,
        )
        row = json.loads(path.read_text(encoding="utf-8"))
        row["whole_child_process_s"] = perf_counter() - started
        results["runs"].append(row)
        write_json(args.output, results)
        print(case, row.get("training_timesteps_per_s", row["status"]), flush=True)


if __name__ == "__main__":
    main()
