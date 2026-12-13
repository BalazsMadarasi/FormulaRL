"""Measure the original FormulaRL reward under candidate training discounts."""

import argparse
import json
from collections import defaultdict
from collections.abc import Callable
from math import fsum, pi
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from formularl.analytical_track import AnalyticalTrack, DrivingTrack
from formularl.driving_env import CONTROL_DT_S, FormulaDrivingEnv
from formularl.track_controller import TrackController

GAMMAS = (0.99, 0.995, 0.999, 1.0)
SEED = 1171
OUTPUT = Path("outputs/training/reward_probes.json")
Action = Callable[[dict[str, Any]], NDArray[np.float32]]


def discount(values: list[float], gamma: float) -> float:
    return fsum(gamma**step * value for step, value in enumerate(values))


def episode(
    env: FormulaDrivingEnv, action: Action, **reset_options: float
) -> dict[str, Any]:
    _, info = env.reset(seed=SEED, options=reset_options)
    rewards = []
    components: dict[str, list[float]] = defaultdict(list)
    peak_progress_m = 0.0
    while True:
        _, reward, terminated, truncated, info = env.step(action(info))
        rewards.append(reward)
        for name, value in info["reward_components"].items():
            components[name].append(value)
        peak_progress_m = max(peak_progress_m, info["progress_m"])
        if terminated or truncated:
            break
    result = {
        "reset_options": reset_options,
        "time_limit_s": env.time_limit_s,
        "outcome": info["outcome"],
        "physics_status": info["physics_status"],
        "steps": len(rewards),
        "elapsed_s": info["elapsed_s"],
        "lap_time_s": info["lap_time_s"],
        "progress_m": info["progress_m"],
        "progress_fraction": info["progress_m"] / env.track.length_m,
        "peak_progress_m": peak_progress_m,
        "returns": {
            str(gamma): {
                "total": discount(rewards, gamma),
                **{
                    name: discount(values, gamma) for name, values in components.items()
                },
            }
            for gamma in GAMMAS
        },
    }
    if info["section_time_s"] is not None:
        result["section_time_s"] = info["section_time_s"]
    return result


def projection_probe(track: DrivingTrack) -> dict[str, Any]:
    # This is a geometric test on prescribed poses, independent of the vehicle.
    previous = -1.0
    deltas = []
    for _ in range(100):
        for station in (0.5, 1.5, 0.5, -1.0):
            frame = track.frame(station)
            projected = track.project(
                *frame.offset_xy(0.7),
                frame.heading_rad,
                previous_station_m=previous,
                max_station_change_m=2.0,
            ).position
            if projected is None:
                raise RuntimeError("The continuity-constrained seam projection failed.")
            deltas.append(projected.unwrapped_station_m - previous)
            previous = projected.unwrapped_station_m
    distant = track.frame(100.0)
    remote = track.project(
        distant.x_m,
        distant.y_m,
        distant.heading_rad,
        previous_station_m=previous,
        max_station_change_m=2.0,
    )
    if remote.valid or abs(fsum(deltas)) > 1e-7:
        raise RuntimeError("The projection admitted a distant jump or false progress.")
    return {
        "oscillations": 100,
        "net_signed_progress_m": fsum(deltas),
        "distant_projection_status": remote.status,
        "discounted_station_deltas_m": {
            str(gamma): discount(deltas, gamma) for gamma in GAMMAS
        },
        "interpretation": "Prescribed geometric poses only; no vehicle reward sampled.",
    }


def constant(steering: float, pedal: float) -> Action:
    action = np.array([steering, pedal], dtype=np.float32)
    return lambda _: action


def track_probes(track: AnalyticalTrack, time_limit_s: float) -> dict[str, Any]:
    with FormulaDrivingEnv(track, time_limit_s=time_limit_s) as env:
        controller = TrackController(track, env.parameters, env.road)
        slow = TrackController(track, env.parameters, env.road)
        slow.target_speeds_mps.fill(10.0)
        steer_away = constant(-1.0, 0.0)

        def late_failure(tracking: Action, field: str, threshold: float) -> Action:
            failing = False

            def policy(info: dict[str, Any]) -> NDArray[np.float32]:
                nonlocal failing
                failing = failing or info[field] >= threshold
                return steer_away(info) if failing else tracking(info)

            return policy

        rows = {
            "controller": episode(env, controller.action),
            "slow_controller_10_mps": episode(env, slow.action),
            "brake_from_default": episode(env, constant(0.0, -1.0)),
            "immediate_low_speed_exit": episode(
                env, constant(0.0, -1.0), speed_mps=8.05
            ),
            "near_boundary_off_track": episode(
                env,
                constant(0.0, 0.0),
                lateral_offset_m=track.width_m / 2 - 0.05,
                heading_error_rad=0.30,
            ),
            "off_track_after_80_percent_progress": episode(
                env,
                late_failure(controller.action, "progress_m", 0.80 * track.length_m),
            ),
            "off_track_after_95_percent_progress": episode(
                env,
                late_failure(controller.action, "progress_m", 0.95 * track.length_m),
            ),
            "off_track_after_80_percent_time": episode(
                env, late_failure(slow.action, "elapsed_s", 0.80 * time_limit_s)
            ),
        }
        with FormulaDrivingEnv(track, time_limit_s=1.0) as short_env:
            rows["coast_to_1s_timeout"] = episode(short_env, constant(0.0, 0.0))
            rows["backward_across_seam_1s"] = episode(
                short_env, constant(0.0, 0.0), heading_error_rad=pi
            )
        return {
            "length_m": track.length_m,
            "episodes": rows,
            "projection": projection_probe(track),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--circle-time-limit", type=float, default=45.0)
    parser.add_argument("--circuit-time-limit", type=float, default=90.0)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    scenarios = (
        (AnalyticalTrack.circle(), args.circle_time_limit),
        (AnalyticalTrack.circuit(), args.circuit_time_limit),
    )
    results = {
        "reward": "original",
        "seed": SEED,
        "control_interval_s": CONTROL_DT_S,
        "time_cost_m_per_s": 1.0,
        "failure_margin_m": 25.0,
        "gammas": GAMMAS,
        "tracks": {
            track.name: track_probes(track, time_limit)
            for track, time_limit in scenarios
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for track_name, probes in results["tracks"].items():
        print(track_name, "(returns at", ", ".join(map(str, GAMMAS)) + ")")
        for name, row in probes["episodes"].items():
            scores = ", ".join(
                f"{row['returns'][str(gamma)]['total']:8.2f}" for gamma in GAMMAS
            )
            print(f"  {name:38s} {row['outcome']:15s} {scores}")
    print(args.output)


if __name__ == "__main__":
    main()
