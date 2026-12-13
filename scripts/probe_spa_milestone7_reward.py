"""Compare Spa reward modes on identical scripted Gymnasium rollouts."""

import argparse
import json
from math import pi
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray

from formularl.driving_env import (
    CONTROL_DT_S,
    REWARD_MODES,
    FormulaDrivingEnv,
    RewardMode,
)
from formularl.spa_controller import SpaController
from formularl.spa_track import SpaTrack
from formularl.training_config import TrainingConfig, spa_geometry_path
from scripts.probe_training_reward import (
    GAMMAS,
    Action,
    constant,
    discount,
    episode,
    projection_probe,
)


def spa_probes(track: SpaTrack, reward_mode: RewardMode) -> dict[str, Any]:
    with FormulaDrivingEnv(track, reward_mode=reward_mode) as env:
        controller = SpaController(track, env.parameters, env.road)
        slow = SpaController(track, env.parameters, env.road, speed_ceiling_mps=12.0)
        steer_away = constant(-1.0, 0.0)

        def late_exit(follow: Action, field: str, threshold: float) -> Action:
            failing = False

            def policy(info: dict[str, Any]) -> NDArray[np.float32]:
                nonlocal failing
                failing = failing or info[field] >= threshold
                return steer_away(info) if failing else follow(info)

            return policy

        rows = {
            "expert_full_lap": episode(env, controller.action),
            "early_off_track": episode(env, steer_away),
            "late_off_track_after_80_percent_progress": episode(
                env, late_exit(controller.action, "progress_m", 0.80 * track.length_m)
            ),
            "slow_off_track_after_80_percent_time": episode(
                env, late_exit(slow.action, "elapsed_s", 0.80 * env.time_limit_s)
            ),
            "slow_sustained_timeout": episode(env, slow.action),
            "brake_to_unsupported_speed": episode(env, constant(0.0, -1.0)),
            "attempt_to_stall": episode(env, constant(0.0, -1.0), speed_mps=8.05),
            **{
                f"expert_section_{meters}m": episode(
                    env,
                    controller.action,
                    start_station_m=2510.0,
                    section_length_m=meters,
                )
                for meters in (300.0, 600.0, 1200.0, 2500.0)
            },
        }
    with FormulaDrivingEnv(track, reward_mode=reward_mode, time_limit_s=1) as env:
        rows["coast_to_timeout"] = episode(env, constant(0.0, 0.0))
        rows["backward_across_seam"] = episode(
            env, constant(0.0, 0.0), heading_error_rad=pi
        )
    return rows


def stationary_failure_returns(track_length_m: float) -> dict[str, Any]:
    """Theoretical zero-progress delay to failure, with no physical state intervention."""
    time_limit_s = 300
    rows = {}
    for delay_s in (0, 1, 50, 100, 250):
        steps = round(delay_s / CONTROL_DT_S)
        legacy = [-CONTROL_DT_S] * steps + [
            -(track_length_m + 25 + time_limit_s - delay_s)
        ]
        progress = [-0.5 * CONTROL_DT_S] * steps + [-5.0]
        rows[str(delay_s)] = {
            reward_mode: {str(gamma): discount(rewards, gamma) for gamma in GAMMAS}
            for reward_mode, rewards in zip(
                REWARD_MODES, (legacy, progress), strict=True
            )
        }
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/training/milestone7/diagnostics/reward_probes.json"),
    )
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    started = perf_counter()
    track = SpaTrack.load(spa_geometry_path(TrainingConfig(circuit="spa")))
    probes = {mode: spa_probes(track, mode) for mode in REWARD_MODES}
    for name in probes["legacy"]:
        legacy, revised = (probes[mode][name] for mode in REWARD_MODES)
        if any(
            legacy[field] != revised[field]
            for field in (
                "outcome",
                "physics_status",
                "steps",
                "progress_m",
                "elapsed_s",
            )
        ):
            raise RuntimeError(f"Reward modes changed the rollout for {name}.")
        print(
            f"{name:43s} {legacy['outcome']:16s}"
            f"{legacy['progress_m']:8.1f} m {legacy['elapsed_s']:6.1f} s  "
            + "  ".join(
                f"{row['returns']['0.999']['total']:9.2f}/{row['returns']['1.0']['total']:9.2f}"
                for row in (legacy, revised)
            ),
            flush=True,
        )
    seam = projection_probe(track)
    seam["counterfactual_one_pose_per_control_interval_progress_v1"] = {
        str(gamma): 0.1 * seam["discounted_station_deltas_m"][str(gamma)]
        + discount([-0.5 * CONTROL_DT_S] * (4 * seam["oscillations"]), gamma)
        for gamma in GAMMAS
    }
    result = {
        "circuit_length_m": track.length_m,
        "episodes": probes,
        "seam_projection": seam,
        "stationary_delay_counterfactual": stationary_failure_returns(track.length_m),
        "elapsed_wall_s": perf_counter() - started,
    }
    with args.output.open("x", encoding="utf-8") as file:
        file.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
