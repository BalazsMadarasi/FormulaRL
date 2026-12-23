"""Record exact Gym observations and Spa expert labels at control decisions."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from math import hypot
from time import perf_counter
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from formularl.driving_env import FormulaDrivingEnv
from formularl.spa_controller import SpaController

ACTION_SCHEMA = "steering-signed-pedal-v1"
SUCCESS_OUTCOMES = {"lap_complete", "section_complete"}
Array = NDArray[np.float32]
Learner = Callable[[Array], Array]


@dataclass(frozen=True)
class DemonstrationCase:
    name: str
    seed: int
    split: Literal["train", "validation", "probe"]
    reset_options: dict[str, Any]
    expert_speed_ceiling_mps: float = 50.0


@dataclass(frozen=True)
class ExpertNoise:
    steering: float = 0.0
    pedal: float = 0.0
    minimum_steps: int = 5
    maximum_steps: int = 15

    def __post_init__(self) -> None:
        if not (0 <= self.steering <= 1 and 0 <= self.pedal <= 1):
            raise ValueError("Expert noise amplitudes must be between zero and one.")
        if not 1 <= self.minimum_steps <= self.maximum_steps:
            raise ValueError("Expert noise block lengths must be positive and ordered.")


def collect_episode(
    env: FormulaDrivingEnv,
    expert: SpaController,
    case: DemonstrationCase,
    *,
    learner: Learner | None = None,
    expert_probability: float = 0.0,
    takeover_clearance_m: float | None = None,
    takeover_speed_mps: float | None = None,
    takeover_yaw_rate_rad_s: float | None = None,
    takeover_steps: int | None = None,
    noise: ExpertNoise | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Record pre-action states, retaining failures and keeping labels distinct."""
    if not 0 <= expert_probability <= 1:
        raise ValueError("Expert mixing probability must be between zero and one.")
    if takeover_clearance_m is not None and not np.isfinite(takeover_clearance_m):
        raise ValueError("Expert takeover clearance must be finite.")
    if takeover_speed_mps is not None and (
        not np.isfinite(takeover_speed_mps) or takeover_speed_mps <= 0
    ):
        raise ValueError("Expert takeover speed must be positive and finite.")
    if takeover_yaw_rate_rad_s is not None and (
        not np.isfinite(takeover_yaw_rate_rad_s) or takeover_yaw_rate_rad_s <= 0
    ):
        raise ValueError("Expert takeover yaw rate must be positive and finite.")
    if takeover_steps is not None and takeover_steps < 1:
        raise ValueError("Expert takeover must last at least one decision.")
    if noise is not None and learner is not None:
        raise ValueError(
            "Collect noisy expert actions and learner rollouts separately."
        )
    rng = np.random.default_rng(np.random.SeedSequence([case.seed, 17]))
    observation, info = env.reset(seed=case.seed, options=case.reset_options)
    spawn = info["station_m"]
    observations: list[Array] = []
    labels: list[Array] = []
    executed: list[Array] = []
    expert_executed: list[bool] = []
    state_rows: list[tuple[float, ...]] = []
    projection_statuses: list[str] = []
    takeovers: list[dict[str, float | int | bool]] = []
    takeover_until = 0
    noise_until = 0
    perturbations: list[Array] = []
    started_at = perf_counter()
    while True:
        label = expert.action(info)
        clearance = min(info["left_clearance_m"], info["right_clearance_m"])
        state = info["state"]
        step = len(labels)
        low_clearance = (
            takeover_clearance_m is not None and clearance < takeover_clearance_m
        )
        low_speed = takeover_speed_mps is not None and state.u_mps < takeover_speed_mps
        high_yaw = (
            takeover_yaw_rate_rad_s is not None
            and abs(state.yaw_rate_rad_s) >= takeover_yaw_rate_rad_s
        )
        if (
            learner is not None
            and step >= takeover_until
            and (low_clearance or low_speed or high_yaw)
        ):
            takeover_until = (
                float("inf") if takeover_steps is None else step + takeover_steps
            )
            takeovers.append(
                {
                    "step": step,
                    "low_clearance": low_clearance,
                    "low_speed": low_speed,
                    "high_yaw": high_yaw,
                    "yaw_rate_rad_s": state.yaw_rate_rad_s,
                    "forward_speed_mps": state.u_mps,
                }
            )
        use_expert = (
            learner is None
            or step < takeover_until
            or rng.random() < expert_probability
        )
        action = label if use_expert else learner(observation)
        if noise is not None:
            if step >= noise_until:
                limits = np.array([noise.steering, noise.pedal])
                perturbation = rng.uniform(-limits, limits).astype(np.float32)
                noise_until = step + int(
                    rng.integers(noise.minimum_steps, noise.maximum_steps + 1)
                )
            action = np.clip(label + perturbation, -1.0, 1.0)
            perturbations.append(perturbation)
            use_expert = bool(np.array_equal(action, label))
        if getattr(env, "racing_plan", None) is not None:
            projection_statuses.append(info.get("projection_status", "ok"))
        observations.append(observation)
        labels.append(label)
        executed.append(action)
        expert_executed.append(use_expert)
        state_rows.append(
            (
                info["elapsed_s"],
                info["station_m"],
                hypot(state.u_mps, state.v_mps),
                info["curvature_inv_m"],
                info["lateral_m"],
                info["heading_error_rad"],
                clearance,
            )
        )
        observation, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break

    columns = (
        "time_s",
        "station_m",
        "speed_mps",
        "curvature_inv_m",
        "lateral_m",
        "heading_error_rad",
        "boundary_clearance_m",
    )
    decisions = len(labels)
    takeover_step = int(takeovers[0]["step"]) if takeovers else None
    outcome = info["outcome"]
    expert_only = learner is None
    eligible = outcome in SUCCESS_OUTCOMES or not expert_only
    rows = {
        "observations": np.asarray(observations, dtype=np.float32),
        "expert_actions": np.asarray(labels, dtype=np.float32),
        "executed_actions": np.asarray(executed, dtype=np.float32),
        "expert_executed": np.asarray(expert_executed, dtype=bool),
        "spawn_station_m": np.full(decisions, spawn, dtype=np.float64),
        "step_index": np.arange(decisions, dtype=np.int32),
        "train_mask": np.full(
            decisions, eligible and case.split == "train", dtype=bool
        ),
        "validation_mask": np.full(
            decisions, eligible and case.split == "validation", dtype=bool
        ),
        **dict(zip(columns, np.asarray(state_rows).T, strict=True)),
    }
    if projection_statuses:
        from formularl.driving_env import (
            SPA_OBSERVATION_FIELDS,
            SPA_PLAN_CURRENT_FIELDS,
        )

        start = len(SPA_OBSERVATION_FIELDS)
        lateral, sine, cosine = (
            start + SPA_PLAN_CURRENT_FIELDS.index(name)
            for name in (
                "line_lateral_error",
                "line_heading_error_sin",
                "line_heading_error_cos",
            )
        )
        rows.update(
            line_tracking_error_m=rows["observations"][:, lateral] * 6,
            line_heading_error_rad=np.arctan2(
                rows["observations"][:, sine], rows["observations"][:, cosine]
            ),
            expert_action_saturated=np.abs(rows["expert_actions"]) >= 1,
            projection_status=np.asarray(projection_statuses),
        )
    if noise is not None:
        rows["sampled_action_noise"] = np.asarray(perturbations, dtype=np.float32)
    metadata = {
        **asdict(case),
        "spawn_station_m": spawn,
        "initial_speed_mps": rows["speed_mps"][0],
        "initial_lateral_m": rows["lateral_m"][0],
        "initial_heading_error_rad": rows["heading_error_rad"][0],
        "start_episode_distance_m": info["episode_distance_m"],
        "decisions": decisions,
        "outcome": outcome,
        "physics_status": info["physics_status"],
        "projection_status": info["projection_status"],
        "progress_m": info["progress_m"],
        "end_station_m": info["station_m"],
        "elapsed_s": info["elapsed_s"],
        "lap_time_s": info["lap_time_s"],
        "section_time_s": info["section_time_s"],
        "terminated": terminated,
        "truncated": truncated,
        "expert_only_collection": expert_only,
        "expert_executed_count": int(sum(expert_executed)),
        "expert_execution_fraction": sum(expert_executed) / decisions,
        "takeover_step": takeover_step,
        "takeovers": takeovers,
        "takeover_state": (
            None
            if takeover_step is None
            else dict(zip(columns, state_rows[takeover_step], strict=True))
        ),
        "wall_s": perf_counter() - started_at,
    }
    return metadata, rows


def summarize_coverage(
    rows: dict[str, np.ndarray], length_m: float, mask: np.ndarray
) -> dict[str, Any]:
    if not mask.any():
        return {"decisions": 0}

    def summary(data: np.ndarray) -> dict[str, Any]:
        values = data[mask]
        quantiles = np.quantile(values, [0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0])
        return dict(
            zip(
                ("min", "p01", "p05", "median", "p95", "p99", "max"),
                quantiles.tolist(),
                strict=True,
            )
        )

    steering, pedal = rows["expert_actions"].T
    counts, edges = np.histogram(rows["station_m"][mask], bins=70, range=(0, length_m))
    return {
        "decisions": int(mask.sum()),
        "station_m": {"edges": edges.tolist(), "counts": counts.tolist()},
        **{
            name: summary(rows[name])
            for name in (
                "speed_mps",
                "curvature_inv_m",
                "lateral_m",
                "heading_error_rad",
                "boundary_clearance_m",
            )
        },
        "steering": summary(steering),
        "signed_pedal": summary(pedal),
        "throttle": summary(np.maximum(pedal, 0)),
        "brake": summary(np.maximum(-pedal, 0)),
        "positive_pedal_fraction": float(np.mean(pedal[mask] > 0)),
        "brake_fraction": float(np.mean(pedal[mask] < 0)),
        "absolute_steering_ge_0p1_fraction": float(
            np.mean(np.abs(steering[mask]) >= 0.1)
        ),
    }
