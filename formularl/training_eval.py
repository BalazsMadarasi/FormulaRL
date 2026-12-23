"""Seeded policy evaluation through the public driving environment API."""

import csv
import json
import tomllib
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from math import atan2, cos, isfinite, sin, sqrt
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from formularl.analytical_track import DrivingTrack
from formularl.driving_env import FormulaDrivingEnv, SurfaceTrack
from formularl.track_controller import TrackController
from formularl.training_config import TrainingConfig, make_driving_env
from formularl.vehicle_dynamics import surface_motion

Observation = NDArray[np.float32]
Action = NDArray[np.float32]
Policy = Callable[[Observation, dict[str, Any]], Action]
LOW_SPEED_STATUSES = frozenset({"unsupported_low_speed", "stopped", "stationary"})
BASELINES = ("random", "controller", "untrained")


def make_spa_controller(track, parameters, road, *, smooth_preview=False, **options):
    """Construct the same numerical teacher for evaluation and replay analysis."""
    from formularl.spa_controller import SpaController

    controller = SpaController(track, parameters, road, **options)
    if smooth_preview:
        from scipy.ndimage import gaussian_filter1d

        plan = controller.racing_plan
        if plan is None:
            raise ValueError("Preview smoothing requires a frozen racing plan")
        # Average only the curvature lookup around the existing preview point.
        # Exclude the duplicate seam sample. Preserve all live feedback terms.
        spacing = plan.period / (len(plan.station) - 1)
        raw = plan.curvature[:-1]
        smooth = gaussian_filter1d(raw, 4.0 / spacing, mode="wrap")
        weight = np.clip((np.sqrt(plan.speed_squared[:-1]) - 55) / 10, 0, 1)
        preview = raw + weight * (smooth - raw)
        controller.curvature_inv_m = np.r_[preview, preview[0]]
    return controller


@dataclass(frozen=True)
class EvaluationScenario:
    name: str
    seed: int
    options: dict[str, float | bool] = field(default_factory=dict)


def load_evaluation_protocol(
    path: Path,
) -> tuple[str, float, tuple[EvaluationScenario, ...]]:
    """Load named, explicitly configured public Gymnasium resets."""
    with path.open("rb") as stream:
        contents = tomllib.load(stream)
    if set(contents) != {"protocol", "time_limit_s", "scenario"}:
        raise ValueError("Provide a protocol, time_limit_s and scenario tables.")
    name = contents["protocol"]
    horizon = contents["time_limit_s"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("The protocol name must be a nonempty string.")
    if type(horizon) not in (int, float) or not isfinite(horizon) or horizon <= 0:
        raise ValueError("The protocol time limit must be finite and positive.")
    scenarios = tuple(EvaluationScenario(**entry) for entry in contents["scenario"])
    _validate_scenarios(scenarios)
    _validate_seeds(tuple(scenario.seed for scenario in scenarios))
    return name, float(horizon), scenarios


def _validate_seeds(seeds: Sequence[int]) -> None:
    if (
        not seeds
        or not all(type(seed) is int and 0 <= seed < 2**32 for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Provide unique evaluation seeds in [0, 2**32).")


def _validate_scenarios(scenarios: Sequence[EvaluationScenario]) -> None:
    names = [scenario.name for scenario in scenarios]
    if (
        not names
        or not all(isinstance(name, str) and name.strip() for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Provide unique, nonempty scenario names.")
    for scenario in scenarios:
        for key, value in scenario.options.items():
            if key in {"randomize", "randomize_station"}:
                if type(value) is not bool:
                    raise ValueError(f"{key} must be a boolean in {scenario.name}.")
            elif type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"{key} must be a finite number in {scenario.name}.")


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    remaining = iter(rows)
    first = next(remaining)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(first), lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(remaining)


def _track_rows(track: DrivingTrack) -> Iterable[dict[str, float]]:
    stations = np.arange(0, track.length_m, 2.0)
    surface = track if isinstance(track, SurfaceTrack) else None
    for station in (*stations, track.length_m):
        frame = track.frame(station)
        left_x, left_y = frame.left_boundary_xy
        right_x, right_y = frame.right_boundary_xy
        row = {
            "station_m": station,
            "x_m": frame.x_m,
            "y_m": frame.y_m,
            "z_m": 0.0,
            "left_x_m": left_x,
            "left_y_m": left_y,
            "right_x_m": right_x,
            "right_y_m": right_y,
            "curvature_inv_m": frame.curvature_inv_m,
        }
        if surface is not None:
            row.update(
                z_m=surface.surface(station).position[2],
                left_z_m=surface.surface(station, frame.left_limit_m).position[2],
                right_z_m=surface.surface(station, frame.right_limit_m).position[2],
            )
        yield row


def _trajectory_row(
    info: dict[str, Any], action: Action | None = None, reward: float = 0.0
) -> dict[str, Any]:
    x, y, heading, u, v, yaw, steering = info["state"]
    row = {
        "elapsed_s": info["elapsed_s"],
        "station_m": info["station_m"],
        "unwrapped_station_m": info["unwrapped_station_m"],
        "progress_m": info["progress_m"],
        "x_m": x,
        "y_m": y,
        "z_m": 0.0,
        "heading_rad": heading,
        "speed_mps": u,
        "lateral_speed_mps": v,
        "yaw_rate_rad_s": yaw,
        "steering_rad": steering,
        "steering_action": None if action is None else float(action[0]),
        "longitudinal_action": None if action is None else float(action[1]),
        "lateral_m": info["lateral_m"],
        "heading_error_rad": info["heading_error_rad"],
        "curvature_inv_m": info["curvature_inv_m"],
        "left_clearance_m": info["left_clearance_m"],
        "right_clearance_m": info["right_clearance_m"],
        "throttle": info.get("throttle"),
        "brake": info.get("brake"),
        "steering_request_rad": info.get("steering_request_rad"),
        "front_utilization": info.get("peak_front_utilization"),
        "rear_utilization": info.get("peak_rear_utilization"),
        "min_front_normal_n": info.get("min_front_normal_n"),
        "min_rear_normal_n": info.get("min_rear_normal_n"),
        "max_pitch_residual_n": info.get("max_pitch_residual_n"),
        "physics_substeps": info.get("physics_substeps", 0),
        "physics_status": info.get("physics_status"),
        "projection_status": info.get("projection_status"),
        "projection_valid": info["projection_valid"],
        "outcome": info.get("outcome"),
        "reward": reward,
        **{
            f"reward_{name}": info.get("reward_components", {}).get(name, 0.0)
            for name in ("progress", "time", "failure", "completion")
        },
    }
    if "surface" in info:
        surface = info["surface"]
        row["z_m"] = None
        row.update(
            dict.fromkeys(
                ("body_forward_z", "normal_x", "normal_y", "normal_z", "speed_xyz_mps")
            )
        )
        if info["projection_valid"]:
            motion = surface_motion(info["state"], surface.height_derivatives)
            row.update(
                z_m=surface.position[2],
                body_forward_z=motion.forward[2],
                normal_x=motion.normal[0],
                normal_y=motion.normal[1],
                normal_z=motion.normal[2],
                speed_xyz_mps=sqrt(u * u + v * v),
            )
    return row


def _episode(
    env: FormulaDrivingEnv,
    policy: Policy,
    scenario: EvaluationScenario,
    export: Path | None,
    gamma: float,
    racing_plan=None,
) -> dict[str, Any]:
    # Keep random-policy actions independent of the sampled initial driving state.
    seed = scenario.seed
    action_seed = int(np.random.SeedSequence([seed, 1]).generate_state(1)[0])
    env.action_space.seed(action_seed)
    observation, info = env.reset(seed=seed, options=scenario.options)
    initial = _trajectory_row(info)
    line_count = 0
    line_squared = line_peak = line_heading_squared = 0.0
    if racing_plan is not None:
        initial.update(_plan_row(racing_plan, info))
    trajectory = [initial] if export is not None else None
    steps = substeps = attempts = projection_invalid_steps = 0
    total_reward = discounted_return = lateral_squared = heading_squared = 0.0
    steering_sum = throttle_sum = brake_sum = 0.0
    throttling_steps = braking_steps = saturated_steering_steps = 0
    discount = 1.0
    initial_speed = initial["speed_mps"]
    prev_speed = min_speed = max_speed = initial_speed
    speed_integral = 0.0
    max_lateral = abs(initial["lateral_m"])
    min_clearance = min(info["left_clearance_m"], info["right_clearance_m"])
    max_heading = abs(initial["heading_error_rad"])
    peak_front = peak_rear = peak_pitch = 0.0
    min_front = min_rear = float("inf")
    reward_components: Counter[str] = Counter()
    terminated = truncated = False
    while not (terminated or truncated):
        action = policy(observation, info)
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        discounted_return += discount * reward
        discount *= gamma
        reward_components.update(info["reward_components"])
        steps += 1
        substeps += info["physics_substeps"]
        attempts += info["physics_attempts"]
        projection_invalid_steps += int(info["projection_status"] != "ok")
        speed = info["state"].u_mps
        speed_integral += (prev_speed + speed) / 2 * info["step_elapsed_s"]
        prev_speed = speed
        min_speed = min(min_speed, speed)
        max_speed = max(max_speed, speed)
        lateral_squared += info["lateral_m"] ** 2
        heading_squared += info["heading_error_rad"] ** 2
        steering_sum += float(action[0])
        throttle_sum += info["throttle"]
        brake_sum += info["brake"]
        throttling_steps += info["throttle"] > 0
        braking_steps += info["brake"] > 0
        saturated_steering_steps += int(abs(action[0]) >= 0.999)
        max_lateral = max(max_lateral, abs(info["lateral_m"]))
        max_heading = max(max_heading, abs(info["heading_error_rad"]))
        min_clearance = min(min_clearance, info["min_boundary_clearance_m"])
        peak_front = max(peak_front, info["peak_front_utilization"])
        peak_rear = max(peak_rear, info["peak_rear_utilization"])
        peak_pitch = max(peak_pitch, info["max_pitch_residual_n"])
        if info["min_front_normal_n"] is not None:
            min_front = min(min_front, info["min_front_normal_n"])
        if info["min_rear_normal_n"] is not None:
            min_rear = min(min_rear, info["min_rear_normal_n"])
        line_row = {}
        if racing_plan is not None:
            line_row = _plan_row(racing_plan, info)
            error = line_row["line_tracking_error_m"]
            if error is not None:
                line_count += 1
                line_squared += error**2
                line_peak = max(line_peak, abs(error))
                line_heading_squared += line_row["line_heading_error_rad"] ** 2
        if trajectory is not None:
            trajectory.append({**_trajectory_row(info, action, reward), **line_row})

    outcome = info["outcome"]
    completed = outcome == "lap_complete" and info["lap_count"] == 1
    section = "section_length_m" in scenario.options
    if trajectory is not None and export is not None:
        _write_csv(export, trajectory)
    elapsed = info["elapsed_s"]
    plan_result = {}
    if racing_plan is not None:
        start = initial["station_m"]
        estimated = racing_plan.time_at(
            start + info["episode_distance_m"]
        ) - racing_plan.time_at(start)
        achieved = (
            info["section_time_s"]
            if section
            else info["lap_time_s"]
            if completed
            else None
        )
        plan_result = {
            "estimated_path_time_s": float(estimated),
            "achieved_minus_estimated_s": float(achieved - estimated)
            if achieved is not None
            else None,
            "line_tracking_samples": line_count,
            "line_tracking_rms_m": sqrt(line_squared / line_count)
            if line_count
            else None,
            "line_tracking_max_abs_m": line_peak if line_count else None,
            "line_heading_rms_rad": sqrt(line_heading_squared / line_count)
            if line_count
            else None,
        }
    return {
        "scenario": scenario.name,
        "seed": seed,
        "action_seed": action_seed,
        "reset_options": scenario.options,
        "start_station_m": initial["station_m"],
        "end_station_m": info["station_m"],
        "episode_distance_m": info["episode_distance_m"],
        "episode_kind": "section" if section else "full_lap",
        "initial_speed_mps": initial_speed,
        "initial_lateral_m": initial["lateral_m"],
        "initial_heading_error_rad": initial["heading_error_rad"],
        "outcome": outcome,
        "terminated": terminated,
        "truncated": truncated,
        "completed": completed,
        "lap_time_s": info["lap_time_s"] if completed else None,
        "section_time_s": info["section_time_s"],
        "elapsed_s": elapsed,
        "steps": steps,
        "physics_substeps": substeps,
        "physics_attempts": attempts,
        "terminal_physics_status": info["physics_status"],
        "terminal_projection_status": info["projection_status"],
        "projection_invalid_steps": projection_invalid_steps,
        "progress_m": info["progress_m"],
        "progress_fraction": info["progress_m"] / env.unwrapped.track.length_m,
        "goal_progress_fraction": info["progress_m"] / info["episode_distance_m"],
        "return": total_reward,
        "discounted_return": discounted_return,
        "reward_components": dict(reward_components),
        "min_speed_mps": min_speed,
        "max_speed_mps": max_speed,
        "average_speed_mps": speed_integral / elapsed if elapsed else initial_speed,
        "rms_lateral_m": sqrt(lateral_squared / steps),
        "rms_heading_error_rad": sqrt(heading_squared / steps),
        "max_abs_lateral_m": max_lateral,
        "max_abs_heading_error_rad": max_heading,
        "min_boundary_clearance_m": min_clearance,
        "max_front_utilization": peak_front,
        "max_rear_utilization": peak_rear,
        "min_front_normal_n": min_front if np.isfinite(min_front) else None,
        "min_rear_normal_n": min_rear if np.isfinite(min_rear) else None,
        "max_pitch_residual_n": peak_pitch,
        "mean_steering_action": steering_sum / steps,
        "steering_saturation_fraction": saturated_steering_steps / steps,
        "mean_throttle": throttle_sum / steps,
        "mean_brake": brake_sum / steps,
        "throttle_step_fraction": throttling_steps / steps,
        "brake_step_fraction": braking_steps / steps,
        "trajectory_csv": None if export is None else export.name,
        **plan_result,
    }


def _plan_row(plan, info):
    offset = target = error = heading_error = None
    if info["projection_valid"]:
        station = info["station_m"]
        offset, heading = plan.course(station)
        target = plan.target_speed(station)
        reference_heading = info["surface"].frame.heading_rad
        error = (info["lateral_m"] - offset) * cos(heading - reference_heading)
        difference = info["state"].heading_rad - heading
        heading_error = atan2(sin(difference), cos(difference))
    return {
        "target_line_offset_m": offset,
        "target_line_speed_mps": target,
        "line_tracking_error_m": error,
        "line_heading_error_rad": heading_error,
    }


def _summary(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(episodes)
    outcomes = Counter(episode["outcome"] for episode in episodes)
    lap_times = [episode["lap_time_s"] for episode in episodes if episode["completed"]]
    progress = [episode["progress_fraction"] for episode in episodes]
    returns = [episode["return"] for episode in episodes]
    low_speed_exits = sum(
        episode["outcome"] == "physics_domain"
        and episode["terminal_physics_status"] in LOW_SPEED_STATUSES
        for episode in episodes
    )
    return {
        "episodes": count,
        "completions": len(lap_times),
        "completion_rate": len(lap_times) / count,
        "no_task_failure_rate": (len(lap_times) + outcomes["time_limit"]) / count,
        "outcome_counts": dict(outcomes),
        "physics_exit_counts": dict(
            Counter(
                episode["terminal_physics_status"]
                for episode in episodes
                if episode["outcome"] == "physics_domain"
            )
        ),
        "off_track_rate": outcomes["off_track"] / count,
        "low_speed_exit_rate": low_speed_exits / count,
        "invalid_geometry_rate": outcomes["invalid_geometry"] / count,
        "physics_substeps": sum(episode["physics_substeps"] for episode in episodes),
        "physics_attempts": sum(episode["physics_attempts"] for episode in episodes),
        "projection_invalid_steps": sum(
            episode["projection_invalid_steps"] for episode in episodes
        ),
        "valid_lap_times_s": lap_times,
        "median_lap_time_s": median(lap_times) if lap_times else None,
        "min_progress_fraction": min(progress),
        "median_progress_fraction": median(progress),
        "max_progress_fraction": max(progress),
        "mean_progress_fraction": float(np.mean(progress)),
        "progress_fraction_p10": float(np.quantile(progress, 0.10)),
        "progress_fraction_p90": float(np.quantile(progress, 0.90)),
        "mean_return": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
        "min_return": min(returns),
        "max_return": max(returns),
        "mean_discounted_return": float(
            np.mean([episode["discounted_return"] for episode in episodes])
        ),
        **{
            f"mean_{key}": float(np.mean([episode[key] for episode in episodes]))
            for key in (
                "steps",
                "average_speed_mps",
                "max_speed_mps",
                "rms_lateral_m",
                "max_front_utilization",
                "max_rear_utilization",
            )
        },
    }


def checkpoint_score(result: dict[str, Any]) -> tuple[float, float, float, float]:
    """Rank reliability, then progress, then median time among completed laps."""
    summary = result["summary"]
    lap_time = summary["median_lap_time_s"]
    return (
        summary["completion_rate"],
        summary["no_task_failure_rate"],
        summary["median_progress_fraction"],
        -lap_time if lap_time is not None else float("-inf"),
    )


def evaluate_policy(
    config: TrainingConfig,
    *,
    model: BaseAlgorithm | None = None,
    normalization: VecNormalize | None = None,
    baseline: str | None = None,
    controller_options: dict[str, Any] | None = None,
    seeds: Sequence[int] | None = None,
    randomize: bool | None = None,
    scenarios: Sequence[EvaluationScenario] | None = None,
    output_dir: Path | None = None,
    artifact_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate fixed starts with unscaled rewards and read-only policy inference."""
    if baseline not in (*BASELINES, None):
        raise ValueError(f"Unknown evaluation baseline: {baseline!r}.")
    if (model is None) == (baseline is None):
        raise ValueError("Provide a trained model or exactly one baseline.")
    if controller_options is not None and (
        baseline != "controller" or config.circuit != "spa"
    ):
        raise ValueError("Controller options require the conventional Spa controller.")
    if scenarios is None:
        seeds = tuple(config.evaluation_seeds if seeds is None else seeds)
        randomize = config.evaluation_randomize if randomize is None else randomize
        scenarios = tuple(
            EvaluationScenario(
                f"seed-{seed}",
                seed,
                {
                    "randomize": randomize,
                    "randomize_station": randomize and config.randomize_start_station,
                },
            )
            for seed in seeds
        )
    else:
        if seeds is not None or randomize is not None:
            raise ValueError(
                "Choose named scenarios or seed and randomization overrides."
            )
        _validate_scenarios(scenarios)
        seeds = tuple(scenario.seed for scenario in scenarios)
    _validate_seeds(seeds)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        if any(output_dir.iterdir()):
            raise FileExistsError(
                f"Use a new empty evaluation directory: {output_dir}."
            )
        with (output_dir / ".gitignore").open("x", encoding="utf-8") as ignore:
            ignore.write("*\n")

    start = perf_counter()
    with make_driving_env(config, evaluation=True) as env:
        base = env.unwrapped
        if isinstance(model, BaseAlgorithm) and (
            model.observation_space != env.observation_space
            or model.action_space != env.action_space
        ):
            raise ValueError(
                f"Policy spaces are incompatible with driving schema {env.observation_schema!r}."
            )
        controller = None
        if baseline == "controller":
            if config.circuit == "spa":
                controller = make_spa_controller(
                    base.track, base.parameters, base.road, **(controller_options or {})
                )
            else:
                controller = TrackController(base.track, base.parameters, base.road)
        if baseline == "untrained":
            from formularl.training import make_model

            vector = DummyVecEnv(
                [lambda: make_driving_env(config) for _ in range(config.n_envs)]
            )
            try:
                model = make_model(config, vector)
            finally:
                vector.close()

        def action(observation: Observation, info: dict[str, Any]) -> Action:
            if controller is not None:
                return controller.action(info)
            if model is None:
                return env.action_space.sample()
            if normalization is not None and normalization.norm_obs:
                observation = normalization.normalize_obs(observation)
            return model.predict(observation, deterministic=True)[0]

        episodes = [
            _episode(
                env,
                action,
                scenario,
                None
                if output_dir is None
                else output_dir / f"seed_{scenario.seed}.csv",
                config.gamma,
                getattr(controller, "racing_plan", None) or base.racing_plan,
            )
            for scenario in scenarios
        ]
        if output_dir is not None:
            _write_csv(output_dir / "track.csv", _track_rows(base.track))
        laps = [
            episode for episode in episodes if episode["episode_kind"] == "full_lap"
        ]
        sections = [
            episode for episode in episodes if episode["episode_kind"] == "section"
        ]
        section_counts = Counter(episode["outcome"] for episode in sections)
        result = {
            "policy": baseline or config.algorithm,
            "algorithm": config.algorithm if model is not None else None,
            "circuit": config.circuit,
            "circuit_length_m": base.track.length_m,
            "observation_schema": env.observation_schema,
            "geometry_sha256": getattr(base.track, "geometry_sha256", None),
            "vehicle_profile": config.vehicle_profile,
            "time_limit_s": config.time_limit_s,
            "reward_mode": config.reward_mode,
            "gamma": config.gamma,
            "randomize_starts": any(
                scenario.options.get("randomize", False) for scenario in scenarios
            ),
            "action_source": baseline or "deterministic_policy",
            "observation_normalization": bool(
                model is not None
                and normalization is not None
                and normalization.norm_obs
            ),
            "seeds": list(seeds),
            "summary": _summary(laps) if laps else None,
            "section_summary": {
                "episodes": len(sections),
                "completions": section_counts["section_complete"],
                "completion_rate": section_counts["section_complete"] / len(sections),
                "outcome_counts": dict(section_counts),
                "median_goal_progress_fraction": median(
                    episode["goal_progress_fraction"] for episode in sections
                ),
            }
            if sections
            else None,
            "episodes": episodes,
            "elapsed_wall_s": perf_counter() - start,
        }
    if artifact_metadata is not None:
        result["provenance"] = artifact_metadata
    if output_dir is not None:
        (output_dir / "evaluation.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return result
