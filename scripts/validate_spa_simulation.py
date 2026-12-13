"""Verify provisional Spa through the public environment and export recorded laps."""

import argparse
import json
import platform
from dataclasses import dataclass
from hashlib import sha256
from math import hypot
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import gymnasium
import numpy as np
import pandas as pd
from gymnasium.utils.env_checker import check_env

from formularl.driving_env import CONTROL_DT_S, PHYSICS_DT_S, FormulaDrivingEnv
from formularl.spa_controller import SpaController
from formularl.spa_track import DEFAULT_SPA_GEOMETRY, SpaTrack
from formularl.vehicle_dynamics import VehicleState, surface_motion
from scripts.benchmark_driving_env import microbenchmark, peak_working_set_mib

DEFAULT_SEED = 1171
OUTPUT = Path("outputs/spa_simulation/validation")
TIME_LIMIT_S = 300.0
PREVIOUS_ANALYTICAL_ENV_STEPS_PER_S = 947.0


@dataclass(frozen=True)
class Case:
    name: str
    options: dict[str, Any]
    seed: int = DEFAULT_SEED
    speed_ceiling_mps: float = 50.0
    physics_dt_s: float = PHYSICS_DT_S


def cases(track: SpaTrack) -> tuple[Case, ...]:
    sections = (
        ("section-la-source", 12.0, 490.0),
        ("section-eau-rouge", 872.0, 325.0),
        ("section-conflict", 4850.0, 305.0),
        ("section-chicane-and-seam", 6625.0, 365.0),
    )
    return (
        *(
            Case(
                name,
                {
                    "start_station_m": track.simulation_station(reference_start),
                    "section_length_m": distance,
                },
            )
            for name, reference_start, distance in sections
        ),
        Case("default", {}),
        Case("default-repeat", {}),
        *(
            Case(f"perturbed-{seed}", {"randomize": True}, seed)
            for seed in (3101, 3102, 3103)
        ),
        *(
            Case(
                f"random-station-{seed}",
                {"randomize": True, "randomize_station": True},
                seed,
            )
            for seed in (3104, 3105)
        ),
        Case("timestep-5ms", {}, physics_dt_s=0.005),
        Case("raised-speed-ceiling", {}, speed_ceiling_mps=55.0),
    )


def trajectory_row(
    info: dict[str, Any],
    controller: SpaController,
    action: np.ndarray | None = None,
    terminated: bool = False,
    truncated: bool = False,
) -> dict[str, Any]:
    x, y, heading, u, v, yaw, steering = info["state"]
    surface = info.get("surface") if info["projection_valid"] else None
    station = info["station_m"]
    has_surface = surface is not None and info["projection_valid"]
    motion = (
        surface_motion(info["state"], surface.height_derivatives)
        if has_surface
        else None
    )
    force = info.get("force_diagnostics")
    clearance = min(info["left_clearance_m"], info["right_clearance_m"])
    endpoint_ok = info.get("physics_status", "ok") == "ok"
    return {
        "time_s": info["elapsed_s"],
        "station_m": station,
        "unwrapped_station_m": info["unwrapped_station_m"],
        "reference_station_m": controller.track.reference_station(station),
        "progress_m": info["progress_m"],
        "x_m": x,
        "y_m": y,
        "z_m": surface.position[2] if has_surface else None,
        "heading_rad": heading,
        **{
            f"{name}_{axis}": value
            for name, vector in (
                ("body_forward", motion.forward if motion else (None,) * 3),
                ("surface_normal", motion.normal if motion else (None,) * 3),
                ("velocity", motion.velocity_xyz if motion else (None,) * 3),
            )
            for axis, value in zip("xyz", vector, strict=True)
        },
        "u_mps": u,
        "v_mps": v,
        "speed_mps": hypot(u, v),
        "yaw_rate_rad_s": yaw,
        "steering_rad": steering,
        "steering_action": float(action[0]) if action is not None else None,
        "pedal_action": float(action[1]) if action is not None else None,
        "throttle": info.get("throttle", 0.0),
        "brake": info.get("brake", 0.0),
        "steering_request_rad": info.get("steering_request_rad", 0.0),
        "front_utilization": info.get("peak_front_utilization"),
        "rear_utilization": info.get("peak_rear_utilization"),
        "front_normal_n": force.front.normal_load_n if force else None,
        "rear_normal_n": force.rear.normal_load_n if force else None,
        "front_min_normal_n": info.get("min_front_normal_n"),
        "rear_min_normal_n": info.get("min_rear_normal_n"),
        "normal_acceleration_mps2": motion.normal_acceleration_mps2 if motion else None,
        "required_normal_load_n": force.required_normal_load_n if force else None,
        "max_pitch_residual_n": info.get("max_pitch_residual_n"),
        "left_clearance_m": info["left_clearance_m"],
        "right_clearance_m": info["right_clearance_m"],
        "minimum_substep_clearance_m": (
            info.get("min_boundary_clearance_m") if action is not None else clearance
        ),
        "lateral_m": info["lateral_m"],
        "heading_error_rad": info["heading_error_rad"],
        "target_speed_mps": controller.target_speed(station),
        "grade_rad": surface.grade_rad if has_surface else None,
        "bank_rad": surface.bank_rad if has_surface else None,
        "physics_substeps": info.get("physics_substeps", 0),
        "terminated": terminated,
        "truncated": truncated,
        "outcome": info.get("outcome"),
        "physics_status": info.get("physics_status"),
        "projection_status": info.get("projection_status"),
        "physical_valid": endpoint_ok and has_surface,
        "track_valid": info["projection_valid"] and clearance >= 0,
    }


def _finite_stat(frame: pd.DataFrame, column: str, operation: str) -> float | None:
    values = frame[column].dropna()
    return float(getattr(values, operation)()) if not values.empty else None


def run_episode(
    env: FormulaDrivingEnv,
    controller: SpaController,
    case: Case,
    export: Path,
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], np.ndarray]]]:
    observation, info = env.reset(seed=case.seed, options=case.options)
    if not env.observation_space.contains(observation):
        raise RuntimeError("The spawn observation is outside its observation space.")
    rows = [trajectory_row(info, controller)]
    contexts: list[tuple[dict[str, Any], np.ndarray]] = []
    terminated = truncated = False
    controller_wall_s = env_wall_s = 0.0
    start = perf_counter()
    while not (terminated or truncated):
        started = perf_counter()
        action = controller.action(info)
        controller_wall_s += perf_counter() - started
        if case.name == "default":
            contexts.append((info, action))
        started = perf_counter()
        observation, reward, terminated, truncated, info = env.step(action)
        env_wall_s += perf_counter() - started
        if not env.observation_space.contains(observation):
            raise RuntimeError(f"Invalid observation in {case.name}.")
        if reward != sum(info["reward_components"].values()):
            raise RuntimeError(f"Inconsistent reward components in {case.name}.")
        rows.append(trajectory_row(info, controller, action, terminated, truncated))
    rollout_wall_s = perf_counter() - start

    frame = pd.DataFrame(rows)
    frame.to_csv(export, index=False, lineterminator="\n")
    steps = len(rows) - 1
    dt = np.diff(frame["time_s"].to_numpy())
    elapsed = float(frame["time_s"].iloc[-1])
    u = frame["speed_mps"].to_numpy()
    ax = np.divide(u[1:] - u[:-1], dt, out=np.zeros_like(dt), where=dt > 0)
    return {
        "case": case.name,
        "seed": case.seed,
        "reset_options": case.options,
        "physics_dt_s": case.physics_dt_s,
        "speed_ceiling_mps": case.speed_ceiling_mps,
        "start_station_m": rows[0]["station_m"],
        "start_reference_station_m": rows[0]["reference_station_m"],
        "start_lateral_m": rows[0]["lateral_m"],
        "start_heading_error_rad": rows[0]["heading_error_rad"],
        "start_speed_mps": rows[0]["speed_mps"],
        "end_station_m": info["station_m"],
        "end_reference_station_m": rows[-1]["reference_station_m"],
        "progress_m": info["progress_m"],
        "elapsed_s": elapsed,
        "lap_time_s": info["lap_time_s"],
        "section_time_s": info.get("section_time_s"),
        "outcome": info["outcome"],
        "physics_status": info["physics_status"],
        "projection_status": info["projection_status"],
        "terminated": terminated,
        "truncated": truncated,
        "all_recorded_transitions_valid": bool(
            frame["physical_valid"].all() and frame["track_valid"].all()
        ),
        "control_steps": steps,
        "physics_substeps": int(frame["physics_substeps"].sum()),
        "peak_speed_mps": float(u.max()),
        "mean_speed_mps": float(np.dot(dt, (u[1:] + u[:-1]) / 2) / elapsed)
        if elapsed
        else None,
        "minimum_forward_speed_mps": _finite_stat(frame, "u_mps", "min"),
        "min_step_mean_acceleration_mps2": float(ax.min()),
        "max_step_mean_acceleration_mps2": float(ax.max()),
        "brake_seconds": float(np.dot(dt, frame["brake"].to_numpy()[1:] > 0)),
        "peak_brake_request": float(frame["brake"].max()),
        "rms_lateral_m": float(np.sqrt(np.mean(frame["lateral_m"] ** 2))),
        "max_abs_lateral_m": float(frame["lateral_m"].abs().max()),
        "min_control_boundary_clearance_m": float(
            frame[["left_clearance_m", "right_clearance_m"]].min().min()
        ),
        "min_substep_boundary_clearance_m": _finite_stat(
            frame, "minimum_substep_clearance_m", "min"
        ),
        "peak_front_utilization": _finite_stat(frame, "front_utilization", "max"),
        "peak_rear_utilization": _finite_stat(frame, "rear_utilization", "max"),
        "min_front_normal_n": _finite_stat(frame, "front_min_normal_n", "min"),
        "min_rear_normal_n": _finite_stat(frame, "rear_min_normal_n", "min"),
        "max_front_normal_n": _finite_stat(frame, "front_normal_n", "max"),
        "max_rear_normal_n": _finite_stat(frame, "rear_normal_n", "max"),
        "max_pitch_residual_n": _finite_stat(frame, "max_pitch_residual_n", "max"),
        "min_normal_acceleration_mps2": _finite_stat(
            frame, "normal_acceleration_mps2", "min"
        ),
        "max_normal_acceleration_mps2": _finite_stat(
            frame, "normal_acceleration_mps2", "max"
        ),
        "env_step_wall_s": env_wall_s,
        "controller_wall_s": controller_wall_s,
        "rollout_wall_s": rollout_wall_s,
        "env_steps_per_s": steps / env_wall_s,
        "controller_and_env_steps_per_s": steps / (env_wall_s + controller_wall_s),
        "trajectory": export.name,
        "trajectory_sha256": sha256(export.read_bytes()).hexdigest(),
    }, contexts


def check_interfaces(track: SpaTrack) -> dict[str, Any]:
    from stable_baselines3.common.env_checker import check_env as sb3_check_env

    with FormulaDrivingEnv(track, time_limit_s=TIME_LIMIT_S) as env:
        check_env(env, skip_render_check=True, skip_close_check=True)
        sb3_check_env(env)
        shape = env.observation_space.shape
    return {
        "gymnasium": "passed",
        "stable_baselines3": "passed",
        "observation_shape": shape,
    }


def comparisons(output: Path, by_name: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if "default" not in by_name:
        return {}
    default = by_name["default"]
    complete = default["outcome"] == "lap_complete"
    results: dict[str, Any] = {}
    if "default-repeat" in by_name:
        results["default_trajectory_byte_identical"] = (
            default["trajectory_sha256"]
            == by_name["default-repeat"]["trajectory_sha256"]
        )
    for member in ("raised-speed-ceiling", "timestep-5ms"):
        other = by_name.get(member)
        if complete and other is not None and other["outcome"] == "lap_complete":
            results[f"{member}_lap_time_change_s"] = (
                other["lap_time_s"] - default["lap_time_s"]
            )
    if "timestep-5ms_lap_time_change_s" in results:
        a = pd.read_csv(output / default["trajectory"])
        b = pd.read_csv(output / by_name["timestep-5ms"]["trajectory"])
        arrays = (a[["x_m", "y_m", "z_m"]], b[["x_m", "y_m", "z_m"]])
        points = np.linspace(0.0, default["progress_m"], 4001)
        xyza, xyzb = (
            np.array(
                [
                    np.interp(
                        points,
                        trace.unwrapped_station_m - trace.unwrapped_station_m.iloc[0],
                        axis,
                    )
                    for _, axis in xyz.items()
                ]
            )
            for trace, xyz in zip((a, b), arrays, strict=True)
        )
        displacement = np.linalg.norm(xyza - xyzb, axis=0)
        results["timestep_comparison_10ms_vs_5ms"] = {
            "station_aligned_position_rms_m": float(np.sqrt(np.mean(displacement**2))),
            "station_aligned_position_max_m": float(displacement.max()),
            "peak_speed_change_mps": by_name["timestep-5ms"]["peak_speed_mps"]
            - default["peak_speed_mps"],
            "minimum_clearance_change_m": (
                by_name["timestep-5ms"]["min_substep_boundary_clearance_m"]
                - default["min_substep_boundary_clearance_m"]
            ),
        }
    return results


def profile_benchmark(
    env: FormulaDrivingEnv,
    controller: SpaController,
    contexts: list[tuple[dict[str, Any], np.ndarray]],
    baseline: dict[str, Any],
) -> dict[str, Any]:
    track = controller.track
    stations = np.linspace(0.0, track.length_m, 256, endpoint=False)
    poses = [
        (*frame.offset_xy(0.5), frame.heading_rad, float(station) - 0.3)
        for station in stations
        for frame in (track.frame(float(station)),)
    ]

    def local_projection(i: int):
        x, y, heading, previous = poses[i % len(poses)]
        return track.project(
            x, y, heading, previous_station_m=previous, max_station_change_m=0.75
        )

    def physics_substep(i: int, *, varying: bool = True):
        info, action = contexts[i % len(contexts)]
        anchor = info["unwrapped_station_m"]
        initial = info["state"]
        initial_derivatives = info["surface"].height_derivatives
        control = env.control_for(action)
        cached_pose: tuple[float, ...] | None = None
        cached_derivatives: tuple[float, ...] | None = None

        def surface_at(state: VehicleState):
            nonlocal cached_pose, cached_derivatives
            pose = state[:3]
            if not varying or pose == initial[:3]:
                return initial_derivatives
            if pose != cached_pose:
                cached_pose = pose
                projection = track.project(
                    *pose, previous_station_m=anchor, max_station_change_m=1.5
                )
                pos = projection.position
                cached_derivatives = (
                    track.surface(pos.frame.station_m, pos.lateral_m).height_derivatives
                    if pos is not None
                    else None
                )
            return cached_derivatives

        return env.model.step(
            initial,
            control,
            env.road,
            dt=PHYSICS_DT_S,
            diagnostics=True,
            surface_at=surface_at,
        )

    checks = [
        abs(local_projection(i).position.unwrapped_station_m - station)
        for i, station in enumerate(stations)
    ]
    stage_sensitivity = []
    sample_status = set()
    for i in range(len(contexts)):
        stage_resolved = physics_substep(i)
        frozen = physics_substep(i, varying=False)
        sample_status.update((stage_resolved.status, frozen.status))
        if stage_resolved.status != "ok" or frozen.status != "ok":
            continue
        a, b = stage_resolved.state, frozen.state
        f, g = stage_resolved.diagnostics, frozen.diagnostics
        stage_sensitivity.append(
            (
                hypot(a.x_m - b.x_m, a.y_m - b.y_m),
                abs(a.heading_rad - b.heading_rad),
                hypot(a.u_mps - b.u_mps, a.v_mps - b.v_mps),
                abs(f.front.normal_load_n - g.front.normal_load_n),
                abs(f.rear.normal_load_n - g.rear.normal_load_n),
            )
        )
    micro = {
        label: microbenchmark(operation, calls, 3)
        for label, operation, calls in (
            (
                "track_frame",
                lambda i: track.frame(float(stations[i % len(stations)])),
                5000,
            ),
            (
                "surface",
                lambda i: track.surface(float(stations[i % len(stations)]), 0.5),
                5000,
            ),
            ("local_projection", local_projection, 5000),
            (
                "controller_action",
                lambda i: controller.action(contexts[i % len(contexts)][0]),
                5000,
            ),
            ("physics_rk4_with_surface_queries", physics_substep, 2000),
            (
                "physics_rk4_fixed_start_surface",
                lambda i: physics_substep(i, varying=False),
                2000,
            ),
        )
    }
    action_replays = []
    for _ in range(2):
        started = perf_counter()
        env.reset(seed=DEFAULT_SEED)
        for i, (_, action) in enumerate(contexts, start=1):
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        wall_s = perf_counter() - started
        if (
            i != len(contexts)
            or info["outcome"] != "lap_complete"
            or info["lap_time_s"] != baseline["lap_time_s"]
        ):
            raise RuntimeError("The timed action replay did not reproduce the lap.")
        action_replays.append({"wall_s": wall_s, "env_steps_per_s": i / wall_s})
    env_steps = median(run["env_steps_per_s"] for run in action_replays)
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "gymnasium": gymnasium.__version__,
        "numpy": np.__version__,
        "control_interval_s": CONTROL_DT_S,
        "physics_dt_s": PHYSICS_DT_S,
        "controller_lap_env_steps_per_s": baseline["env_steps_per_s"],
        "controller_lap_env_and_action_steps_per_s": baseline[
            "controller_and_env_steps_per_s"
        ],
        "controller_lap_full_recording_wall_s": baseline["rollout_wall_s"],
        "sustained_action_replays": action_replays,
        "median_replayed_env_steps_per_s": env_steps,
        "estimated_simulation_only_minutes_per_million_steps": 1e6 / env_steps / 60,
        "historical_analytical_env_steps_per_s": PREVIOUS_ANALYTICAL_ENV_STEPS_PER_S,
        "fraction_of_historical_analytical_rate": (
            env_steps / PREVIOUS_ANALYTICAL_ENV_STEPS_PER_S
        ),
        "projection_analytic_offset_roundtrip_max_station_error_m": float(max(checks)),
        "physics_only_substeps_per_s": 1e6
        / micro["physics_rk4_with_surface_queries"]["median_us"],
        "physics_only_sample_statuses": sorted(sample_status),
        "frozen_vs_stage_resolved_surface_10ms": {
            "samples": len(stage_sensitivity),
            "maximum_absolute_difference": dict(
                zip(
                    (
                        "horizontal_position_m",
                        "heading_rad",
                        "tangent_velocity_mps",
                        "front_load_n",
                        "rear_load_n",
                    ),
                    np.max(stage_sensitivity, axis=0).tolist(),
                    strict=True,
                )
            ),
        },
        "microbenchmarks": micro,
        "peak_process_working_set_mib": peak_working_set_mib(),
    }


def write_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    staging = path.with_suffix(".tmp")
    staging.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    staging.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=DEFAULT_SPA_GEOMETRY)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--case", action="append", help="Run selected case(s).")
    parser.add_argument(
        "--historical-bank",
        action="store_true",
        help="Evaluate the historical-informed crossfall sensitivity configuration.",
    )
    parser.add_argument("--skip-checkers", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()
    track = SpaTrack.load(args.geometry, historical_bank=args.historical_bank)
    available = cases(track)
    by_name = {case.name: case for case in available}
    if args.case and (unknown := set(args.case) - by_name.keys()):
        parser.error(f"Unknown cases {sorted(unknown)}. Choose from {list(by_name)}.")
    selected = tuple(by_name[name] for name in args.case) if args.case else available
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "validation_summary.json"
    summary: dict[str, Any] = {
        "geometry": args.geometry.as_posix(),
        "geometry_sha256": sha256(args.geometry.read_bytes()).hexdigest(),
        "geometry_length_m": track.length_m,
        "historical_bank_sensitivity": args.historical_bank,
        "interface_checks": ({} if args.skip_checkers else check_interfaces(track)),
        "episodes": [],
    }
    write_checkpoint(summary_path, summary)
    completed: dict[str, dict[str, Any]] = {}
    controllers: dict[float, SpaController] = {}
    for case in selected:
        print(f"Running {case.name}", flush=True)
        with FormulaDrivingEnv(
            track, time_limit_s=TIME_LIMIT_S, physics_dt_s=case.physics_dt_s
        ) as env:
            if case.speed_ceiling_mps not in controllers:
                controllers[case.speed_ceiling_mps] = SpaController(
                    track,
                    env.parameters,
                    env.road,
                    speed_ceiling_mps=case.speed_ceiling_mps,
                )
            controller = controllers[case.speed_ceiling_mps]
            row, contexts = run_episode(
                env, controller, case, args.output_dir / f"{case.name}.csv"
            )
            summary["episodes"].append(row)
            completed[case.name] = row
            write_checkpoint(summary_path, summary)
            print(
                f"{case.name}: {row['outcome']} after {row['elapsed_s']:.3f} s, "
                f"reference station {row['end_reference_station_m']:.2f} m",
                flush=True,
            )
            if (
                contexts
                and row["outcome"] == "lap_complete"
                and not args.skip_benchmark
            ):
                summary["benchmark"] = profile_benchmark(env, controller, contexts, row)
                write_checkpoint(summary_path, summary)
    summary["comparisons"] = comparisons(args.output_dir, completed)
    write_checkpoint(summary_path, summary)
    print(summary_path)
    if any(
        row["outcome"] not in {"lap_complete", "section_complete"}
        for row in completed.values()
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
