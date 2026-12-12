"""Run the official checker, reproduce laps and probe reward and terminal behavior."""

import argparse
import json
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium.utils.env_checker import check_env

from formularl.analytical_track import AnalyticalTrack
from formularl.driving_env import CONTROL_DT_S, FormulaDrivingEnv
from formularl.track_controller import TrackController
from formularl.vehicle_forces import VehicleParameters

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "environment"


def check_gymnasium() -> None:
    env_id = "FormulaRL-Analytical-v0"
    if env_id not in gym.registry:
        gym.register(id=env_id, entry_point=FormulaDrivingEnv)
    with gym.make(env_id) as env:
        check_env(env.unwrapped)


def trajectory_row(info: dict[str, Any], controller: TrackController) -> dict[str, Any]:
    x, y, heading, u, v, yaw, steering = info["state"]
    return {
        "elapsed_s": info["elapsed_s"],
        "station_m": info["station_m"],
        "progress_m": info["progress_m"],
        "x_m": x,
        "y_m": y,
        "heading_rad": heading,
        "speed_mps": u,
        "lateral_speed_mps": v,
        "yaw_rate_rad_s": yaw,
        "steering_rad": steering,
        "target_speed_mps": controller.target_speed(info["station_m"]),
        "lateral_m": info["lateral_m"],
        "heading_error_rad": info["heading_error_rad"],
        "left_clearance_m": info["left_clearance_m"],
        "right_clearance_m": info["right_clearance_m"],
        "throttle": info.get("throttle", 0.0),
        "brake": info.get("brake", 0.0),
        "steering_request_rad": info.get("steering_request_rad", 0.0),
        "front_utilization": info.get("peak_front_utilization", 0.0),
        "rear_utilization": info.get("peak_rear_utilization", 0.0),
        "min_front_normal_n": info.get("min_front_normal_n"),
        "min_rear_normal_n": info.get("min_rear_normal_n"),
        "max_pitch_residual_n": info.get("max_pitch_residual_n", 0.0),
        "physics_substeps": info.get("physics_substeps", 0),
        **{
            f"reward_{name}": info.get("reward_components", {}).get(name, 0.0)
            for name in ("progress", "time", "failure")
        },
    }


def run_episode(
    env: FormulaDrivingEnv,
    controller: TrackController,
    name: str,
    options: dict[str, Any],
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    observation, info = env.reset(seed=seed, options=options)
    rows = [trajectory_row(info, controller)]
    terminated = truncated = False
    while not (terminated or truncated):
        observation, reward, terminated, truncated, info = env.step(
            controller.action(info)
        )
        if not env.observation_space.contains(observation):
            raise RuntimeError(f"Invalid observation in episode {name}")
        row = trajectory_row(info, controller)
        if reward != sum(info["reward_components"].values()):
            raise RuntimeError(
                "The reward components do not sum to the returned reward."
            )
        rows.append(row)
    trace = pd.DataFrame(rows)
    lateral = trace["lateral_m"].abs()
    stats = {
        "case": name,
        "track": env.track.name,
        "seed": seed,
        "reset_options": options,
        "initial_lateral_m": rows[0]["lateral_m"],
        "initial_heading_error_rad": rows[0]["heading_error_rad"],
        "initial_speed_mps": rows[0]["speed_mps"],
        "outcome": info["outcome"],
        "terminated": terminated,
        "truncated": truncated,
        "lap_count": info["lap_count"],
        "lap_time_s": info["lap_time_s"],
        "elapsed_s": info["elapsed_s"],
        "steps": len(trace) - 1,
        "physics_substeps": int(trace["physics_substeps"].sum()),
        "last_step_substeps": info["physics_substeps"],
        "return": float(
            trace[["reward_progress", "reward_time", "reward_failure"]].sum().sum()
        ),
        "min_speed_mps": float(trace["speed_mps"].min()),
        "max_speed_mps": float(trace["speed_mps"].max()),
        "speed_tracking_rmse_mps": float(
            np.sqrt(((trace["speed_mps"] - trace["target_speed_mps"]) ** 2).mean())
        ),
        "max_abs_lateral_m": float(lateral.max()),
        "rms_lateral_m": float(np.sqrt((trace["lateral_m"] ** 2).mean())),
        "max_abs_heading_error_deg": float(
            np.rad2deg(trace["heading_error_rad"].abs().max())
        ),
        "min_boundary_clearance_m": float(
            min(trace["left_clearance_m"].min(), trace["right_clearance_m"].min())
        ),
        "max_front_utilization": float(trace["front_utilization"].max()),
        "max_rear_utilization": float(trace["rear_utilization"].max()),
        "min_front_normal_n": min(
            (
                r["min_front_normal_n"]
                for r in rows
                if r["min_front_normal_n"] is not None
            ),
            default=None,
        ),
        "min_rear_normal_n": min(
            (
                r["min_rear_normal_n"]
                for r in rows
                if r["min_rear_normal_n"] is not None
            ),
            default=None,
        ),
        "max_pitch_residual_n": float(trace["max_pitch_residual_n"].max()),
    }
    return trace, stats


def reward_probes() -> dict[str, Any]:
    env = FormulaDrivingEnv(time_limit_s=1.0)
    cases = (
        ("coast_to_timeout", {}, (0.0, 0.0)),
        ("early_brake", {"speed_mps": 8.05}, (0.0, -1.0)),
        (
            "leave_track",
            {"lateral_offset_m": 5.95, "heading_error_rad": 0.30},
            (0.0, 0.0),
        ),
        ("backward_across_seam", {"heading_error_rad": float(np.pi)}, (0.0, 0.0)),
    )
    outcomes = {}
    for name, options, action in cases:
        env.reset(options=options)
        total_reward = 0.0
        count = 0
        while True:
            _, reward, end, stop, info = env.step(np.array(action, dtype=np.float32))
            total_reward += reward
            count += 1
            if end or stop:
                break
        outcomes[name] = {
            "outcome": info["outcome"],
            "return": total_reward,
            "progress_m": info["progress_m"],
            "actual_station_m": info["unwrapped_station_m"],
            "elapsed_s": info["elapsed_s"],
            "last_step_elapsed_s": info["step_elapsed_s"],
            "actions": count,
            "lap_count": info["lap_count"],
            "terminal_reward_components": info["reward_components"],
        }
    valid_returns = [
        outcomes[key]["return"] for key in ("coast_to_timeout", "backward_across_seam")
    ]
    for name in ("early_brake", "leave_track"):
        if outcomes[name]["return"] >= min(valid_returns):
            raise RuntimeError(
                "A deliberate failure outscored a valid timed trajectory."
            )
    if outcomes["backward_across_seam"]["progress_m"] >= 0:
        raise RuntimeError("Backward crossing accumulated positive progress.")
    if any(row["lap_count"] != 0 for row in outcomes.values()):
        raise RuntimeError("A probe falsely completed a lap.")

    track = env.track
    previous = -1.0
    delta = []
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
                raise RuntimeError(
                    "A supported local projection failed the seam probe."
                )
            delta.append(projected.unwrapped_station_m - previous)
            previous = projected.unwrapped_station_m
    far = track.frame(100.0)
    remote = track.project(
        far.x_m,
        far.y_m,
        far.heading_rad,
        previous_station_m=previous,
        max_station_change_m=2.0,
    )
    if remote.valid or abs(sum(delta)) > 1e-7:
        raise RuntimeError(
            "Projection admitted a remote jump or false lap accumulation."
        )
    env.close()
    return {
        **outcomes,
        "seam_oscillations": 100,
        "seam_signed_progress_m": sum(delta),
        "distant_projection_status": remote.status,
    }


def track_table(track: AnalyticalTrack) -> pd.DataFrame:
    stations, _ = track.sample(2.0)
    rows = []
    for s in np.r_[stations, track.length_m]:
        f = track.frame(s)
        left_x, left_y = f.left_boundary_xy
        right_x, right_y = f.right_boundary_xy
        rows.append(
            (s, f.x_m, f.y_m, left_x, left_y, right_x, right_y, f.curvature_inv_m)
        )
    return pd.DataFrame(
        rows,
        columns=(
            "station_m",
            "x_m",
            "y_m",
            "left_x_m",
            "left_y_m",
            "right_x_m",
            "right_y_m",
            "curvature_inv_m",
        ),
    )


def validate(output: Path) -> dict[str, Any]:
    check_gymnasium()
    output.mkdir(parents=True, exist_ok=True)
    circle = AnalyticalTrack.circle()
    circuit = AnalyticalTrack.circuit()
    records = []
    geometry = {}
    repeat_traces = []
    perturbations = (
        {"lateral_offset_m": 1.2, "heading_error_rad": 0.07, "speed_mps": 18.0},
        {"lateral_offset_m": -1.2, "heading_error_rad": -0.07, "speed_mps": 12.0},
        {"lateral_offset_m": 1.2, "heading_error_rad": -0.07, "speed_mps": 12.0},
        {"lateral_offset_m": -1.2, "heading_error_rad": 0.07, "speed_mps": 18.0},
    )
    for track in (circle, circuit):
        env = FormulaDrivingEnv(track)
        controller = TrackController(track, env.parameters, env.road)
        table = track_table(track)
        table.to_csv(
            output / f"{track.name}_geometry.csv", index=False, lineterminator="\n"
        )
        geometry[track.name] = {
            "length_m": track.length_m,
            "width_m": track.width_m,
            "curvature_range_inv_m": [
                float(table["curvature_inv_m"].min()),
                track.max_curvature_inv_m,
            ],
            "x_extent_m": [float(table["x_m"].min()), float(table["x_m"].max())],
            "y_extent_m": [float(table["y_m"].min()), float(table["y_m"].max())],
            "pieces_length_entry_exit_curvature": track.pieces,
        }
        cases = [("default", {}, 1171)]
        if track is circuit:
            cases += [(f"repeat_{i}", {}, 1171) for i in (2, 3)]
            cases += [
                (f"offset_{i}", opt, 1171) for i, opt in enumerate(perturbations, 1)
            ]
            cases += [(f"seeded_{i}", {"randomize": True}, i) for i in (10, 11, 12, 13)]
        for label, options, seed in cases:
            trace, stats = run_episode(
                env, controller, f"{track.name}_{label}", options, seed
            )
            if track is circuit and not options:
                repeat_traces.append(trace)
            trace.to_csv(
                output / f"{stats['case']}.csv", index=False, lineterminator="\n"
            )
            records.append(stats)
            print(
                f"{stats['case']}: {stats['outcome']} after {stats['elapsed_s']:.3f} s"
            )
        env.close()

    env = FormulaDrivingEnv(
        circuit, VehicleParameters.load(ROOT / "configs" / "formula_vehicle.toml")
    )
    controller = TrackController(circuit, env.parameters, env.road)
    trace, stats = run_episode(env, controller, "nominal_profile_comparison", {}, 1171)
    trace.to_csv(
        output / "nominal_profile_comparison.csv", index=False, lineterminator="\n"
    )
    env.close()
    exact_repeat = all(trace.equals(repeat_traces[0]) for trace in repeat_traces)
    if not exact_repeat:
        raise RuntimeError("The three default representative rollouts differ.")
    return {
        "gymnasium_version": gym.__version__,
        "official_checker": "passed",
        "control_interval_s": CONTROL_DT_S,
        "exact_default_repeats": exact_repeat,
        "geometry": geometry,
        "episodes": records,
        "nominal_comparison": stats,
        "reward_probes": reward_probes(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = validate(args.output)
    (args.output / "validation.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    records = result["episodes"]
    print(
        f"{sum(row['outcome'] == 'lap_complete' for row in records)}/{len(records)} calibrated laps completed"
    )
    required = {
        track: sum(
            row["track"] == track
            and row["outcome"] == "lap_complete"
            and not row["reset_options"]
            for row in records
        )
        for track in ("circle", "analytical_circuit")
    }
    if required != {"circle": 1, "analytical_circuit": 3}:
        raise SystemExit(
            "Required default laps did not complete. See validation.json for all outcomes."
        )


if __name__ == "__main__":
    main()
