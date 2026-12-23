"""Reconstruct longitudinal interventions and compare station splits from Spa replays."""

import argparse
import json
from itertools import combinations, pairwise
from math import hypot
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d

from formularl.spa_braking_diagnostics import (
    BRAKING_STATIONS,
    BRAKING_ZONES,
    fastest_lap_braking,
)
from formularl.spa_controller import SpaPlanLimits
from formularl.spa_racing_plan import RacingPlan
from formularl.training_config import load_config, make_driving_env
from formularl.training_eval import make_spa_controller
from formularl.vehicle_dynamics import VehicleState

STATION_SPLITS = (0, 320, 800, 1250, 2050, 2350, 3100, 3800, 4600, 5500, 6200, 6600)


def station_times(frame, lap_time, length, stations=None):
    """Interpolate first passages of fixed stations, using the official finish time."""
    origin = frame.station_m.iloc[0]
    if stations is None:
        stations = np.r_[STATION_SPLITS, length]
    times = frame.elapsed_s.to_numpy(copy=True)
    progress = np.minimum(np.maximum.accumulate(frame.progress_m.to_numpy()), length)
    times[-1], progress[-1] = lap_time, length
    unique, first = np.unique(progress, return_index=True)
    crossings = np.interp(
        (np.asarray(stations) - origin) % length, unique, times[first]
    )
    return np.diff(crossings) % lap_time


def control_metrics(samples, *, policy=False):
    if not len(samples):
        return {"decisions": 0}
    dt, actual, requested, speed, target, deceleration, yaw, stable, fast_stable = (
        samples.T
    )
    elapsed = dt.sum()
    clipped = requested - actual > 1e-5
    positive = requested > 0
    brake = actual < -0.05
    drive = actual > 0.05
    result = {
        "decisions": len(dt),
        "drive_acceleration_p95_mps2": float(np.percentile(-deceleration[drive], 95))
        if drive.any()
        else None,
        "analyzed_seconds": float(elapsed),
        "traction_reserve_intervention_steps": int(clipped.sum()),
        "traction_reserve_intervention_fraction": float(clipped.mean()),
        "request_steps_with_positive_drive": int(positive.sum()),
        "traction_reserve_share_of_positive_drive": (
            float(clipped.sum() / positive.sum()) if positive.any() else None
        ),
        "stable_straight_steps": int(stable.sum()),
        "stable_straight_reserve_steps": int((clipped & (stable > 0)).sum()),
        "fast_stable_straight_steps": int(fast_stable.sum()),
        "fast_stable_straight_reserve_steps": int((clipped & (fast_stable > 0)).sum()),
        "median_throttle_reduction_when_limited": (
            float(np.median((requested - actual)[clipped])) if clipped.any() else None
        ),
        "mean_applied_throttle": float(np.average(np.maximum(actual, 0), weights=dt)),
        "full_throttle_time_fraction": float(dt[actual >= 0.99].sum() / elapsed),
        "speed_tracking_rms_mps": float(
            np.sqrt(np.average((speed - target) ** 2, weights=dt))
        ),
        "max_speed_above_target_mps": float(max(0, (speed - target).max())),
        "braking_abs_yaw_p95_rad_s": float(np.percentile(abs(yaw[brake]), 95))
        if brake.any()
        else None,
        "braking_deceleration_p95_mps2": float(np.percentile(deceleration[brake], 95))
        if brake.any()
        else None,
        "max_braking_deceleration_mps2": float(deceleration[brake].max())
        if brake.any()
        else None,
        "max_brake_pedal": float(max(0, -actual.min())),
        "braking_time_fraction": float(dt[brake].sum() / elapsed),
        "direct_drive_brake_reversals": int(
            ((drive[:-1] & brake[1:]) | (brake[:-1] & drive[1:])).sum()
        ),
    }
    if policy:
        # A policy replay has no unguarded teacher request to compare against.
        for key in (
            "traction_reserve_intervention_steps",
            "traction_reserve_intervention_fraction",
            "request_steps_with_positive_drive",
            "traction_reserve_share_of_positive_drive",
            "stable_straight_reserve_steps",
            "fast_stable_straight_reserve_steps",
            "median_throttle_reduction_when_limited",
        ):
            result[key] = None
    return result


def analyze_evaluation(path, env, *, braking_diagnostics=False):
    evaluation = json.loads(path.read_text(encoding="utf-8"))
    provenance = evaluation["provenance"]
    policy = evaluation.get("action_source") == "deterministic_policy"
    plan = RacingPlan.load(Path(provenance["racing_plan"]))
    if plan.metadata["plan_sha256"] != provenance["racing_plan_sha256"]:
        raise ValueError(f"Spa plan hash differs from evaluation: {path}")
    context = plan.metadata["context"]
    options = {
        "racing_plan": plan,
        "smooth_preview": provenance.get("smooth_preview", False),
        "limits": SpaPlanLimits(**context["expert_limits"]),
        "speed_ceiling_mps": context["speed_ceiling_mps"],
    }
    plain = (
        None
        if policy
        else make_spa_controller(env.track, env.parameters, env.road, **options)
    )
    guarded = (
        make_spa_controller(
            env.track, env.parameters, env.road, traction_reserve=True, **options
        )
        if not policy and provenance.get("spa_traction_reserve")
        else plain
    )
    episodes, lap_samples, splits = [], [], {}
    fastest, braking_splits = None, {}
    residual = 0.0
    track = pd.read_csv(path.with_name("track.csv"))
    track_s = track.station_m.to_numpy()
    spacing = float(np.median(np.diff(track_s)))
    envelope = maximum_filter1d(
        abs(track.curvature_inv_m.to_numpy()[:-1]),
        size=2 * round(25 / spacing) + 1,
        mode="wrap",
    )
    for episode in evaluation["episodes"]:
        frame = pd.read_csv(
            path.parent / episode["trajectory_csv"], float_precision="round_trip"
        )
        frame["road_is_straight"] = (
            np.interp(
                frame.station_m, track_s[:-1], envelope, period=env.track.length_m
            )
            <= 0.001
        )
        samples = []
        for row, following in pairwise(frame.itertuples(index=False)):
            dt = following.elapsed_s - row.elapsed_s
            if dt <= 0 or not row.projection_valid:
                continue
            station = row.station_m
            if policy:
                request = following.throttle - following.brake
                residual = max(residual, abs(request - following.longitudinal_action))
            else:
                info = {
                    "state": VehicleState(
                        row.x_m,
                        row.y_m,
                        row.heading_rad,
                        row.speed_mps,
                        row.lateral_speed_mps,
                        row.yaw_rate_rad_s,
                        row.steering_rad,
                    ),
                    "surface": env.track.surface(station, row.lateral_m),
                    "station_m": station,
                    "lateral_m": row.lateral_m,
                    "projection_valid": True,
                }
                action = guarded.action(info)
                request = (plain.action(info) if guarded is not plain else action)[1]
                residual = max(
                    residual,
                    abs(action[0] - following.steering_action),
                    abs(action[1] - following.longitudinal_action),
                )
            speed = hypot(row.speed_mps, row.lateral_speed_mps)
            next_speed = hypot(following.speed_mps, following.lateral_speed_mps)
            stable = (
                row.road_is_straight
                and abs(row.steering_rad) < 0.015
                and following.rear_utilization < 0.90
            )
            samples.append(
                (
                    dt,
                    following.longitudinal_action,
                    float(request),
                    speed,
                    plan.target_speed(station),
                    (speed - next_speed) / dt,
                    row.yaw_rate_rad_s,
                    stable,
                    stable and row.speed_mps > 55,
                )
            )
        samples = np.asarray(samples)
        episodes.append(
            {
                "seed": episode["seed"],
                "scenario": episode["scenario"],
                "outcome": episode["outcome"],
                "average_forward_speed_mps": episode["average_speed_mps"],
                "max_forward_speed_mps": episode["max_speed_mps"],
                "min_cg_clearance_m": episode["min_boundary_clearance_m"],
                "line_tracking_rms_m": episode.get("line_tracking_rms_m"),
                "max_front_utilization": episode["max_front_utilization"],
                "max_rear_utilization": episode["max_rear_utilization"],
                **control_metrics(samples, policy=policy),
            }
        )
        if episode["episode_kind"] == "full_lap" and len(samples):
            lap_samples.append(samples)
            if episode["completed"]:
                splits[episode["seed"]] = station_times(
                    frame, episode["lap_time_s"], env.track.length_m
                )
                if braking_diagnostics:
                    braking_splits[episode["seed"]] = station_times(
                        frame,
                        episode["lap_time_s"],
                        env.track.length_m,
                        BRAKING_STATIONS,
                    )[::2]
                    if (
                        fastest is None
                        or episode["lap_time_s"] < fastest[0]["lap_time_s"]
                    ):
                        fastest = episode, frame
    if not residual <= 1e-5:
        raise ValueError(
            f"Archived action reconstruction differs by {residual:g}: {path}"
        )
    # Keep decision-adjacent reversal counts within laps.
    full_laps = (
        control_metrics(np.concatenate(lap_samples), policy=policy)
        if lap_samples
        else {}
    )
    if lap_samples:
        full_laps["direct_drive_brake_reversals"] = sum(
            control_metrics(samples)["direct_drive_brake_reversals"]
            for samples in lap_samples
        )
    report = {
        "evaluation": str(path),
        "plan_sha256": provenance["racing_plan_sha256"],
        "max_action_reconstruction_residual": None if policy else float(residual),
        "max_policy_pedal_mapping_residual": float(residual) if policy else None,
        "full_laps": full_laps,
        "episodes": episodes,
    }
    if fastest is not None:
        episode, frame = fastest
        report["fastest_lap_braking"] = {
            "seed": episode["seed"],
            "lap_time_s": episode["lap_time_s"],
            **fastest_lap_braking(frame, plan, env),
        }
    return report, splits, braking_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--evaluations", type=Path, nargs="+", required=True)
    parser.add_argument("--braking-diagnostics", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    if config.circuit != "spa":
        parser.error("Provide the evaluation Spa config.")
    runs, comparisons = [], []
    with make_driving_env(config) as env:
        replays = [
            analyze_evaluation(path, env, braking_diagnostics=args.braking_diagnostics)
            for path in args.evaluations
        ]
        runs = [run for run, _, _ in replays]
        for (reference, a, brake_a), (candidate, b, brake_b) in combinations(
            replays, 2
        ):
            shared = sorted(a.keys() & b.keys())
            if shared:
                delta = np.stack([b[s] - a[s] for s in shared])
                comparisons.append(
                    {
                        "reference": reference["evaluation"],
                        "candidate": candidate["evaluation"],
                        "seeds": shared,
                        "station_edges_m": [*STATION_SPLITS, env.track.length_m],
                        "paired_median_delta_s": np.median(delta, axis=0).tolist(),
                        "paired_mean_delta_s": delta.mean(axis=0).tolist(),
                    }
                )
                if args.braking_diagnostics:
                    braking_delta = np.stack([brake_b[s] - brake_a[s] for s in shared])
                    comparisons[-1]["braking_zone_paired_median_delta_s"] = dict(
                        zip(
                            BRAKING_ZONES,
                            np.median(braking_delta, axis=0).tolist(),
                            strict=True,
                        )
                    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "longitudinal.json").open("x", encoding="utf-8") as stream:
        json.dump(
            {"runs": runs, "paired_station_times": comparisons},
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
