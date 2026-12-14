"""Measure Spa braking capability and audit checkpoint inference on saved traces."""

import argparse
import json
from hashlib import sha256
from math import atan, log, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.integrate import quad
from scipy.optimize import brentq

from formularl.driving_env import (
    AIR_DENSITY_KG_M3,
    CONTROL_DT_S,
    LOOKAHEAD_M,
    SPA_CURVATURE_LOOKAHEAD_M,
    SPA_OBSERVATION_FIELDS,
    SPA_PREVIEW_SCALES,
    SPA_SURFACE_LOOKAHEAD_M,
    calibrated_parameters,
)
from formularl.spa_track import SpaTrack
from formularl.training import load_policy
from formularl.vehicle_dynamics import BicycleModel, Control, VehicleState
from formularl.vehicle_forces import RoadPlane
from scripts.analyze_spa_racing import quantiles, read_evaluation


def braking_probe() -> dict:
    parameters = calibrated_parameters()
    model = BicycleModel(parameters)
    speeds_kph = (180, 195, 220, 250, 280)
    target_kph = 60
    target = target_kph / 3.6
    results = {}

    def instant(
        speed: float, control: Control, road: RoadPlane
    ) -> tuple[VehicleState, tuple[float, float]]:
        state = VehicleState(0.0, 0.0, 0.0, speed, 0.0, 0.0, 0.0)
        rate, forces = model.evaluate(state, control, road)
        if forces.status != "ok":
            raise RuntimeError(
                f"Unsupported probe at {speed} m/s and grade angle {road.grade_rad}."
            )
        return rate, (forces.front.utilization, forces.rear.utilization)

    def decel_distance(speed: float, brake: float, road: RoadPlane) -> float:
        control = Control(brake=brake)
        distance, _ = quad(
            lambda u: u / -instant(u, control, road)[0].u_mps,
            target,
            speed,
            epsabs=1e-4,
        )
        return distance

    def full_throttle_acceleration(speed: float, road: RoadPlane) -> float:
        return instant(speed, Control(throttle=1), road)[0].u_mps

    for grade in (-0.08, 0.0, 0.08):
        road = RoadPlane(grade_rad=atan(grade), air_density_kg_m3=AIR_DENSITY_KG_M3)
        results[grade] = {
            "isolated_straight_terminal_speed_kph": 3.6
            * brentq(full_throttle_acceleration, 50.0, 150.0, args=(road,)),
            "estimates": {},
        }
        for kph in speeds_kph:
            speed = kph / 3.6
            brake, utilization = instant(speed, Control(brake=1), road)
            results[grade]["estimates"][kph] = {
                "full_throttle_acceleration_mps2": full_throttle_acceleration(
                    speed, road
                ),
                "full_brake_deceleration_mps2": -brake.u_mps,
                "full_brake_axle_utilization": utilization,
                "full_brake_distance_m": decel_distance(speed, 1.0, road),
                "half_brake_distance_m": decel_distance(speed, 0.5, road),
                "distance_at_constant_5.5_mps2_m": (speed**2 - target**2) / 11.0,
                "distance_at_constant_10_mps2_m": (speed**2 - target**2) / 20.0,
                "distance_during_0.25_s_control_margin_m": speed * 0.25,
            }
    return {"target_kph": target_kph, "constant_grade_slope": results}


def reconstruct_pre_action_observations(
    rows: pd.DataFrame, episode: dict, horizon: float, track: SpaTrack, max_steer: float
) -> np.ndarray:
    """Use recorded valid state at t, plus the frozen geometry, for the action at t+1."""
    pre = rows.iloc[:-1]
    half_width = (pre.left_clearance_m + pre.right_clearance_m) / 2
    dynamics = np.column_stack(
        (
            pre.speed_mps / 80,
            pre.lateral_speed_mps / 20,
            pre.yaw_rate_rad_s / 2,
            pre.steering_rad / max_steer,
            pre.lateral_m / half_width,
            np.sin(pre.heading_error_rad),
            np.cos(pre.heading_error_rad),
            pre.left_clearance_m / half_width,
            pre.right_clearance_m / half_width,
        )
    )
    stations = pre.station_m.to_numpy()
    curvature = (
        np.asarray(
            [
                track.lookahead_curvatures(
                    s, (*LOOKAHEAD_M, *SPA_CURVATURE_LOOKAHEAD_M)
                )
                for s in stations
            ]
        )
        / 0.02
    )
    surface = np.asarray(
        [track.surface_preview(s, SPA_SURFACE_LOOKAHEAD_M) for s in stations]
    ) / np.asarray(SPA_PREVIEW_SCALES)
    return np.column_stack(
        (
            dynamics,
            curvature[:, : len(LOOKAHEAD_M)],
            pre.progress_m / episode["episode_distance_m"],
            (horizon - pre.elapsed_s) / horizon,
            curvature[:, len(LOOKAHEAD_M) :],
            surface.reshape(len(pre), -1),
        )
    ).astype(np.float32)


def checkpoint_probe(track: SpaTrack, checkpoint: Path, evaluation: Path) -> dict:
    torch.set_num_threads(1)
    model, normalization, manifest = load_policy(checkpoint, device="cpu")
    if normalization is None:
        raise ValueError("An observation-normalized PPO checkpoint is required.")
    try:
        meta = read_evaluation(evaluation)
        if track.geometry_sha256 != meta["geometry_sha256"]:
            raise ValueError("Evaluation and geometry hashes differ.")
        provenance = meta["provenance"]
        for field, filename in (
            ("model_sha256", "model.zip"),
            ("normalization_sha256", "normalization.pkl"),
        ):
            if (
                sha256((checkpoint / filename).read_bytes()).hexdigest()
                != provenance[field]
            ):
                raise ValueError(
                    f"Evaluation provenance does not match checkpoint {filename}."
                )
        rms = normalization.obs_rms
        epsilon = normalization.epsilon
        gamma = model.gamma
        result = {
            "checkpoint": str(checkpoint),
            "evaluation": str(evaluation),
            "stored_observation_count": float(rms.count),
            "clip_obs": normalization.clip_obs,
            "actor_std": model.policy.log_std.detach().exp().tolist(),
            "actor_log_std": model.policy.log_std.detach().tolist(),
            "loaded_optimizer_learning_rates": [
                group["lr"] for group in model.policy.optimizer.param_groups
            ],
            "configured_learning_rate": manifest["config"]["learning_rate"],
            "optimization_updates": manifest["optimization_updates"],
            "optimizer_steps_per_network": manifest["optimizer_steps_per_network"],
            "gamma": gamma,
            "discount_half_life_s": CONTROL_DT_S * log(0.5) / log(gamma),
            "gae_e_folding_s": -CONTROL_DT_S / log(gamma * model.gae_lambda),
            "illustrative_discount_at_s": {
                t: gamma ** (t / CONTROL_DT_S) for t in (25, 50, 80, 200)
            },
            "illustrative_raw_forward_speed_z": {
                kph: float((kph / 3.6 / 80 - rms.mean[0]) / sqrt(rms.var[0] + epsilon))
                for kph in (195, 220, 250, 280)
            },
            "observations": {
                field: {"running_mean": float(mean), "running_std": float(sqrt(var))}
                for field, mean, var in zip(
                    SPA_OBSERVATION_FIELDS, rms.mean, rms.var, strict=True
                )
            },
            "episodes": {},
        }
        frozen_normalization_count = rms.count
        max_steer = calibrated_parameters().max_steering_angle_rad
        for episode in meta["episodes"]:
            rows = pd.read_csv(
                evaluation / episode["trajectory_csv"], float_precision="round_trip"
            )
            observations = reconstruct_pre_action_observations(
                rows, episode, meta["time_limit_s"], track, max_steer
            )
            z = (observations - rms.mean) / np.sqrt(rms.var + epsilon)
            normalized = normalization.normalize_obs(observations)
            actual = (
                rows[["steering_action", "longitudinal_action"]].iloc[1:].to_numpy()
            )
            with torch.no_grad():
                policy_input, _ = model.policy.obs_to_tensor(normalized)
                distribution = model.policy.get_distribution(policy_input).distribution
                raw_actions = distribution.mean.cpu().numpy()
                critic_values = (
                    model.policy.predict_values(policy_input).flatten().cpu().numpy()
                )
            predicted = np.clip(
                raw_actions, model.action_space.low, model.action_space.high
            )
            residual = float(np.max(np.abs(predicted - actual)))
            if residual > 0.0001:
                raise ValueError(
                    f"Replay and checkpoint actions differ by {residual} for {episode['scenario']}."
                )
            result["episodes"][episode["scenario"]] = {
                "decisions": len(actual),
                "executed_action_reconstruction_max_error": residual,
                "raw_mean_bounds_clipping_counts": (np.abs(raw_actions) > 1)
                .sum(axis=0)
                .tolist(),
                "raw_mean_abs_peak_per_axis": np.abs(raw_actions).max(axis=0).tolist(),
                "raw_observation_abs_z_peaks": dict(
                    zip(
                        SPA_OBSERVATION_FIELDS,
                        np.abs(z).max(axis=0).tolist(),
                        strict=True,
                    )
                ),
                "observation_clipping_counts": dict(
                    zip(
                        SPA_OBSERVATION_FIELDS,
                        (np.abs(z) > normalization.clip_obs).sum(axis=0).tolist(),
                        strict=True,
                    )
                ),
                "critic_values": quantiles(critic_values),
            }
        if rms.count != frozen_normalization_count:
            raise RuntimeError("The replay changed frozen observation statistics.")
        return result
    finally:
        normalization.close()


def preview_probe(track: SpaTrack) -> dict:
    distances = (*LOOKAHEAD_M, *SPA_CURVATURE_LOOKAHEAD_M)
    stations = np.arange(0.0, track.length_m, 0.25)
    curvature = np.asarray([track.lookahead_curvatures(s, (0.0,))[0] for s in stations])
    result = {}
    for name, lo, hi in (
        ("La Source", 220, 500),
        ("Eau Rouge/Raidillon", 930, 1100),
        ("Kemmel braking and Les Combes", 2150, 2500),
        ("Prior failure at 6700 m", 6680, 6740),
    ):
        matches = np.flatnonzero((stations >= lo) & (stations <= hi))
        peak = int(matches[np.abs(curvature[matches]).argmax()])
        at_peak = float(stations[peak])
        result[name] = {
            "peak_abs_horizontal_curvature_inv_m": float(abs(curvature[peak])),
            "peak_station_m": at_peak,
            "local_grade_percent": 100 * track.surface_preview(at_peak, (0.0,))[0][0],
            "curvature_samples_inv_m_by_distance_to_peak_m": {
                offset: list(track.lookahead_curvatures(at_peak - offset, distances))
                for offset in (120, 180, 220, 260, 320)
            },
        }
    return {
        "curvature_distances_m": distances,
        "surface_distances_m": SPA_SURFACE_LOOKAHEAD_M,
        "regions": result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    track = SpaTrack.load()
    results = {
        "geometry_sha256": track.geometry_sha256,
        "straight_force_and_braking": braking_probe(),
        "preview": preview_probe(track),
        "checkpoint_inference": checkpoint_probe(
            track, args.checkpoint, args.evaluation
        ),
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
