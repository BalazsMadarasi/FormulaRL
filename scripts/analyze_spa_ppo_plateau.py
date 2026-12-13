"""Reproduce the pre-imitation Spa PPO diagnostics from protected artifacts."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from formularl.driving_env import SPA_OBSERVATION_FIELDS
from formularl.spa_track import SpaTrack
from formularl.training import load_policy, read_checkpoint
from formularl.training_config import config_from_dict, make_driving_env

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = {
    "pilot_final": ("ppo-spa-pilot", "final-000000102400", "spa-pilot-final"),
    "500k_selected": ("ppo-spa-500k", "periodic-000000131072", "spa-500k-best"),
    "500k_final": ("ppo-spa-500k", "final-000000503808", None),
    "1m_selected": ("ppo-spa-1m", "periodic-000000606208", "spa-1m-best"),
    "1m_final": ("ppo-spa-1m", "final-000001003520", "spa-1m-final"),
}
REGIONS = ((2700.0, 2910.0), (6530.0, 6780.0))
OPTIMIZATION_TAGS = (
    "train/approx_kl",
    "train/clip_fraction",
    "train/value_loss",
    "train/explained_variance",
    "train/std",
    "train/entropy_loss",
    "formularl/outcome_section_complete_rate",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def distribution(values: pd.Series | np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "rms": float(np.sqrt(np.mean(values**2))),
        "p05": float(np.quantile(values, 0.05)),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def actions(rows: pd.DataFrame) -> dict[str, Any]:
    decisions = rows.dropna(subset=["steering_action"])
    steer = decisions.steering_action
    pedal = decisions.longitudinal_action
    return {
        "decisions": len(decisions),
        "steering": distribution(steer),
        "longitudinal": distribution(pedal),
        "throttle": distribution(decisions.throttle),
        "brake": distribution(decisions.brake),
        "throttle_fraction": float((pedal > 0).mean()),
        "brake_fraction": float((pedal < 0).mean()),
        "steering_saturated_fraction": float((steer.abs() >= 0.999).mean()),
        "pedal_saturated_fraction": float((pedal.abs() >= 0.999).mean()),
        "lateral_m": distribution(decisions.lateral_m),
        "positive_lateral_fraction": float((decisions.lateral_m > 0).mean()),
        "heading_error_rad": distribution(decisions.heading_error_rad),
    }


def saved_development(
    training: Path,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    runs = {}
    trajectories = {}
    for label, (run_name, checkpoint_name, evaluation_name) in RUNS.items():
        run = training / run_name
        manifest = read_checkpoint(run / "checkpoints" / checkpoint_name)
        step = manifest["timesteps"]
        evaluation = next(
            row
            for row in read_json(run / "evaluation.json")
            if row["timesteps"] == step
        )
        # TensorBoard writes each run into its own child under tensorboard/.
        events = EventAccumulator(
            str(next((run / "tensorboard").rglob("events.out*"))),
            size_guidance={"scalars": 0},
        )
        events.Reload()
        scalars = {}
        for tag in OPTIMIZATION_TAGS:
            history = [event for event in events.Scalars(tag) if event.step <= step]
            if not history:
                continue
            sample = history[-1]
            scalars[tag] = {
                "latest_step": sample.step,
                "latest": sample.value,
                "last_10_distribution": distribution(
                    np.asarray([event.value for event in history[-10:]])
                ),
            }
        result = {
            "checkpoint": str(run / "checkpoints" / checkpoint_name),
            "checkpoint_timesteps": step,
            "config": manifest["config"],
            "development_summary": evaluation["summary"],
            "latest_logged_optimization": scalars,
        }
        if evaluation_name is not None:
            directory = training / "evaluation" / evaluation_name
            saved = read_json(directory / "evaluation.json")
            result["standalone_summary"] = saved["summary"]
            result["rollouts"] = {}
            for entry in saved["episodes"]:
                seed = entry["seed"]
                rows = pd.read_csv(directory / entry["trajectory_csv"])
                trajectories[f"{label}/{seed}"] = rows
                end = rows.iloc[-1]
                result["rollouts"][str(seed)] = {
                    **entry,
                    "start_station_m": float(rows.station_m.iloc[0]),
                    "end_station_m": float(end.station_m),
                    "terminal_lateral_m": float(end.lateral_m),
                    "terminal_heading_error_rad": float(end.heading_error_rad),
                    "terminal_forward_speed_mps": float(end.speed_mps),
                    "controls": actions(rows),
                }
        runs[label] = result
    return runs, trajectories


def replay_critic(checkpoint: Path, seeds: tuple[int, ...]) -> dict[str, Any]:
    model, normalization, manifest = load_policy(checkpoint, device="cpu")
    if normalization is None or normalization.training or normalization.norm_reward:
        raise RuntimeError("Expected frozen observation normalization only.")
    config = config_from_dict(manifest["config"])
    rms = normalization.obs_rms
    if isinstance(rms, dict):
        raise TypeError("Expected the flat spa-v1 observation schema.")
    raw_mean = rms.mean
    raw_std = np.sqrt(rms.var)
    result: dict[str, Any] = {
        "rms_count": rms.count,
        "clip_obs": normalization.clip_obs,
        "stats": {
            field: {"mean": float(mean), "std": float(std)}
            for field, mean, std in zip(
                SPA_OBSERVATION_FIELDS, raw_mean, raw_std, strict=True
            )
        },
        "actor_gaussian_std": model.policy.log_std.detach().exp().tolist(),
        "episodes": {},
    }
    try:
        with make_driving_env(config, evaluation=True) as env:
            for seed in seeds:
                observation, info = env.reset(
                    seed=seed, options={"randomize": True, "randomize_station": True}
                )
                raw, rewards = [], []
                while True:
                    raw.append(observation)
                    action, _ = model.predict(
                        normalization.normalize_obs(observation), deterministic=True
                    )
                    observation, reward, terminated, truncated, info = env.step(action)
                    rewards.append(reward)
                    if terminated or truncated:
                        break
                batch = np.asarray(raw)
                with torch.no_grad():
                    inputs, _ = model.policy.obs_to_tensor(
                        normalization.normalize_obs(batch)
                    )
                    values = model.policy.predict_values(inputs).flatten().numpy()
                z = (batch - raw_mean) / np.sqrt(rms.var + normalization.epsilon)
                next_values = np.r_[values[1:], 0.0]
                if truncated:
                    raise RuntimeError(
                        "The archived failure probe unexpectedly timed out."
                    )
                advantages = np.zeros(len(rewards))
                delta = rewards + config.gamma * next_values - values
                for index in range(len(delta) - 1, -1, -1):
                    following = (
                        0.0 if index == len(delta) - 1 else advantages[index + 1]
                    )
                    advantages[index] = delta[index] + (
                        config.gamma * config.ppo.gae_lambda * following
                    )
                result["episodes"][str(seed)] = {
                    "outcome": info["outcome"],
                    "end_station_m": info["station_m"],
                    "steps": len(rewards),
                    "critic_values": distribution(values),
                    "raw_gae_advantages": distribution(advantages),
                    "terminal_reward": rewards[-1],
                    "value_before_failure": float(values[-1]),
                    "final_raw_z": dict(
                        zip(SPA_OBSERVATION_FIELDS, z[-1].tolist(), strict=True)
                    ),
                    "fraction_clipped": dict(
                        zip(
                            SPA_OBSERVATION_FIELDS,
                            (np.abs(z) > normalization.clip_obs).mean(axis=0).tolist(),
                            strict=True,
                        )
                    ),
                }
        if normalization.obs_rms.count != result["rms_count"]:
            raise RuntimeError("Evaluation mutated normalization statistics.")
    finally:
        normalization.close()
    return result


def local_geometry(
    track: SpaTrack, trajectories: dict[str, pd.DataFrame], output: Path
) -> dict[str, Any]:
    figure, axes = plt.subplots(3, 2, sharex="col", figsize=(13, 8))
    result = {}
    colors = {"expert": "black", "1m_selected": "#275DAD", "1m_final": "#BB4D00"}
    for column, (start, end) in enumerate(REGIONS):
        frames = [track.frame(float(s)) for s in np.arange(start, end + 1)]
        stations = [frame.station_m for frame in frames]
        left = [frame.left_limit_m for frame in frames]
        right = [frame.right_limit_m for frame in frames]
        curvature = [frame.curvature_inv_m for frame in frames]
        bounds, speed, curve = axes[:, column]
        bounds.fill_between(stations, right, left, color="0.92", label="CG limits")
        curve.plot(stations, curvature, color="0.3", label="Horizontal curvature")
        at_stations = (
            (2800, 2840, 2860, 2872, 2890)
            if column == 0
            else (6530, 6610, 6650, 6700, 6719, 6760)
        )
        region = {
            "geometry_samples": [
                {
                    "station_m": s,
                    "left_limit_m": track.frame(s).left_limit_m,
                    "right_limit_m": track.frame(s).right_limit_m,
                    "curvature_inv_m": track.frame(s).curvature_inv_m,
                }
                for s in at_stations
            ],
            "trajectories": {},
        }
        for name, rows in trajectories.items():
            policy = name.partition("/")[0]
            if policy not in colors:
                continue
            subset = rows[rows.station_m.between(start, end)]
            if subset.empty:
                continue
            region["trajectories"][name] = actions(subset)
            color = colors[policy]
            bounds.plot(subset.station_m, subset.lateral_m, label=name, color=color)
            speed.plot(subset.station_m, subset.speed_mps * 3.6, color=color)
            last = rows.iloc[-1]
            if name != "expert" and start <= last.station_m <= end:
                bounds.scatter(last.station_m, last.lateral_m, color=color, marker="x")
        result[f"{start:g}-{end:g}m"] = region
        bounds.set_title(f"Station {start:g}–{end:g} m")
        bounds.set_ylabel("Lateral offset (m)")
        bounds.legend(loc="best", fontsize=8)
        speed.set_ylabel("Forward speed (km/h)")
        curve.set_ylabel("Curvature (1/m)")
        curve.set_xlabel("Spa simulation station (m)")
        for axis in (bounds, speed, curve):
            axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=Path("outputs/training"))
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/training/milestone7/diagnostics")
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for filename in ("plateau.json", "plateau_sections.png"):
        path = args.output / filename
        if path.exists():
            raise FileExistsError(path)
    start = perf_counter()
    torch.set_num_threads(1)
    runs, trajectories = saved_development(args.training)
    controller_path = Path("outputs/spa_simulation/validation/default.csv")
    expert = pd.read_csv(controller_path).rename(
        columns={"pedal_action": "longitudinal_action"}
    )
    trajectories["expert"] = expert
    for name in ("1m_selected", "1m_final"):
        run = runs[name]
        replay = replay_critic(Path(run["checkpoint"]), (2101, 2103))
        for seed, episode in replay["episodes"].items():
            saved = run["rollouts"][seed]
            if (
                episode["outcome"] != saved["outcome"]
                or abs(episode["end_station_m"] - saved["end_station_m"]) > 0.001
            ):
                raise RuntimeError(
                    f"Replay diverged from the archived rollout {name}/{seed}."
                )
        run["critic_and_normalization"] = replay
    result = {
        "runs": runs,
        "expert_source": str(controller_path),
        "expert_controls": actions(expert),
        "local_geometry": local_geometry(
            SpaTrack.load(), trajectories, args.output / "plateau_sections.png"
        ),
        "elapsed_wall_s": perf_counter() - start,
    }
    path = args.output / "plateau.json"
    with path.open("x", encoding="utf-8") as file:
        file.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
