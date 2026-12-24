"""Typed configuration and Gymnasium environment construction for RL runs."""

import tomllib
from dataclasses import dataclass, replace
from hashlib import file_digest
from math import isfinite
from pathlib import Path
from sysconfig import get_path
from typing import Any, Literal

import numpy as np

from formularl.analytical_track import AnalyticalTrack
from formularl.driving_env import (
    ANALYTICAL_OBSERVATION_SCHEMA,
    CONTROL_DT_S,
    OBSERVATION_FIELDS,
    REWARD_MODES,
    SPA_OBSERVATION_FIELDS,
    SPA_OBSERVATION_SCHEMA,
    SPA_PLAN_OBSERVATION_FIELDS,
    SPA_PLAN_OBSERVATION_SCHEMA,
    FormulaDrivingEnv,
    RewardMode,
)
from formularl.vehicle_forces import VehicleParameters

ROOT = Path(__file__).resolve().parents[1]
PROFILE_FILES = {
    "calibrated": "formula_vehicle_calibrated_spa.toml",
    "cornering": "formula_vehicle_spa_cornering.toml",
    "banked": "formula_vehicle_spa_banked.toml",
    "nominal": "formula_vehicle.toml",
}


@dataclass(frozen=True)
class PPOConfig:
    n_steps: int = 512
    batch_size: int = 128
    n_epochs: int = 5
    gae_lambda: float = 0.98
    clip_range: float = 0.2
    ent_coef: float = 0.0
    policy_std: float = 0.2


@dataclass(frozen=True)
class SACConfig:
    buffer_size: int = 100_000
    learning_starts: int = 500
    batch_size: int = 128
    train_freq: int = 4
    gradient_steps: int = 1
    tau: float = 0.005
    ent_coef: float | str = "auto_0.1"
    save_replay_buffer: bool = True


@dataclass(frozen=True)
class TrainingConfig:
    algorithm: Literal["ppo", "sac"] = "ppo"
    circuit: Literal["circle", "representative", "spa"] = "circle"
    vehicle_profile: Literal["calibrated", "cornering", "banked", "nominal"] = (
        "calibrated"
    )
    timesteps: int = 4_096
    seed: int = 1171
    evaluation_seeds: tuple[int, ...] = (2101, 2102, 2103)
    holdout_seeds: tuple[int, ...] = (3101, 3102, 3103, 3104, 3105)
    device: Literal["cpu", "cuda", "auto"] = "cpu"
    n_envs: int = 1
    # "batch" steps all Spa cars in one vectorized simulator.
    vec_env: Literal["dummy", "subproc", "batch"] = "dummy"
    network_arch: tuple[int, ...] = (64, 64)
    learning_rate: float = 0.0003
    gamma: float = 0.999
    eval_every: int = 2_048
    checkpoint_every: int = 2_048
    time_limit_s: float | None = None
    spa_geometry_path: str | None = None
    spa_plan_path: str | None = None
    # Open the rear wing in the DRS zones measured in qualifying.
    drs: bool = False
    start_station_m: float = 0.0
    randomize_start_station: bool = False
    # Read historical moving-start checkpoints for evaluation only.
    moving_start_probability: float = 0.0
    section_length_m: float | None = None
    # Share of vectorized resets drawn near the planned line and speed.
    plan_start_fraction: float = 0.0
    output_dir: str = "outputs/training/ppo-smoke"
    normalize_observations: bool = False
    normalize_rewards: bool = False
    randomize_starts: bool = True
    evaluation_randomize: bool = True
    reward_mode: RewardMode = "legacy"
    torch_threads: int = 1
    deterministic: bool = False
    sentry: bool = False
    ppo: PPOConfig = PPOConfig()
    sac: SACConfig = SACConfig()

    def __post_init__(self) -> None:
        choices = (
            (self.algorithm, ("ppo", "sac"), "algorithm"),
            (self.circuit, ("circle", "representative", "spa"), "circuit"),
            (self.vehicle_profile, PROFILE_FILES, "vehicle_profile"),
            (self.device, ("cpu", "cuda", "auto"), "device"),
            (self.vec_env, ("dummy", "subproc", "batch"), "vec_env"),
            (self.reward_mode, REWARD_MODES, "reward_mode"),
        )
        for value, allowed, name in choices:
            if value not in allowed:
                raise ValueError(f"{name} must be one of {tuple(allowed)}")
        for value in (
            self.timesteps,
            self.n_envs,
            self.torch_threads,
            *self.network_arch,
        ):
            if type(value) is not int or value < 1:
                raise ValueError(
                    "Timesteps, environment count, threads and widths must be positive integers."
                )
        if (
            not self.network_arch
            or not isinstance(self.output_dir, str)
            or not self.output_dir.strip()
        ):
            raise ValueError(
                "Provide at least one hidden layer and an output directory."
            )
        for value in (self.eval_every, self.checkpoint_every):
            if type(value) is not int or value < 0:
                raise ValueError(
                    "Evaluation and checkpoint frequencies must be nonnegative integers."
                )
        for value in (
            self.normalize_observations,
            self.normalize_rewards,
            self.randomize_starts,
            self.randomize_start_station,
            self.evaluation_randomize,
            self.deterministic,
            self.sentry,
            self.drs,
            self.sac.save_replay_buffer,
        ):
            if type(value) is not bool:
                raise ValueError("Training switches must be booleans.")
        if self.drs and self.circuit != "spa":
            raise ValueError("DRS zones exist only for circuit='spa'.")
        if self.time_limit_s is None:
            object.__setattr__(
                self, "time_limit_s", 300.0 if self.circuit == "spa" else 45.0
            )
        if not isfinite(self.time_limit_s) or self.time_limit_s < CONTROL_DT_S:
            raise ValueError(
                "The episode time limit must allow at least one control step."
            )
        if not isfinite(self.start_station_m):
            raise ValueError("Start station must be finite.")
        if not 0 <= self.moving_start_probability <= 1 or (
            self.moving_start_probability
            and (
                self.algorithm != "ppo"
                or not self.spa_plan_path
                or not self.randomize_starts
                or not self.randomize_start_station
                or self.section_length_m is None
            )
        ):
            raise ValueError(
                "Moving starts require randomized plan-conditioned PPO sections and a probability in [0,1]."
            )
        if self.vec_env == "batch" and (
            self.circuit != "spa"
            or self.reward_mode != "progress-v1"
            or not self.randomize_starts
            or not self.randomize_start_station
        ):
            raise ValueError(
                "The vectorized simulator requires Spa, progress-v1 and randomized starts."
            )
        if not 0 <= self.plan_start_fraction <= 1 or (
            self.plan_start_fraction
            and (self.vec_env != "batch" or self.spa_plan_path is None)
        ):
            raise ValueError(
                "Planned starts require vec_env='batch', a Spa plan and a share in [0, 1]."
            )
        if self.section_length_m is not None and (
            not isfinite(self.section_length_m) or self.section_length_m <= 0
        ):
            raise ValueError("Section distance must be finite and positive.")
        if self.spa_plan_path is not None and (
            self.circuit != "spa"
            or not isinstance(self.spa_plan_path, str)
            or not self.spa_plan_path.strip()
        ):
            raise ValueError("Provide a nonempty Spa plan path only for circuit='spa'.")
        if self.spa_geometry_path is not None and (
            self.circuit != "spa"
            or not isinstance(self.spa_geometry_path, str)
            or not self.spa_geometry_path.strip()
        ):
            raise ValueError(
                "Provide a nonempty Spa geometry path only for circuit='spa'."
            )
        if (
            not 0 < self.gamma <= 1
            or not isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("Use gamma in (0, 1] and a finite positive learning rate.")
        if not self.evaluation_seeds or not self.holdout_seeds:
            raise ValueError("Provide development evaluation and holdout seeds.")
        seeds = (self.seed, *self.evaluation_seeds, *self.holdout_seeds)
        if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
            raise ValueError("Seeds must be unsigned 32-bit integers.")
        if self.seed + self.n_envs > 2**32:
            raise ValueError("The training worker seed range exceeds 32 bits.")
        if len(set(seeds)) != len(seeds) or any(
            self.seed <= seed < self.seed + self.n_envs for seed in seeds[1:]
        ):
            raise ValueError(
                "Training workers, development evaluation and holdout require distinct seeds."
            )
        if self.algorithm == "ppo":
            ppo = self.ppo
            if (
                any(
                    type(value) is not int
                    for value in (ppo.n_steps, ppo.batch_size, ppo.n_epochs)
                )
                or ppo.n_steps < 1
                or ppo.batch_size < 2
                or ppo.n_epochs < 1
                or (ppo.n_steps * self.n_envs) % ppo.batch_size
                or not 0 <= ppo.gae_lambda <= 1
                or not 0 < ppo.clip_range < 1
                or not isfinite(ppo.ent_coef)
                or ppo.ent_coef < 0
                or not 0 < ppo.policy_std <= 1
            ):
                raise ValueError(
                    "Invalid PPO settings. A batch must divide the flattened rollout."
                )
        else:
            sac = self.sac
            sizes = (
                sac.buffer_size,
                sac.batch_size,
                sac.train_freq,
                sac.gradient_steps,
            )
            if (
                any(type(value) is not int or value < 1 for value in sizes)
                or type(sac.learning_starts) is not int
                or sac.learning_starts < 0
                or sac.buffer_size < max(sac.batch_size, self.n_envs)
                or not 0 < sac.tau <= 1
            ):
                raise ValueError(
                    "Invalid SAC buffer, update or target-network settings."
                )
            if sac.ent_coef != "auto":
                value = sac.ent_coef
                automatic = isinstance(value, str) and value.startswith("auto_")
                entropy = float(value.removeprefix("auto_")) if automatic else value
                if (
                    not isinstance(entropy, (int, float))
                    or not isfinite(entropy)
                    or entropy < 0
                    or (automatic and entropy == 0)
                ):
                    raise ValueError(
                        "SAC ent_coef must be nonnegative, 'auto', or 'auto_<positive value>'."
                    )

    @property
    def observation_schema(self) -> str:
        if self.spa_plan_path is not None:
            return SPA_PLAN_OBSERVATION_SCHEMA
        return (
            SPA_OBSERVATION_SCHEMA
            if self.circuit == "spa"
            else ANALYTICAL_OBSERVATION_SCHEMA
        )

    @property
    def observation_fields(self) -> tuple[str, ...]:
        if self.spa_plan_path is not None:
            return SPA_PLAN_OBSERVATION_FIELDS
        return SPA_OBSERVATION_FIELDS if self.circuit == "spa" else OBSERVATION_FIELDS


def spa_plan_identity(config: TrainingConfig) -> dict[str, str] | None:
    if config.spa_plan_path is None:
        return None
    path = Path(config.spa_plan_path)
    identity = {}
    for key, file in (
        ("sha256", path),
        ("manifest_sha256", path.with_suffix(".manifest.json")),
    ):
        with file.open("rb") as stream:
            identity[key] = file_digest(stream, "sha256").hexdigest()
    return identity


def transfer_plan(config, path, normalization, provenance):
    """Change only the frozen profile after load_policy verifies the source."""
    from formularl.spa_racing_plan import RacingPlan

    if config.algorithm != "ppo" or config.observation_schema != "spa-plan-v1":
        raise ValueError("Plan transfer requires a plan-conditioned PPO checkpoint")
    if (
        normalization is None
        or not normalization.norm_obs
        or normalization.training
        or normalization.norm_reward
    ):
        raise ValueError("Plan transfer requires frozen observation normalization")
    original = Path(config.spa_plan_path)
    source = RacingPlan.load(original)
    target = RacingPlan.load(path)
    if source.metadata["plan_sha256"] != provenance["racing_plan_sha256"]:
        raise ValueError("Checkpoint source plan changed")
    if source.metadata["plan_sha256"] == target.metadata["plan_sha256"]:
        raise ValueError("Transfer requires a different speed profile")
    with np.load(original) as a, np.load(path) as b:
        profile = {
            "speed_mps",
            "speed_cap_mps",
            "segment_acceleration_mps2",
            "cumulative_time_s",
        }
        if set(a.files) != set(b.files) or any(
            not np.array_equal(a[key], b[key]) for key in set(a.files) - profile
        ):
            raise ValueError("Plan transfer requires the identical frozen line")
    # The environment separately validates the destination against the live
    # track, banking, vehicle, road and observation/action spaces.
    for key in (
        "geometry_sha256",
        "historical_bank",
        "vehicle_parameters_sha256",
        "road_parameters_sha256",
    ):
        if source.metadata["context"][key] != target.metadata["context"][key]:
            raise ValueError(f"Incompatible transfer plan context: {key}")
    candidate = replace(config, spa_plan_path=str(path))
    provenance.update(
        plan_transfer="zero-shot-development",
        original_racing_plan=str(original.resolve()),
        original_racing_plan_sha256=source.metadata["plan_sha256"],
        original_manifest_sha256=spa_plan_identity(config)["manifest_sha256"],
        racing_plan=str(path.resolve()),
        racing_plan_sha256=target.metadata["plan_sha256"],
        racing_plan_manifest_sha256=spa_plan_identity(candidate)["manifest_sha256"],
    )
    return candidate


def config_from_dict(values: dict[str, Any]) -> TrainingConfig:
    settings = dict(values)
    for key in ("network_arch", "evaluation_seeds", "holdout_seeds"):
        if key in settings:
            settings[key] = tuple(settings[key])
    for key, section in (("ppo", PPOConfig), ("sac", SACConfig)):
        if key in settings:
            settings[key] = section(**settings[key])
    return TrainingConfig(**settings)


def load_config(path: Path | str) -> TrainingConfig:
    with Path(path).open("rb") as stream:
        return config_from_dict(tomllib.load(stream))


def profile_path(profile: str) -> Path:
    filename = PROFILE_FILES[profile]
    checkout = ROOT / "configs" / filename
    installed = Path(get_path("data")) / "share" / "formularl" / "configs" / filename
    return checkout if checkout.is_file() else installed


def spa_geometry_path(config: TrainingConfig) -> Path:
    from formularl.spa_track import DEFAULT_SPA_GEOMETRY

    if config.spa_geometry_path is not None:
        return Path(config.spa_geometry_path)
    return ROOT / DEFAULT_SPA_GEOMETRY


def make_driving_env(
    config: TrainingConfig, *, evaluation: bool = False
) -> FormulaDrivingEnv:
    if config.circuit == "spa":
        from formularl.spa_track import SPA_DRS_ZONES_M, SpaTrack

        track = SpaTrack.load(spa_geometry_path(config))
        if config.drs:
            # Other circuits list their zones in the manifest.
            zones = track.manifest.get("drs_zones_m")
            if zones is None:
                if "geographic_transform" not in track.manifest:
                    raise ValueError("This track file does not list DRS zones")
                zones = SPA_DRS_ZONES_M
            track.drs_zones = tuple(map(tuple, zones))
    else:
        track = (
            AnalyticalTrack.circle()
            if config.circuit == "circle"
            else AnalyticalTrack.circuit()
        )
    racing_plan = None
    if config.spa_plan_path is not None:
        from formularl.spa_racing_plan import RacingPlan

        racing_plan = RacingPlan.load(Path(config.spa_plan_path))
    return FormulaDrivingEnv(
        track,
        VehicleParameters.load(profile_path(config.vehicle_profile)),
        time_limit_s=config.time_limit_s,
        start_station_m=config.start_station_m,
        section_length_m=None if evaluation else config.section_length_m,
        reward_mode=config.reward_mode,
        racing_plan=racing_plan,
    )
