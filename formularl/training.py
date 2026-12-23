"""Stable Baselines3 training, portable checkpoints and run provenance."""

import hashlib
import json
import math
import os
import platform
import random
import subprocess
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecEnv,
    VecEnvWrapper,
    VecNormalize,
)

from formularl.driving_env import (
    ANALYTICAL_OBSERVATION_SCHEMA,
)
from formularl.training_config import (
    PROFILE_FILES,
    ROOT,
    TrainingConfig,
    config_from_dict,
    make_driving_env,
    profile_path,
    spa_geometry_path,
    spa_plan_identity,
)
from formularl.training_observability import OperationalMonitor, operational_monitor

ALGORITHMS = {"ppo": PPO, "sac": SAC}
CHECKPOINT_VERSION = 1
OUTCOMES = (
    "lap_complete",
    "section_complete",
    "off_track",
    "physics_domain",
    "invalid_geometry",
    "wrong_way",
    "time_limit",
)
LOW_SPEED_STATUSES = {"unsupported_low_speed", "stopped", "stationary"}
PROGRESS_INTERVAL_S = 20


class DrivingMonitor(Monitor):
    """Aggregate physical metrics once per control step and emit on episode end."""

    def __init__(self, config: TrainingConfig) -> None:
        env = make_driving_env(config)
        super().__init__(env)
        self.randomize = config.randomize_starts
        self.randomize_station = config.randomize_start_station

    def reset(self, **kwargs):
        options = kwargs.pop("options", None) or {}
        options = {
            "randomize": self.randomize,
            "randomize_station": self.randomize_station
            and "start_station_m" not in options,
            **options,
        }
        self.speed_sum = self.speed_max = self.lateral_sq_sum = self.lateral_max = 0.0
        self.front_utilization = self.rear_utilization = 0.0
        return super().reset(options=options, **kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        speed = info["state"].u_mps
        lateral = abs(info["lateral_m"])
        self.speed_sum += speed
        self.speed_max = max(self.speed_max, speed)
        self.lateral_sq_sum += lateral * lateral
        self.lateral_max = max(self.lateral_max, lateral)
        self.front_utilization = max(
            self.front_utilization, info["peak_front_utilization"]
        )
        self.rear_utilization = max(
            self.rear_utilization, info["peak_rear_utilization"]
        )
        if terminated or truncated:
            episode = info["episode"]
            episode.update(
                outcome=info["outcome"],
                lap_time_s=info["lap_time_s"],
                progress_fraction=info["progress_m"] / info["episode_distance_m"],
                low_speed_exit=info["physics_status"] in LOW_SPEED_STATUSES,
                mean_speed_mps=self.speed_sum / episode["l"],
                max_speed_mps=self.speed_max,
                rms_lateral_m=math.sqrt(self.lateral_sq_sum / episode["l"]),
                max_abs_lateral_m=self.lateral_max,
                peak_front_utilization=self.front_utilization,
                peak_rear_utilization=self.rear_utilization,
            )
        return obs, reward, terminated, truncated, info


class TimedDrivingVecEnv(VecEnvWrapper):
    """Measure vector stepping wall time, including normalization and IPC."""

    def __init__(self, venv: VecEnv) -> None:
        super().__init__(venv)
        self.step_seconds = 0.0
        self.step_started = 0.0

    def reset(self):
        return self.venv.reset()

    def step_async(self, actions) -> None:
        self.step_started = perf_counter()
        self.venv.step_async(actions)

    def step_wait(self):
        result = self.venv.step_wait()
        self.step_seconds += perf_counter() - self.step_started
        return result


def configure_torch(config: TrainingConfig) -> str:
    os.environ["OMP_NUM_THREADS"] = str(config.torch_threads)
    os.environ["MKL_NUM_THREADS"] = str(config.torch_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(config.torch_threads)
    if config.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(config.torch_threads)
    torch.use_deterministic_algorithms(config.deterministic)
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot use a CUDA device.")
    device = config.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    set_random_seed(config.seed, using_cuda=device == "cuda")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = config.deterministic
    return device


def make_vec_env(
    config: TrainingConfig, *, normalization_path: Path | None = None
) -> VecEnv:
    if config.vec_env == "batch":
        from formularl.batch_env import BatchSpaEnv

        env = BatchSpaEnv.from_config(config)
    else:
        factories = [partial(DrivingMonitor, config) for _ in range(config.n_envs)]
        env = (
            DummyVecEnv(factories)
            if config.vec_env == "dummy"
            else SubprocVecEnv(factories, start_method="spawn")
        )
    try:
        env.seed(config.seed)
        if normalization_path is not None:
            return VecNormalize.load(str(normalization_path), env)
        if config.normalize_observations or config.normalize_rewards:
            return VecNormalize(
                env,
                norm_obs=config.normalize_observations,
                norm_reward=config.normalize_rewards,
                gamma=config.gamma,
            )
        return env
    except BaseException:
        env.close()
        raise


def make_model(
    config: TrainingConfig, vec_env: VecEnv, *, tensorboard_log: Path | None = None
) -> PPO | SAC:
    settings = asdict(config.ppo if config.algorithm == "ppo" else config.sac)
    policy_kwargs: dict[str, Any] = {"net_arch": list(config.network_arch)}
    if config.algorithm == "ppo":
        policy_kwargs["log_std_init"] = math.log(settings.pop("policy_std"))
    else:
        settings.pop("save_replay_buffer")
    return ALGORITHMS[config.algorithm](
        "MlpPolicy",
        vec_env,
        device=config.device,
        seed=config.seed,
        policy_kwargs=policy_kwargs,
        learning_rate=config.learning_rate,
        gamma=config.gamma,
        tensorboard_log=None if tensorboard_log is None else str(tensorboard_log),
        **settings,
    )


def _json_write(path: Path, payload: Any) -> None:
    with NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf-8", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-c", f"safe.directory={ROOT.as_posix()}", "-C", str(ROOT), *args],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _hardware() -> dict:
    cpu_name = platform.processor()
    ram_bytes = None
    if os.name == "nt":
        import ctypes
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            cpu_name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        ram_kib = ctypes.c_ulonglong()
        if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(
            ctypes.byref(ram_kib)
        ):
            ram_bytes = ram_kib.value * 1024
    elif hasattr(os, "sysconf"):
        try:
            ram_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except ValueError:
            pass
        if Path("/proc/cpuinfo").is_file():
            fields = Path("/proc/cpuinfo").read_text().splitlines()
            cpu_name = next(
                (
                    line.split(":", 1)[1].strip()
                    for line in fields
                    if line.startswith("model name")
                ),
                cpu_name,
            )
    cuda_available = torch.cuda.is_available()
    gpu = torch.cuda.get_device_properties(0) if cuda_available else None
    return {
        "platform": platform.platform(),
        "cpu": cpu_name,
        "logical_cpu_count": os.cpu_count(),
        "installed_ram_bytes": ram_bytes,
        "cuda_available": cuda_available,
        "cuda_runtime": torch.version.cuda,
        "gpu": None
        if gpu is None
        else {
            "name": gpu.name,
            "vram_bytes": gpu.total_memory,
            "capability": [gpu.major, gpu.minor],
        },
    }


def run_metadata(config: TrainingConfig, device: str) -> dict:
    packages = {}
    for package in (
        "formula-rl",
        "numpy",
        "gymnasium",
        "torch",
        "stable-baselines3",
        "tensorboard",
        "sentry-sdk",
    ):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    hashes = {
        str(path.relative_to(ROOT).as_posix()): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for directory in ("formularl", "scripts")
        for path in sorted((ROOT / directory).glob("*.py"))
    }
    for profile in PROFILE_FILES:
        path = profile_path(profile)
        hashes[f"configs/{path.name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    git_status = _git("status", "--porcelain")
    metadata = {
        "started_utc": datetime.now(UTC).isoformat(),
        "config": asdict(config),
        "observation_schema": config.observation_schema,
        "resolved_device": device,
        "python": platform.python_version(),
        "packages": packages,
        "hardware": _hardware(),
        "git_revision": _git("rev-parse", "HEAD"),
        "git_dirty": None if git_status is None else bool(git_status),
        "source_sha256": hashes,
        "seeds": {
            "policy": config.seed,
            "workers": list(range(config.seed, config.seed + config.n_envs)),
            "evaluation": config.evaluation_seeds,
            "holdout": config.holdout_seeds,
        },
    }
    if config.circuit == "spa":
        metadata["simulation_geometry_sha256"] = _spa_geometry_digest(config)
    if config.spa_plan_path is not None:
        metadata["racing_plan"] = spa_plan_identity(config)
    return metadata


def _spa_geometry_digest(config: TrainingConfig) -> str:
    return hashlib.sha256(spa_geometry_path(config).read_bytes()).hexdigest()


def _check_checkpoint_geometry(config: TrainingConfig, manifest: dict) -> None:
    if config.spa_plan_path is not None:
        metadata = manifest["run_metadata"]
        identity = spa_plan_identity(config)
        profile = profile_path(config.vehicle_profile)
        if (
            metadata.get("racing_plan") != identity
            or metadata["source_sha256"].get(f"configs/{profile.name}")
            != hashlib.sha256(profile.read_bytes()).hexdigest()
        ):
            raise ValueError(
                "Checkpoint Spa plan or vehicle profile fingerprint differs."
            )
    if config.circuit == "spa":
        recorded = manifest["run_metadata"].get("simulation_geometry_sha256")
        if recorded != _spa_geometry_digest(config):
            raise ValueError(
                "Checkpoint Spa simulation geometry checksum differs from the current artifact."
            )


def read_checkpoint(checkpoint: Path | str) -> dict:
    root = Path(checkpoint)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported checkpoint schema in {root}")
    config = config_from_dict(manifest["config"])
    schema = manifest.get("observation_schema", ANALYTICAL_OBSERVATION_SCHEMA)
    if schema != config.observation_schema:
        raise ValueError(
            f"Checkpoint observation schema {schema!r} is incompatible with {config.observation_schema!r}."
        )
    expected = {"model.zip"}
    if config.normalize_observations or config.normalize_rewards:
        expected.add("normalization.pkl")
    if config.algorithm == "sac" and config.sac.save_replay_buffer:
        expected.add("replay_buffer.pkl")
    if set(manifest["files"]) != expected:
        raise ValueError(
            "Checkpoint manifest lists the wrong files for its configuration."
        )
    for name in sorted(expected):
        if (root / name).stat().st_size != manifest["files"][name]:
            raise ValueError(f"Checkpoint contains an incomplete {name}")
    return manifest


def load_policy(
    checkpoint: Path | str, device: str = "cpu"
) -> tuple[PPO | SAC, VecNormalize | None, dict]:
    root = Path(checkpoint)
    manifest = read_checkpoint(root)
    config = config_from_dict(manifest["config"])
    _check_checkpoint_geometry(config, manifest)
    model = ALGORITHMS[config.algorithm].load(root / "model.zip", device=device)
    if model.observation_space.shape != (
        len(config.observation_fields),
    ) or model.action_space.shape != (2,):
        raise ValueError(
            "Checkpoint model spaces are incompatible with its driving observation schema."
        )
    _check_checkpoint_counters(model, manifest)
    normalization = None
    if "normalization.pkl" in manifest["files"]:
        dummy = DummyVecEnv([partial(make_driving_env, config)])
        try:
            normalization = VecNormalize.load(str(root / "normalization.pkl"), dummy)
            normalization.training = False
            normalization.norm_reward = False
        except BaseException:
            dummy.close()
            raise
    return model, normalization, manifest


def _check_checkpoint_counters(model: PPO | SAC, manifest: dict) -> None:
    if (
        model.num_timesteps != manifest["timesteps"]
        or model._n_updates != manifest["optimization_updates"]
    ):
        raise ValueError("Checkpoint model counters differ from its manifest.")


def _finite_policy(model: PPO | SAC) -> None:
    if (
        not torch.stack(
            [
                parameter.detach().isfinite().all()
                for parameter in model.policy.parameters()
            ]
        )
        .all()
        .item()
    ):
        raise FloatingPointError("The learned policy contains nonfinite parameters.")


def _optimizer_steps(model: PPO | SAC) -> int:
    if isinstance(model, PPO):
        return model._n_updates * model.n_steps * model.n_envs // model.batch_size
    return model._n_updates


def save_checkpoint(
    destination: Path,
    model: PPO | SAC,
    config: TrainingConfig,
    metadata: dict,
    history: list,
    *,
    kind: str,
) -> None:
    """Publish a complete checkpoint bundle in one filesystem operation."""
    _finite_policy(model)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(prefix=".staging-", dir=destination.parent) as scratch:
        temporary = Path(scratch) / "bundle"
        temporary.mkdir()
        model.save(temporary / "model.zip")
        normalization = model.get_vec_normalize_env()
        if normalization is not None:
            normalization.save(str(temporary / "normalization.pkl"))
        if isinstance(model, SAC) and config.sac.save_replay_buffer:
            model.save_replay_buffer(temporary / "replay_buffer.pkl")
        manifest = {
            "schema_version": CHECKPOINT_VERSION,
            "kind": kind,
            "config": asdict(config),
            "observation_schema": config.observation_schema,
            "timesteps": model.num_timesteps,
            "optimization_updates": model._n_updates,
            "optimizer_steps_per_network": _optimizer_steps(model),
            "run_metadata": metadata,
            "evaluation_history": history,
            "files": {p.name: p.stat().st_size for p in temporary.iterdir()},
        }
        _json_write(temporary / "manifest.json", manifest)
        temporary.rename(destination)


def copy_ppo_actor(source: PPO, target: PPO) -> None:
    """Copy the deterministic actor and any compatible learned actor features."""
    if (
        source.observation_space != target.observation_space
        or source.action_space != target.action_space
        or source.policy.net_arch != target.policy.net_arch
        or type(source.policy) is not type(target.policy)
        or type(source.policy.action_dist) is not type(target.policy.action_dist)
        or source.policy.squash_output != target.policy.squash_output
        or source.policy.activation_fn is not target.policy.activation_fn
        or type(source.policy.pi_features_extractor)
        is not type(target.policy.pi_features_extractor)
    ):
        raise ValueError("Incompatible PPO actor architecture or action semantics.")
    for source_module, target_module in (
        (source.policy.pi_features_extractor, target.policy.pi_features_extractor),
        (
            source.policy.mlp_extractor.policy_net,
            target.policy.mlp_extractor.policy_net,
        ),
        (source.policy.action_net, target.policy.action_net),
    ):
        target_module.load_state_dict(source_module.state_dict())


def _initialize_ppo_actor(model: PPO, config: TrainingConfig, checkpoint: Path) -> dict:
    source, source_norm, manifest = load_policy(checkpoint, device=str(model.device))
    try:
        source_config = config_from_dict(manifest["config"])
        target_norm = model.get_vec_normalize_env()
        if (
            not isinstance(source, PPO)
            or source_norm is None
            or target_norm is None
            or not source_norm.norm_obs
            or not target_norm.norm_obs
        ):
            raise ValueError(
                "PPO actor initialization requires normalized PPO policies."
            )
        profile = profile_path(config.vehicle_profile)
        if (
            source_config.circuit != config.circuit
            or source_config.vehicle_profile != config.vehicle_profile
            or manifest["run_metadata"]["source_sha256"].get(f"configs/{profile.name}")
            != hashlib.sha256(profile.read_bytes()).hexdigest()
        ):
            raise ValueError(
                "Source actor uses a different circuit or vehicle profile."
            )
        _check_checkpoint_geometry(config, manifest)
        copy_ppo_actor(source, model)
        # Compare actual public observations, under both inference transforms.
        with make_driving_env(config, evaluation=True) as verification:
            raw = np.stack(
                [verification.reset(seed=config.seed)[0]]
                + [
                    verification.reset(
                        seed=(config.seed + sample) % 2**32,
                        options={"randomize": True, "randomize_station": True},
                    )[0]
                    for sample in range(1, 32)
                ]
            )
        left = source_norm.normalize_obs(raw)
        right = target_norm.normalize_obs(raw)
        np.testing.assert_array_equal(left, right)
        np.testing.assert_array_equal(
            source_norm.obs_rms.mean, target_norm.obs_rms.mean
        )
        np.testing.assert_array_equal(source_norm.obs_rms.var, target_norm.obs_rms.var)
        if source_norm.obs_rms.count != target_norm.obs_rms.count:
            raise ValueError("PPO normalization sample count differs from the source.")
        source_actions = source.predict(left, deterministic=True)[0]
        target_actions = model.predict(right, deterministic=True)[0]
        np.testing.assert_allclose(source_actions, target_actions, atol=1e-6, rtol=0)
        if model.policy.optimizer.state:
            raise RuntimeError(
                "Actor initialization unexpectedly populated the optimizer."
            )
        exploration_std = model.policy.log_std.detach().exp()
        torch.testing.assert_close(
            exploration_std, torch.full_like(exploration_std, config.ppo.policy_std)
        )
        return {
            "checkpoint": str(checkpoint),
            "model_sha256": hashlib.sha256(
                (checkpoint / "model.zip").read_bytes()
            ).hexdigest(),
            "normalization_sha256": hashlib.sha256(
                (checkpoint / "normalization.pkl").read_bytes()
            ).hexdigest(),
            "observation_count": target_norm.obs_rms.count,
            "normalization_frozen": not target_norm.training,
            "deterministic_action_check_samples": len(raw),
            "deterministic_action_max_error": float(
                np.max(np.abs(source_actions - target_actions))
            ),
            "critic": "fresh SB3 value network and head",
            "optimizer": "fresh SB3 optimizer",
            "exploration_std": config.ppo.policy_std,
            "initial_policy_std_by_action": exploration_std.cpu().tolist(),
            "source_policy_std_by_action": source.policy.log_std.detach()
            .exp()
            .cpu()
            .tolist(),
            "initial_optimizer_learning_rates": [
                group["lr"] for group in model.policy.optimizer.param_groups
            ],
            "initial_learning_rate_schedule": float(model.lr_schedule(1.0)),
        }
    finally:
        if source_norm is not None:
            source_norm.close()


def _initialize_ppo_critic(
    model: PPO, config: TrainingConfig, checkpoint: Path
) -> dict:
    # SB3 reseeds during load. Keep the fresh-critic branch's rollout RNG stream.
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    cuda_devices = (
        list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    )
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            source, source_norm, manifest = load_policy(checkpoint, device="cpu")
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    try:
        source_config = config_from_dict(manifest["config"])
        target_norm = model.get_vec_normalize_env()
        profile = profile_path(config.vehicle_profile)
        _check_checkpoint_geometry(config, manifest)
        if (
            not isinstance(source, PPO)
            or source._n_updates == 0
            or source_config.normalize_rewards
            or any(
                getattr(source_config, name) != getattr(config, name)
                for name in (
                    "circuit",
                    "vehicle_profile",
                    "reward_mode",
                    "gamma",
                    "section_length_m",
                    "time_limit_s",
                )
            )
            or manifest["run_metadata"]["source_sha256"].get(f"configs/{profile.name}")
            != hashlib.sha256(profile.read_bytes()).hexdigest()
        ):
            raise ValueError(
                "The critic must be trained on a compatible PPO objective."
            )
        if (
            source_norm is None
            or target_norm is None
            or not source_norm.norm_obs
            or not target_norm.norm_obs
            or source_norm.clip_obs != target_norm.clip_obs
            or source_norm.epsilon != target_norm.epsilon
            or not np.array_equal(source_norm.obs_rms.mean, target_norm.obs_rms.mean)
            or not np.array_equal(source_norm.obs_rms.var, target_norm.obs_rms.var)
        ):
            raise ValueError("Critic and actor observation transforms must match.")
        if (
            source.observation_space != model.observation_space
            or source.policy.net_arch != model.policy.net_arch
            or source.policy.activation_fn is not model.policy.activation_fn
            or type(source.policy.vf_features_extractor)
            is not type(model.policy.vf_features_extractor)
            or source.policy.vf_features_extractor.state_dict()
            or model.policy.vf_features_extractor.state_dict()
        ):
            raise ValueError(
                "Critic transfer requires compatible parameter-free features."
            )
        model.policy.mlp_extractor.value_net.load_state_dict(
            source.policy.mlp_extractor.value_net.state_dict()
        )
        model.policy.value_net.load_state_dict(source.policy.value_net.state_dict())
        _finite_policy(model)
        return {
            "checkpoint": str(checkpoint),
            "model_sha256": hashlib.sha256(
                (checkpoint / "model.zip").read_bytes()
            ).hexdigest(),
            "normalization_sha256": hashlib.sha256(
                (checkpoint / "normalization.pkl").read_bytes()
            ).hexdigest(),
            "source_timesteps": manifest["timesteps"],
            "source_optimization_updates": manifest["optimization_updates"],
        }
    finally:
        if source_norm is not None:
            source_norm.close()


class TrainingCallback(BaseCallback):
    def __init__(
        self,
        config: TrainingConfig,
        output: Path,
        metadata: dict,
        history: list,
        monitor: OperationalMonitor,
        initial_timesteps: int,
        resume: Path | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.output = output
        self.metadata = metadata
        self.history = history
        self.monitor = monitor
        self.initial_timesteps = initial_timesteps
        self.evaluation_seconds = self.checkpoint_seconds = 0.0
        self.next_evaluation = self._next(config.eval_every)
        self.next_checkpoint = self._next(config.checkpoint_every)
        self.episodes: deque[dict] = deque(maxlen=100)
        self.losses: dict[str, float] = {}
        self.best_checkpoint: Path | None = None
        self.best_score: tuple | None = None
        self.started = perf_counter()
        self.last_progress_at = self.started
        self.last_progress_steps = initial_timesteps
        self.latest_checkpoint = resume
        self.next_metrics = initial_timesteps + 256

    def _next(self, frequency: int) -> float:
        return (
            ((self.num_timesteps or self.initial_timesteps) // frequency + 1)
            * frequency
            if frequency
            else math.inf
        )

    def _on_training_start(self) -> None:
        self.report_progress(force=True)
        if not self.history or self.history[-1]["timesteps"] != self.num_timesteps:
            self.evaluate()
            if self.config.checkpoint_every:
                self.save("periodic")

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode" in info:
                self.episodes.append(info["episode"])
        if self.num_timesteps >= self.next_metrics:
            self._record_metrics()
            self.next_metrics = self.num_timesteps + 256
        self.report_progress()
        return True

    def report_progress(self, *, force: bool = False) -> None:
        now = perf_counter()
        recent_seconds = now - self.last_progress_at
        if not force and recent_seconds < PROGRESS_INTERVAL_S:
            return
        elapsed = now - self.started
        completed = self.num_timesteps
        target = self.config.timesteps
        remaining = max(0, target - completed)
        recent = (completed - self.last_progress_steps) / max(recent_seconds, 1e-9)
        overall = (completed - self.initial_timesteps) / max(elapsed, 1e-9)
        eta = f"{remaining / overall:.0f}s" if overall else "pending"
        checkpoint = (
            self.latest_checkpoint.name if self.latest_checkpoint else "pending"
        )
        percent = min(1.0, completed / target)
        line = (
            f"Training {completed:,}/{target:,} steps ({percent:.1%})"
            f" | elapsed {elapsed:.0f}s"
            f" | {recent:,.1f} recent, {overall:,.1f} overall steps/s"
            f" | ETA estimate {eta} | checkpoint {checkpoint}"
        )
        if self.episodes and self.config.section_length_m is not None:
            count = len(self.episodes)
            finished = sum(ep["outcome"] == "section_complete" for ep in self.episodes)
            mean_progress = sum(ep["progress_fraction"] for ep in self.episodes) / count
            line += (
                f" | recent sections {finished}/{count} complete ({finished / count:.0%})"
                f", mean progress {mean_progress:.0%}"
            )
        print(line, flush=True)
        self.last_progress_at = now
        self.last_progress_steps = completed

    def _on_rollout_end(self) -> None:
        if isinstance(self.model, PPO):
            rollout = self.model.rollout_buffer
            for name in ("advantages", "returns", "values"):
                samples = getattr(rollout, name)
                self.logger.record(
                    f"formularl/rollout_{name}_mean", float(samples.mean())
                )
                self.logger.record(
                    f"formularl/rollout_{name}_std", float(samples.std())
                )

    def _check_losses(self) -> None:
        for name, value in self.logger.name_to_value.items():
            if not name.startswith("train/") or not isinstance(
                value, (float, np.floating)
            ):
                continue
            if name == "train/explained_variance" and math.isnan(value):
                continue  # SB3 reports undefined variance for constant targets.
            if not math.isfinite(value):
                raise FloatingPointError(f"Nonfinite optimization metric {name}")
            self.losses[name] = float(value)

    def _on_rollout_start(self) -> None:
        # A new rollout starts only after the previous optimizer update.
        self._check_losses()
        evaluated = self.num_timesteps >= self.next_evaluation
        if evaluated:
            self.evaluate()
            self.next_evaluation = self._next(self.config.eval_every)
        if self.num_timesteps >= self.next_checkpoint or (
            evaluated and self._improved()
        ):
            self.save("periodic")
            self.next_checkpoint = self._next(self.config.checkpoint_every)

    def _on_training_end(self) -> None:
        self._check_losses()
        _finite_policy(self.model)
        self.evaluate()
        self._record_metrics()
        self.logger.dump(self.num_timesteps)

    def _record_metrics(self) -> None:
        transitions = self.num_timesteps - self.initial_timesteps
        active = (
            perf_counter()
            - self.started
            - self.evaluation_seconds
            - self.checkpoint_seconds
        )
        if transitions and active > 0:
            self.logger.record("formularl/training_steps_per_s", transitions / active)
            step_seconds = self.training_env.step_seconds
            if step_seconds:
                self.logger.record(
                    "formularl/vector_env_steps_per_s", transitions / step_seconds
                )
        self.logger.record("formularl/optimization_updates", self.model._n_updates)
        if not self.episodes:
            return
        count = len(self.episodes)
        outcomes = Counter(episode["outcome"] for episode in self.episodes)
        for outcome in OUTCOMES:
            self.logger.record(
                f"formularl/outcome_{outcome}_rate", outcomes[outcome] / count
            )
        for name in (
            "r",
            "l",
            "progress_fraction",
            "low_speed_exit",
            "mean_speed_mps",
            "max_speed_mps",
            "rms_lateral_m",
            "max_abs_lateral_m",
            "peak_front_utilization",
            "peak_rear_utilization",
        ):
            label = {"r": "episode_return", "l": "episode_length"}.get(name, name)
            self.logger.record(
                f"formularl/{label}", sum(ep[name] for ep in self.episodes) / count
            )
        lap_times = [
            ep["lap_time_s"] for ep in self.episodes if ep["lap_time_s"] is not None
        ]
        if lap_times:
            self.logger.record(
                "formularl/mean_valid_lap_time_s", sum(lap_times) / len(lap_times)
            )

    def evaluate(self) -> None:
        from formularl.training_eval import evaluate_policy

        started = perf_counter()
        with self.monitor.operation("evaluation"):
            result = evaluate_policy(
                self.config,
                model=self.model,
                normalization=self.model.get_vec_normalize_env(),
            )
            result.update(
                timesteps=self.num_timesteps, optimization_updates=self.model._n_updates
            )
            self.history.append(result)
            _json_write(self.output / "evaluation.json", self.history)
        self.evaluation_seconds += perf_counter() - started
        summary = result["summary"]
        for name, value in summary.items():
            if isinstance(value, (int, float)):
                self.logger.record(f"evaluation/{name}", value)
        self._record_metrics()
        self.logger.dump(self.num_timesteps)
        print(
            f"{self.num_timesteps:,} steps | completion {summary['completion_rate']:.0%}"
            f" | median progress {summary['median_progress_fraction']:.1%}",
            flush=True,
        )

    def _improved(self) -> bool:
        from formularl.training_eval import checkpoint_score

        if not self.history or self.history[-1]["timesteps"] != self.num_timesteps:
            return False
        score = checkpoint_score(self.history[-1])
        return self.best_score is None or score > self.best_score

    def save(self, kind: str) -> Path:
        from formularl.training_eval import checkpoint_score

        started = perf_counter()
        with self.monitor.operation("checkpoint"):
            checkpoints = self.output / "checkpoints"
            destination = checkpoints / f"{kind}-{self.num_timesteps:012d}"
            save_checkpoint(
                destination,
                self.model,
                self.config,
                self.metadata,
                self.history,
                kind=kind,
            )
            self.latest_checkpoint = destination
            if self._improved():
                self.best_checkpoint = destination
                self.best_score = checkpoint_score(self.history[-1])
                _json_write(
                    self.output / "best_checkpoint.json",
                    {
                        "checkpoint": destination.relative_to(self.output).as_posix(),
                        "timesteps": self.num_timesteps,
                        "criteria": list(self.best_score[:-1])
                        + [
                            self.best_score[-1]
                            if math.isfinite(self.best_score[-1])
                            else None
                        ],
                    },
                )
        self.checkpoint_seconds += perf_counter() - started
        return destination


@contextmanager
def _training_env(config: TrainingConfig, normalization_path: Path | None):
    env = TimedDrivingVecEnv(
        make_vec_env(config, normalization_path=normalization_path)
    )
    try:
        yield env
    finally:
        try:
            env.close()
        except (BrokenPipeError, EOFError):
            # A failed worker may have disconnected before SB3 could broadcast close.
            vector = env.venv.venv if isinstance(env.venv, VecNormalize) else env.venv
            if not isinstance(vector, SubprocVecEnv):
                raise
            for remote in vector.remotes:
                remote.close()
            for process in vector.processes:
                if process.is_alive():
                    process.terminate()
                process.join()


def validate_resume(config: TrainingConfig, manifest: dict) -> None:
    original = config_from_dict(manifest["config"])
    if original.moving_start_probability:
        raise ValueError(
            "Moving-start checkpoints support evaluation only, not resume."
        )
    mutable = {
        "timesteps",
        "device",
        "output_dir",
        "eval_every",
        "checkpoint_every",
        "vec_env",
        "torch_threads",
        "deterministic",
        "sentry",
    }
    incompatible = [
        key
        for key in asdict(original)
        if key not in mutable and getattr(original, key) != getattr(config, key)
    ]
    if incompatible:
        raise ValueError(f"Incompatible resume settings: {', '.join(incompatible)}")
    if config.timesteps <= manifest["timesteps"]:
        raise ValueError(
            "Resume timesteps must exceed the checkpoint's actual cumulative step count."
        )


def train(
    config: TrainingConfig,
    *,
    resume: Path | None = None,
    initialize_actor: Path | None = None,
    initialize_critic: Path | None = None,
) -> dict:
    if config.moving_start_probability:
        raise ValueError("Moving-start training and resume are no longer supported.")
    if initialize_critic is not None and initialize_actor is None:
        raise ValueError(
            "Critic initialization requires a fresh PPO actor initialization."
        )
    if initialize_actor is not None and (
        resume is not None
        or config.algorithm != "ppo"
        or not config.normalize_observations
        or config.normalize_rewards
    ):
        raise ValueError(
            "Actor initialization starts a new PPO run with observation-only normalization."
        )
    with operational_monitor(config.sentry) as monitor:
        return _train(config, resume, initialize_actor, initialize_critic, monitor)


def _train(
    config: TrainingConfig,
    resume: Path | None,
    initialize_actor: Path | None,
    initialize_critic: Path | None,
    monitor: OperationalMonitor,
) -> dict:
    started = perf_counter()
    output = Path(config.output_dir)
    with monitor.operation("initialization"):
        manifest = read_checkpoint(resume) if resume is not None else None
        if manifest is not None:
            validate_resume(config, manifest)
            _check_checkpoint_geometry(config, manifest)
        normalization_path = None
        if initialize_actor is not None:
            source_config = config_from_dict(
                read_checkpoint(initialize_actor)["config"]
            )
            if (
                source_config.algorithm != "ppo"
                or not source_config.normalize_observations
            ):
                raise ValueError(
                    "The source must be a PPO checkpoint with observation normalization."
                )
            normalization_path = initialize_actor / "normalization.pkl"
        elif manifest is not None and "normalization.pkl" in manifest["files"]:
            normalization_path = resume / "normalization.pkl"
        initial = 0 if manifest is None else manifest["timesteps"]
        initial_updates = 0 if manifest is None else manifest["optimization_updates"]
        history = [] if manifest is None else manifest["evaluation_history"]
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise FileExistsError(f"Use a new empty run directory: {output}")
        (output / ".gitignore").write_text("*\n", encoding="utf-8")
        (output / "checkpoints").mkdir()
        tensorboard = output / "tensorboard"
        device = configure_torch(config)
        metadata = run_metadata(config, device)
        metadata["resume"] = (
            None
            if manifest is None
            else {
                "checkpoint": str(resume),
                "manifest_sha256": hashlib.sha256(
                    (resume / "manifest.json").read_bytes()
                ).hexdigest(),
                "timesteps": initial,
                "optimization_updates": initial_updates,
                "previous_run": manifest["run_metadata"]["started_utc"],
                "replay_buffer_restored": "replay_buffer.pkl" in manifest["files"],
            }
        )
        metadata["sentry_enabled"] = monitor.sdk is not None
        _json_write(output / "metadata.json", metadata)
        if history:
            _json_write(output / "evaluation.json", history)
    with _training_env(config, normalization_path) as env:
        with monitor.operation("initialization"):
            if manifest is None:
                model = make_model(config, env, tensorboard_log=tensorboard)
                if initialize_actor is not None:
                    env.venv.training = False
                    env.venv.norm_reward = False
                    metadata["actor_initialization"] = _initialize_ppo_actor(
                        model, config, initialize_actor
                    )
                    if initialize_critic is not None:
                        metadata["critic_initialization"] = _initialize_ppo_critic(
                            model, config, initialize_critic
                        )
                        metadata["actor_initialization"]["critic"] = (
                            "transferred PPO value network and head"
                        )
                    _json_write(output / "metadata.json", metadata)
            else:
                model = ALGORITHMS[config.algorithm].load(
                    resume / "model.zip",
                    env=env,
                    device=device,
                    tensorboard_log=str(tensorboard),
                )
                _check_checkpoint_counters(model, manifest)
                if isinstance(model, SAC) and "replay_buffer.pkl" in manifest["files"]:
                    model.load_replay_buffer(resume / "replay_buffer.pkl")
                elif isinstance(model, SAC):
                    print(
                        "SAC checkpoint has no replay buffer. Resuming with empty replay.",
                        flush=True,
                    )
            callback = TrainingCallback(
                config, output, metadata, history, monitor, initial, resume
            )
            init_seconds = perf_counter() - started
        with monitor.operation("training"):
            model.learn(
                total_timesteps=config.timesteps - initial,
                reset_num_timesteps=manifest is None,
                callback=callback,
                log_interval=1 if config.algorithm == "ppo" else 4,
                tb_log_name=config.algorithm,
            )
            final = callback.save("final")
            callback.report_progress(force=True)
            wall = perf_counter() - callback.started
            active = wall - callback.evaluation_seconds - callback.checkpoint_seconds
            steps = model.num_timesteps - initial
            best = callback.best_checkpoint or final
            summary = {
                "target_timesteps": config.timesteps,
                "initial_timesteps": initial,
                "timesteps": model.num_timesteps,
                "timesteps_this_invocation": steps,
                "optimization_updates": model._n_updates,
                "optimization_updates_this_invocation": model._n_updates
                - initial_updates,
                "optimizer_steps_per_network": _optimizer_steps(model),
                "initialization_wall_s": init_seconds,
                "training_wall_s": wall,
                "active_training_wall_s": active,
                "evaluation_wall_s": callback.evaluation_seconds,
                "checkpoint_wall_s": callback.checkpoint_seconds,
                "vector_environment_wall_s": env.step_seconds,
                "training_steps_per_s": steps / active,
                "end_to_end_steps_per_s": steps / wall,
                "vector_environment_steps_per_s": steps / env.step_seconds,
                "finite_policy_parameters": True,
                "last_optimization_metrics": callback.losses,
                "final_checkpoint": final.relative_to(output).as_posix(),
                "best_checkpoint": best.relative_to(output).as_posix(),
                "final_evaluation": history[-1]["summary"],
            }
            _json_write(output / "summary.json", summary)
    return summary
