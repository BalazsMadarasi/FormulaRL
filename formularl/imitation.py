"""Supervised training of a standard SB3 PPO actor from driving demonstrations."""

import hashlib
import json
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from numpy.typing import NDArray
from stable_baselines3 import PPO
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.vec_env import VecNormalize
from torch.utils.tensorboard import SummaryWriter

from formularl.demonstrations import ACTION_SCHEMA
from formularl.driving_env import SPA_OBSERVATION_FIELDS
from formularl.training import (
    _json_write,
    configure_torch,
    copy_ppo_actor,
    load_policy,
    make_model,
    make_vec_env,
    run_metadata,
    save_checkpoint,
)
from formularl.training_config import (
    ROOT,
    TrainingConfig,
    profile_path,
    spa_geometry_path,
    spa_plan_identity,
)

EPISODE_CONTEXT = tuple(
    SPA_OBSERVATION_FIELDS.index(field) for field in ("lap_progress", "time_remaining")
)
STEERING_SEQUENCE_FIELDS = tuple(
    SPA_OBSERVATION_FIELDS.index(field) for field in ("curvature_now", "curvature_15m")
)
STEERING_SEQUENCE_SCALE = 0.02
# Near-perfect expert traces can make the observation transform clip modest
# recovery deviations. These standard deviations use the units of spa-v1.
RECOVERY_STD_FLOORS = {
    "lateral_speed": 0.04,
    "yaw_rate": 0.08,
    "steering": 0.045,
    "lateral_offset": 0.12,
    "heading_error_sin": 0.035,
    "heading_error_cos": 0.01,
    "left_clearance": 0.12,
    "right_clearance": 0.12,
}


def _read_dataset(
    path: Path,
    config: TrainingConfig,
    use_steering_sequences: bool,
    *,
    experimental_teacher: bool = False,
) -> tuple[dict, list[NDArray], NDArray, NDArray]:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    archive_path = path / "decisions.npz"
    expected_hashes = {
        "dataset": archive_path,
        "geometry": spa_geometry_path(config),
        "vehicle_profile": profile_path(config.vehicle_profile),
    }
    actual_hashes = {}
    for key, file in expected_hashes.items():
        with file.open("rb") as stream:
            actual_hashes[key] = hashlib.file_digest(stream, "sha256").hexdigest()
    if (
        manifest.get("schema_version") != 1
        or manifest.get("observation_schema") != config.observation_schema
        or manifest.get("action_schema") != ACTION_SCHEMA
        or any(manifest[key]["sha256"] != value for key, value in actual_hashes.items())
    ):
        raise ValueError(f"Schema or fingerprint mismatch in {path}.")
    if config.spa_plan_path is not None and (
        manifest.get("racing_plan") != spa_plan_identity(config)
        or tuple(manifest.get("observation_fields", ())) != config.observation_fields
        or not manifest.get("teacher_selection")
        or type(manifest.get("spa_traction_reserve")) is not bool
    ):
        raise ValueError(f"Plan observation or teacher identity differs in {path}.")
    if config.spa_plan_path is not None:
        from scripts.generate_demonstrations import check_teacher, teacher_limitations

        mode = "experimental" if experimental_teacher else "qualified"
        if manifest.get("teacher_mode", "qualified") != mode:
            raise ValueError(
                f"Explicit teacher mode differs from the dataset in {path}."
            )

        selection = manifest["teacher_selection"]
        selection_path = ROOT / selection["path"]
        if (
            hashlib.sha256(selection_path.read_bytes()).hexdigest()
            != selection["sha256"]
        ):
            raise ValueError(f"Teacher selection fingerprint differs in {path}.")
        settings_path, reserve, reserved_seeds = check_teacher(
            config, selection_path, experimental=experimental_teacher
        )
        if experimental_teacher:
            record = json.loads(selection_path.read_text(encoding="utf-8"))
            if manifest.get("teacher_limitations") != teacher_limitations(
                record
            ) or manifest.get("smooth_preview", False) != (
                record["status"] == "experimental_unqualified"
            ):
                raise ValueError(f"Experimental teacher limitations differ in {path}.")
        if (
            manifest["spa_traction_reserve"] != reserve
            or manifest["expert_settings"]["settings_file"]["sha256"]
            != hashlib.sha256(settings_path.read_bytes()).hexdigest()
            or reserved_seeds.intersection(
                episode["seed"] for episode in manifest["episodes"]
            )
        ):
            raise ValueError(
                f"Teacher settings or episode seeds differ from eligibility in {path}."
            )
    with np.load(archive_path, allow_pickle=False) as archive:
        observations = archive["observations"]
        actions = archive["expert_actions"]
        episode = archive["episode_id"]
        training = archive["train_mask"]
        validation = archive["validation_mask"]
        if use_steering_sequences:
            steps = archive["step_index"]
    rows = len(observations)
    if (
        observations.shape != (rows, len(config.observation_fields))
        or actions.shape != (rows, 2)
        or observations.dtype != np.float32
        or actions.dtype != np.float32
        or not np.isfinite(observations).all()
        or not np.isfinite(actions).all()
        or (np.abs(actions) > 1).any()
        or episode.shape != (rows,)
        or training.shape != (rows,)
        or validation.shape != (rows,)
        or training.dtype != np.bool_
        or validation.dtype != np.bool_
        or np.intersect1d(episode[training], episode[validation]).size
        or not training.any()
    ):
        raise ValueError(
            f"Invalid observations, actions or episode split in {archive_path}."
        )
    centers = np.empty(0, dtype=np.int64)
    steering_targets = np.empty(0, dtype=np.float32)
    if use_steering_sequences:
        if steps.shape != (rows,) or not np.issubdtype(steps.dtype, np.integer):
            raise ValueError(f"Invalid demonstration step indexes in {archive_path}.")
        eligible = (
            training
            & (observations[:, 0] >= 55 / 80)
            & (np.abs(observations[:, STEERING_SEQUENCE_FIELDS]) <= 0.001 / 0.02).all(
                axis=1
            )
        )
        # All three decisions must be consecutive in one episode and in the fit split.
        adjacent = (episode[1:] == episode[:-1]) & (steps[1:] - steps[:-1] == 1)
        centers = (
            np.flatnonzero(
                eligible[:-2]
                & eligible[1:-1]
                & eligible[2:]
                & adjacent[:-1]
                & adjacent[1:]
            )
            + 1
        )
        steering_targets = (
            actions[centers - 1, 0] - 2 * actions[centers, 0] + actions[centers + 1, 0]
        )
        centers = np.searchsorted(np.flatnonzero(training), centers)
    data = [
        observations[training],
        actions[training],
        observations[validation],
        actions[validation],
    ]
    return manifest, data, centers, steering_targets


def _action_loss(mean: torch.Tensor, expert: torch.Tensor) -> torch.Tensor:
    # Steering has a much smaller usable range than the pedal. Extra weight keeps
    # larger steering demands and the relatively infrequent brake labels visible.
    steer, pedal = expert.unbind(dim=1)
    steer_error, pedal_error = (mean - expert).unbind(dim=1)
    return (
        (1 + (steer.abs() / 0.12).clamp(max=2)) * (steer_error / 0.08).square()
        + (1 + 2 * (-pedal / 0.20).clamp(min=0, max=1)) * (pedal_error / 0.45).square()
    ).mean()


@torch.no_grad()
def _metrics(model: PPO, observations: torch.Tensor, expert: torch.Tensor) -> dict:
    mean = torch.cat(
        [
            model.policy.get_distribution(batch).mode()
            for batch in observations.split(8192)
        ]
    )
    loss = _action_loss(mean, expert)
    errors = mean.clamp(-1, 1) - expert
    steer = errors[:, 0]
    pedal = errors[:, 1]
    brakes = expert[:, 1] < -0.05
    return {
        "weighted_mse": float(loss),
        "steering_mae": float(steer.abs().mean()),
        "steering_bias": float(steer.mean()),
        "steering_rmse": float(steer.square().mean().sqrt()),
        "steering_abs_p95": float(torch.quantile(steer.abs(), 0.95)),
        "pedal_mae": float(pedal.abs().mean()),
        "pedal_rmse": float(pedal.square().mean().sqrt()),
        "braking_pedal_mae": float(pedal[brakes].abs().mean())
        if brakes.any()
        else None,
        "steering_saturation": float((mean[:, 0].abs() >= 1).float().mean()),
        "pedal_saturation": float((mean[:, 1].abs() >= 1).float().mean()),
    }


def fit_actor(
    config: TrainingConfig,
    datasets: list[Path],
    *,
    epochs: int = 150,
    patience: int = 25,
    batch_size: int = 512,
    learning_rate: float = 0.001,
    initialize_actor: Path | None = None,
    corrective_weight: float = 1,
    recovery_normalization: bool = False,
    checkpoint_every: int = 0,
    retain_parent_fraction: float = 0.0,
    steering_sequence_weight: float = 0.0,
    experimental_teacher: bool = False,
) -> dict:
    """Fit Gaussian means, retaining standard PPO prediction and bundle semantics."""
    if (
        config.circuit != "spa"
        or config.algorithm != "ppo"
        or not config.normalize_observations
        or config.normalize_rewards
        or not datasets
        or min(epochs, patience, batch_size) < 1
        or not 0 < learning_rate <= 1
        or not 0 < corrective_weight <= 10
        or (initialize_actor is not None and recovery_normalization)
        or checkpoint_every < 0
        or not 0 <= retain_parent_fraction <= 1
        or (retain_parent_fraction and (initialize_actor is None or len(datasets) < 2))
        or not 0 <= steering_sequence_weight <= 1
        or (experimental_teacher and config.spa_plan_path is None)
    ):
        raise ValueError("Use normalized Spa PPO, data and valid supervised settings.")
    started = perf_counter()
    archives = [
        _read_dataset(
            path,
            config,
            bool(steering_sequence_weight),
            experimental_teacher=experimental_teacher,
        )
        for path in datasets
    ]
    loaded = [(manifest, data) for manifest, data, _, _ in archives]
    plan_conditioned = config.spa_plan_path is not None
    if plan_conditioned:
        teacher = loaded[0][0]
        seen_seeds = set()
        for manifest, _ in loaded:
            seeds = [episode["seed"] for episode in manifest["episodes"]]
            if (
                len(set(seeds)) != len(seeds)
                or seen_seeds.intersection(seeds)
                or manifest["teacher_selection"]["sha256"]
                != teacher["teacher_selection"]["sha256"]
                or manifest["spa_traction_reserve"] != teacher["spa_traction_reserve"]
            ):
                raise ValueError(
                    "Plan imitation requires distinct episode seeds and one teacher."
                )
            seen_seeds.update(seeds)
    sequence_offsets = np.cumsum([0, *(len(data[0]) for _, data in loaded)])
    centers = np.concatenate(
        [
            indexes + offset
            for (_, _, indexes, _), offset in zip(
                archives, sequence_offsets[:-1], strict=True
            )
        ]
    )
    if steering_sequence_weight and not len(centers):
        raise ValueError("Steering sequence loss requires eligible training sequences.")
    if retain_parent_fraction and loaded[-1][0].get("collection_mode") != "corrective":
        raise ValueError("Parent retention requires a final corrective dataset.")
    train_obs = np.concatenate([data[0] for _, data in loaded])
    train_actions = np.concatenate([data[1] for _, data in loaded])
    val_obs, val_actions = loaded[0][1][2:]
    if not len(val_obs) or any(len(data[2]) for _, data in loaded[1:]):
        raise ValueError("The first dataset must supply the fixed validation episodes.")
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Use a new empty run directory: {output}")
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    (output / "checkpoints").mkdir()
    device = configure_torch(config)
    config = replace(config, device=device, n_envs=1, vec_env="dummy")
    metadata = run_metadata(config, device)
    floors = dict(RECOVERY_STD_FLOORS) if recovery_normalization else {}
    if plan_conditioned:
        floors.update(
            {
                field: 0.02
                for field in config.observation_fields[len(SPA_OBSERVATION_FIELDS) :]
            }
        )
        metadata["teacher_selection"] = teacher["teacher_selection"]
        metadata["spa_traction_reserve"] = teacher["spa_traction_reserve"]
        if experimental_teacher:
            metadata["teacher_mode"] = "experimental"
            metadata["teacher_limitations"] = teacher["teacher_limitations"]
        metadata["teacher_expert_settings"] = teacher["expert_settings"][
            "settings_file"
        ]
    metadata["imitation"] = {
        "datasets": [
            {
                "path": str(path),
                "manifest_sha256": hashlib.sha256(
                    (path / "manifest.json").read_bytes()
                ).hexdigest(),
                "training_decisions": len(data[0]),
                "validation_decisions": len(data[2]),
            }
            for path, (_, data) in zip(datasets, loaded, strict=True)
        ],
        "initialize_actor": str(initialize_actor)
        if initialize_actor is not None
        else None,
        "optimizer": "serialized policy Adam"
        if plan_conditioned
        else "supervised Adam (not exported)",
        "critic": "fresh SB3 initialization",
        "loss": "weighted scaled MSE of unsquashed Gaussian means",
        "masked_observation_fields": [
            SPA_OBSERVATION_FIELDS[i] for i in EPISODE_CONTEXT
        ],
        "training_decisions": len(train_obs),
        "validation_decisions": len(val_obs),
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "max_epochs": epochs,
        "patience": patience,
        "corrective_weight": corrective_weight,
        "checkpoint_every": checkpoint_every,
        "retain_parent_fraction": retain_parent_fraction,
        "normalization_fit": "aggregate" if recovery_normalization else "expert",
        "normalization_std_floors": floors,
    }
    if initialize_actor is not None:
        metadata["imitation"]["normalization_std_floors"] = {}
        metadata["imitation"]["normalization_fit"] = "source checkpoint"
    if steering_sequence_weight:
        metadata["imitation"]["steering_sequence"] = {
            "weight": steering_sequence_weight,
            "scale": STEERING_SEQUENCE_SCALE,
            "target": "expert steering second difference over three consecutive decisions",
            "min_forward_speed_mps": 55,
            "max_abs_curvature_inv_m_at_0_and_15m": 0.001,
            "training_sequences": len(centers),
            "sequences_per_dataset": [len(item[2]) for item in archives],
        }
    _json_write(output / "metadata.json", metadata)
    with ExitStack() as stack:
        normalization_path = (
            initialize_actor / "normalization.pkl"
            if initialize_actor is not None
            else None
        )
        vector = make_vec_env(config, normalization_path=normalization_path)
        stack.callback(vector.close)
        assert isinstance(vector, VecNormalize)
        if initialize_actor is None:
            vector.obs_rms.update(
                train_obs if recovery_normalization else loaded[0][1][0]
            )
            for field, floor in floors.items():
                i = config.observation_fields.index(field)
                vector.obs_rms.var[i] = max(vector.obs_rms.var[i], floor**2)
        vector.training = False
        vector.norm_reward = False
        model = make_model(config, vector)
        assert isinstance(model, PPO)
        if initialize_actor is not None:
            previous, norm, previous_manifest = load_policy(
                initialize_actor, device=device
            )
            if norm is not None:
                stack.callback(norm.close)
            previous_metadata = previous_manifest["run_metadata"]
            profile_key = f"configs/{profile_path(config.vehicle_profile).name}"
            if (
                not isinstance(previous, PPO)
                or norm is None
                or not norm.norm_obs
                or previous_metadata.get("racing_plan") != metadata.get("racing_plan")
                or (
                    plan_conditioned
                    and previous_metadata.get("teacher_mode", "qualified")
                    != teacher.get("teacher_mode", "qualified")
                )
                or previous_metadata.get("simulation_geometry_sha256")
                != metadata["simulation_geometry_sha256"]
                or previous_metadata["source_sha256"].get(profile_key)
                != metadata["source_sha256"][profile_key]
            ):
                raise ValueError(
                    "Imitation initialization requires a compatible normalized Spa PPO actor."
                )
            copy_ppo_actor(previous, model)
        policy = model.policy
        if (
            not isinstance(policy.action_dist, DiagGaussianDistribution)
            or policy.squash_output
        ):
            raise ValueError("Imitation requires the standard unsquashed PPO Gaussian.")
        first_layer = policy.mlp_extractor.policy_net[0]
        with torch.no_grad():
            first_layer.weight[:, EPISODE_CONTEXT] = 0
        if plan_conditioned:
            optimizer = policy.optimizer
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
        else:
            optimizer = torch.optim.Adam(
                [
                    *policy.pi_features_extractor.parameters(),
                    *policy.mlp_extractor.policy_net.parameters(),
                    *policy.action_net.parameters(),
                ],
                lr=learning_rate,
            )
        best_optimizer_state = None
        train_obs = vector.normalize_obs(train_obs)
        val_obs = vector.normalize_obs(val_obs)
        train_obs[:, EPISODE_CONTEXT] = 0
        val_obs[:, EPISODE_CONTEXT] = 0
        train_x, train_y, val_x, val_y = (
            torch.as_tensor(values, device=device)
            for values in (train_obs, train_actions, val_obs, val_actions)
        )
        if retain_parent_fraction:
            retained = len(train_x) - len(loaded[-1][1][0])
            with torch.no_grad():
                for observations, targets in zip(
                    train_x[:retained].split(8192),
                    train_y[:retained].split(8192),
                    strict=True,
                ):
                    parent_actions = policy.get_distribution(observations).mode()
                    targets.lerp_(parent_actions.clamp(-1, 1), retain_parent_fraction)
            metadata["imitation"]["retained_parent_decisions"] = retained
            _json_write(output / "metadata.json", metadata)
        if steering_sequence_weight:
            steering_x = torch.as_tensor(
                centers[:, None] + np.arange(-1, 2), device=device
            )
            steering_y = torch.as_tensor(
                np.concatenate([targets for _, _, _, targets in archives]),
                device=device,
            )
            sequence_rng = torch.Generator(device=device).manual_seed(config.seed)
        writer = stack.enter_context(SummaryWriter(str(output / "tensorboard")))
        history = []
        best_loss = float("inf")
        best_epoch = steps = 0
        best_state = None
        rng = torch.Generator(device=device).manual_seed(config.seed)
        indices = torch.arange(len(train_x), device=device)
        base_count = len(loaded[0][1][0])
        if corrective_weight != 1 and base_count < len(train_x):
            corrections = torch.arange(base_count, len(train_x), device=device)
        else:
            corrections = None
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        training_started = perf_counter()
        for epoch in range(1, epochs + 1):
            if corrections is None:
                order = torch.randperm(len(train_x), device=device, generator=rng)
            else:
                corrective_count = round(corrective_weight * len(corrections))
                cycle = torch.cat(
                    [
                        indices[:base_count],
                        corrections[
                            torch.randint(
                                len(corrections),
                                (corrective_count,),
                                device=device,
                                generator=rng,
                            )
                        ],
                    ]
                )
                order = cycle[torch.randperm(len(cycle), device=device, generator=rng)]
            policy.set_training_mode(True)
            batches = order.split(batch_size)
            if steering_sequence_weight:
                sequence_order = torch.randperm(
                    len(steering_x), device=device, generator=sequence_rng
                )
                sequence_batches = sequence_order.tensor_split(len(batches))
                sequence_error = torch.zeros((), device=device)
            for index, batch in enumerate(batches):
                mean = policy.get_distribution(train_x[batch]).mode()
                loss = _action_loss(mean, train_y[batch])
                if steering_sequence_weight and len(
                    sequence_batch := sequence_batches[index]
                ):
                    states = train_x[steering_x[sequence_batch].flatten()]
                    steering = policy.get_distribution(states).mode()[:, 0]
                    delta = steering.reshape(-1, 3).diff(n=2).flatten()
                    error = (
                        (delta - steering_y[sequence_batch]) / STEERING_SEQUENCE_SCALE
                    ).square()
                    loss = loss + steering_sequence_weight * error.mean()
                    sequence_error += error.detach().sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                steps += 1
            policy.set_training_mode(False)
            row = {
                "epoch": epoch,
                "optimizer_steps": steps,
                "train": _metrics(model, train_x, train_y),
                "validation": _metrics(model, val_x, val_y),
            }
            if steering_sequence_weight:
                row["train"]["steering_sequence_scaled_mse"] = float(
                    sequence_error / len(steering_x)
                )
            history.append(row)
            for split in ("train", "validation"):
                for name, value in row[split].items():
                    if value is not None:
                        writer.add_scalar(f"{split}/{name}", value, epoch)
            score = row["validation"]["weighted_mse"]
            if not np.isfinite(score):
                raise FloatingPointError(
                    "The supervised validation objective is nonfinite."
                )
            if score < best_loss:
                best_loss, best_epoch = score, epoch
                best_state = {
                    key: value.detach().clone()
                    for key, value in policy.state_dict().items()
                }
                if plan_conditioned:
                    best_optimizer_state = deepcopy(optimizer.state_dict())
            if epoch == 1 or epoch % 10 == 0:
                print(
                    f"Epoch {epoch:>3} | validation loss {score:.5f} | best epoch {best_epoch}",
                    flush=True,
                )
            if checkpoint_every and epoch % checkpoint_every == 0:
                periodic = output / "checkpoints" / f"bc-periodic-epoch-{epoch:03d}"
                metadata["imitation"].update(
                    epoch=epoch, supervised_optimizer_steps=steps
                )
                save_checkpoint(
                    periodic, model, config, metadata, [], kind="bc-periodic"
                )
            if epoch - best_epoch >= patience:
                break

        final = output / "checkpoints" / f"bc-final-epoch-{epoch:03d}"
        metadata["imitation"].update(epoch=epoch, supervised_optimizer_steps=steps)
        save_checkpoint(final, model, config, metadata, [], kind="bc-final")
        policy.load_state_dict(best_state)
        if best_optimizer_state is not None:
            optimizer.load_state_dict(best_optimizer_state)
        best = output / "checkpoints" / f"bc-best-epoch-{best_epoch:03d}"
        metadata["imitation"].update(
            epoch=best_epoch,
            supervised_optimizer_steps=history[best_epoch - 1]["optimizer_steps"],
        )
        save_checkpoint(best, model, config, metadata, [], kind="bc-best")
        summary = {
            "device": device,
            "train_decisions": len(train_x),
            "validation_decisions": len(val_x),
            "epochs": epoch,
            "best_epoch": best_epoch,
            "optimizer_steps": steps,
            "fit_wall_s": perf_counter() - training_started,
            "wall_s": perf_counter() - started,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()
            if device == "cuda"
            else None,
            "normalization_count": vector.obs_rms.count,
            "best_checkpoint": best.relative_to(output).as_posix(),
            "final_checkpoint": final.relative_to(output).as_posix(),
            "best_metrics": history[best_epoch - 1],
            "final_metrics": history[-1],
        }
        if experimental_teacher:
            summary["teacher_mode"] = "experimental"
            summary["teacher_limitations"] = teacher["teacher_limitations"]
        _json_write(output / "learning_curves.json", history)
        _json_write(output / "summary.json", summary)
        return summary
