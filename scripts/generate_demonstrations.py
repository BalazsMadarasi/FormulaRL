"""Collect Spa expert demonstrations or corrective labels from a learned policy."""

import argparse
import json
import os
import platform
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import file_digest
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from typing import Any

import gymnasium
import numpy as np

from formularl.demonstrations import (
    ACTION_SCHEMA,
    DemonstrationCase,
    ExpertNoise,
    Learner,
    collect_episode,
    summarize_coverage,
)
from formularl.driving_env import CONTROL_DT_S, PHYSICS_DT_S
from formularl.spa_controller import (
    MIN_PLAN_SPEED_MPS,
    PROFILE_SPACING_M,
    SpaController,
    SpaPlanLimits,
)
from formularl.spa_track import SpaTrack
from formularl.training_config import (
    ROOT,
    TrainingConfig,
    load_config,
    make_driving_env,
    profile_path,
    spa_geometry_path,
    spa_plan_identity,
)
from formularl.training_eval import load_evaluation_protocol, make_spa_controller
from formularl.vehicle_dynamics import MIN_DYNAMIC_SPEED_MPS
from scripts.benchmark_driving_env import peak_working_set_mib

DEFAULT_CONFIG = Path("configs/training/spa_initial.toml")
DIFFICULT_STATIONS_M = (0.0, 900.0, 1900.0, 2873.0, 3870.0, 4900.0, 5850.0, 6700.0)
Collection = tuple[dict[str, Any], dict[str, np.ndarray]]


def excluded_starts():
    for suffix in ("longitudinal_screen", "development", "independent"):
        path = ROOT / f"configs/training/spa_milestone10b_{suffix}.toml"
        yield from load_evaluation_protocol(path)[2]


def teacher_limitations(record):
    if record["status"] == "experimental_unqualified":
        return ["M13D development only, no independent qualification"]
    return record["development"]["steering_blockers"]


def scenarios(args: argparse.Namespace) -> list[DemonstrationCase]:
    ceiling = args.expert_settings.get("speed_ceiling_mps", 50.0)
    if args.scenarios is not None:
        return [
            DemonstrationCase(case.name, case.seed, "train", case.options, ceiling)
            for case in args.scenario_cases
        ]
    seed = args.seed
    rng = np.random.default_rng(seed)
    cases = (
        [DemonstrationCase("default", seed, "train", {}, ceiling)] if args.laps else []
    )
    holdout = args.learner is None and not args.train_only
    for i in range(1, args.laps):
        validation_stride = 3 if args.config_resolved.spa_plan_path else 4
        split = (
            "validation" if holdout and (i + 1) % validation_stride == 0 else "train"
        )
        options = {
            "randomize_station": True,
            "randomize": True,
            "speed_mps": float(rng.uniform(12.0, 24.0)),
        }
        cases.append(
            DemonstrationCase(f"random-lap-{i:02}", seed + i, split, options, ceiling)
        )
    for i, station in enumerate(args.focus_stations):
        validation_family = i % 4 == 3
        for j in range(args.sections_per_station):
            case_seed = seed + 100 + i * args.sections_per_station + j
            validation = (
                validation_family if args.config_resolved.spa_plan_path else j == 2
            )
            split = "validation" if holdout and validation else "train"
            options = {
                "start_station_m": station - float(rng.uniform(110.0, 270.0)),
                "section_length_m": args.section_length_m,
                "lateral_offset_m": float(
                    rng.choice([-1, 1]) * rng.uniform(0.35, 1.15)
                ),
                "heading_error_rad": float(rng.uniform(-0.075, 0.075)),
                "speed_mps": float(
                    rng.uniform(
                        args.section_min_start_speed_mps,
                        args.section_max_start_speed_mps,
                    )
                ),
            }
            cases.append(
                DemonstrationCase(
                    f"section-{i:02}-{j:02}", case_seed, split, options, ceiling
                )
            )
    if args.compare_expert_ceiling:
        options = {
            "start_station_m": args.ceiling_probe_start_m,
            "section_length_m": 1000.0,
        }
        for i, ceiling in enumerate((50.0, 47.5)):
            cases.append(
                DemonstrationCase(
                    f"ceiling-{ceiling:g}", seed + 10000 + i, "probe", options, ceiling
                )
            )
    return cases


class RolloutWorker:
    def __init__(self, args: argparse.Namespace):
        config = args.config_resolved
        if args.scenarios is not None:
            config = replace(config, time_limit_s=args.scenario_horizon)
        self.env = make_driving_env(config, evaluation=True)
        if not isinstance(self.env.track, SpaTrack):
            raise TypeError("Expert demonstration collection requires Spa geometry.")
        self.controllers: dict[float, SpaController] = {}
        self.traction_reserve = getattr(args, "spa_traction_reserve", False)
        self.smooth_preview = getattr(args, "smooth_preview", False)
        self.limits = SpaPlanLimits(**args.expert_settings.get("limits", {}))
        self.profile_section_starts = args.profile_section_starts
        self.expert_probability = args.expert_probability
        self.takeover_clearance_m = args.takeover_clearance_m
        self.takeover_speed_mps = args.takeover_speed_mps
        self.takeover_yaw_rate_rad_s = args.takeover_yaw_rate_rad_s
        self.takeover_steps = args.takeover_steps
        self.noise = args.noise
        self.learner: Learner | None = None
        if args.learner is not None:
            import torch

            from formularl.training import load_policy

            torch.set_num_threads(1)
            model, norm, manifest = load_policy(args.learner, device="cpu")
            if (
                manifest["observation_schema"] != self.env.observation_schema
                or manifest["run_metadata"]["simulation_geometry_sha256"]
                != self.env.track.geometry_sha256
                or manifest["run_metadata"].get("racing_plan")
                != spa_plan_identity(config)
                or manifest["config"]["vehicle_profile"] != config.vehicle_profile
                or (
                    config.spa_plan_path
                    and manifest["run_metadata"].get("teacher_mode", "qualified")
                    != (
                        "experimental"
                        if getattr(args, "experimental_teacher", False)
                        else "qualified"
                    )
                )
                or (
                    getattr(args, "experimental_teacher", False)
                    and manifest["run_metadata"]
                    .get("teacher_selection", {})
                    .get("sha256")
                    != _fingerprint(args.teacher_selection)["sha256"]
                )
            ):
                raise ValueError(
                    "The learner checkpoint does not match the demonstration simulator."
                )

            def predict(observation: np.ndarray) -> np.ndarray:
                if norm is not None:
                    observation = norm.normalize_obs(observation)
                return model.predict(observation, deterministic=True)[0]

            self.learner = predict

    def __call__(self, case: DemonstrationCase) -> Collection:
        ceiling = case.expert_speed_ceiling_mps
        if ceiling not in self.controllers:
            self.controllers[ceiling] = make_spa_controller(
                self.env.track,
                self.env.parameters,
                self.env.road,
                smooth_preview=self.smooth_preview,
                speed_ceiling_mps=ceiling,
                limits=self.limits,
                racing_plan=self.env.racing_plan,
                traction_reserve=self.traction_reserve,
            )
        expert = self.controllers[ceiling]
        options = case.reset_options
        if self.profile_section_starts and "section_length_m" in options:
            limit = max(
                MIN_DYNAMIC_SPEED_MPS,
                0.9 * expert.target_speed(options["start_station_m"]),
            )
            case = replace(
                case,
                reset_options={
                    **options,
                    "speed_mps": min(options["speed_mps"], limit),
                },
            )
        summary, rows = collect_episode(
            self.env,
            expert,
            case,
            learner=self.learner,
            expert_probability=self.expert_probability,
            takeover_clearance_m=self.takeover_clearance_m,
            takeover_speed_mps=self.takeover_speed_mps,
            takeover_yaw_rate_rad_s=self.takeover_yaw_rate_rad_s,
            takeover_steps=self.takeover_steps,
            noise=self.noise,
        )
        summary["peak_worker_working_set_mib"] = peak_working_set_mib()
        return summary, rows


_worker: RolloutWorker | None = None


def _initialize_worker(args: argparse.Namespace) -> None:
    global _worker
    _worker = RolloutWorker(args)


def _collect(case: DemonstrationCase) -> Collection:
    assert _worker is not None
    return _worker(case)


def _fingerprint(path: Path) -> dict[str, str]:
    path = path.resolve()
    with path.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    location = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    return {"path": location.as_posix(), "sha256": checksum}


def write_dataset(
    args: argparse.Namespace,
    results: list[Collection],
    wall_s: float,
) -> dict[str, Any]:
    episodes, rollouts = zip(*results, strict=True)
    rows = {name: np.concatenate([r[name] for r in rollouts]) for name in rollouts[0]}
    rows["episode_id"] = np.repeat(
        np.arange(len(episodes), dtype=np.int32),
        [episode["decisions"] for episode in episodes],
    )
    for i, episode in enumerate(episodes):
        episode["episode_id"] = i
    dataset = args.output_dir / "decisions.npz"
    np.savez_compressed(dataset, **rows)

    config = args.config_resolved
    geometry = spa_geometry_path(config)
    track = SpaTrack.load(geometry)
    argv = [
        "-m",
        "scripts.generate_demonstrations",
        "--config",
        str(args.config),
        "--output-dir",
        str(args.output_dir),
        "--workers",
        str(args.workers),
    ]
    if args.scenarios is None:
        argv.extend(
            (
                "--seed",
                str(args.seed),
                "--laps",
                str(args.laps),
                "--section-length-m",
                str(args.section_length_m),
                "--section-min-start-speed-mps",
                str(args.section_min_start_speed_mps),
                "--section-max-start-speed-mps",
                str(args.section_max_start_speed_mps),
                "--sections-per-station",
                str(args.sections_per_station),
                "--focus-stations",
                *map(str, args.focus_stations),
            )
        )
    else:
        argv.extend(("--scenarios", str(args.scenarios)))
    if args.compare_expert_ceiling:
        argv.extend(
            (
                "--compare-expert-ceiling",
                "--ceiling-probe-start-m",
                str(args.ceiling_probe_start_m),
            )
        )
    if args.expert_settings_file is not None and args.teacher_selection is None:
        argv.extend(("--expert-settings", str(args.expert_settings_file)))
    if args.spa_plan is not None:
        argv.extend(("--spa-plan", str(args.spa_plan)))
    if args.teacher_selection is not None:
        argv.extend(("--teacher-selection", str(args.teacher_selection)))
    if getattr(args, "experimental_teacher", False):
        argv.append("--experimental-teacher")
    if args.profile_section_starts:
        argv.append("--profile-section-starts")
    if args.learner is not None:
        argv.extend(
            (
                "--learner",
                str(args.learner),
                "--expert-probability",
                str(args.expert_probability),
            )
        )
    if args.takeover_clearance_m is not None:
        argv.extend(("--takeover-clearance-m", str(args.takeover_clearance_m)))
    if args.takeover_speed_mps is not None:
        argv.extend(("--takeover-speed-mps", str(args.takeover_speed_mps)))
    if args.takeover_yaw_rate_rad_s is not None:
        argv.extend(("--takeover-yaw-rate-rad-s", str(args.takeover_yaw_rate_rad_s)))
    if args.takeover_steps is not None:
        argv.extend(("--takeover-steps", str(args.takeover_steps)))
    if args.train_only:
        argv.append("--train-only")
    if args.noise is not None:
        argv.extend(
            (
                "--steering-noise",
                str(args.noise.steering),
                "--pedal-noise",
                str(args.noise.pedal),
                "--noise-min-steps",
                str(args.noise.minimum_steps),
                "--noise-max-steps",
                str(args.noise.maximum_steps),
            )
        )
    command = " ".join(
        [
            r".\.venv\Scripts\python.exe",
            *("'" + a.replace("'", "''") + "'" for a in argv),
        ]
    )
    limits = SpaPlanLimits(**args.expert_settings.get("limits", {}))
    manifest = {
        "schema_version": 1,
        "observation_schema": config.observation_schema,
        **(
            {
                "racing_plan": spa_plan_identity(config),
                "teacher_selection": _fingerprint(args.teacher_selection),
                "spa_traction_reserve": args.spa_traction_reserve,
                **(
                    {
                        "teacher_mode": "experimental",
                        "teacher_limitations": args.teacher_limitations,
                    }
                    if getattr(args, "experimental_teacher", False)
                    else {}
                ),
            }
            if config.spa_plan_path
            else {}
        ),
        "observation_fields": config.observation_fields,
        "action_schema": ACTION_SCHEMA,
        "action_fields": ("normalized_steering", "signed_throttle_and_brake"),
        "control_interval_s": CONTROL_DT_S,
        "physics_interval_s": PHYSICS_DT_S,
        "time_limit_s": config.time_limit_s
        if args.scenarios is None
        else args.scenario_horizon,
        "scenario_protocol": None
        if args.scenarios is None
        else {**_fingerprint(args.scenarios), "protocol": args.scenario_protocol},
        "collection_mode": "expert" if args.learner is None else "corrective",
        **({"smooth_preview": True} if getattr(args, "smooth_preview", False) else {}),
        "expert_action_noise": None
        if args.noise is None
        else {
            **asdict(args.noise),
            "distribution": "independent uniform channels held over uniformly sampled blocks",
            "seed_sequence": "[episode_seed, 17]",
        },
        "expert_settings": {
            "type": "formularl.spa_controller.SpaController",
            "speed_ceiling_mps_per_episode": True,
            "acceleration_limit_mps2": limits.acceleration_mps2,
            "braking_limit_mps2": limits.braking_mps2,
            "lateral_acceleration_limit_mps2": limits.lateral_acceleration_mps2,
            "lateral_capacity_fraction": limits.tyre_capacity_fraction,
            "plan_spacing_m": PROFILE_SPACING_M,
            "plan_minimum_speed_mps": MIN_PLAN_SPEED_MPS,
            "section_start_speed_cap_fraction": 0.9
            if args.profile_section_starts
            else None,
            "settings_file": None
            if args.expert_settings_file is None
            else _fingerprint(args.expert_settings_file),
        },
        "mixing": {
            "expert_execution_probability_per_step": 1.0
            if args.learner is None
            else args.expert_probability,
            "takeover_below_clearance_m": args.takeover_clearance_m,
            "takeover_below_forward_speed_mps": args.takeover_speed_mps,
            "takeover_at_abs_yaw_rate_rad_s": args.takeover_yaw_rate_rad_s,
            "takeover_steps": args.takeover_steps,
            "takeover_until_episode_end": args.takeover_steps is None
            and (
                args.takeover_clearance_m is not None
                or args.takeover_speed_mps is not None
                or args.takeover_yaw_rate_rad_s is not None
            ),
            "mixing_seed_sequence": "[episode_seed, 17]",
        },
        "learner_checkpoint": None
        if args.learner is None
        else [
            _fingerprint(args.learner / name)
            for name in ("manifest.json", "model.zip", "normalization.pkl")
            if (args.learner / name).is_file()
        ],
        "geometry": _fingerprint(geometry),
        "track_length_m": track.length_m,
        "vehicle_profile": _fingerprint(profile_path(config.vehicle_profile)),
        "environment_config": _fingerprint(args.config),
        "sources": [
            _fingerprint(ROOT / name)
            for name in (
                "formularl/driving_env.py",
                "formularl/spa_controller.py",
                "formularl/spa_racing_plan.py",
                "formularl/training_config.py",
                "formularl/demonstrations.py",
                "scripts/generate_demonstrations.py",
            )
        ],
        "dataset": _fingerprint(dataset),
        "regeneration_arguments": argv,
        "regeneration_command_powershell": command,
        "collection_seed": args.seed if args.scenarios is None else None,
        "collection_workers": args.workers,
        "collection_wall_s": wall_s,
        "working_set_per_worker_mib": max(
            (
                e["peak_worker_working_set_mib"]
                for e in episodes
                if e["peak_worker_working_set_mib"] is not None
            ),
            default=None,
        ),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "gymnasium": gymnasium.__version__,
        "outcomes": dict(Counter(e["outcome"] for e in episodes)),
        "episodes": episodes,
        "coverage": {
            split: summarize_coverage(rows, track.length_m, mask)
            for split, mask in (
                ("all", np.ones(len(rows["episode_id"]), dtype=bool)),
                ("train", rows["train_mask"]),
                ("validation", rows["validation_mask"]),
            )
        },
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return manifest


def _record_result(result: Collection) -> None:
    metadata, _ = result
    print(
        f"{metadata['name']}: {metadata['outcome']} after {metadata['decisions']} decisions "
        f"({metadata['wall_s']:.1f} s wall, expert fraction {metadata['expert_execution_fraction']:.1%})",
        flush=True,
    )


def _check_experimental_teacher(
    config: TrainingConfig, record: dict[str, Any]
) -> tuple[Path, bool, set[int]]:
    """Check development evidence without treating it as independent qualification."""
    from formularl.training_eval import load_evaluation_protocol
    from scripts.run_experiment import evaluation_gate

    development, independent = record["development"], record["independent"]
    if (
        record["schema_version"] != 1
        or record["status"] != "experimental"
        or development["pace_and_reliability_gates_passed"] is not True
        or development["steering_stability_passed"] is not False
        or not development["steering_blockers"]
        or independent.get("driven") is not False
        or independent.get("passed") is not False
    ):
        raise ValueError(
            "Expected a separate, explicitly unqualified experimental teacher."
        )
    candidate = record["candidate"]
    identity = spa_plan_identity(config)
    plan = Path(candidate["plan"])
    settings = Path(candidate["expert_settings"])
    reserve = candidate["spa_traction_reserve"]
    if (
        identity is None
        or candidate["plan_sha256"] != identity["sha256"]
        or reserve is not True
    ):
        raise ValueError("Experimental teacher plan or traction reserve differs.")
    geometry = spa_geometry_path(config)
    vehicle = profile_path(config.vehicle_profile)
    protocol = Path(independent["protocol"])
    required = (
        plan,
        plan.with_suffix(".manifest.json"),
        settings,
        geometry,
        vehicle,
        protocol,
        Path(development["screen_evaluation"]),
        Path(development["screen_protocol"]),
        Path(development["evaluation"]),
        Path(development["protocol"]),
        Path(development["reference_evaluation"]),
        Path(development["steering_report"]),
    )
    fingerprints = record["fingerprints"]
    for path in required:
        pin = _fingerprint(path)
        if fingerprints.get(pin["path"]) != pin["sha256"]:
            raise ValueError(f"Experimental teacher fingerprint differs for {path}.")
    for path, digest in fingerprints.items():
        if _fingerprint(Path(path))["sha256"] != digest:
            raise ValueError(f"Experimental teacher fingerprint differs for {path}.")
    if (
        _fingerprint(plan)["sha256"] != identity["sha256"]
        or _fingerprint(plan.with_suffix(".manifest.json"))["sha256"]
        != identity["manifest_sha256"]
        or _fingerprint(protocol)["sha256"] != independent["sha256"]
    ):
        raise ValueError("Experimental teacher plan or reserved protocol differs.")
    _, _, reserved_cases = load_evaluation_protocol(protocol)
    reserved_seeds = {case.seed for case in reserved_cases}
    if len(reserved_cases) != 16 or len(reserved_seeds) != 16:
        raise ValueError("Expected the frozen 16-case independent protocol.")
    for evidence_key, protocol_key, gate in (
        ("screen_evaluation", "screen_protocol", {"laps": 0, "sections": 7}),
        (
            "evaluation",
            "protocol",
            {
                "laps": 10,
                "sections": 16,
                "max_median_lap_time_s": 143.0,
                "max_paired_delta_s": 0.0,
                "reference": development["reference_evaluation"],
            },
        ),
    ):
        evidence = json.loads(
            Path(development[evidence_key]).read_text(encoding="utf-8")
        )
        cases_path = Path(development[protocol_key])
        _, _, cases = load_evaluation_protocol(cases_path)
        seeds = {row["seed"] for row in evidence["episodes"]}
        provenance = evidence["provenance"]
        result = evaluation_gate(evidence, {**gate, "max_invalid_projections": 0})
        if (
            result["gate_issues"]
            or seeds != {case.seed for case in cases}
            or seeds != set(evidence["seeds"])
            or len(seeds) != len(evidence["episodes"])
            or reserved_seeds.intersection(seeds)
            or evidence["policy"] != "controller"
            or evidence["geometry_sha256"] != _fingerprint(geometry)["sha256"]
            or evidence["vehicle_profile"] != config.vehicle_profile
            or provenance["racing_plan_sha256"] != identity["sha256"]
            or provenance["expert_settings_sha256"] != _fingerprint(settings)["sha256"]
            or provenance.get("spa_traction_reserve") is not True
            or provenance["protocol_sha256"] != _fingerprint(cases_path)["sha256"]
            or any(
                row["terminal_physics_status"] != "ok"
                or row["outcome"] not in ("lap_complete", "section_complete")
                or not np.isfinite(
                    row["lap_time_s"]
                    if row["episode_kind"] == "full_lap"
                    else row["section_time_s"]
                )
                for row in evidence["episodes"]
            )
        ):
            raise ValueError(f"Experimental teacher failed the {evidence_key} checks.")
        if evidence_key == "evaluation" and (
            not np.isfinite(result["median_lap_time_s"])
            or result["comparison"]["paired_laps"] != 10
            or not np.isfinite(result["comparison"]["paired_median_delta_s"])
        ):
            raise ValueError("Experimental teacher requires ten finite paired laps.")
    return settings, reserve, reserved_seeds


def check_teacher(
    config: TrainingConfig, selection: Path, *, experimental: bool = False
) -> tuple[Path, bool, set[int]]:
    """Require independent evidence by default; research mode is explicit."""
    from scripts.run_experiment import evaluation_gate

    record = json.loads(selection.read_text(encoding="utf-8"))
    if record.get("status") == "experimental_unqualified":
        from scripts.run_experiment import read_toml

        pins = read_toml(ROOT / "configs/experiments/spa_milestone13e1_transfer.toml")[
            "pins"
        ]
        if (
            not experimental
            or _fingerprint(selection)["sha256"]
            != pins["configs/experiments/spa_milestone13d_development_teacher.json"]
        ):
            raise ValueError("M13D requires the pinned experimental teacher.")
        plan = Path(record["plan"])
        if Path(config.spa_plan_path).resolve() != plan.resolve():
            raise ValueError("M13D requires its frozen racing plan.")
        for name, expected in record["fingerprints"].items():
            if _fingerprint(Path(name))["sha256"] != expected:
                raise ValueError(f"M13D teacher fingerprint differs for {name}.")
        return (
            plan.with_name("expert-settings.json"),
            record["spa_traction_reserve"],
            {c.seed for c in excluded_starts()},
        )
    if experimental:
        return _check_experimental_teacher(config, record)
    development, independent = record["development"], record["independent"]
    if (
        record["schema_version"] != 1
        or record["status"] != "complete"
        or development["pace_and_reliability_gates_passed"] is not True
        or development["steering_stability_passed"] is not True
        or independent.get("driven") is not True
        or independent.get("passed") is not True
    ):
        raise ValueError(
            "Teacher is blocked pending development acceptance and independent qualification."
        )
    candidate = record["candidate"]
    identity = spa_plan_identity(config)
    assert identity is not None
    if candidate["plan_sha256"] != identity["sha256"]:
        raise ValueError("Selected teacher and observation plan hashes differ.")
    settings_path = Path(candidate["expert_settings"])
    reserve = candidate["spa_traction_reserve"]
    if type(reserve) is not bool:
        raise ValueError("Expected the frozen teacher traction reserve flag.")
    evidence_path = Path(independent["evaluation"])
    fingerprints = record["fingerprints"]
    for path in (
        Path(candidate["plan"]),
        Path(candidate["plan"]).with_suffix(".manifest.json"),
        settings_path,
        evidence_path,
        Path(independent["reference_evaluation"]),
        Path(independent["protocol"]),
    ):
        if _fingerprint(path)["sha256"] != fingerprints[path.as_posix()]:
            raise ValueError(f"Teacher qualification fingerprint differs for {path}.")
    if (
        _fingerprint(Path(candidate["plan"]).with_suffix(".manifest.json"))["sha256"]
        != identity["manifest_sha256"]
    ):
        raise ValueError(
            "Selected teacher plan manifest differs from the observation plan."
        )
    evaluation = json.loads(evidence_path.read_text(encoding="utf-8"))
    provenance = evaluation["provenance"]
    gate = evaluation_gate(
        evaluation,
        {
            "laps": 10,
            "sections": 6,
            "max_invalid_projections": 0,
            "max_median_lap_time_s": 143.0,
            "max_paired_delta_s": -0.5,
            "reference": independent["reference_evaluation"],
        },
    )
    reference = json.loads(
        Path(independent["reference_evaluation"]).read_text(encoding="utf-8")
    )
    if (
        gate["gate_issues"]
        or gate["comparison"]["paired_laps"] != 10
        or reference["policy"] != "controller"
        or reference["provenance"].get("racing_plan_sha256") is not None
        or reference["provenance"].get("expert_settings_sha256")
        != _fingerprint(ROOT / "configs/training/spa_milestone8_expert_280.json")[
            "sha256"
        ]
        or reference["provenance"]["protocol_sha256"] != provenance["protocol_sha256"]
        or evaluation["seeds"] != reference["seeds"]
        or evaluation["policy"] != "controller"
        or any(
            row["terminal_physics_status"] != "ok"
            or row["outcome"] not in ("lap_complete", "section_complete")
            for row in evaluation["episodes"]
        )
        or evaluation["geometry_sha256"]
        != _fingerprint(spa_geometry_path(config))["sha256"]
        or evaluation["vehicle_profile"] != config.vehicle_profile
        or provenance["racing_plan_sha256"] != identity["sha256"]
        or provenance["expert_settings_sha256"] != _fingerprint(settings_path)["sha256"]
        or provenance.get("spa_traction_reserve", False) != reserve
        or provenance["protocol_sha256"]
        != _fingerprint(Path(independent["protocol"]))["sha256"]
    ):
        raise ValueError(
            "Independent qualification evidence does not match the frozen teacher."
        )
    return settings_path, reserve, set(evaluation["seeds"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=1707)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--scenarios",
        type=Path,
        help="Collect only the named TOML resets with its time limit, for training only.",
    )
    parser.add_argument("--laps", type=int, default=12)
    parser.add_argument("--section-length-m", type=float, default=450.0)
    parser.add_argument("--section-min-start-speed-mps", type=float, default=12.0)
    parser.add_argument("--section-max-start-speed-mps", type=float, default=25.0)
    parser.add_argument("--sections-per-station", type=int, default=3)
    parser.add_argument(
        "--focus-stations", type=float, nargs="+", default=DIFFICULT_STATIONS_M
    )
    parser.add_argument("--compare-expert-ceiling", action="store_true")
    parser.add_argument(
        "--spa-plan", type=Path, help="Enable spa-plan-v1 with this frozen plan."
    )
    parser.add_argument(
        "--teacher-selection",
        type=Path,
        help="Reviewed optimized expert selection or separate experimental record.",
    )
    parser.add_argument(
        "--experimental-teacher",
        action="store_true",
        help="Allow a development-tested, explicitly unqualified teacher for research.",
    )
    parser.add_argument(
        "--check-teacher",
        action="store_true",
        help="Check teacher readiness without collecting.",
    )
    parser.add_argument("--expert-settings", dest="expert_settings_file", type=Path)
    parser.add_argument(
        "--profile-section-starts",
        action="store_true",
        help="Cap requested section spawn speeds at 90%% of the expert's planned speed.",
    )
    parser.add_argument("--ceiling-probe-start-m", type=float, default=2450.0)
    parser.add_argument("--learner", type=Path)
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Use successful demonstrations for training and preserve the original validation partition.",
    )
    parser.add_argument("--steering-noise", type=float, default=0.0)
    parser.add_argument("--pedal-noise", type=float, default=0.0)
    parser.add_argument("--noise-min-steps", type=int, default=5)
    parser.add_argument("--noise-max-steps", type=int, default=15)
    parser.add_argument("--expert-probability", type=float, default=0.0)
    parser.add_argument("--takeover-clearance-m", type=float)
    parser.add_argument("--takeover-speed-mps", type=float)
    parser.add_argument(
        "--takeover-yaw-rate-rad-s",
        type=float,
        help="Trigger expert takeover at or above this absolute yaw rate.",
    )
    parser.add_argument(
        "--takeover-steps",
        type=int,
        help="Return control to the learner after this many expert decisions.",
    )
    args = parser.parse_args()
    if args.output_dir is None and not args.check_teacher:
        parser.error("--output-dir is required for collection.")
    try:
        args.config_resolved = load_config(args.config)
        if args.spa_plan is not None:
            args.config_resolved = replace(
                args.config_resolved, spa_plan_path=str(args.spa_plan)
            )
        reserved_seeds = set()
        if args.config_resolved.spa_plan_path:
            if (
                args.teacher_selection is None
                or args.expert_settings_file
                or args.compare_expert_ceiling
            ):
                raise ValueError(
                    "Plan collection requires --teacher-selection with frozen settings."
                )
            (
                args.expert_settings_file,
                args.spa_traction_reserve,
                reserved_seeds,
            ) = check_teacher(
                args.config_resolved,
                args.teacher_selection,
                experimental=args.experimental_teacher,
            )
            if args.experimental_teacher:
                record = json.loads(args.teacher_selection.read_text(encoding="utf-8"))
                args.teacher_limitations = teacher_limitations(record)
                args.smooth_preview = record["status"] == "experimental_unqualified"
        elif args.teacher_selection or args.check_teacher or args.experimental_teacher:
            raise ValueError("Teacher readiness requires a Spa plan.")
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    if args.scenarios is not None:
        try:
            (
                args.scenario_protocol,
                args.scenario_horizon,
                args.scenario_cases,
            ) = load_evaluation_protocol(args.scenarios)
            if args.scenario_horizon < CONTROL_DT_S:
                raise ValueError("The scenario time limit must allow a control step.")
            if args.compare_expert_ceiling:
                raise ValueError("Choose named scenarios or generated ceiling probes.")
            if args.profile_section_starts and any(
                "section_length_m" in case.options
                and not {"start_station_m", "speed_mps"} <= case.options.keys()
                for case in args.scenario_cases
            ):
                raise ValueError(
                    "A capped section needs an explicit station and speed."
                )
        except (OSError, ValueError, TypeError) as error:
            parser.error(str(error))
    args.expert_settings = {}
    if args.expert_settings_file is not None:
        try:
            args.expert_settings = json.loads(
                args.expert_settings_file.read_text(encoding="utf-8")
            )
            if not isinstance(args.expert_settings, dict) or set(
                args.expert_settings
            ) - {"speed_ceiling_mps", "limits"}:
                raise ValueError(
                    "Expected expert settings with speed_ceiling_mps and/or limits."
                )
            if (
                not MIN_PLAN_SPEED_MPS
                < args.expert_settings.get("speed_ceiling_mps", 50.0)
                <= 100
            ):
                raise ValueError("Expert speed ceiling is outside the planning range.")
            SpaPlanLimits(**args.expert_settings.get("limits", {}))
        except (OSError, ValueError, TypeError) as error:
            parser.error(str(error))
    if args.compare_expert_ceiling and (
        args.expert_settings_file or args.profile_section_starts
    ):
        parser.error(
            "Use the original expert and start speeds for the legacy ceiling comparison."
        )
    if (
        args.workers < 1
        or args.laps < 0
        or args.sections_per_station < 0
        or args.seed < 0
    ):
        parser.error(
            "Require positive workers and nonnegative laps, sections per station and seed."
        )
    if not 0 <= args.expert_probability <= 1:
        parser.error("Expert mixing probability must be between zero and one.")
    if not (
        MIN_DYNAMIC_SPEED_MPS
        <= args.section_min_start_speed_mps
        <= args.section_max_start_speed_mps
        and np.isfinite(args.section_max_start_speed_mps)
    ):
        parser.error(
            "Section start speeds must be ordered within the moving-start domain."
        )
    takeover_condition = any(
        threshold is not None
        for threshold in (
            args.takeover_clearance_m,
            args.takeover_speed_mps,
            args.takeover_yaw_rate_rad_s,
        )
    )
    if args.learner is None and (args.expert_probability or takeover_condition):
        parser.error("Mixing and takeover options require a learner checkpoint.")
    if args.takeover_steps is not None and (
        not takeover_condition or args.takeover_steps < 1
    ):
        parser.error(
            "Bounded takeover requires a threshold and a positive decision count."
        )
    if args.learner is not None and args.compare_expert_ceiling:
        parser.error("The expert ceiling comparison requires expert-only collection.")
    args.noise = None
    if args.steering_noise or args.pedal_noise:
        if args.learner is not None or args.compare_expert_ceiling:
            parser.error(
                "Collect noisy expert actions separately from learner rollouts and speed probes."
            )
        args.noise = ExpertNoise(
            args.steering_noise,
            args.pedal_noise,
            args.noise_min_steps,
            args.noise_max_steps,
        )
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(variable, "1")

    if args.check_teacher:
        # Construct the teacher to verify the plan context and controller settings.
        worker = RolloutWorker(args)
        with worker.env:
            make_spa_controller(
                worker.env.track,
                worker.env.parameters,
                worker.env.road,
                smooth_preview=worker.smooth_preview,
                speed_ceiling_mps=args.expert_settings["speed_ceiling_mps"],
                limits=worker.limits,
                racing_plan=worker.env.racing_plan,
                traction_reserve=worker.traction_reserve,
            )
        print(
            "EXPERIMENTAL ONLY: development-tested teacher; "
            "not independently qualified."
            if args.experimental_teacher
            else "Frozen optimized teacher is eligible for collection."
        )
        return
    cases = scenarios(args)
    if getattr(args, "smooth_preview", False):
        # Exclude reset states even if renamed, reseeded or given a different horizon.
        fields = (
            "start_station_m",
            "speed_mps",
            "lateral_offset_m",
            "heading_error_rad",
        )
        excluded = {
            tuple(c.options.get(k, 0) for k in fields) for c in excluded_starts()
        }
        if any(
            tuple(c.reset_options.get(k, 0) for k in fields) in excluded for c in cases
        ):
            parser.error("M13D training overlaps a reserved or evaluation reset.")
    if reserved_seeds.intersection(case.seed for case in cases):
        parser.error("Collection seeds overlap the teacher's independent protocol.")
    if not cases:
        parser.error("Select at least one full lap, section or ceiling probe.")
    if args.experimental_teacher:
        print("EXPERIMENTAL ONLY: collecting from an unqualified teacher.", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    results = []
    started = perf_counter()
    if args.workers == 1:
        worker = RolloutWorker(args)
        for case in cases:
            result = worker(case)
            _record_result(result)
            results.append(result)
        worker.env.close()
    else:
        with ProcessPoolExecutor(
            args.workers,
            mp_context=get_context("spawn"),
            initializer=_initialize_worker,
            initargs=(args,),
        ) as pool:
            for result in pool.map(_collect, cases):
                _record_result(result)
                results.append(result)
    manifest = write_dataset(args, results, perf_counter() - started)
    print(
        f"Saved {manifest['coverage']['all']['decisions']} decisions to {args.output_dir} "
        f"in {manifest['collection_wall_s']:.1f} s."
    )


if __name__ == "__main__":
    main()
