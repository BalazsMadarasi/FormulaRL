"""Run a sequential FormulaRL experiment from a TOML recipe."""

import argparse
import json
import re
import subprocess
import sys
import tomllib
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
from itertools import combinations
from math import isclose, isfinite
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    "collect": "generate_demonstrations",
    "imitation": "train_imitation",
    "train": "train_agent",
    "evaluate": "evaluate_agent",
    "driving_quality": "analyze_driving_quality",
    "spa_plan": "optimize_spa_racing",
    "spa_longitudinal": "analyze_spa_longitudinal",
}
CHECKPOINT_OPTIONS = {
    "resume",
    "initialize_actor",
    "initialize_critic",
    "checkpoint",
    "learner",
}
FILE_OPTIONS = {
    "config",
    "scenarios",
    "expert_settings",
    "planner_settings",
    "spa_plan",
    "transfer_plan",
    "source_plan",
    "teacher_selection",
}
PROVENANCE_OPTIONS = CHECKPOINT_OPTIONS | FILE_OPTIONS | {"data", "circuit"}
PROFILE_FILES = {
    "calibrated": "configs/formula_vehicle_calibrated_spa.toml",
    "nominal": "configs/formula_vehicle.toml",
}
RECEIPT = ".experiment-step.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_toml(path):
    with path.open("rb") as stream:
        return tomllib.load(stream)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    pending.replace(path)


def safe_name(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name) or name.endswith("."):
        raise ValueError(f"Invalid step or suite name {name!r}")
    return name


def inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError(f"Expected a path inside {root}, got {relative}")
    return path


def checkpoint_files(path):
    manifest_path = path / "manifest.json"
    manifest = read_json(manifest_path)
    files = manifest["files"]
    if "model.zip" not in files:
        raise ValueError(f"Missing model.zip in {manifest_path}")
    for name, size in files.items():
        data = inside(path, name)
        if data.stat().st_size != size:
            raise ValueError(f"Wrong size for checkpoint file {data}")
    return [manifest_path, *(path / name for name in files)]


def input_files(kind, options):
    if kind in {"spa_longitudinal", "driving_quality"}:
        longitudinal = kind == "spa_longitudinal"
        paths = (
            input_files("evaluate", {"config": options["config"]})
            if longitudinal
            else [Path(options["vehicle_config"])]
        )
        for path in map(Path, options["evaluations"]):
            evaluation = read_json(path)
            paths.extend((path, path.with_name("track.csv")))
            if longitudinal:
                plan = Path(evaluation["provenance"]["racing_plan"])
                paths.extend((plan, plan.with_suffix(".manifest.json")))
            paths.extend(
                inside(path.parent, row["trajectory_csv"])
                for row in evaluation["episodes"]
                if longitudinal
                or row["episode_kind"] == options.get("kind", "full_lap")
            )
        return paths
    paths = [Path(options[key]) for key in FILE_OPTIONS & options.keys()]
    for key in ("spa_plan", "source_plan", "transfer_plan"):
        if key in options:
            paths.append(Path(options[key]).with_suffix(".manifest.json"))
    if kind in {"collect", "imitation"} and "config" not in options:
        paths.append(Path("configs/training/spa_initial.toml"))
    for key in CHECKPOINT_OPTIONS & options.keys():
        paths.extend(checkpoint_files(Path(options[key])))
    datasets = options.get("data", [])
    for item in [datasets] if isinstance(datasets, str) else datasets:
        dataset = Path(item)
        paths.extend((dataset / "manifest.json", dataset / "decisions.npz"))
    if kind == "evaluate" and "checkpoint" in options:
        config = read_json(Path(options["checkpoint"]) / "manifest.json")["config"]
    elif "config" in options:
        config = read_toml(Path(options["config"]))
    elif kind == "train" and "resume" in options:
        config = read_json(Path(options["resume"]) / "manifest.json")["config"]
    elif kind in {"collect", "imitation"}:
        config = read_toml(Path("configs/training/spa_initial.toml"))
    else:
        config = {}
    if "spa_plan" not in options and config.get("spa_plan_path"):
        plan = Path(config["spa_plan_path"])
        paths.extend((plan, plan.with_suffix(".manifest.json")))
    if "teacher_selection" in options:
        selection = read_json(Path(options["teacher_selection"]))
        paths.extend(Path(path) for path in selection["fingerprints"])
    paths.append(Path(PROFILE_FILES[config.get("vehicle_profile", "calibrated")]))
    if options.get("circuit", config.get("circuit")) == "spa":
        geometry = Path(
            config.get("spa_geometry_path") or "outputs/spa_simulation/spa_v1.npz"
        )
        paths.extend((geometry, geometry.with_suffix(".manifest.json")))
    return paths


def output_hashes(output):
    return {
        path.relative_to(output).as_posix(): digest(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path != output / RECEIPT
    }


def command(kind, options, output):
    argv = [sys.executable, "-u", "-m", f"scripts.{MODULES[kind]}"]
    if kind == "driving_quality":
        return [
            *argv,
            *(str(Path(path).resolve()) for path in options["evaluations"]),
            *(("--kind", options["kind"]) if "kind" in options else ()),
            "--vehicle-config",
            str(Path(options["vehicle_config"]).resolve()),
            "--output",
            str(output / "driving-quality.json"),
            *(("--diagnostic-only",) if options.get("diagnostic_only") else ()),
        ]
    for key, value in options.items():
        if (
            not re.fullmatch(r"[a-z][a-z0-9_]*", key)
            or "output_dir".startswith(key)
            or key == "help"
        ):
            raise ValueError(f"Invalid or runner-managed option {key!r}")
        if key not in PROVENANCE_OPTIONS and any(
            name.startswith(key) for name in PROVENANCE_OPTIONS
        ):
            raise ValueError(f"Use the full recipe option name instead of {key!r}")
        flag = "--" + key.replace("_", "-")
        if type(value) is bool:
            argv.append(flag if value else "--no-" + flag[2:])
        else:
            values = value if isinstance(value, list) else [value]
            if not values or any(
                type(item) not in (str, int, float) or str(item).startswith("--")
                for item in values
            ):
                raise ValueError(f"Invalid value for {flag}: {value!r}")
            argv.extend([flag, *map(str, values)])
    return [*argv, "--output-dir", str(output)]


def check_output(kind, output):
    if kind == "driving_quality":
        if not read_json(output / "driving-quality.json")["matched"]:
            raise ValueError(f"Missing matched driving quality analysis in {output}")
    elif kind == "spa_longitudinal":
        if not read_json(output / "longitudinal.json")["runs"]:
            raise ValueError(f"Missing Spa longitudinal analysis in {output}")
    elif kind == "evaluate":
        evaluation = read_json(output / "evaluation.json")
        if not evaluation["episodes"] or not (output / "track.csv").is_file():
            raise ValueError(f"Missing evaluation traces in {output}")
        for row in evaluation["episodes"]:
            if not inside(output, row["trajectory_csv"]).is_file():
                raise ValueError(f"Missing replay for seed {row['seed']} in {output}")
    elif kind == "collect":
        if (
            not read_json(output / "manifest.json")["episodes"]
            or not (output / "decisions.npz").is_file()
        ):
            raise ValueError(f"Missing demonstration decisions in {output}")
    elif kind == "spa_plan":
        report = read_json(output / "optimization-report.json")
        plans = report["plans"]
        fixed_line = report.get("mode") == "fixed-line"
        variants = (
            plans if fixed_line else ("reference", "minimum-curvature", "minimum-time")
        )
        if not variants:
            raise ValueError(f"No Spa plans exported in {output}")
        for variant in variants:
            archive = inside(output, plans[variant]["artifact"])
            manifest = read_json(archive.with_suffix(".manifest.json"))
            if (
                manifest["plan_sha256"] != digest(archive)
                or not manifest["geometry"]["feasible"]
                or not manifest["geometry"]["discretization_checks_passed"]
                or not manifest["profile"]["force_feasible"]
                or not archive.with_name("trajectory.csv").is_file()
                or (
                    fixed_line
                    and not archive.with_name("expert-settings.json").is_file()
                )
            ):
                raise ValueError(f"Missing or infeasible Spa plan artifact {archive}")
    else:
        summary = read_json(output / "summary.json")
        if not summary["final_checkpoint"] or not (output / "metadata.json").is_file():
            raise ValueError(f"Missing training results in {output}")
        for key in ("final_checkpoint", "best_checkpoint"):
            if summary.get(key):
                checkpoint_files(inside(output, summary[key]))


def episode_completed(row):
    if row["episode_kind"] == "section":
        return row["outcome"] == "section_complete"
    return row["completed"]


def comparison(reference, candidate, *, include_progress=False):
    context = (
        "circuit",
        "circuit_length_m",
        "geometry_sha256",
        "vehicle_profile",
        "time_limit_s",
    )
    protocol_a = reference.get("provenance", {}).get("protocol_sha256")
    protocol_b = candidate.get("provenance", {}).get("protocol_sha256")
    if (
        not protocol_a
        or protocol_a != protocol_b
        or any(reference[key] != candidate[key] for key in context)
    ):
        raise ValueError(
            "Comparisons require the same named protocol and driving context."
        )
    rows_a, rows_b = (
        {row["seed"]: row for row in run["episodes"]} for run in (reference, candidate)
    )
    if (
        rows_a.keys() != rows_b.keys()
        or len(rows_a) != len(reference["episodes"])
        or len(rows_b) != len(candidate["episodes"])
    ):
        raise ValueError("Comparisons require the same unique episode seeds.")
    pairs = []
    for seed, a in rows_a.items():
        b = rows_b[seed]
        if any(
            a[key] != b[key] for key in ("scenario", "episode_kind", "reset_options")
        ) or any(
            not isclose(a[key], b[key], rel_tol=0, abs_tol=1e-8)
            for key in (
                "start_station_m",
                "episode_distance_m",
                "initial_speed_mps",
                "initial_lateral_m",
                "initial_heading_error_rad",
            )
        ):
            raise ValueError(f"Different reset for seed {seed}")
        key = "lap_time_s" if a["episode_kind"] == "full_lap" else "section_time_s"
        both_completed = episode_completed(a) and episode_completed(b)
        delta = b[key] - a[key] if both_completed else None
        pairs.append(
            {
                "seed": seed,
                "scenario": a["scenario"],
                "kind": a["episode_kind"],
                "reference_outcome": a["outcome"],
                "candidate_outcome": b["outcome"],
                "reference_time_s": a[key],
                "candidate_time_s": b[key],
                "delta_s": delta,
            }
        )
        if include_progress:
            for side, row in (("reference", a), ("candidate", b)):
                for field in (
                    "elapsed_s",
                    "progress_m",
                    "goal_progress_fraction",
                    "terminal_physics_status",
                ):
                    pairs[-1][f"{side}_{field}"] = row[field]
            pairs[-1]["progress_delta_m"] = b["progress_m"] - a["progress_m"]
    laps = [row for row in pairs if row["kind"] == "full_lap"]
    deltas = [row["delta_s"] for row in laps if row["delta_s"] is not None]
    return {
        "paired_laps": len(deltas),
        "expected_laps": len(laps),
        "faster_laps": sum(delta < 0 for delta in deltas),
        "paired_median_delta_s": median(deltas)
        if laps and len(laps) == len(deltas)
        else None,
        "reference_invalid_projections": sum(
            row["projection_invalid_steps"] for row in rows_a.values()
        ),
        "episodes": pairs,
    }


def qualification(evaluation, suite):
    result = {}
    issues = []
    for key, kind in (("laps", "full_lap"), ("sections", "section")):
        episodes = [
            row for row in evaluation["episodes"] if row["episode_kind"] == kind
        ]
        required = suite.get(key, len(episodes))
        completed = sum(episode_completed(row) for row in episodes)
        result[key] = {"completed": completed, "total": len(episodes)}
        if completed != required or len(episodes) != required:
            issues.append(
                f"{key} {completed}/{len(episodes)}, expected {required}/{required}"
            )
    invalid = sum(row["projection_invalid_steps"] for row in evaluation["episodes"])
    result["invalid_projections"] = invalid
    if invalid > suite.get("max_invalid_projections", 0):
        issues.append(f"{invalid} invalid projection steps")
    result["failures"] = [
        {"seed": row["seed"], "scenario": row["scenario"], "outcome": row["outcome"]}
        for row in evaluation["episodes"]
        if not episode_completed(row)
    ]
    return result, issues


def transfer_summary(evaluation):
    """Keep lap and section metrics separate, including unsuccessful episodes."""
    groups = {}
    for kind in ("full_lap", "section"):
        rows = [r for r in evaluation["episodes"] if r["episode_kind"] == kind]
        if not rows:
            continue
        errors = [
            r["line_tracking_rms_m"]
            for r in rows
            if r["line_tracking_rms_m"] is not None
        ]
        groups[kind] = {
            "completed": sum(episode_completed(r) for r in rows),
            "total": len(rows),
            "median_tracking_rms_m": median(errors) if errors else None,
            "min_clearance_m": min(r["min_boundary_clearance_m"] for r in rows),
            "peak_front": max(r["max_front_utilization"] for r in rows),
            "peak_rear": max(r["max_rear_utilization"] for r in rows),
        }
    return groups


def evaluation_gate(evaluation, gate):
    """Apply completion, projection and optional pace gates before downstream steps."""
    result, issues = qualification(evaluation, gate)
    if "transfer_references" in gate:
        provenance = evaluation["provenance"]
        if (
            provenance.get("plan_transfer") != "zero-shot-development"
            or evaluation["observation_schema"] != "spa-plan-v1"
            or not evaluation["observation_normalization"]
            or evaluation["action_source"] != "deterministic_policy"
            or provenance["normalization_training"]
            or provenance["normalization_rewards"]
            or provenance.get("smooth_preview")
            or provenance.get("spa_traction_reserve")
        ):
            raise ValueError("Transfer must use unmodified deterministic PPO actions")
        result["original_plan_sha256"] = provenance["original_racing_plan_sha256"]
        result["replacement_plan_sha256"] = provenance["racing_plan_sha256"]
        result["transfer"] = transfer_summary(evaluation)
        result["references"] = {}
        for label, path in gate["transfer_references"].items():
            reference = read_json(Path(path))
            if (
                label == "original_ppo"
                and reference["provenance"]["racing_plan_sha256"]
                != result["original_plan_sha256"]
            ):
                raise ValueError("Original PPO reference plan differs from checkpoint")
            result["references"][label] = {
                "summary": transfer_summary(reference),
                "candidate_minus_reference": comparison(
                    reference, evaluation, include_progress=True
                ),
            }
            keys = (
                (
                    "model_sha256",
                    "normalization_sha256",
                    "normalization_observation_count",
                    "checkpoint_timesteps",
                    "checkpoint_optimization_updates",
                )
                if label == "original_ppo"
                else ("racing_plan_sha256",)
            )
            if any(
                reference["provenance"][k] != evaluation["provenance"][k] for k in keys
            ):
                raise ValueError(f"Transfer identity differs from {label}")
    if "max_median_lap_time_s" in gate:
        threshold = gate["max_median_lap_time_s"]
        if not isfinite(threshold) or threshold <= 0:
            raise ValueError(
                "Evaluation median lap threshold must be positive and finite"
            )
        laps = evaluation["summary"] or {}
        lap_time = laps.get("median_lap_time_s")
        result["median_lap_time_s"] = lap_time
        if lap_time is None or lap_time > threshold:
            issues.append(f"Median lap time must be <= {threshold} s")
    if "max_paired_delta_s" in gate:
        threshold = gate["max_paired_delta_s"]
        if "reference" not in gate or not isfinite(threshold):
            raise ValueError(
                "Paired evaluation gate requires a reference and finite threshold"
            )
        paired = comparison(read_json(Path(gate["reference"])), evaluation)
        result["comparison"] = paired
        if paired["reference_invalid_projections"] > gate.get(
            "max_invalid_projections", 0
        ):
            issues.append("Pace reference exceeded the invalid projection limit")
        delta = paired["paired_median_delta_s"]
        if delta is None or delta > threshold:
            issues.append(f"Paired median lap delta must be <= {threshold} s")
        if "max_individual_delta_s" in gate:
            limit = gate["max_individual_delta_s"]
            if any(
                row["kind"] == "full_lap"
                and (row["delta_s"] is None or row["delta_s"] > limit)
                for row in paired["episodes"]
            ):
                issues.append(f"Every paired lap delta must be <= {limit} s")
    return {**result, "gate_issues": issues}


def check_braking_profile(reference, output, *, acceleration=False):
    """Verify both the solver context and the settings read by the teacher."""
    import numpy as np

    source = reference / "profile/unpaced"
    target = output / "unpaced"
    a, b = [read_json(p / "plan.manifest.json") for p in (source, target)]
    expected = a["context"]
    expected["expert_limits"]["braking_mps2"] = 15.0
    if acceleration:
        expected["expert_limits"]["acceleration_mps2"] = 10.0
    if "braking_schedule" in b["profile"]:
        raise ValueError("Expected constant braking")
    settings = read_json(target / "expert-settings.json")
    if (
        b["context"] != expected
        or b["source_plan_sha256"] != a["plan_sha256"]
        or b["pace_ceiling_kmh"] is not None
        or settings["limits"] != expected["expert_limits"]
        or settings["speed_ceiling_mps"] != expected["speed_ceiling_mps"]
    ):
        raise ValueError("Unexpected fixed-line braking settings")
    with np.load(source / "plan.npz") as old, np.load(target / "plan.npz") as new:
        if set(old.files) != set(new.files):
            raise ValueError("Frozen plan fields changed")
        for key in old.files:
            if key not in {
                "speed_mps",
                "speed_cap_mps",
                "segment_acceleration_mps2",
                "cumulative_time_s",
            } and not np.array_equal(old[key], new[key]):
                raise ValueError(f"Frozen geometry changed in {key}")


def braking_gate(reference, output, outcome, *, acceleration=False, stability=False):
    """Apply the predeclared 13A safety and paired performance checks."""
    from formularl.spa_braking_diagnostics import braking_suite

    control = reference / output.name
    a, b = [read_json(folder / "evaluation.json") for folder in (control, output)]
    paired = comparison(a, b)
    issues = outcome["gate_issues"]
    rows = b["episodes"]
    laps = [p for p in paired["episodes"] if p["kind"] == "full_lap"]
    if laps and not stability and paired["faster_laps"] < 8:
        issues.append("Need eight faster laps")
    if any(p["delta_s"] is None or p["delta_s"] > 0.20 for p in laps):
        issues.append("No matched lap may lose over 0.20 s")
    if stability:
        for key in ("racing_plan_sha256", "expert_settings_sha256"):
            if a["provenance"][key] != b["provenance"][key]:
                raise ValueError(f"Stability reference changed: {key}")
        if not b["provenance"].get("smooth_preview"):
            raise ValueError("Missing stability candidate setting")
        outcome["plan_sha256"] = b["provenance"]["racing_plan_sha256"]
    minima = [
        min(r["min_boundary_clearance_m"] for r in run["episodes"]) for run in (a, b)
    ]
    outcome["clearance_min_m"] = minima
    if minima[1] <= 0 or minima[0] - minima[1] > 0.10:
        issues.append("Nonpositive clearance or suite minimum lost over 0.10 m")
    for row in rows:
        if (
            row["terminal_physics_status"] != "ok"
            or min(row["min_front_normal_n"], row["min_rear_normal_n"]) <= 0
        ):
            issues.append(f"Invalid contact for {row['seed']}")
    if not b["provenance"].get("spa_traction_reserve"):
        issues.append("Missing traction reserve")
    by_seed = {r["seed"]: r for r in a["episodes"]}
    replays = [
        (
            control / by_seed[r["seed"]]["trajectory_csv"],
            output / r["trajectory_csv"],
            r,
        )
        for r in rows
    ]
    metrics, failures = braking_suite(
        replays,
        b["circuit_length_m"],
        require_stops=bool(laps) and not stability,
        check_exits=acceleration,
        stability=stability,
    )
    outcome.update(metrics)
    issues.extend(failures)


def braking_experiment(experiment):
    """Use separate roots so the reproducibility check cannot reuse step receipts."""
    experiment.check_pins()
    first = experiment.output
    second = first.with_name(first.name + "-repeat")
    reference = Path(experiment.longitudinal_reference)
    report = first / (
        "stability-comparison.json"
        if experiment.stability
        else "acceleration-comparison.json"
        if experiment.acceleration
        else "braking-comparison.json"
    )

    if first.exists() or second.exists():
        raise FileExistsError(
            "Use --output-dir with a fresh root and fresh -repeat sibling"
        )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    result = {"revision": revision, "repeat_root": str(second), "status": "pending"}
    for run in (experiment, Experiment(experiment.recipe_path, second)):
        code = run.run()
        if experiment.acceleration or experiment.stability:
            if run is experiment:
                gates = {
                    key: step["gate"]
                    for key, step in run.results.items()
                    if "gate" in step
                }
                pace = gates.get("development", {}).get("comparison", {})
                result["baseline_vs_candidate"] = {
                    "status": "rejected" if code else "passed",
                    "baseline": str(reference),
                    "candidate": str(first),
                    "candidate_minus_baseline_median_s": pace.get(
                        "paired_median_delta_s"
                    ),
                    "faster_laps": pace.get("faster_laps"),
                    "gates": gates,
                }
                result["candidate_vs_repeat"] = {
                    "status": "not_run" if code else "pending"
                }
                write_json(report, result)
            elif code:
                result["candidate_vs_repeat"] = {"status": "repeat_failed_gates"}
        if code:
            result.update(status="rejected", rejected_root=str(run.output))
            write_json(report, result)
            return code
    issues = []
    repeat = result.get("candidate_vs_repeat", result)
    if experiment.stability:
        hashes = [
            read_json(root / "development/evaluation.json")["provenance"][
                "racing_plan_sha256"
            ]
            for root in (first, second)
        ]
    else:
        hashes = [digest(root / "profile/unpaced/plan.npz") for root in (first, second)]
    repeat["plan_sha256"] = hashes
    if hashes[0] != hashes[1]:
        issues.append("Repeat plan differs")
    for stage in ("screen", "development"):
        paired = comparison(
            *(read_json(root / stage / "evaluation.json") for root in (first, second))
        )
        repeat[stage] = paired
        for row in paired["episodes"]:
            if (
                row["reference_outcome"] != row["candidate_outcome"]
                or row["delta_s"] is None
                or abs(row["delta_s"]) > 0.001
            ):
                issues.append(f"Repeat differs for {stage} seed {row['seed']}")
    repeat.update(status="rejected" if issues else "passed", gate_issues=issues)
    result["status"] = repeat["status"]
    write_json(report, result)
    print(f"Longitudinal comparison {result['status']}. See {report}")
    return 2 if issues else 0


class Experiment:
    def __init__(self, recipe_path, output_override):
        self.recipe_path = recipe_path.resolve()
        self.recipe = read_toml(self.recipe_path)
        self.frozen_teacher = self.recipe.get("transfer_teacher")
        self.acceleration = "acceleration_reference" in self.recipe
        self.stability = "stability_reference" in self.recipe
        self.longitudinal_reference = (
            self.recipe.get("stability_reference")
            or self.recipe.get("acceleration_reference")
            or self.recipe.get("braking_reference")
        )
        if self.recipe.get("version") != 1:
            raise ValueError("Expected experiment recipe version = 1")
        self.consumed = self.recipe.get("consumed", False)
        if type(self.consumed) is not bool:
            raise ValueError("Recipe 'consumed' must be a boolean")
        self.output = Path(output_override or self.recipe["output_dir"]).resolve()
        self.steps = self.recipe["step"]
        self.diagnostic_only = self.recipe.get("diagnostic_only", False)
        if type(self.diagnostic_only) is not bool:
            raise ValueError("Recipe 'diagnostic_only' must be a boolean")
        if self.diagnostic_only and any(
            step["kind"] not in ("evaluate", "driving_quality") for step in self.steps
        ):
            raise ValueError("Diagnostic recipes may only evaluate and analyze")
        names = [safe_name(step["name"]).casefold() for step in self.steps]
        if not names or len(set(names)) != len(names):
            raise ValueError("Provide unique step names")
        preceding = {}
        for step in self.steps:
            if step["kind"] not in MODULES:
                raise ValueError(f"Unknown step kind {step['kind']!r}")
            if any(name not in preceding for name in step.get("requires_passed", [])):
                raise ValueError("Step prerequisites must refer to preceding steps")
            sources = step.get("evaluation_steps", [])
            if sources and (
                step["kind"] not in ("driving_quality", "spa_longitudinal")
                or any(preceding.get(name) != "evaluate" for name in sources)
            ):
                raise ValueError(
                    "Analysis sources must refer to preceding evaluation steps"
                )
            preceding[step["name"]] = step["kind"]
        self.pins = self.recipe.get("pins", {})
        self.source = {}
        self.packages = {}
        self.results = {}

    def expand(self, value):
        if isinstance(value, str):
            return value.replace("{output}", str(self.output))
        if isinstance(value, list):
            return [self.expand(item) for item in value]
        if isinstance(value, dict):
            return {key: self.expand(item) for key, item in value.items()}
        return value

    def check_pins(self):
        for name, expected in self.pins.items():
            if digest(Path(name)) != expected:
                raise ValueError(f"Pinned SHA-256 differs for {name}")
        receipts = []
        if self.frozen_teacher:
            teacher = read_json(Path(self.frozen_teacher))
            for name, expected in teacher["fingerprints"].items():
                if digest(Path(name)) != expected:
                    raise ValueError(f"Frozen teacher fingerprint differs for {name}")
            receipts.extend(map(Path, teacher["receipts"]))
        if self.longitudinal_reference:
            stages = ("profile", "screen", "development", "longitudinal", "quality")
            receipts.extend(
                Path(self.longitudinal_reference) / stage / RECEIPT for stage in stages
            )
        for path in receipts:
            receipt = read_json(path)
            if output_hashes(path.parent) != receipt["outputs"] or any(
                digest(Path(k)) != v for k, v in receipt["signature"]["inputs"].items()
            ):
                raise ValueError(f"Archived receipt differs for {path}")

    def check_prerequisite(self, dry_run):
        requirement = self.recipe.get("requires_completed_experiment")
        if requirement is None:
            return
        path = Path(requirement["report"])
        if dry_run:
            print(f"Requires a complete development report at {path}")
            return
        if not path.is_file():
            raise ValueError(f"Run development before qualification: {path}")
        report = read_json(path)
        if report["status"] != "complete" or report["recipe_sha256"] != digest(
            Path(requirement["recipe"])
        ):
            raise ValueError(
                f"Development prerequisite is incomplete or differs: {path}"
            )

    def invoke(self, kind, options, output, dry_run):
        argv = command(kind, options, output)
        if dry_run:
            print(subprocess.list2cmdline(argv))
            return
        print(f"[{output.relative_to(self.output).as_posix()}] {kind}", flush=True)
        signature = {
            "version": 1,
            "argv": argv,
            "sources": self.source,
            "python": sys.version,
            "packages": self.packages,
            "inputs": {
                str(path.resolve()): digest(path)
                for path in sorted(set(input_files(kind, options)))
            },
        }
        receipt = output / RECEIPT
        if output.exists():
            if not receipt.is_file():
                raise ValueError(
                    f"{output} already exists without a completion receipt. Preserve it and choose a new output root or step name."
                )
            previous = read_json(receipt)
            if previous["signature"] != signature or previous[
                "outputs"
            ] != output_hashes(output):
                raise ValueError(
                    f"Artifact provenance or file digest differs in {output}. Choose a new output root or step name."
                )
            check_output(kind, output)
            print("  Reused verified artifacts", flush=True)
            return
        if kind == "driving_quality":
            output.mkdir(parents=True)
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(argv, cwd=ROOT, check=True)
        check_output(kind, output)
        if any(
            digest(Path(path)) != expected
            for path, expected in signature["inputs"].items()
        ):
            raise ValueError(f"Inputs changed while producing {output}.")
        if any(
            digest(ROOT / path) != expected for path, expected in self.source.items()
        ):
            raise ValueError(f"Sources changed while producing {output}.")
        write_json(receipt, {"signature": signature, "outputs": output_hashes(output)})

    def run_steps(self, dry_run):
        if dry_run:
            self.check_pins()
            self.check_prerequisite(dry_run=True)
        if dry_run and self.consumed:
            print(f"Archived plan for consumed protocol: {self.recipe_path.name}")
        if dry_run and self.diagnostic_only:
            print(f"Diagnostic-only development plan: {self.recipe_path.name}")
        for raw_step in self.steps:
            step = self.expand(raw_step)
            name, kind = step["name"], step["kind"]
            output = inside(self.output, name)
            if not dry_run:
                unmet = [
                    source
                    for source in step.get("requires_passed", [])
                    if self.results[source]["status"] != "complete"
                ]
                if unmet:
                    self.results[name] = {
                        "status": "skipped",
                        "unmet_prerequisites": unmet,
                    }
                    print(f"[{name}] Skipped after {', '.join(unmet)}")
                    continue
            options = step.get("options", {})
            if sources := step.get("evaluation_steps"):
                available = [
                    str(inside(self.output, source) / "evaluation.json")
                    for source in sources
                    if dry_run
                    or self.results[source]["status"] in ("complete", "rejected")
                ]
                evaluations = [*options.get("evaluations", []), *available]
                if kind == "driving_quality" and len(evaluations) < 2:
                    self.results[name] = {
                        "status": "skipped",
                        "reason": "No candidate evaluation",
                    }
                    continue
                options = {**options, "evaluations": evaluations}
            paired_analysis = kind == "driving_quality" and (
                self.diagnostic_only or step.get("paired_pace", False)
            )
            if self.diagnostic_only and kind == "driving_quality":
                options = {**options, "diagnostic_only": True}
            self.invoke(kind, options, output, dry_run)
            if dry_run:
                continue
            result = self.results[name] = {"output": str(output), "status": "complete"}
            if kind == "spa_plan" and self.longitudinal_reference:
                check_braking_profile(
                    Path(self.longitudinal_reference),
                    output,
                    acceleration=self.acceleration,
                )
            if kind == "evaluate" and (gate := step.get("gate")) is not None:
                outcome = evaluation_gate(read_json(output / "evaluation.json"), gate)
                result["gate"] = outcome
                if self.longitudinal_reference:
                    braking_gate(
                        Path(self.longitudinal_reference),
                        output,
                        outcome,
                        acceleration=self.acceleration,
                        stability=self.stability,
                    )
                if issues := outcome["gate_issues"]:
                    result["status"] = "rejected"
                    print(f"  Gate failed: {', '.join(issues)}", flush=True)
                    if not step.get("continue_on_reject", False):
                        return "rejected"
            if paired_analysis:
                if self.longitudinal_reference:
                    from formularl.spa_braking_diagnostics import braking_quality

                    review = braking_quality(
                        read_json(output / "driving-quality.json"),
                        stability=self.stability,
                    )
                    result["gate"] = review
                    if review["gate_issues"]:
                        result["status"] = "rejected"
                runs = [(str(p), read_json(Path(p))) for p in options["evaluations"]]
                result["paired_pace"] = [
                    {"reference": left, "candidate": right, **comparison(a, b)}
                    for (left, a), (right, b) in combinations(runs, 2)
                ]
            if kind == "collect" and step.get("require_complete", False):
                episodes = read_json(output / "manifest.json")["episodes"]
                failures = [
                    row["name"]
                    for row in episodes
                    if row["outcome"] not in ("lap_complete", "section_complete")
                ]
                if failures:
                    result["rejected_episodes"] = failures
                    return "rejected"
        if (self.longitudinal_reference or self.frozen_teacher) and any(
            step["status"] != "complete" for step in self.results.values()
        ):
            return "rejected"
        return "complete"

    def run(self):
        if self.frozen_teacher and self.output.exists():
            raise FileExistsError(
                "Use a fresh --output-dir for this frozen teacher experiment"
            )
        if self.consumed:
            raise ValueError(
                "This qualification recipe has been consumed. Use --dry-run to inspect the archived plan."
            )
        self.check_pins()
        self.check_prerequisite(dry_run=False)
        marker = self.output / ".experiment.json"
        if self.output.exists() and not marker.exists() and any(self.output.iterdir()):
            raise ValueError(
                f"Existing output root is not owned by an experiment: {self.output}"
            )
        self.output.mkdir(parents=True, exist_ok=True)
        lock = self.output / ".experiment.lock"
        with lock.open("x", encoding="utf-8") as stream:
            stream.write(str(self.recipe_path) + "\n")
        report = self.output / "experiment-report.json"
        try:
            if marker.exists():
                if read_json(marker)["recipe"] != str(self.recipe_path):
                    raise ValueError(
                        f"Output root is owned by a different recipe: {self.output}"
                    )
            else:
                write_json(marker, {"recipe": str(self.recipe_path)})
            self.source = {
                path.relative_to(ROOT).as_posix(): digest(path)
                for path in [
                    *sorted((ROOT / "formularl").glob("*.py")),
                    *(
                        ROOT / "scripts" / f"{module}.py"
                        for module in (*MODULES.values(), "run_experiment")
                    ),
                ]
            }
            for package in (
                "gymnasium",
                "numpy",
                "pandas",
                "scipy",
                "stable-baselines3",
                "torch",
                "tensorboard",
            ):
                try:
                    self.packages[package] = version(package)
                except PackageNotFoundError:
                    self.packages[package] = None
            record = {
                "recipe": str(self.recipe_path),
                "recipe_sha256": digest(self.recipe_path),
                "pins": self.pins,
                "steps": self.results,
            }
            if self.diagnostic_only:
                record["purpose"] = "diagnostic"
            if self.recipe.get("transfer_teacher"):
                record["purpose"] = "zero-shot development transfer, unqualified"
                record["teacher"] = self.recipe["transfer_teacher"]
            try:
                status = self.run_steps(dry_run=False)
            except (
                OSError,
                ValueError,
                TypeError,
                KeyError,
                subprocess.CalledProcessError,
                KeyboardInterrupt,
            ) as error:
                failure_report = (
                    self.output / "experiment-last-error.json"
                    if report.exists()
                    else report
                )
                write_json(
                    failure_report, {**record, "status": "failed", "error": str(error)}
                )
                raise
            write_json(report, {**record, "status": status})
            print(f"Experiment {status}. Report at {report}")
            return 0 if status == "complete" else 2
        finally:
            lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the execution plan without writing outputs",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Override the recipe's output root"
    )
    args = parser.parse_args()
    try:
        if Path.cwd().resolve() != ROOT:
            raise ValueError(f"Run from the repository root {ROOT}")
        experiment = Experiment(args.recipe, args.output_dir)
        if args.dry_run:
            experiment.run_steps(dry_run=True)
            return 0
        if experiment.longitudinal_reference:
            return braking_experiment(experiment)
        return experiment.run()
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"Experiment failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
