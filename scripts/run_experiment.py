"""Run a sequential FormulaRL experiment from a TOML recipe."""

import argparse
import glob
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
    if kind == "spa_longitudinal":
        paths = input_files("evaluate", {"config": options["config"]})
        for value in options["evaluations"]:
            path = Path(value)
            evaluation = read_json(path)
            plan = Path(evaluation["provenance"]["racing_plan"])
            paths.extend(
                (
                    path,
                    path.with_name("track.csv"),
                    plan,
                    plan.with_suffix(".manifest.json"),
                )
            )
            paths.extend(
                inside(path.parent, row["trajectory_csv"])
                for row in evaluation["episodes"]
            )
        return paths
    if kind == "driving_quality":
        paths = [Path(options["vehicle_config"])]
        for value in options["evaluations"]:
            path = Path(value)
            paths.extend((path, path.with_name("track.csv")))
            paths.extend(
                inside(path.parent, row["trajectory_csv"])
                for row in read_json(path)["episodes"]
                if row["episode_kind"] == "full_lap"
            )
        return paths
    paths = [Path(options[key]) for key in FILE_OPTIONS & options.keys()]
    for key in ("spa_plan", "source_plan"):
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


def comparison(reference, candidate):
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


def evaluation_gate(evaluation, gate):
    """Apply completion, projection and optional pace gates before downstream steps."""
    result, issues = qualification(evaluation, gate)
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
    return {**result, "gate_issues": issues}


def driving_quality_gate(match, gate, laps):
    issues = []
    bands = {
        row["speed_mps"]: row
        for row in match.get("road_and_speed", [])
        if row["road"] == "straight"
    }
    if len(match.get("matched_seeds", [])) != laps:
        issues.append("Driving quality requires all matched full-lap seeds")
    for band in ("55-65", "65+"):
        row = bands.get(band)
        if (
            row is None
            or row["shared_seconds"]
            < gate["min_shared_fraction"] * row["reference_seconds"]
        ):
            issues.append(f"Insufficient shared straight coverage at {band} m/s")
    for band, station in (("55-65", 700), ("65+", 6500)):
        coverage = bands.get(band, {}).get("station_coverage", {}).get(str(station))
        if (
            coverage is None
            or coverage["shared_seconds"]
            < gate["min_hotspot_fraction"] * coverage["reference_seconds"]
        ):
            issues.append(
                f"Insufficient shared coverage at station {station} m, {band} m/s"
            )
    primary = bands.get("55-65")
    reduction = None
    if primary and primary["reference"]["hf_steer_rms_rad"] > 0:
        reduction = 1 - (
            primary["candidate"]["hf_steer_rms_rad"]
            / primary["reference"]["hf_steer_rms_rad"]
        )
    if reduction is None or reduction < gate["min_reduction"]:
        issues.append(
            f"Driving quality requires {gate['min_reduction']:.0%} less high-pass "
            "steering RMS on matched 55–65 m/s straights"
        )
    return reduction, issues


class Experiment:
    def __init__(self, recipe_path, output_override):
        self.recipe_path = recipe_path.resolve()
        self.recipe = read_toml(self.recipe_path)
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
            path = Path(name)
            if digest(path) != expected:
                raise ValueError(f"Pinned SHA-256 differs for {path}")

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

    def screen(self, step, dry_run):
        output = inside(self.output, step["name"])
        candidates = []
        patterns = step.get("checkpoints", [])
        named = step.get("candidates", {})
        if not (patterns or named) or not step["suite"]:
            raise ValueError("A screen needs checkpoint paths and at least one suite")
        for name, value in named.items():
            path = Path(value).resolve()
            if dry_run and not path.is_dir() and path.is_relative_to(self.output):
                print(f"[{step['name']}] Deferred checkpoint {name} at {path}")
            else:
                candidates.append((safe_name(name), path))
        for pattern in patterns:
            paths = [
                Path(path).resolve()
                for path in glob.glob(pattern)
                if Path(path).is_dir()
            ]
            if not paths:
                if dry_run and Path(pattern).is_relative_to(self.output):
                    print(
                        f"[{step['name']}] Deferred checkpoint discovery under {pattern}"
                    )
                else:
                    raise ValueError(f"No checkpoints matched {pattern}")
            candidates.extend((safe_name(path.name), path) for path in paths)
        candidates = sorted(set(candidates))
        suites = step["suite"]
        names = [safe_name(suite["name"]).casefold() for suite in suites]
        if len(set(names)) != len(names):
            raise ValueError("Provide unique suite names")
        for suite in suites:
            if "max_paired_delta_s" in suite and (
                "reference" not in suite or not isfinite(suite["max_paired_delta_s"])
            ):
                raise ValueError(
                    "A pace gate needs a finite threshold and a reference evaluation"
                )
            if "min_faster_laps" in suite and "reference" not in suite:
                raise ValueError("A faster-laps gate needs a reference evaluation")
            gate = suite.get("driving_quality")
            if gate:
                if "reference" not in suite or not suite.get("laps"):
                    raise ValueError(
                        "Driving quality requires a reference and full laps"
                    )
                for key in (
                    "min_shared_fraction",
                    "min_hotspot_fraction",
                    "min_reduction",
                ):
                    if not 0 < gate[key] <= 1:
                        raise ValueError(f"Driving quality {key} must be in (0, 1]")
                reference = Path(suite["reference"])
                reference_checkpoint = Path(gate["reference_checkpoint"])
                checkpoint_files(reference_checkpoint)
                provenance = read_json(reference)["provenance"]
                for filename, key in (
                    ("model.zip", "model_sha256"),
                    ("normalization.pkl", "normalization_sha256"),
                ):
                    if digest(reference_checkpoint / filename) != provenance[key]:
                        raise ValueError(
                            f"Driving quality reference {key} differs from checkpoint"
                        )
            for key in (
                "laps",
                "sections",
                "max_invalid_projections",
                "min_faster_laps",
            ):
                if key in suite and (type(suite[key]) is not int or suite[key] < 0):
                    raise ValueError(f"{key} must be a nonnegative integer")
            read_toml(Path(suite["protocol"]))
            if dry_run:
                print(
                    f"[{step['name']}/{suite['name']}] Gate on {suite['protocol']}"
                    + (
                        f", compare with {suite['reference']}"
                        if "reference" in suite
                        else ""
                    )
                    + (
                        f", require {gate['min_reduction']:.0%} less high-pass steering"
                        if gate
                        else ""
                    )
                )
        names = [name.casefold() for name, _ in candidates]
        if len(set(names)) != len(names):
            raise ValueError("Screen checkpoints must have distinct directory names")
        selection = step.get("selection_candidates", [])
        if selection and (
            not isinstance(selection, list)
            or any(name not in named for name in selection)
            or patterns
        ):
            raise ValueError(
                "Selection candidates must be explicitly named checkpoints"
            )
        results = []
        for name, checkpoint in candidates:
            checkpoint_files(checkpoint)
            entry = {
                "name": name,
                "checkpoint": str(checkpoint),
                "eligible_for_selection": not selection or name in selection,
                "suites": {},
                "qualified": True,
            }
            results.append(entry)
            for suite in suites:
                path = inside(output, Path(name) / suite["name"])
                options = {
                    "checkpoint": str(checkpoint),
                    "scenarios": suite["protocol"],
                    "device": step.get("device", "cpu"),
                }
                self.invoke("evaluate", options, path, dry_run)
                gate = suite.get("driving_quality")
                if gate:
                    quality_path = inside(
                        output, Path(name) / f"{suite['name']}-quality"
                    )
                    quality_options = {
                        "evaluations": [
                            suite["reference"],
                            str(path / "evaluation.json"),
                        ],
                        "vehicle_config": gate["vehicle_config"],
                    }
                if dry_run:
                    if gate:
                        self.invoke(
                            "driving_quality", quality_options, quality_path, True
                        )
                    continue
                evaluation = read_json(path / "evaluation.json")
                result, issues = qualification(evaluation, suite)
                if "reference" in suite:
                    paired = comparison(read_json(Path(suite["reference"])), evaluation)
                    result["comparison"] = paired
                    delta = paired["paired_median_delta_s"]
                    if {
                        "max_paired_delta_s",
                        "min_faster_laps",
                    } & suite.keys() and paired[
                        "reference_invalid_projections"
                    ] > suite.get("max_invalid_projections", 0):
                        issues.append(
                            "Pace reference exceeded the invalid projection limit"
                        )
                    if "max_paired_delta_s" in suite and (
                        delta is None or delta > suite["max_paired_delta_s"]
                    ):
                        issues.append(
                            f"Pace gate requires paired median <= {suite['max_paired_delta_s']} s"
                        )
                    if "min_faster_laps" in suite and (
                        delta is None
                        or paired["faster_laps"] < suite["min_faster_laps"]
                    ):
                        issues.append(
                            f"Pace gate requires {suite['min_faster_laps']} faster laps"
                        )
                entry["suites"][suite["name"]] = {**result, "gate_issues": issues}
                if gate and result["laps"]["completed"] == suite["laps"]:
                    self.invoke("driving_quality", quality_options, quality_path, False)
                    quality_report = quality_path / "driving-quality.json"
                    (match,) = read_json(quality_report)["matched"]
                    reduction, quality_issues = driving_quality_gate(
                        match, gate, suite["laps"]
                    )
                    issues.extend(quality_issues)
                    result_path = entry["suites"][suite["name"]]
                    result_path["driving_quality"] = {
                        "report": str(quality_report),
                        "thresholds": {
                            key: gate[key]
                            for key in (
                                "min_shared_fraction",
                                "min_hotspot_fraction",
                                "min_reduction",
                            )
                        },
                        "straight_55_65_reduction": reduction,
                        "matched": match,
                    }
                print(
                    f"  {result['laps']['completed']}/{result['laps']['total']} laps, "
                    f"{result['sections']['completed']}/{result['sections']['total']} sections, "
                    f"{result['invalid_projections']} invalid projections"
                    + (
                        f", paired median {delta:+.6f} s"
                        if "reference" in suite and delta is not None
                        else ""
                    ),
                    flush=True,
                )
                if issues:
                    entry["qualified"] = False
                    print(f"  Gate failed: {', '.join(issues)}", flush=True)
                    if step.get("stop_on_reject", True):
                        break
        comparisons = []
        evaluated_suites = {entry["name"]: entry["suites"] for entry in results}
        for pair in step.get("compare", []):
            label = f"{pair['candidate']} vs {pair['reference']} on {pair['suite']}"
            paths = [
                inside(output, Path(safe_name(pair[key])) / safe_name(pair["suite"]))
                / "evaluation.json"
                for key in ("reference", "candidate")
            ]
            if dry_run:
                print(f"[{step['name']}] Compare {label}")
            elif all(
                pair["suite"] in evaluated_suites.get(pair[key], {})
                for key in ("reference", "candidate")
            ):
                paired = comparison(*(read_json(path) for path in paths))
                comparisons.append({**pair, **paired})
                delta = paired["paired_median_delta_s"]
                pace = f"{delta:+.6f} s" if delta is not None else "unavailable"
                print(f"  {label}: paired median {pace}", flush=True)
            else:
                comparisons.append({**pair, "reason": "A suite was not reached"})
        if dry_run:
            return {}
        eligible = [entry for entry in results if entry["eligible_for_selection"]]
        qualified = [entry for entry in eligible if entry["qualified"]]

        def score(entry):
            return next(
                (
                    item["comparison"]["paired_median_delta_s"]
                    for item in reversed(list(entry["suites"].values()))
                    if item.get("comparison", {}).get("paired_median_delta_s")
                    is not None
                ),
                float("inf"),
            )

        selected = min(qualified, key=score)["checkpoint"] if qualified else None
        print(
            f"[{step['name']}] {len(qualified)}/{len(eligible)} eligible checkpoints qualified"
            + (f", selected {Path(selected).name}" if selected else ""),
            flush=True,
        )
        return {
            "candidates": results,
            "selected_checkpoint": selected,
            "selected_checkpoint_sha256": {
                path.name: digest(path) for path in checkpoint_files(Path(selected))
            }
            if selected
            else None,
            "comparisons": comparisons,
        }

    def run_steps(self, dry_run):
        self.check_pins()
        if dry_run:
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
            if kind == "screen":
                result = self.screen(step, dry_run)
                if not dry_run:
                    self.results[name] = result
                    if result["selected_checkpoint"] is None:
                        return "rejected"
            else:
                if kind not in MODULES:
                    raise ValueError(f"Unknown step kind {kind!r} in {name}")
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
                if not dry_run:
                    self.results[name] = {"output": str(output), "status": "complete"}
                    if kind == "evaluate" and (gate := step.get("gate")) is not None:
                        outcome = evaluation_gate(
                            read_json(output / "evaluation.json"), gate
                        )
                        self.results[name]["gate"] = outcome
                        if issues := outcome["gate_issues"]:
                            self.results[name]["status"] = "rejected"
                            print(f"  Gate failed: {', '.join(issues)}", flush=True)
                            if not step.get("continue_on_reject", False):
                                return "rejected"
                    if paired_analysis:
                        evaluations = [
                            (str(path), read_json(Path(path)))
                            for path in options["evaluations"]
                        ]
                        self.results[name]["paired_pace"] = [
                            {
                                "reference": reference_path,
                                "candidate": candidate_path,
                                **comparison(reference, candidate),
                            }
                            for (reference_path, reference), (
                                candidate_path,
                                candidate,
                            ) in combinations(evaluations, 2)
                        ]
                    if kind == "collect" and step.get("require_complete", False):
                        episodes = read_json(output / "manifest.json")["episodes"]
                        failures = [
                            row["name"]
                            for row in episodes
                            if row["outcome"]
                            not in ("lap_complete", "section_complete")
                        ]
                        if failures:
                            self.results[name]["rejected_episodes"] = failures
                            return "rejected"
        return "complete"

    def run(self):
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
