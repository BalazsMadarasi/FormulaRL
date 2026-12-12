"""Fit on calibration/development laps, then score the frozen holdout."""

import argparse
import json
import platform
import sys
from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import fastf1
import numpy as np
import pandas as pd
import scipy

from formularl.calibration_data import load_partition
from formularl.calibration_lateral import (
    analyze_lap_geometry,
    evaluate_lateral,
    lateral_demand_at_car,
    lateral_sensitivities,
    lateral_summary,
    load_reference_geometry,
)
from formularl.calibration_longitudinal import (
    RHO_KG_M3,
    LongitudinalData,
    evaluate_longitudinal,
    fit_longitudinal,
    prepare_longitudinal,
)
from formularl.vehicle_forces import VehicleParameters

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "outputs" / "calibration" / "dataset"
OUTPUT = ROOT / "outputs" / "calibration" / "experiment"
REFERENCE = ROOT / "outputs" / "reconstruction" / "final" / "geometry_1m.csv"
NOMINAL = ROOT / "configs" / "formula_vehicle.toml"
PROCEDURE = (
    "scripts/calibrate_vehicle.py",
    "scripts/prepare_calibration.py",
    "formularl/calibration_data.py",
    "formularl/calibration_lateral.py",
    "formularl/calibration_longitudinal.py",
    "formularl/vehicle_forces.py",
    "formularl/vehicle_dynamics.py",
    "formularl/dataset.py",
    "formularl/telemetry.py",
    "formularl/synchronization.py",
    "formularl/geometry.py",
)
FIT_SPLITS = ("calibration", "development")
HOLDOUT = "holdout"
MINIMUM_IMPROVEMENT = 0.05
PREFERENCE_ORDER = ("power_only", "power_shared_drag")


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    frame.to_csv(path, index=False, lineterminator="\n")


def fingerprints(dataset: Path, reference: Path) -> dict:
    return {
        "dataset_manifest_sha256": digest(dataset / "manifest.json"),
        "reference_geometry_sha256": digest(reference),
        "nominal_toml_sha256": digest(NOMINAL),
        "procedure_sha256": {name: digest(ROOT / name) for name in PROCEDURE},
        "software": {
            "python": platform.python_version(),
            "fastf1": fastf1.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
    }


def select_candidate(scores: dict[str, float]) -> str:
    """Require a 5% improvement over nominal and prefer the simpler adequate fit."""
    if set(scores) != {"nominal", *PREFERENCE_ORDER} or not all(
        np.isfinite(value) and value >= 0 for value in scores.values()
    ):
        raise ValueError("Expected finite nonnegative scores for the three candidates.")
    best = min(scores.values())
    if scores["nominal"] == 0 or best > (1 - MINIMUM_IMPROVEMENT) * scores["nominal"]:
        return "nominal"
    threshold = min(
        (1 - MINIMUM_IMPROVEMENT) * scores["nominal"], (1 + MINIMUM_IMPROVEMENT) * best
    )
    return next(name for name in PREFERENCE_ORDER if scores[name] <= threshold)


def write_profile(
    path: Path,
    parameters: VehicleParameters,
    name: str,
    inputs: dict,
    resampling: dict[str, list[float]] | None = None,
) -> None:
    """Export a complete profile that uses the original strict TOML loader."""
    lines = [
        f"# FormulaRL dry Spa vehicle calibration, candidate {name}.",
        "# See docs/vehicle_calibration_report.md for priors and conditional uncertainty.",
        f"# Dataset manifest SHA-256 {inputs['dataset_manifest_sha256']}.",
        "# SI units. Parameters are effective values for the reduced vehicle model.",
    ]
    if resampling is not None:
        power_low, _, power_high = resampling["power_w"]
        drag_low, _, drag_high = resampling["drag_scale"]
        lines.extend(
            (
                f"# Dry Spa telemetry comparison used {RHO_KG_M3} kg/m^3 air density.",
                "# Conditional P05-P95 block-refit spread under the modeled force laws.",
                f"# Wheel power {power_low / 1000:.1f} to {power_high / 1000:.1f} kW.",
                f"# Common drag scale {drag_low:.4f} to {drag_high:.4f}.",
            )
        )
    lines.append("")
    values = asdict(parameters)
    lines.extend(
        f"{key} = {value!r}"
        for key, value in values.items()
        if not isinstance(value, dict)
    )
    for section, fields in values.items():
        if isinstance(fields, dict):
            lines.extend(("", f"[{section}]"))
            lines.extend(f"{key} = {value!r}" for key, value in fields.items())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    if VehicleParameters.load(path) != parameters:
        raise ValueError("Calibration profile failed its round-trip check.")


def prepare_partition(
    dataset: Path, split: str, reference: Path
) -> tuple[LongitudinalData, dict[str, pd.DataFrame]]:
    laps = load_partition(dataset, split)
    if not laps:
        raise ValueError(f"No usable laps in {split!r}.")
    frozen_reference = load_reference_geometry(reference)
    geometries = {lap.key: analyze_lap_geometry(lap, frozen_reference) for lap in laps}
    lateral_demand = {
        lap.key: lateral_demand_at_car(geometries[lap.key], lap.car) for lap in laps
    }
    return prepare_longitudinal(laps, lateral_demand), geometries


def score_partition(
    output: Path,
    prepared: tuple[LongitudinalData, dict[str, pd.DataFrame]],
    candidates: dict[str, VehicleParameters],
) -> dict:
    longitudinal, geometries = prepared
    summary = {"selection": longitudinal.selection, "models": {}}
    output.mkdir()
    for key, geometry in geometries.items():
        write_csv(output / f"{key}_geometry.csv", geometry)
    for name, parameters in candidates.items():
        model_path = output / name
        model_path.mkdir()
        evaluation = evaluate_longitudinal(longitudinal, parameters)
        write_csv(model_path / "longitudinal.csv", evaluation.samples)
        write_csv(model_path / "speed_traces.csv", evaluation.traces)
        lateral = {}
        for key, geometry in geometries.items():
            forces = evaluate_lateral(geometry, parameters, air_density_kg_m3=RHO_KG_M3)
            write_csv(model_path / f"{key}_lateral.csv", forces)
            lateral[key] = lateral_summary(geometry, forces)
        summary["models"][name] = {
            "longitudinal": evaluation.summary,
            "lateral_by_lap": lateral,
        }
    write_json(output / "summary.json", summary)
    return summary


def fit(
    dataset: Path, reference: Path, output: Path, seed: int, replicates: int
) -> None:
    """Compute train/development artifacts and atomically publish a freeze."""
    if output.exists():
        raise FileExistsError(
            f"Use a fresh output directory for a new freeze: {output}"
        )
    inputs = fingerprints(dataset, reference)
    training, development = [
        prepare_partition(dataset, split, reference) for split in FIT_SPLITS
    ]
    nominal = VehicleParameters.load(NOMINAL)
    result = fit_longitudinal(
        training[0], nominal, seed=seed, bootstrap_replicates=replicates
    )
    candidates = {**result.candidates, "nominal": nominal}

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fit-", dir=output.parent) as stage:
        temporary = Path(stage) / "frozen"
        temporary.mkdir()
        spread = result.summary["blocked_refits"]["empirical_spread"]
        for name, parameters in candidates.items():
            write_profile(
                temporary / f"{name}.toml", parameters, name, inputs, spread.get(name)
            )
        score_partition(temporary / FIT_SPLITS[0], training, candidates)
        dev_summary = score_partition(
            temporary / FIT_SPLITS[1], development, candidates
        )
        scores = {
            name: report["longitudinal"]["fit_score_mps2"]
            for name, report in dev_summary["models"].items()
        }
        selected = select_candidate(scores)
        write_json(temporary / "optimization.json", result.summary)
        write_json(
            temporary / "development_lateral_sensitivity.json",
            {
                key: lateral_sensitivities(
                    geometry, candidates[selected], air_density_kg_m3=RHO_KG_M3
                )
                for key, geometry in development[1].items()
            },
        )
        artifacts = {
            file.relative_to(temporary).as_posix(): digest(file)
            for file in sorted(temporary.rglob("*"))
            if file.is_file()
        }
        if inputs != fingerprints(dataset, reference):
            raise RuntimeError(
                "The dataset, reference or procedure changed during fitting."
            )
        write_json(
            temporary / "freeze.json",
            {
                "schema_version": 1,
                "inputs": inputs,
                "artifact_sha256": artifacts,
                "fit_splits": FIT_SPLITS,
                "sealed_split": HOLDOUT,
                "candidate_files": {name: f"{name}.toml" for name in candidates},
                "selected": selected,
                "development_scores_mps2": scores,
                "minimum_relative_improvement": MINIMUM_IMPROVEMENT,
                "preference_order": PREFERENCE_ORDER,
                "seed": seed,
                "bootstrap_replicates": replicates,
            },
        )
        temporary.rename(output)
    print(f"Froze {selected} at {output}")
    print(f"Freeze SHA-256: {digest(output / 'freeze.json')}")


def evaluate(dataset: Path, reference: Path, output: Path) -> None:
    """Verify the frozen protocol before reading holdout telemetry."""
    freeze_path = output / "freeze.json"
    freeze = json.loads(freeze_path.read_bytes())
    frozen_digest = digest(freeze_path)
    if (
        freeze["schema_version"] != 1
        or freeze["sealed_split"] != HOLDOUT
        or freeze["fit_splits"] != list(FIT_SPLITS)
        or freeze["inputs"] != fingerprints(dataset, reference)
    ):
        raise ValueError("Freeze does not match the dataset and evaluation procedure.")
    for name, expected in freeze["artifact_sha256"].items():
        if digest(output / name) != expected:
            raise ValueError(f"Frozen artifact checksum mismatch for {name}.")
    held_out = output / HOLDOUT
    if held_out.exists():
        raise FileExistsError(f"Holdout evaluation already exists in {held_out}")
    candidates = {
        name: VehicleParameters.load(output / file)
        for name, file in freeze["candidate_files"].items()
    }
    prepared = prepare_partition(dataset, HOLDOUT, reference)
    with TemporaryDirectory(prefix=".evaluate-", dir=output) as stage:
        temporary = Path(stage) / HOLDOUT
        score_partition(temporary, prepared, candidates)
        write_json(
            temporary / "provenance.json",
            {
                "freeze_sha256": frozen_digest,
                "selected": freeze["selected"],
                "artifact_sha256": {
                    file.relative_to(temporary).as_posix(): digest(file)
                    for file in sorted(temporary.rglob("*"))
                    if file.is_file()
                },
            },
        )
        if frozen_digest != digest(freeze_path) or freeze["inputs"] != fingerprints(
            dataset, reference
        ):
            raise RuntimeError("The frozen protocol changed during holdout scoring.")
        temporary.rename(held_out)
    print(
        f"Scored the sealed holdout using {freeze['selected']} and frozen comparisons."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=1171)
    parser.add_argument("--bootstrap", type=int, default=32)
    args = parser.parse_args()
    if args.seed < 0 or args.bootstrap < 0:
        parser.error("Seed and bootstrap count must be nonnegative.")
    start_wall, start_cpu = perf_counter(), process_time()
    if args.stage == "fit":
        fit(args.dataset, args.reference, args.output, args.seed, args.bootstrap)
    else:
        evaluate(args.dataset, args.reference, args.output)
    print(
        f"{args.stage}: {perf_counter() - start_wall:.2f} s wall, "
        f"{process_time() - start_cpu:.2f} s process CPU",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
