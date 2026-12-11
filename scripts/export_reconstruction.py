"""Freeze a reconstruction-only selection or score the sealed validation split."""

import argparse
import json
import shutil
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
import scipy

from formularl.dataset import SPLITS
from formularl.reconstruction_data import load_reconstruction
from formularl.reconstruction_validation import (
    evaluate_curve,
    geometry_diagnostics,
    indicative_acceleration,
    load_validation,
    prepare_evaluation,
    prepare_training,
    residual_summary,
)
from formularl.reference_path import ReferencePath
from scripts.reconstruction_experiments import (
    BASELINES,
    DATASET,
    OUTPUT,
    ROOT,
    Candidate,
    decode,
    fit,
    run_fingerprint,
    write_json,
)

FINAL = OUTPUT.parent / "final"


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def freeze(
    dataset: Path, experiments: Path, output: Path, name: str, rationale: str
) -> None:
    output = output.resolve()
    if output.exists():
        raise ValueError(
            f"{output} already exists. Use a fresh directory for a new freeze."
        )
    if not rationale.strip():
        raise ValueError("Record the reconstruction-only selection rationale.")
    registry = json.loads((experiments / "candidates.json").read_bytes())
    candidate = decode(registry[name])
    frames, provenance = load_reconstruction(dataset)
    training = prepare_training(frames)
    fingerprint = run_fingerprint()
    scored = {}
    for model in {name, *BASELINES}:
        for driver in SPLITS["reconstruction"]:
            path = experiments / "folds" / driver / f"{model}.json"
            fold = json.loads(path.read_bytes())
            expected = provenance["reconstruction_position_files"]
            if (
                "error" in fold
                or fold["candidate"] != registry[model]
                or fold["source"]["algorithm_sha256"] != fingerprint
                or fold["source"]["omitted_position_file"] != expected[driver]
                or fold["source"]["training_position_files"]
                != {d: source for d, source in expected.items() if d != driver}
                or digest(path.with_suffix(".csv")) != fold["residual_sha256"]
            ):
                raise ValueError(
                    f"Freeze needs current verified fold results for {model}/{driver}."
                )
            scored[f"{driver}/{model}"] = {
                "residual_sha256": fold["residual_sha256"],
                "summary": fold["residual"],
            }

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(mkdtemp(prefix=".freeze-", dir=output.parent)).resolve()
    if temporary.parent != output.parent or not temporary.name.startswith(".freeze-"):
        raise ValueError("Freeze staging path escaped the output directory.")
    try:
        (temporary / "baselines").mkdir()
        geometry_rows = []
        artifact_names = {}
        for current in [
            candidate,
            *(Candidate(name) for name in BASELINES if name != candidate.name),
        ]:
            is_selected = current.name == candidate.name
            curve, fit_info, joint = fit(current, training)
            path = (
                "reference_path.json"
                if is_selected
                else f"baselines/{current.name}.json"
            )
            artifact_names[current.name] = path
            metadata = {
                "candidate": asdict(current),
                "training_reference_driver": training.reference_driver,
                "input_provenance": provenance,
                "algorithm_sha256": fingerprint,
                "object_fit": fit_info,
            }
            reference = ReferencePath.from_curve(curve, metadata)
            reference.save(temporary / path)
            recovered = ReferencePath.load(temporary / path)
            if not np.array_equal(recovered.curve.c, curve.c):
                raise ValueError("Spline coefficients changed on export and reload.")
            geometry_rows.append(
                {
                    "candidate": current.name,
                    **geometry_diagnostics(curve, training, detailed=True),
                }
            )
            if not is_selected:
                continue
            native = training.observations
            valid = native["correspondence_status"].eq("matched").to_numpy()
            observations_q = (
                joint.q_m if joint else native.loc[valid, "unwrapped_q_m"].to_numpy()
            )
            pd.DataFrame(reference.sample(observation_q_m=observations_q)).to_csv(
                temporary / "geometry_1m.csv", index=False
            )
            probes = np.linspace(0, reference.length_m, 1024)
            inverse_error = np.max(
                np.abs(
                    reference.arc.at_parameter(reference.arc.at_distance(probes))
                    - probes
                )
            )
            if inverse_error > 1e-6:
                raise ValueError(
                    f"Fitted arc inverse check failed ({inverse_error:.3g} m)."
                )
            geometry_rows[-1]["arc_inverse_round_trip_max_m"] = inverse_error
            evaluation = evaluate_curve(curve, native, training.regions)
            evaluation["fitted_q_m"] = np.nan
            evaluation.loc[valid, "fitted_q_m"] = observations_q
            if joint:
                evaluation["fit_weight"] = getattr(
                    training.weights, candidate.weighting
                )
                pd.DataFrame([asdict(step) for step in joint.history]).to_csv(
                    temporary / "fit_trace.csv", index=False
                )
            evaluation.to_csv(temporary / "reconstruction_residuals.csv", index=False)
            indicative_acceleration(
                curve,
                training,
                dataset,
                dataset_manifest_sha256=provenance["dataset_manifest_sha256"],
            ).to_csv(temporary / "indicative_acceleration.csv", index=False)
        pd.DataFrame(geometry_rows).to_csv(
            temporary / "geometry_diagnostics.csv", index=False
        )
        artifacts = {
            path.relative_to(temporary).as_posix(): digest(path)
            for path in temporary.rglob("*")
            if path.is_file()
        }
        write_json(
            temporary / "manifest.json",
            {
                "schema_version": 1,
                "candidate": asdict(candidate),
                "selection_rationale": rationale.strip(),
                "input_provenance": provenance,
                "algorithm_sha256": fingerprint,
                "refit_export_sha256": digest(Path(__file__)),
                "evaluator_sha256": digest(ROOT / "formularl" / "reference_path.py"),
                "numerics": {
                    "numpy": np.__version__,
                    "scipy": scipy.__version__,
                    "pandas": pd.__version__,
                },
                "reference_driver": training.reference_driver,
                "reference_period_m": training.reference.period,
                "regions_q_m": training.regions,
                "frozen_models": artifact_names,
                "cross_validation": scored,
                "cross_validation_csv_sha256": digest(
                    experiments / "cross_validation.csv"
                ),
                "artifacts_sha256": artifacts,
            },
        )
        temporary.replace(output)
    finally:
        if temporary.exists() and temporary.resolve() == temporary:
            shutil.rmtree(temporary)
    print(
        f"Frozen {name} with manifest {digest(output / 'manifest.json')}.", flush=True
    )


def evaluate(dataset: Path, output: Path) -> None:
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if (
        manifest["schema_version"] != 1
        or manifest["algorithm_sha256"] != run_fingerprint()
        or manifest["refit_export_sha256"] != digest(Path(__file__))
        or manifest["evaluator_sha256"]
        != digest(ROOT / "formularl" / "reference_path.py")
    ):
        raise ValueError("The frozen manifest and current reconstruction code differ.")
    for name, expected in manifest["artifacts_sha256"].items():
        if digest(output / name) != expected:
            raise ValueError(f"Frozen artifact checksum mismatch for {name}.")
    models = {
        candidate: ReferencePath.load(output / path)
        for candidate, path in manifest["frozen_models"].items()
    }
    frames, provenance = load_reconstruction(dataset)
    if manifest["input_provenance"] != provenance:
        raise ValueError("Prepared reconstruction inputs differ from the frozen fit.")
    training = prepare_training(frames)
    if {k: list(v) for k, v in training.regions.items()} != manifest["regions_q_m"]:
        raise ValueError("Spatial diagnostic regions differ from the freeze.")

    # This is the first read of any validation CSV, after all freeze checks.
    heldout, source = load_validation(
        dataset, dataset_manifest_sha256=provenance["dataset_manifest_sha256"]
    )
    observations = prepare_evaluation(training, heldout)
    results, rows, regions = [], [], []
    for candidate, path in models.items():
        residuals = evaluate_curve(path.curve, observations, training.regions)
        residuals.insert(0, "candidate", candidate)
        results.append(residuals)
        for name, group in [
            ("all", residuals),
            *residuals.groupby("driver", sort=False),
        ]:
            rows.append(
                {"candidate": candidate, "driver": name, **residual_summary(group)}
            )
            for region in training.regions:
                local = group.loc[group[f"region_{region}"]]
                regions.append(
                    {
                        "candidate": candidate,
                        "driver": name,
                        "region": region,
                        **residual_summary(local),
                    }
                )
    pd.concat(results, ignore_index=True).to_csv(
        output / "held_out_residuals.csv", index=False
    )
    pd.DataFrame(rows).to_csv(output / "held_out_summary.csv", index=False)
    pd.DataFrame(regions).to_csv(output / "held_out_regions.csv", index=False)
    write_json(
        output / "held_out_provenance.json",
        {
            "frozen_manifest_sha256": digest(manifest_path),
            "position_files": source,
            "artifacts_sha256": {
                name: digest(output / name)
                for name in (
                    "held_out_residuals.csv",
                    "held_out_summary.csv",
                    "held_out_regions.csv",
                )
            },
        },
    )
    print(
        f"Scored {len(observations)} held-out observations on {len(models)} frozen curves."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "held-out"))
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--experiments", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=FINAL)
    parser.add_argument("--candidate")
    parser.add_argument("--rationale-file", type=Path)
    args = parser.parse_args()
    if args.stage == "freeze":
        if args.candidate is None or args.rationale_file is None:
            parser.error("Freeze requires --candidate and --rationale-file.")
        freeze(
            args.dataset,
            args.experiments,
            args.output,
            args.candidate,
            args.rationale_file.read_text(encoding="utf-8"),
        )
    else:
        evaluate(args.dataset, args.output)


if __name__ == "__main__":
    main()
