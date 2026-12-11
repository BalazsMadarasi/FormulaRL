"""Reproducible, resumable leave-one-driver-out reconstruction experiments."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
from scipy.interpolate import PPoly

from formularl.dataset import SPLITS
from formularl.periodic import observation_weights
from formularl.reconstruction_data import XYZ, load_reconstruction
from formularl.reconstruction_validation import (
    Training,
    evaluate_curve,
    fit_baseline,
    geometry_diagnostics,
    prepare_evaluation,
    prepare_training,
    residual_summary,
)
from formularl.regularized import FitSettings, JointFit, fit_periodic

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "outputs" / "datasets"
OUTPUT = ROOT / "outputs" / "reconstruction" / "experiments"
BASELINES = ("native", "mean_5", "mean_10", "mean_20")


@dataclass(frozen=True)
class Candidate:
    name: str
    settings: FitSettings | None = None
    weighting: str = "per_driver"

    @property
    def family(self) -> str:
        if self.settings is None:
            return "native" if self.name == "native" else "mean"
        return "iterative" if self.settings.reproject else "fixed"


def decode(data: dict) -> Candidate:
    return Candidate(
        data["name"],
        FitSettings(**data["settings"]) if data["settings"] else None,
        data["weighting"],
    )


def coarse_candidates() -> list[Candidate]:
    return [Candidate(name) for name in BASELINES] + [
        Candidate(f"k{k}_h{h}_z{z}", FitSettings(k, h, z))
        for k in (12, 24, 40)
        for h, z in ((8, 128), (8, 2048), (128, 2048), (2048, 2048), (128, 32768))
    ]


def refine_candidates(anchor: Candidate) -> list[Candidate]:
    s = anchor.settings
    if s is None:
        raise ValueError("Refinement requires a joint fit as its anchor.")
    k, h, z = s.knot_spacing_m, s.horizontal_penalty_m4, s.vertical_penalty_m4
    nearby = [
        ("dense", replace(s, knot_spacing_m=k * 2 / 3), anchor.weighting),
        ("sparse", replace(s, knot_spacing_m=k * 1.5), anchor.weighting),
        ("h_low", replace(s, horizontal_penalty_m4=h / 4), anchor.weighting),
        ("h_high", replace(s, horizontal_penalty_m4=h * 4), anchor.weighting),
        ("z_low", replace(s, vertical_penalty_m4=z / 4), anchor.weighting),
        ("z_high", replace(s, vertical_penalty_m4=z * 4), anchor.weighting),
        (
            "balance",
            replace(s, horizontal_penalty_m4=h * 4, vertical_penalty_m4=z * 4),
            anchor.weighting,
        ),
        (
            "balance_dense",
            replace(
                s,
                knot_spacing_m=k * 2 / 3,
                horizontal_penalty_m4=h * 4,
                vertical_penalty_m4=z * 4,
            ),
            anchor.weighting,
        ),
        ("uniform", s, "uniform"),
        ("density", s, "density"),
        ("huber", replace(s, huber_xy_m=0.25, huber_z_m=0.12), anchor.weighting),
        ("huber_z", replace(s, huber_z_m=0.12), anchor.weighting),
        ("iter_ols", replace(s, reproject=True, max_iterations=80), anchor.weighting),
        (
            "iter_huber",
            replace(
                s, reproject=True, huber_xy_m=0.25, huber_z_m=0.12, max_iterations=80
            ),
            anchor.weighting,
        ),
        (
            "iter_huber_loose",
            replace(
                s,
                reproject=True,
                huber_xy_m=0.25,
                huber_z_m=0.12,
                max_iterations=80,
                relative_tolerance=1e-3,
                geometry_tolerance_m=0.05,
                parameter_tolerance_m=0.1,
            ),
            anchor.weighting,
        ),
    ]
    return [
        Candidate(f"{anchor.name}_{name}", config, weight)
        for name, config, weight in nearby
    ]


def sensitivity_candidates(anchor: Candidate) -> list[Candidate]:
    s = anchor.settings
    if s is None:
        raise ValueError("Sensitivity requires a joint fit as its anchor.")
    return [
        Candidate(
            f"{anchor.name}_h_half",
            replace(s, horizontal_penalty_m4=s.horizontal_penalty_m4 / 2),
            anchor.weighting,
        ),
        Candidate(
            f"{anchor.name}_h_double",
            replace(s, horizontal_penalty_m4=s.horizontal_penalty_m4 * 2),
            anchor.weighting,
        ),
        Candidate(
            f"{anchor.name}_z_half",
            replace(s, vertical_penalty_m4=s.vertical_penalty_m4 / 2),
            anchor.weighting,
        ),
        Candidate(
            f"{anchor.name}_z_double",
            replace(s, vertical_penalty_m4=s.vertical_penalty_m4 * 2),
            anchor.weighting,
        ),
        Candidate(
            f"{anchor.name}_loose",
            replace(
                s,
                relative_tolerance=1e-3,
                geometry_tolerance_m=0.05,
                parameter_tolerance_m=0.1,
            ),
            anchor.weighting,
        ),
        Candidate(
            f"{anchor.name}_narrow", replace(s, corridor_m=6.0), anchor.weighting
        ),
    ][: 6 if s.reproject else 4]


def fit(
    candidate: Candidate, training: Training
) -> tuple[PPoly, dict, JointFit | None]:
    if candidate.settings is None:
        spacing = (
            None if candidate.name == "native" else float(candidate.name.split("_")[1])
        )
        curve, metadata = fit_baseline(training, spacing)
        return curve, {"status": "baseline", **metadata}, None
    observations = training.observations
    valid = observations["correspondence_status"].eq("matched").to_numpy()
    native = observations.loc[valid]
    weights = getattr(training.weights, candidate.weighting)[valid]
    joint = fit_periodic(
        native["unwrapped_q_m"].to_numpy(),
        native[XYZ].to_numpy(),
        weights,
        training.reference.period,
        candidate.settings,
        drivers=native["driver"].to_numpy(),
    )
    metadata = {
        "status": joint.status,
        "knot_spacing_m": joint.knot_spacing_m,
        "horizontal_condition": joint.horizontal_condition,
        "vertical_condition": joint.vertical_condition,
        "iterations": len(joint.history) - 1,
        "initial_objective_m2": joint.history[0].objective_m2,
        "final_objective_m2": min(item.objective_m2 for item in joint.history),
        "max_shift_m": float(
            np.max(np.abs(joint.q_m - native["unwrapped_q_m"].to_numpy()))
        ),
        **{f"last_{k}": value for k, value in asdict(joint.history[-1]).items()},
    }
    if candidate.settings.reproject:
        updated_density = observation_weights(
            joint.q_m, native["driver"].to_numpy(str), training.reference.period
        ).density
        original_density = training.weights.density[valid]
        metadata["post_reprojection_density_tv"] = float(
            np.abs(updated_density - original_density).sum() / 2
        )
    return joint.curve, metadata, joint


def _finite_json(value):
    if isinstance(value, dict):
        return {key: _finite_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_finite_json(item) for item in value]
    return None if isinstance(value, float) and not isfinite(value) else value


def write_json(path: Path, value: dict | list) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_finite_json(value), sort_keys=True, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def run_fingerprint() -> str:
    paths = (
        Path(__file__),
        ROOT / "formularl" / "regularized.py",
        ROOT / "formularl" / "periodic.py",
        ROOT / "formularl" / "spline.py",
        ROOT / "formularl" / "reconstruction_validation.py",
        ROOT / "formularl" / "reconstruction_data.py",
        ROOT / "formularl" / "geometry.py",
        ROOT / "formularl" / "dataset.py",
    )
    versions = f"{np.__version__}/{scipy.__version__}/{pd.__version__}".encode()
    return sha256(b"".join(path.read_bytes() for path in paths) + versions).hexdigest()


def run_fold(
    omitted: str, candidates: list[Candidate], dataset: Path, output: Path, code: str
) -> None:
    frames, provenance = load_reconstruction(dataset)
    training = prepare_training({d: x for d, x in frames.items() if d != omitted})
    evaluation = prepare_evaluation(training, {omitted: frames[omitted]})
    directory = output / "folds" / omitted
    directory.mkdir(parents=True, exist_ok=True)
    source = {
        "algorithm_sha256": code,
        "training_position_files": {
            d: x
            for d, x in provenance["reconstruction_position_files"].items()
            if d != omitted
        },
        "omitted_position_file": provenance["reconstruction_position_files"][omitted],
        "training_reference_driver": training.reference_driver,
        "reference_period_m": training.reference.period,
        "regions_q_m": {k: list(v) for k, v in training.regions.items()},
        "training_correspondence": training.observations["correspondence_status"]
        .value_counts()
        .to_dict(),
    }
    for candidate in candidates:
        path = directory / (candidate.name + ".json")
        csv = path.with_suffix(".csv")
        identity = {"candidate": asdict(candidate), "source": source, "fold": omitted}
        if path.exists():
            saved = json.loads(path.read_bytes())
            if (
                saved.get("candidate") == identity["candidate"]
                and saved.get("source") == source
                and (
                    "error" in saved
                    or (
                        csv.exists()
                        and sha256(csv.read_bytes()).hexdigest()
                        == saved.get("residual_sha256")
                    )
                )
            ):
                continue
        start = perf_counter()
        try:
            curve, fit_info, joint = fit(candidate, training)
            residuals = evaluate_curve(curve, evaluation, training.regions)
            geometry = geometry_diagnostics(curve, training)
            residuals.to_csv(csv, index=False)
            result = {
                "residual": residual_summary(residuals),
                "regions": {
                    name: residual_summary(residuals.loc[residuals[f"region_{name}"]])
                    for name in training.regions
                },
                "geometry": geometry,
                "fit": fit_info,
                "residual_sha256": sha256(csv.read_bytes()).hexdigest(),
                "trace": [asdict(item) for item in joint.history] if joint else [],
            }
        except (ValueError, np.linalg.LinAlgError) as error:
            result = {"error": str(error)}
        write_json(path, {**identity, **result, "seconds": perf_counter() - start})
        print(f"{omitted} {candidate.name} {result.get('error', '')}", flush=True)


def summarize(output: Path, candidates: dict[str, Candidate]) -> None:
    folds, pooled = [], []
    for candidate in candidates.values():
        residuals, scored = [], []
        for driver in SPLITS["reconstruction"]:
            path = output / "folds" / driver / (candidate.name + ".json")
            data = json.loads(path.read_bytes())
            row = {
                "candidate": candidate.name,
                "family": candidate.family,
                "omitted": driver,
                "reference": data["source"]["training_reference_driver"],
                "seconds": data["seconds"],
                "error": data.get("error", ""),
            }
            if "residual" in data:
                row.update(data["residual"] | data["geometry"] | data["fit"])
                residuals.append(pd.read_csv(path.with_suffix(".csv")))
                scored.append(row)
            folds.append(row)
        row = {
            "candidate": candidate.name,
            "family": candidate.family,
            "folds_scored": len(scored),
        }
        if len(scored) == len(SPLITS["reconstruction"]):
            row.update(residual_summary(pd.concat(residuals, ignore_index=True)))
            for key, reducer in (
                ("vertical_curvature_inv_m_abs_max", max),
                ("vertical_curvature_total_variation_inv_m", max),
                ("horizontal_curvature_inv_m_abs_max", max),
                ("horizontal_curvature_total_variation_inv_m", max),
                ("length_m", min),
                ("minimum_tangent", min),
                ("near_zero_tangent_samples", max),
                ("opposing_knot_chord_samples", max),
            ):
                row[key] = reducer(item[key] for item in scored)
            row["worst_fold_spatial_rmse_m"] = max(
                item["spatial_m_rmse"] for item in scored
            )
            row["fold_length_range_m"] = (
                max(item["length_m"] for item in scored) - row["length_m"]
            )
            row["fit_statuses"] = ",".join(item["status"] for item in scored)
        pooled.append(row)
    pd.DataFrame(folds).to_csv(output / "cross_validation_folds.csv", index=False)
    table = pd.DataFrame(pooled)
    objectives = [
        "spatial_m_rmse",
        "vertical_curvature_inv_m_abs_max",
        "horizontal_curvature_total_variation_inv_m",
    ]
    points = table[objectives].to_numpy()
    eligible = (
        np.isfinite(points).all(axis=1)
        & (table["observations"] == table["projected"])
        & (table["near_zero_tangent_samples"] == 0)
        & (table["opposing_knot_chord_samples"] == 0)
    )
    table["pareto"] = [
        bool(
            ok
            and not np.any(
                (points[eligible] <= p).all(axis=1) & (points[eligible] < p).any(axis=1)
            )
        )
        for ok, p in zip(eligible, points, strict=True)
    ]
    table.to_csv(output / "cross_validation.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("coarse", "refine", "sensitivity"))
    parser.add_argument("--anchor")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, choices=range(1, 4), default=1)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    registry = output / "candidates.json"
    saved = json.loads(registry.read_bytes()) if registry.exists() else {}
    candidates = {name: decode(data) for name, data in saved.items()}
    if args.stage == "coarse":
        stage = coarse_candidates()
    else:
        if args.anchor not in candidates:
            parser.error("--anchor must name a candidate from a previous stage.")
        stage = (
            refine_candidates if args.stage == "refine" else sensitivity_candidates
        )(candidates[args.anchor])
    candidates.update({item.name: item for item in stage})
    write_json(registry, {name: asdict(item) for name, item in candidates.items()})
    code = run_fingerprint()
    jobs = [
        (omitted, list(candidates.values()), args.dataset.resolve(), output, code)
        for omitted in SPLITS["reconstruction"]
    ]
    if args.workers == 1:
        for job in jobs:
            run_fold(*job)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for future in [pool.submit(run_fold, *job) for job in jobs]:
                future.result()
    summarize(output, candidates)


if __name__ == "__main__":
    main()
