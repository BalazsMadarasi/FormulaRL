"""Quantify length conventions and sampling using the unchanged frozen curves."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray
from scipy.optimize import brentq

from formularl.reference_path import ReferencePath

FINAL = Path("outputs/reconstruction/final")
RESULT = Path("outputs/independent/spa/length_audit.json")


def horizontal_scale_to_length(
    planar_speed: NDArray,
    vertical_speed: NDArray,
    half: NDArray,
    weights: NDArray,
    length_m: float,
) -> float:
    def length_gap(horizontal_scale: float) -> float:
        speed = np.hypot(horizontal_scale * planar_speed, vertical_speed)
        return float(half @ (speed @ weights)) - length_m

    return brentq(length_gap, 0, 2)


def audit(frozen: Path) -> dict:
    manifest_path = frozen / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    artifacts = manifest["artifacts_sha256"]
    for name, digest in artifacts.items():
        if sha256((frozen / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen artifact checksum mismatch for {name}.")
    models = {}
    official = 7004.0
    for name in artifacts:
        if name != "reference_path.json" and not name.startswith("baselines/"):
            continue
        path = ReferencePath.load(frozen / name)
        nodes, weights = leggauss(24)
        breaks = path.curve.x
        half = np.diff(breaks) / 2
        q = (breaks[:-1] + half)[:, None] + half[:, None] * nodes
        derivatives = path.curve(q, 1)
        planar_speed = np.linalg.norm(derivatives[:, :, :2], axis=-1)
        planar = float(half @ (planar_speed @ weights))
        spatial = path.length_m
        sampling = {}
        for spacing in (1, 5, 10, 20, 40):
            samples = path.sample(spacing)
            xyz = np.column_stack([samples[f"{axis}_m"] for axis in "xyz"])
            chord = float(np.linalg.norm(np.roll(xyz, -1, axis=0) - xyz, axis=1).sum())
            sampling[str(spacing)] = {
                "vertices": len(xyz),
                "length_3d_m": chord,
                "lost_3d_m": spatial - chord,
            }

        models[name] = {
            "horizontal_arc_m": planar,
            "spatial_arc_m": spatial,
            "spatial_minus_horizontal_m": spatial - planar,
            "official_minus_spatial_m": official - spatial,
            "isotropic_scale_needed_to_force_official": official / spatial,
            "horizontal_only_scale_needed_to_force_official": horizontal_scale_to_length(
                planar_speed, derivatives[:, :, 2], half, weights, official
            ),
            "closed_chords_at_target_spacing_m": sampling,
        }
    return {
        "official_centreline_m": official,
        "official_measurement_rule": (
            "FIA 2024 Appendix O, Article 8. Track centreline between white lines. "
            "Prefer field mean of both edges, otherwise combine plan and profile."
        ),
        "frozen_manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
        "verified_frozen_artifacts": artifacts,
        "models": models,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=FINAL)
    parser.add_argument("--output", type=Path, default=RESULT)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.frozen.resolve()):
        parser.error("--output must be outside the frozen artifact directory")
    result = audit(args.frozen)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
