"""Screen bounded speed plans on Spa sections before full development laps."""

import argparse
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

from formularl.spa_controller import SpaPlanLimits
from formularl.training_config import load_config, profile_path
from formularl.training_eval import (
    EvaluationScenario,
    evaluate_policy,
    load_evaluation_protocol,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/training/spa_milestone7_ppo_progress.toml"
DEVELOPMENT = ROOT / "configs/training/spa_milestone7_development.toml"
PROFILES = {
    "baseline": (180, SpaPlanLimits()),
    "ceiling-220": (220, SpaPlanLimits()),
    "ceiling-250": (250, SpaPlanLimits()),
    "ceiling-280": (280, SpaPlanLimits()),
    "pace-220": (220, SpaPlanLimits(5.5, 8.0, 12.0, 0.68)),
    "pace-250": (250, SpaPlanLimits(7.5, 10.0, 15.0, 0.75)),
    "pace-280": (280, SpaPlanLimits(9.0, 12.0, 18.0, 0.82)),
}
EXTRA_SECTIONS = (
    EvaluationScenario(
        "eau-rouge-moving-approach",
        8171,
        {"start_station_m": 585.0, "section_length_m": 815.0, "speed_mps": 35.0},
    ),
    EvaluationScenario(
        "kemmel-straight",
        8172,
        {"start_station_m": 1420.0, "section_length_m": 730.0, "speed_mps": 35.0},
    ),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", required=True, choices=("sections", "default", "full")
    )
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--scenarios", type=Path, default=DEVELOPMENT)
    args = parser.parse_args()
    protocol, horizon, scenarios = load_evaluation_protocol(args.scenarios)
    if args.phase == "sections":
        scenarios = tuple(s for s in scenarios if "section_length_m" in s.options)
        if args.scenarios.resolve() == DEVELOPMENT:
            scenarios += EXTRA_SECTIONS
    elif args.phase == "default":
        scenarios = tuple(s for s in scenarios if s.name == "default")
    if not scenarios:
        parser.error(f"No scenarios match phase {args.phase!r}.")
    config = replace(load_config(args.config), time_limit_s=horizon)
    fingerprint_paths = (
        Path(__file__),
        args.config,
        args.scenarios,
        profile_path(config.vehicle_profile),
        *(
            ROOT / f"formularl/{name}.py"
            for name in (
                "spa_controller",
                "spa_track",
                "driving_env",
                "vehicle_dynamics",
                "vehicle_forces",
                "training_config",
                "training_eval",
            )
        ),
    )
    fingerprints = {
        str(path.resolve()): sha256(path.read_bytes()).hexdigest()
        for path in fingerprint_paths
    }
    for profile in args.profiles:
        ceiling, limits = PROFILES[profile]
        result = evaluate_policy(
            config,
            baseline="controller",
            controller_options={
                "speed_ceiling_mps": ceiling / 3.6,
                "limits": limits,
            },
            scenarios=scenarios,
            output_dir=args.output_dir / args.phase / profile,
            artifact_metadata={
                "protocol": protocol,
                "phase": args.phase,
                "expert_profile": profile,
                "speed_ceiling_kmh": ceiling,
                "limits": asdict(limits),
                "sha256": fingerprints,
            },
        )
        print(
            json.dumps(
                {
                    "profile": profile,
                    "wall_s": result["elapsed_wall_s"],
                    "summary": result["summary"],
                    "section_summary": result["section_summary"],
                    "outcomes": [
                        [
                            e["scenario"],
                            e["outcome"],
                            e["elapsed_s"],
                            e["max_speed_mps"],
                        ]
                        for e in result["episodes"]
                    ],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
