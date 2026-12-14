import csv
import json
from hashlib import sha256

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from formularl.training_config import TrainingConfig, make_driving_env
from formularl.training_eval import (
    EvaluationScenario,
    checkpoint_score,
    evaluate_policy,
    load_evaluation_protocol,
)
from scripts.run_experiment import (
    Experiment,
    command,
    comparison,
    driving_quality_gate,
    input_files,
    qualification,
)


def test_seeded_random_evaluation_exports_raw_complete_episode(tmp_path):
    config = TrainingConfig(time_limit_s=0.11)
    result = evaluate_policy(
        config, baseline="random", seeds=(31,), output_dir=tmp_path
    )
    repeat = evaluate_policy(config, baseline="random", seeds=(31,))
    assert result["summary"] == repeat["summary"]
    assert result["summary"]["episodes"] == 1
    assert result["summary"]["completion_rate"] == 0
    assert result["summary"]["valid_lap_times_s"] == []
    episode = result["episodes"][0]
    assert episode["lap_time_s"] is None
    assert episode["elapsed_s"] == pytest.approx(config.time_limit_s)
    assert episode["outcome"] == "time_limit"
    with (tmp_path / episode["trajectory_csv"]).open(newline="") as stream:
        steps = list(csv.DictReader(stream))
    assert len(steps) == episode["steps"] + 1
    assert steps[0]["steering_action"] == ""
    assert steps[-1]["outcome"] == "time_limit"
    assert sum(float(step["reward"]) for step in steps) == pytest.approx(
        episode["return"]
    )
    assert (tmp_path / "track.csv").is_file()
    assert json.loads((tmp_path / "evaluation.json").read_text()) == result


def test_policy_inference_freezes_normalization_and_completion_ranks_first():
    config = TrainingConfig(normalize_observations=True, normalize_rewards=True)
    seed = 321
    norm = VecNormalize(DummyVecEnv([lambda: make_driving_env(config)]))
    norm.seed(seed)
    norm.reset()
    mean = norm.obs_rms.mean.copy()
    counts = norm.obs_rms.count, norm.ret_rms.count
    with make_driving_env(config) as env:
        initial, _ = env.reset(seed=seed, options={"randomize": True})
    seen = []

    class BrakePolicy:
        def predict(self, observation, *, deterministic):
            assert deterministic
            seen.append(observation)
            return np.array([0.0, -1.0], dtype=np.float32), None

    try:
        result = evaluate_policy(
            config, model=BrakePolicy(), normalization=norm, seeds=(seed,)
        )
        np.testing.assert_array_equal(seen[0], norm.normalize_obs(initial))
        np.testing.assert_array_equal(norm.obs_rms.mean, mean)
        assert (norm.obs_rms.count, norm.ret_rms.count) == counts
    finally:
        norm.close()
    raw = evaluate_policy(config, model=BrakePolicy(), seeds=(seed,))
    assert result["summary"] == raw["summary"]
    assert result["summary"]["low_speed_exit_rate"] == 1.0
    assert result["summary"]["median_lap_time_s"] is None
    controller = evaluate_policy(config, baseline="controller", seeds=(seed,))
    assert controller["summary"]["completion_rate"] == 1.0
    assert controller["summary"]["median_lap_time_s"] > 0
    assert checkpoint_score(controller) > checkpoint_score(result)


def test_protocol_preserves_reset_options_and_separates_section_completions(tmp_path):
    protocol = tmp_path / "scenarios.toml"
    protocol.write_text(
        'protocol = "test-v1"\n'
        "time_limit_s = 0.1\n"
        '[[scenario]]\nname = "lap"\nseed = 32\n'
        '[[scenario]]\nname = "section"\nseed = 33\n'
        "options = { start_station_m = 10.0, section_length_m = 1.0, speed_mps = 20.0 }\n",
        encoding="utf-8",
    )
    name, horizon, scenarios = load_evaluation_protocol(protocol)
    assert name == "test-v1"
    assert scenarios[0] == EvaluationScenario("lap", 32)
    result = evaluate_policy(
        TrainingConfig(time_limit_s=horizon),
        baseline="controller",
        scenarios=scenarios,
        artifact_metadata={
            "protocol_sha256": sha256(protocol.read_bytes()).hexdigest()
        },
    )
    assert result["summary"]["episodes"] == 1
    assert result["summary"]["outcome_counts"] == {"time_limit": 1}
    assert result["section_summary"]["completions"] == 1
    section = result["episodes"][1]
    assert section["start_station_m"] == 10.0
    assert section["initial_speed_mps"] == 20.0
    assert section["section_time_s"] > 0
    assert section["goal_progress_fraction"] == pytest.approx(1.0)
    assert section["lap_time_s"] is None
    gate, issues = qualification(result, {"laps": 1, "sections": 1})
    assert gate["sections"] == {"completed": 1, "total": 1}
    assert issues == ["laps 0/1, expected 1/1"]
    matched = comparison(result, result)
    assert matched["paired_median_delta_s"] is None
    assert matched["episodes"][1]["delta_s"] == 0.0


def test_experiment_input_provenance_requires_full_option_names(tmp_path):
    with pytest.raises(ValueError, match="full recipe option name"):
        command("evaluate", {"scen": "protocol.toml"}, tmp_path)
    paths = input_files("imitation", {"data": str(tmp_path)})
    assert tmp_path / "manifest.json" in paths
    assert tmp_path / "decisions.npz" in paths


def test_steering_gate_requires_reduction_and_speed_station_overlap():
    gate = {
        "min_reduction": 0.30,
        "min_shared_fraction": 0.90,
        "min_hotspot_fraction": 0.80,
    }
    bands = [
        {
            "road": "straight",
            "speed_mps": band,
            "reference_seconds": 10.0,
            "shared_seconds": 9.5,
            "station_coverage": {
                station: {"reference_seconds": 1.0, "shared_seconds": 0.9}
            },
            "reference": {"hf_steer_rms_rad": 0.003},
            "candidate": {"hf_steer_rms_rad": 0.002},
        }
        for band, station in [("55-65", "700"), ("65+", "6500")]
    ]
    match = {"matched_seeds": [11, 12], "road_and_speed": bands}
    reduction, issues = driving_quality_gate(match, gate, laps=2)
    assert reduction == pytest.approx(1 / 3)
    assert not issues

    bands[0]["candidate"]["hf_steer_rms_rad"] = 0.0025
    bands[0]["shared_seconds"] = 8.0
    bands[1]["station_coverage"]["6500"]["shared_seconds"] = 0.0
    match["matched_seeds"].pop()
    _, issues = driving_quality_gate(match, gate, laps=2)
    assert len(issues) == 4


def test_diagnostic_recipe_reports_paired_failures_without_screening(
    tmp_path, monkeypatch
):
    recipe = tmp_path / "recipe.toml"
    recipe.write_text(
        'version = 1\ndiagnostic_only = true\n[[step]]\nname = "quality"\n'
        'kind = "driving_quality"\n',
        encoding="utf-8",
    )
    run = evaluate_policy(
        TrainingConfig(time_limit_s=0.11),
        baseline="random",
        seeds=(31,),
        artifact_metadata={"protocol_sha256": "test-protocol"},
    )
    paths = [tmp_path / f"{name}.json" for name in ("reference", "candidate")]
    for path in paths:
        path.write_text(json.dumps(run), encoding="utf-8")
    experiment = Experiment(recipe, tmp_path / "output")
    experiment.steps[0]["options"] = {"evaluations": [str(path) for path in paths]}

    def invoke(kind, options, output, dry_run):
        assert kind == "driving_quality"
        assert options["diagnostic_only"] is True
        assert not dry_run

    monkeypatch.setattr(experiment, "invoke", invoke)
    assert experiment.run() == 0
    report = json.loads((experiment.output / "experiment-report.json").read_text())
    assert report["purpose"] == "diagnostic"
    (paired,) = report["steps"]["quality"]["paired_pace"]
    assert paired["expected_laps"] == 1
    assert paired["paired_laps"] == 0
    assert paired["paired_median_delta_s"] is None
    assert paired["episodes"][0]["candidate_outcome"] == "time_limit"

    recipe.write_text(
        recipe.read_text(encoding="utf-8").replace("driving_quality", "screen"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="only evaluate and analyze"):
        Experiment(recipe, tmp_path / "output")


def test_consumed_qualification_refuses_to_launch(tmp_path):
    recipe = tmp_path / "recipe.toml"
    recipe.write_text(
        'version = 1\nconsumed = true\n[[step]]\nname = "reserved"\nkind = "evaluate"\n',
        encoding="utf-8",
    )
    output = tmp_path / "fresh"
    with pytest.raises(ValueError, match="consumed"):
        Experiment(recipe, output).run()
    assert not output.exists()


def test_staged_evaluation_stops_after_a_failed_section(tmp_path, monkeypatch):
    recipe = tmp_path / "recipe.toml"
    recipe.write_text(
        'version = 1\n[[step]]\nname = "regression"\nkind = "evaluate"\n'
        "gate = { laps = 0, sections = 1 }\n"
        '[[step]]\nname = "development"\nkind = "evaluate"\n',
        encoding="utf-8",
    )
    experiment = Experiment(recipe, tmp_path / "output")

    def invoke(kind, options, output, dry_run):
        assert output.name == "regression"
        outcome = {
            "seed": 5174,
            "scenario": "test-regression",
            "episode_kind": "section",
            "outcome": "physics_domain",
            "projection_invalid_steps": 0,
        }
        output.mkdir()
        (output / "evaluation.json").write_text(json.dumps({"episodes": [outcome]}))

    monkeypatch.setattr(experiment, "invoke", invoke)
    assert experiment.run() == 2
    report = json.loads((experiment.output / "experiment-report.json").read_text())
    assert report["status"] == "rejected"
    assert set(report["steps"]) == {"regression"}
    assert report["steps"]["regression"]["gate"]["sections"]["completed"] == 0


def test_staged_comparison_skips_only_the_failed_arm(tmp_path, monkeypatch):
    recipe = tmp_path / "recipe.toml"
    recipe.write_text(
        'version = 1\n[[step]]\nname = "rejected-screen"\nkind = "evaluate"\n'
        "continue_on_reject = true\ngate = { laps = 0, sections = 1 }\n"
        '[[step]]\nname = "rejected-laps"\nkind = "evaluate"\n'
        'requires_passed = ["rejected-screen"]\n'
        '[[step]]\nname = "other-laps"\nkind = "evaluate"\n',
        encoding="utf-8",
    )
    experiment = Experiment(recipe, tmp_path / "output")
    evaluated = []

    def invoke(kind, options, output, dry_run):
        evaluated.append(output.name)
        if output.name == "rejected-screen":
            output.mkdir()
            (output / "evaluation.json").write_text(
                json.dumps(
                    {
                        "episodes": [
                            {
                                "seed": 1,
                                "scenario": "test",
                                "episode_kind": "section",
                                "outcome": "off_track",
                                "projection_invalid_steps": 0,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

    monkeypatch.setattr(experiment, "invoke", invoke)
    assert experiment.run() == 0
    assert evaluated == ["rejected-screen", "other-laps"]
    assert experiment.results["rejected-screen"]["status"] == "rejected"
    assert experiment.results["rejected-laps"]["status"] == "skipped"
    assert experiment.results["other-laps"]["status"] == "complete"


def test_experiment_retry_preserves_previous_report(tmp_path, monkeypatch):
    recipe = tmp_path / "recipe.toml"
    recipe.write_text(
        'version = 1\n[[step]]\nname = "reference"\nkind = "evaluate"\n',
        encoding="utf-8",
    )
    experiment = Experiment(recipe, tmp_path)
    (tmp_path / ".experiment.json").write_text(
        json.dumps({"recipe": str(recipe.resolve())}), encoding="utf-8"
    )
    report = tmp_path / "experiment-report.json"
    report.write_text('{"status":"rejected"}', encoding="utf-8")

    def fail(*, dry_run):
        raise ValueError("stale artifact")

    monkeypatch.setattr(experiment, "run_steps", fail)
    with pytest.raises(ValueError, match="stale artifact"):
        experiment.run()
    assert report.read_text(encoding="utf-8") == '{"status":"rejected"}'
    failure = json.loads(
        (tmp_path / "experiment-last-error.json").read_text(encoding="utf-8")
    )
    assert failure["status"] == "failed"
    assert not (tmp_path / ".experiment.lock").exists()
