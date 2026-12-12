import json

import pytest

from scripts import calibrate_vehicle


@pytest.mark.parametrize(
    ("scores", "selected"),
    [
        ((1.0, 0.96, 0.98), "nominal"),
        ((1.0, 0.52, 0.50), "power_only"),
        ((1.0, 0.56, 0.50), "power_shared_drag"),
    ],
)
def test_development_selection_requires_gain_and_prefers_simpler_fit(scores, selected):
    names = ("nominal", "power_only", "power_shared_drag")
    assert (
        calibrate_vehicle.select_candidate(dict(zip(names, scores, strict=True)))
        == selected
    )


def test_holdout_reader_waits_for_artifact_verification(monkeypatch, tmp_path):
    freeze = {
        "schema_version": 1,
        "sealed_split": "holdout",
        "fit_splits": ["calibration", "development"],
        "inputs": {},
        "artifact_sha256": {"nominal.toml": "recorded-digest"},
    }
    (tmp_path / "freeze.json").write_text(json.dumps(freeze), encoding="utf-8")
    (tmp_path / "nominal.toml").write_text("modified", encoding="utf-8")
    monkeypatch.setattr(calibrate_vehicle, "fingerprints", lambda *_: {})

    def prevent_open(*_):
        pytest.fail("Holdout opened before freeze verification.")

    monkeypatch.setattr(calibrate_vehicle, "prepare_partition", prevent_open)
    with pytest.raises(ValueError, match="Frozen artifact checksum mismatch"):
        calibrate_vehicle.evaluate(tmp_path, tmp_path, tmp_path)
