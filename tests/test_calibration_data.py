"""Verify clock support and partition-scoped calibration input reads."""

import json

import numpy as np
import pandas as pd
import pytest

from formularl.calibration_data import (
    file_hash,
    load_partition,
    local_derivative,
    supported_interpolation,
)
from scripts.prepare_calibration import is_deleted, race_control_status


def test_native_interpolation_rejects_gaps_and_keeps_exact_observations():
    time = np.array([0.0, 1.0, 1.2])
    query = np.array([-0.1, 0.0, 0.5, 1.0, 1.1, 1.2, 1.3])
    values = 2 * time
    expected = np.array([np.nan, 0.0, np.nan, 2.0, 2.2, 2.4, np.nan])
    np.testing.assert_allclose(supported_interpolation(time, values, query), expected)


def test_local_derivative_requires_contiguous_two_sided_support():
    time = np.r_[np.arange(0, 1.01, 0.2), np.arange(2, 3.01, 0.2)]
    segments = (time >= 2).astype(int)
    speed = 5 + 2.5 * time - 0.5 * time**2
    query = np.array([0.0, 0.5, 1.5, 2.5, 3.0])
    result = local_derivative(time, speed, query, 0.65, segments)
    np.testing.assert_allclose(result, [np.nan, 2.0, np.nan, 0.0, np.nan], atol=1e-12)


def test_load_partition_validates_hash_without_reading_holdout(tmp_path):
    root = tmp_path / "dataset"
    folder = root / "calibration" / "test_lap"
    folder.mkdir(parents=True)
    time = np.arange(31) * 0.2
    car = pd.DataFrame(
        {
            "session_time_s": time,
            "speed_mps": 50 + 2 * time,
            "within_recorded_lap": True,
            "gear": 6,
            "drs": [8] * 10 + [9] * 10 + [14] * 11,
            "brake": False,
            "throttle_pct": 100,
        }
    )
    position = pd.DataFrame(
        {"session_time_s": time, "arc_horizontal_m": time * 50, "z_m": -1.2 * time}
    )
    for name, table in (("car", car), ("position", position)):
        table.to_csv(folder / f"{name}.csv", index=False)
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "laps": [
                    {"partition": "holdout", "key": "unavailable"},
                    {
                        "partition": "calibration",
                        "key": "test_lap",
                        "sha256": {
                            name: file_hash(folder / f"{name}.csv")
                            for name in ("car", "position")
                        },
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (lap,) = load_partition(root, "calibration")
    assert not lap.car.loc[0, "drs_open"]
    assert pd.isna(lap.car.loc[15, "drs_open"])
    assert lap.car.loc[30, "drs_open"]
    assert lap.car.loc[15, "acceleration_mps2"] == pytest.approx(2)
    assert lap.car.loc[15, "grade"] == pytest.approx(-0.024)
    (folder / "car.csv").write_text("replaced data\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Telemetry checksum mismatch"):
        load_partition(root, "calibration")


def test_race_control_rejects_caution_and_matches_deleted_times():
    messages = pd.DataFrame(
        {
            "date": [
                "2025-07-26T14:00:00Z",
                "2025-07-26T14:18:00Z",
                "2025-07-26T14:20:00Z",
                "2025-07-26T14:20:12Z",
            ],
            "scope": ["Track", "Track", "Sector", None],
            "flag": ["GREEN", "CHEQUERED", "YELLOW", None],
            "message": [
                "GREEN LIGHT",
                "CHEQUERED FLAG",
                "YELLOW IN TRACK SECTOR 4",
                "CAR 81 (PIA) TIME 1:41.736 DELETED - TRACK LIMITS LAP 6",
            ],
        }
    )
    start = pd.Timestamp("2025-07-26T14:17:00Z")
    end = pd.Timestamp("2025-07-26T14:19:00Z")
    assert race_control_status(messages, start, end) == "green_with_chequered_finish"
    assert (
        race_control_status(messages, start, pd.Timestamp("2025-07-26T14:20:05Z"))
        is None
    )
    assert is_deleted(messages, 81, 101.736)
    assert not is_deleted(messages, 4, 101.736)
