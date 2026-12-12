"""Native telemetry inputs and support-limited derivatives for calibration."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from formularl.geometry import FloatArray

PARTITIONS = ("calibration", "development", "holdout")
MAX_GAP_S = 0.6
ACCELERATION_WINDOWS_S = (0.65, 0.95)
GRADE_WINDOWS_M = (70.0, 110.0)
OPEN_DRS_CODES = (10, 12, 14)
CLOSED_DRS_CODES = (0, 1, 8)


@dataclass(frozen=True)
class CalibrationLap:
    key: str
    metadata: dict
    car: pd.DataFrame
    position: pd.DataFrame


def file_hash(path: Path) -> str:
    with path.open("rb") as file:
        return sha256(file.read()).hexdigest()


def supported_interpolation(
    time: FloatArray, values: FloatArray, query: FloatArray
) -> FloatArray:
    """Interpolate bracketed samples only, with no interpolation across gaps."""
    right = np.searchsorted(time, query).clip(1, len(time) - 1)
    left = right - 1
    bracket = (
        (query >= time[left])
        & (query <= time[right])
        & (time[right] - time[left] <= MAX_GAP_S)
    )
    exact = (query == time[right]) | (query == time[left])
    return np.where(bracket | exact, np.interp(query, time, values), np.nan)


def local_derivative(
    x: FloatArray,
    y: FloatArray,
    query: FloatArray,
    half_window: float,
    segments: np.ndarray,
) -> FloatArray:
    """Centered local quadratic slopes on irregular, contiguous samples."""
    slopes = np.full(len(query), np.nan)
    left = np.searchsorted(x, query - half_window)
    right = np.searchsorted(x, query + half_window, side="right")
    for i, (start, end) in enumerate(zip(left, right, strict=True)):
        if end - start < 5 or segments[start] != segments[end - 1]:
            continue
        dx = (x[start:end] - query[i]) / half_window
        sample = y[start:end]
        if dx[0] > -0.4 or dx[-1] < 0.4 or not np.isfinite(sample).all():
            continue
        design = np.column_stack((np.ones(len(dx)), dx, dx**2))
        slopes[i] = np.linalg.lstsq(design, sample, rcond=None)[0][1] / half_window
    return slopes


def car_derivatives(car: pd.DataFrame, position: pd.DataFrame) -> pd.DataFrame:
    """Attach diagnostics to native car rows without changing either clock."""
    time = car["session_time_s"].to_numpy()
    speed = car["speed_mps"].to_numpy()
    interval = np.diff(time)
    segments = np.r_[0, np.cumsum(interval > MAX_GAP_S)]
    acceleration, acceleration_alt = [
        local_derivative(time, speed, time, window, segments)
        for window in ACCELERATION_WINDOWS_S
    ]
    progress = np.r_[
        0.0,
        np.cumsum(
            np.where(interval <= MAX_GAP_S, interval, 0) * (speed[1:] + speed[:-1]) / 2
        ),
    ]
    first_in_lap = np.flatnonzero(car["within_recorded_lap"].to_numpy(dtype=bool))[0]
    progress -= progress[first_in_lap]

    pos_time = position["session_time_s"].to_numpy()
    pos_arc = position["arc_horizontal_m"].to_numpy()
    pos_segments = np.r_[0, np.cumsum(np.diff(pos_time) > MAX_GAP_S)]
    arc = supported_interpolation(pos_time, pos_arc, time)
    altitude = position["z_m"].to_numpy()
    grade, grade_alt = [
        local_derivative(pos_arc, altitude, arc, window, pos_segments)
        for window in GRADE_WINDOWS_M
    ]

    drs = car["drs"]
    drs_open = pd.Series(pd.NA, index=car.index, dtype="boolean")
    drs_open.loc[drs.isin(OPEN_DRS_CODES)] = True
    drs_open.loc[drs.isin(CLOSED_DRS_CODES)] = False
    gear = car["gear"].to_numpy()
    transitions = (time[:-1] + interval / 2)[
        (gear[:-1] != gear[1:]) & (interval <= MAX_GAP_S)
    ]
    gear_change = np.zeros(len(time), dtype=bool)
    if len(transitions):
        indices = np.searchsorted(transitions, time)
        nearest_before = transitions[np.clip(indices - 1, 0, len(transitions) - 1)]
        nearest_after = transitions[np.clip(indices, 0, len(transitions) - 1)]
        gear_change = (
            np.minimum(abs(time - nearest_before), abs(time - nearest_after)) <= 0.4
        )
    brake = car["brake"].to_numpy(dtype=bool)
    wot = car["throttle_pct"].to_numpy() >= 98
    regime = np.select(
        [
            brake,
            gear_change,
            wot & drs_open.fillna(False).to_numpy(dtype=bool),
            wot & ~drs_open.fillna(True).to_numpy(dtype=bool),
            wot,
        ],
        [
            "braking",
            "gear_change",
            "full_throttle_open",
            "full_throttle_closed",
            "full_throttle_drs_unknown",
        ],
        default="partial_throttle",
    )
    return car.assign(
        acceleration_mps2=acceleration,
        acceleration_window_delta_mps2=acceleration_alt - acceleration,
        progress_m=progress,
        grade=grade,
        grade_window_delta=grade_alt - grade,
        drs_open=drs_open,
        gear_change=gear_change,
        regime=regime,
    )


def load_partition(root: Path, partition: str) -> list[CalibrationLap]:
    """Load and verify only the complete laps assigned to the named partition."""
    if partition not in PARTITIONS:
        raise ValueError(f"Unknown calibration partition {partition!r}")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    laps = []
    for metadata in manifest["laps"]:
        if metadata["partition"] != partition:
            continue
        folder = root / partition / metadata["key"]
        streams = []
        for stream in ("car", "position"):
            path = folder / f"{stream}.csv"
            if file_hash(path) != metadata["sha256"][stream]:
                raise ValueError(f"Telemetry checksum mismatch for {path}")
            streams.append(pd.read_csv(path))
        car, position = streams
        laps.append(
            CalibrationLap(
                metadata["key"], metadata, car_derivatives(car, position), position
            )
        )
    if not laps:
        raise ValueError(f"No laps in the {partition} partition")
    return laps
