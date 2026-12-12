"""Prepare the fixed McLaren Spa calibration, development and holdout inputs."""

import json
import re
import time
import warnings
from argparse import ArgumentParser
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

from formularl.calibration_data import MAX_GAP_S, file_hash, supported_interpolation
from formularl.dataset import (
    DEFAULT_THRESHOLDS,
    car_table,
    identify_samples,
    position_table,
)

ROOT = Path(__file__).resolve().parents[1]
EVENT = "Belgian Grand Prix"
SEASON = 2025
OPENF1 = "https://api.openf1.org/v1"
DRIVERS = {4: "NOR", 81: "PIA"}
SESSIONS = {"Q": (9935, "Qualifying"), "SQ": (9930, "Sprint Qualifying")}
SPLIT = {
    ("Q", 4): "calibration",
    ("Q", 81): "development",
    ("SQ", 4): "holdout",
    ("SQ", 81): "holdout",
}
FASTEST_OFFICIAL_S = {
    ("Q", 4): 100.562,
    ("Q", 81): 100.626,
    ("SQ", 4): 101.128,
    ("SQ", 81): 100.510,
}
SOURCES = {
    "openf1_schema": "https://openf1.org/docs/",
    "Q_results": "https://www.formula1.com/en/results/2025/races/1265/belgium/qualifying",
    "SQ_results": "https://www.formula1.com/en/results/2025/races/1265/belgium/sprint-qualifying",
    "Q_weather": "https://www.fia.com/sites/default/files/2025_13_bel_f1_q0_timing_qualifyingsessionweatherreport_v01.pdf",
    "SQ_weather": "https://www.fia.com/sites/default/files/2025_13_bel_f1_sq0_timing_sprintqualifyingsessionweatherreport_v01.pdf",
}


class Archive:
    """Keep immutable API replies and a fingerprint for every input consumed."""

    def __init__(self, path: Path, offline: bool):
        self.path = path
        self.offline = offline
        self.inputs: dict[str, dict[str, str]] = {}

    def read(self, name: str, url: str) -> list[dict]:
        path = self.path / f"{name}.json"
        if not path.exists():
            if self.offline:
                raise FileNotFoundError(f"Missing OpenF1 archive response {path}")
            with urlopen(url, timeout=60) as response:
                body = response.read()
            if not isinstance(json.loads(body), list):
                raise ValueError(f"Unexpected archive response for {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
            time.sleep(0.5)
        self.inputs[path.name] = {"url": url, "sha256": file_hash(path)}
        return json.loads(path.read_bytes())

    def query(
        self, endpoint: str, session: int | None = None, driver: int | None = None
    ) -> pd.DataFrame:
        name = "_".join(str(value) for value in (endpoint, session, driver) if value)
        params = (
            {"session_key": session}
            if session
            else {"year": SEASON, "country_name": "Belgium"}
        )
        if driver:
            params["driver_number"] = driver
        return pd.DataFrame(self.read(name, f"{OPENF1}/{endpoint}?{urlencode(params)}"))

    def traffic(
        self,
        session: int,
        driver: int,
        lap: int,
        start: pd.Timestamp,
        end: pd.Timestamp,
    ) -> pd.DataFrame:
        pad = pd.Timedelta(seconds=1)
        low = quote((start - pad).isoformat(), safe="")
        high = quote((end + pad).isoformat(), safe="")
        return pd.DataFrame(
            self.read(
                f"traffic_{session}_{driver}_{lap}",
                f"{OPENF1}/location?session_key={session}&date>{low}&date<{high}",
            )
        )


def timestamps(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, utc=True, format="mixed")


def native_slice(
    raw: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    epoch: pd.Timestamp,
    *,
    car: bool,
) -> pd.DataFrame:
    date = timestamps(raw["date"])
    pad = pd.Timedelta(seconds=1) if car else pd.Timedelta(0)
    window = date.between(start - pad, end + pad)
    rows = raw.loc[window].copy()
    rows["Date"] = date[window]
    rows["SessionTime"] = rows["Date"] - epoch
    rows["Time"] = rows["Date"] - start
    rows["Source"] = "OpenF1 car_data" if car else "OpenF1 location"
    if car:
        rows["raw_brake_code"] = rows["brake"]
        rows["brake"] = rows["brake"].map({0: False, 100: True})
        rows = rows.rename(
            columns={
                "speed": "Speed",
                "throttle": "Throttle",
                "brake": "Brake",
                "n_gear": "nGear",
                "rpm": "RPM",
                "drs": "DRS",
            }
        )
    else:
        rows = rows.rename(columns={"x": "X", "y": "Y", "z": "Z"})
    return rows.reset_index(drop=True)


def weather_context(
    weather: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> dict | None:
    """Use preceding per-minute observations throughout the lap."""
    date = timestamps(weather["date"])
    pad = pd.Timedelta(seconds=90)
    relevant = weather.loc[date.between(start - pad, end)]
    if (
        len(relevant) < 2
        or not date[relevant.index].le(start).any()
        or end - date[relevant.index].iloc[-1] > pad
        or not relevant["rainfall"].eq(0).all()
    ):
        return None
    channels = (
        "air_temperature",
        "track_temperature",
        "pressure",
        "humidity",
        "wind_speed",
        "wind_direction",
    )
    return {
        "rainfall": False,
        "samples": len(relevant),
        **{
            name: [float(relevant[name].min()), float(relevant[name].max())]
            for name in channels
        },
    }


def race_control_status(
    race: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> str | None:
    date = timestamps(race["date"])
    flag = race["flag"].fillna("")
    active = race["scope"].eq("Track") & flag.eq("GREEN") & date.le(start)
    if not active.any():
        return None
    last_green = date[active].max()
    caution = flag.isin({"YELLOW", "DOUBLE YELLOW", "RED", "VSC", "SC"})
    if (caution & date.between(last_green, end)).any():
        return None
    return (
        "green_with_chequered_finish"
        if (flag.eq("CHEQUERED") & date.between(start, end)).any()
        else "green"
    )


def is_deleted(race: pd.DataFrame, driver: int, duration: float) -> bool:
    """Match published driver and time; archive lap indices may differ from FIA."""
    minutes = int(duration // 60)
    seconds = duration - 60 * minutes
    target = rf"\bCAR {driver}\b.*TIME {minutes}:{seconds:06.3f}\b.*DELETED"
    return any(re.search(target, message) for message in race["message"])


def describe_stream(table: pd.DataFrame, duration: float) -> dict:
    time = table.loc[table["within_recorded_lap"], "lap_time_s"].to_numpy()
    dt = np.diff(time)
    return {
        "samples": len(table),
        "in_lap_samples": len(time),
        "first_lap_time_s": float(time[0]),
        "last_lap_time_s": float(time[-1]),
        "median_interval_s": float(np.median(dt)),
        "max_interval_s": float(np.max(dt)),
        "unsupported_gap_count": int(np.count_nonzero(dt > MAX_GAP_S)),
        "unsupported_gap_duration_s": float(dt[dt > MAX_GAP_S].sum()),
        "edge_coverage_s": [float(time[0]), float(duration - time[-1])],
    }


def valid_native_streams(car: pd.DataFrame, pos: pd.DataFrame, duration: float) -> bool:
    for frame in (car, pos):
        time = frame["session_time_s"].to_numpy()
        if len(time) < 250 or not np.isfinite(time).all():
            return False
        step = np.diff(time)
        if np.any(step <= 0):
            return False
        summary = describe_stream(frame, duration)
        if (
            summary["max_interval_s"] > 1.5
            or summary["unsupported_gap_duration_s"] > 0.08 * duration
            or max(summary["edge_coverage_s"]) > 0.55
        ):
            return False
    live_car = car.loc[car["within_recorded_lap"]]
    xy = pos[["x_m", "y_m"]].to_numpy()
    if (
        car["flag_invalid_speed"].any()
        or car["flag_invalid_optional_channel"].any()
        or not live_car["speed_mps"].between(15, 105).all()
        or not live_car["gear"].between(1, 8).all()
        or not live_car["throttle_pct"].between(0, 100).all()
        or pos["flag_invalid_coordinates"].any()
        or np.any(np.linalg.norm(xy, axis=1) < 1)
    ):
        return False
    return bool(6_750 <= pos["arc_horizontal_m"].iloc[-1] <= 7_200)


def traffic_context(
    nearby: pd.DataFrame, position: pd.DataFrame, epoch: pd.Timestamp, driver: int
) -> dict:
    """Identify sustained same-direction proximity in an approximate XY corridor."""
    if nearby.empty:
        raise ValueError("No OpenF1 location evidence for candidate traffic screen")
    own_t = position["session_time_s"].to_numpy()
    own_xyz = position[["x_m", "y_m", "z_m"]].to_numpy()
    along = np.gradient(own_xyz[:, :2], axis=0)
    norm = np.linalg.norm(along, axis=1)
    tangent = along / np.where(norm > 0, norm, 1)[:, None]
    consecutive = 0
    considered = []
    for number, rows in nearby.groupby("driver_number", sort=True):
        if number == driver:
            continue
        time = (timestamps(rows["date"]) - epoch).dt.total_seconds().to_numpy()
        if len(time) < 2 or np.any(np.diff(time) <= 0):
            continue
        considered.append(int(number))
        xyz = np.column_stack(
            [
                supported_interpolation(time, rows[key].to_numpy() / 10, own_t)
                for key in ("x", "y", "z")
            ]
        )
        delta = xyz - own_xyz
        ahead = np.einsum("ij,ij->i", delta[:, :2], tangent)
        sideways = np.linalg.norm(delta[:, :2] - ahead[:, None] * tangent, axis=1)
        velocity = np.gradient(xyz[:, :2], axis=0)
        heading = np.einsum("ij,ij->i", velocity, tangent)
        close = (
            (ahead > 0)
            & (ahead < 45)
            & (sideways < 12)
            & (abs(delta[:, 2]) < 12)
            & (heading > 0)
        )
        edges = np.flatnonzero(np.diff(np.r_[False, close, False]))
        if len(edges):
            consecutive = max(consecutive, int(np.max(edges[1::2] - edges[::2])))
    if len(considered) < 10:
        raise ValueError("Incomplete field coverage for the traffic screen")
    return {"other_driver_streams": len(considered), "max_close_samples": consecutive}


def export_openf1(archive: Archive, output: Path) -> dict:
    sessions = archive.query("sessions").set_index("session_key")
    accepted = []
    rejected = []
    pressure_values = {}
    for code, (session, name) in SESSIONS.items():
        session_info = sessions.loc[session]
        if session_info["session_name"] != name or session_info["is_cancelled"]:
            raise ValueError(
                f"Unexpected OpenF1 session {session_info['session_name']}"
            )
        epoch = pd.Timestamp(session_info["date_start"])
        race = archive.query("race_control", session)
        weather = archive.query("weather", session)
        pressure_values[code] = [
            float(weather["pressure"].min()),
            float(weather["pressure"].max()),
        ]
        roster = archive.query("drivers", session).set_index("driver_number")
        pit = archive.query("pit", session)
        for driver, acronym in DRIVERS.items():
            car = archive.query("car_data", session, driver)
            position = archive.query("location", session, driver)
            laps = archive.query("laps", session, driver)
            stints = archive.query("stints", session, driver)
            for lap in laps.itertuples(index=False):
                reason, result = prepare_openf1_lap(
                    archive,
                    code,
                    session,
                    epoch,
                    driver,
                    lap,
                    stints,
                    pit,
                    race,
                    weather,
                    car,
                    position,
                )
                if reason:
                    rejected.append(
                        {
                            "session": code,
                            "driver": acronym,
                            "lap_number": lap.lap_number,
                            "reason": reason,
                        }
                    )
                    continue
                metadata, native_car, native_position = result
                metadata["constructor"] = str(roster.at[driver, "team_name"])
                if metadata["constructor"] != "McLaren":
                    raise ValueError("The fixed coherent team population changed")
                accepted.append(
                    write_lap(output, metadata, native_car, native_position)
                )
    for partition in set(SPLIT.values()):
        if not any(lap["partition"] == partition for lap in accepted):
            raise ValueError(f"No suitable laps remain for {partition}")
    return {
        "schema_version": 1,
        "source": "OpenF1 historical API v1",
        "source_documents": SOURCES,
        "software_versions": {
            name: version(name) for name in ("fastf1", "numpy", "pandas")
        },
        "inputs": archive.inputs,
        "partition_plan": {
            f"{code}_{DRIVERS[driver]}": partition
            for (code, driver), partition in SPLIT.items()
        },
        "session_weather_pressure_hpa": pressure_values,
        "exclusion_counts": dict(
            sorted(Counter(lap["reason"] for lap in rejected).items())
        ),
        "excluded_laps": rejected,
        "laps": accepted,
        "limitations": [
            "OpenF1 historical data used after configured FastF1 token expiry blocked acquisition.",
            "OpenF1 lap starts are approximate UTC timing boundaries. Native streams are separate.",
            "Position units use the FastF1 decimetre convention checked against Spa lap length.",
            "OpenF1 location has no native OnTrack status and does not resolve precise lateral placement.",
            "Race-control messages establish lap status. OpenF1 minisector colors are inconsistent.",
            "Traffic screen tests sustained proximity within 45 m in an approximate 12 m corridor.",
            "Potential longer-range tow and off-line traffic are unresolved.",
            "Slick compounds, weather, official timing and race control jointly support dry conditions.",
        ],
    }


def prepare_openf1_lap(
    archive,
    code,
    session,
    epoch,
    driver,
    lap,
    stints,
    pit,
    race,
    weather,
    raw_car,
    raw_position,
):
    duration = lap.lap_duration
    if lap.is_pit_out_lap:
        return "pit_out", None
    if not np.isfinite(duration) or pd.isna(lap.date_start):
        return "incomplete_timing", None
    start = pd.Timestamp(lap.date_start)
    end = start + pd.Timedelta(seconds=duration)
    pit_date = timestamps(pit["date"])
    if (pit["driver_number"].eq(driver) & pit_date.between(start, end)).any():
        return "pit_in", None
    if is_deleted(race, driver, duration):
        return "deleted", None
    if duration > 1.016 * FASTEST_OFFICIAL_S[(code, driver)]:
        return "outside_fast_lap_band", None
    sector_time = [getattr(lap, f"duration_sector_{i}") for i in range(1, 4)]
    if not np.isfinite(sector_time).all() or abs(sum(sector_time) - duration) > 0.010:
        return "inconsistent_sector_timing", None
    stint = stints.loc[
        stints["lap_start"].le(lap.lap_number) & stints["lap_end"].ge(lap.lap_number)
    ]
    if len(stint) != 1 or stint.iloc[0]["compound"] != "SOFT":
        return "other_or_unverified_compound", None
    stint = stint.iloc[0]
    track_status = race_control_status(race, start, end)
    if track_status is None:
        return "unverified_unrestricted_track", None
    conditions = weather_context(weather, start, end)
    if conditions is None:
        return "unverified_dry_weather", None
    relative_start, relative_end = start - epoch, end - epoch
    car_raw = native_slice(raw_car, start, end, epoch, car=True)
    position_raw = native_slice(raw_position, start, end, epoch, car=False)
    car = car_table(car_raw, relative_start, relative_end, DEFAULT_THRESHOLDS)
    car["raw_brake_code"] = car_raw["raw_brake_code"]
    position, _ = position_table(position_raw, relative_start, relative_end)
    if not valid_native_streams(car, position, duration):
        return "native_stream_quality", None
    traffic = traffic_context(
        archive.traffic(session, driver, lap.lap_number, start, end),
        position,
        epoch,
        driver,
    )
    if traffic["max_close_samples"] >= 3:
        return "nearby_traffic", None
    acronym = DRIVERS[driver]
    key = f"{code}_{acronym}_{lap.lap_number:02d}"
    metadata = {
        "key": key,
        "partition": SPLIT[(code, driver)],
        "event": EVENT,
        "year": SEASON,
        "session": code,
        "session_name": SESSIONS[code][1],
        "source_session_key": session,
        "driver": acronym,
        "driver_number": driver,
        "lap_number": lap.lap_number,
        "lap_time_s": duration,
        "sector_times_s": sector_time,
        "lap_start_utc_approximate": start.isoformat(),
        "lap_end_utc_approximate": end.isoformat(),
        "official_start_session_s": relative_start.total_seconds(),
        "official_end_session_s": relative_end.total_seconds(),
        "tyre_compound": "SOFT",
        "tyre_age_at_start_laps": int(
            stint["tyre_age_at_start"] + lap.lap_number - stint["lap_start"]
        ),
        "track_status": track_status,
        "weather": conditions,
        "traffic": traffic,
        "native_streams": {
            "car": describe_stream(car, duration),
            "position": describe_stream(position, duration),
        },
    }
    return None, (metadata, car, position)


def write_lap(
    output: Path, metadata: dict, car: pd.DataFrame, position: pd.DataFrame
) -> dict:
    partition, driver, lap = (
        metadata["partition"],
        metadata["driver"],
        metadata["lap_number"],
    )
    folder = output / partition / metadata["key"]
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, table in (("car", car), ("position", position)):
        file = folder / f"{name}.csv"
        identify_samples(table, partition, driver, lap).to_csv(
            file, index=False, lineterminator="\n"
        )
        hashes[name] = file_hash(file)
    return {**metadata, "sha256": hashes}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("openf1",), required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--cache", type=Path, default=ROOT / "cache" / "calibration" / "openf1"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs" / "calibration" / "dataset"
    )
    args = parser.parse_args()
    if (args.output / "manifest.json").exists():
        raise FileExistsError(
            f"Dataset already exported at {args.output}. Use a fresh --output."
        )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The 'generic' unit for NumPy timedelta",
            category=DeprecationWarning,
        )
        manifest = export_openf1(Archive(args.cache, args.offline), args.output)
    data = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    (args.output / "manifest.json").write_text(data, encoding="utf-8", newline="\n")
    print(Counter(lap["partition"] for lap in manifest["laps"]))
    print(manifest["exclusion_counts"])


if __name__ == "__main__":
    main()
