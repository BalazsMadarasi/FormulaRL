"""Measure driving quality from existing evaluation JSON and replay CSVs."""

import argparse
import json
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt

from formularl.vehicle_forces import VehicleParameters

SPEED_BANDS = ("<40", "40-55", "55-65", "65+")
HIGH_PASS_HZ = 2.0
STATION_BIN_M = 100
# A 0.1-degree RMS threshold over roughly one second identifies oscillating intervals.
OSCILLATION_RAD = np.deg2rad(0.1)
MATCH_FIELDS = (
    "scenario",
    "reset_options",
    "episode_kind",
    "episode_distance_m",
    "start_station_m",
    "initial_speed_mps",
    "initial_lateral_m",
    "initial_heading_error_rad",
)


def number(value):
    return float(value) if np.isfinite(value) else None


def rms(values):
    return number(np.sqrt((values**2).mean()))


def high_pass(signal, step_s):
    """Filter contiguous uniform samples, ignoring filter edges and missing rows."""
    samples = signal.to_numpy(dtype=float)
    result = np.full(len(signal), np.nan)
    if not np.isfinite(step_s) or step_s >= 0.5 / HIGH_PASS_HZ:
        return result
    sos = butter(2, HIGH_PASS_HZ, fs=1 / step_s, btype="highpass", output="sos")
    margin = max(1, round(0.5 / step_s))
    valid = np.isfinite(samples)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        if stop - start > max(10, 2 * margin):
            filtered = sosfiltfilt(sos, samples[start:stop])
            result[start + margin : stop - margin] = filtered[margin:-margin]
    return result


def replay(path, track, parameters):
    frame = pd.read_csv(path)
    if len(frame) < 2:
        raise ValueError(f"{path} has no driving intervals")
    dt = frame.elapsed_s.diff()
    if not (dt.iloc[1:].ge(0) & np.isfinite(dt.iloc[1:])).all():
        raise ValueError(f"{path} has invalid timestamps")
    valid = (
        dt.gt(0)
        & frame.projection_valid
        & frame.projection_valid.shift(fill_value=False)
    )
    if "physics_status" in frame:
        valid &= frame.physics_status.eq("ok")
    dt = dt.where(valid)
    step_s = dt.median()
    # Do not let differences or filters bridge an invalid transition.
    uniform = valid & np.isclose(dt, step_s, rtol=0.01)
    if "steering_request_rad" not in frame:
        frame["steering_request_rad"] = np.nan
    frame["action_change"] = frame.steering_action.diff().where(valid)
    frame["steer_change"] = frame.steering_rad.diff().where(valid)
    frame["action_rate"] = frame.action_change / dt
    frame["steer_rate"] = frame.steer_change / dt
    if parameters is not None:
        frame["at_steer_rate_limit"] = (
            frame.steer_rate.abs()
            .ge(0.99 * parameters.max_steering_rate_rad_s)
            .where(frame.steer_rate.notna())
            .astype(float)
        )
    for source, target in (
        ("steering_action", "hf_action"),
        ("steering_rad", "hf_steer"),
        ("steering_request_rad", "hf_request"),
        ("yaw_rate_rad_s", "hf_yaw"),
        ("lateral_m", "hf_offset"),
    ):
        frame[target] = high_pass(frame[source].where(uniform), step_s)
    if np.isfinite(step_s):
        window = max(1, 2 * round(0.5 / step_s) + 1)
        square = frame.hf_steer.pow(2).fillna(0).to_numpy()
        covered = uniform_filter1d(frame.hf_steer.notna().to_numpy(dtype=float), window)
        frame["local_hf_steer"] = np.where(
            covered > 0.999,
            np.sqrt(np.maximum(0, uniform_filter1d(square, window))),
            np.nan,
        )
    else:
        frame["local_hf_steer"] = np.nan
    u, v, r = (
        frame[key] for key in ("speed_mps", "lateral_speed_mps", "yaw_rate_rad_s")
    )
    u_mid, v_mid, r_mid = ((signal + signal.shift()) / 2 for signal in (u, v, r))
    frame["ax"] = u.diff() / dt - v_mid * r_mid
    frame["ay"] = v.diff() / dt + u_mid * r_mid
    frame["jerk_y"] = frame.ay.diff() / ((dt + dt.shift()) / 2)
    if parameters is not None:
        steer = frame.steering_rad
        sin_steer, cos_steer = np.sin(steer), np.cos(steer)
        front_v = v + parameters.front_axle_distance_m * r
        rear_v = v - parameters.rear_axle_distance_m * r
        frame["front_slip"] = np.arctan2(
            sin_steer * u - cos_steer * front_v, cos_steer * u + sin_steer * front_v
        ).where(u > 0)
        frame["rear_slip"] = np.arctan2(-rear_v, u).where(u > 0)
    coordinates = ["x_m", "y_m"] + (["z_m"] if "z_m" in frame else [])
    position_delta = frame[coordinates].diff().to_numpy()
    frame["distance"] = np.linalg.norm(position_delta, axis=1)
    frame["horizontal_distance"] = np.linalg.norm(position_delta[:, :2], axis=1)
    frame["progress"] = frame.unwrapped_station_m.diff()
    frame["dt"] = dt
    frame["speed_band"] = pd.cut(
        u_mid, [0, 40, 55, 65, np.inf], labels=SPEED_BANDS, right=False
    )
    station = frame.station_m
    curvature = frame.curvature_inv_m.abs()
    if track is not None:
        stations = track.station_m.to_numpy()
        # The export has periodic centerline geometry sampled every two metres.
        spacing = float(np.median(np.diff(stations)))
        envelope = maximum_filter1d(
            track.curvature_inv_m.abs().to_numpy()[:-1],
            size=2 * round(25 / spacing) + 1,
            mode="wrap",
        )
        curvature = np.interp(station, stations[:-1], envelope, period=stations[-1])
    frame["road"] = np.select(
        [curvature <= 0.001, curvature >= 0.002],
        ["straight", "corner"],
        default="transition",
    )
    frame["station_bin_m"] = (station // STATION_BIN_M) * STATION_BIN_M
    return frame.loc[valid].copy()


def metrics(rows):
    if rows.empty:
        return {"samples": 0}
    oscillating = rows.local_hf_steer.ge(OSCILLATION_RAD)
    stable = rows.local_hf_steer.notna() & ~oscillating
    result = {
        "samples": len(rows),
        "seconds": number(rows.dt.sum()),
        "steering_action_std": number(rows.steering_action.std(ddof=0)),
        "steering_rad_std": number(rows.steering_rad.std(ddof=0)),
        "action_rate_abs_p95_per_s": number(rows.action_rate.abs().quantile(0.95)),
        "steer_rate_abs_p95_rad_s": number(rows.steer_rate.abs().quantile(0.95)),
        "action_total_variation": number(rows.action_change.abs().sum(min_count=1)),
        "steer_total_variation_rad": number(rows.steer_change.abs().sum(min_count=1)),
        "hf_action_rms": rms(rows.hf_action),
        "hf_request_rms_rad": rms(rows.hf_request),
        "hf_steer_rms_rad": rms(rows.hf_steer),
        "yaw_rate_std_rad_s": number(rows.yaw_rate_rad_s.std(ddof=0)),
        "hf_yaw_rms_rad_s": rms(rows.hf_yaw),
        "hf_lateral_offset_rms_m": rms(rows.hf_offset),
        "lateral_accel_rms_mps2": rms(rows.ay),
        "lateral_jerk_abs_p95_mps3": number(rows.jerk_y.abs().quantile(0.95)),
        "longitudinal_accel_mean_mps2": number(rows.ax.mean()),
        "oscillating_seconds": number(rows.loc[oscillating, "dt"].sum()),
        "stable_seconds": number(rows.loc[stable, "dt"].sum()),
        "oscillating_longitudinal_accel_mean_mps2": number(
            rows.loc[oscillating, "ax"].mean()
        ),
        "stable_longitudinal_accel_mean_mps2": number(rows.loc[stable, "ax"].mean()),
        "driven_distance_m": number(rows.distance.sum(min_count=1)),
        "driven_horizontal_distance_m": number(
            rows.horizontal_distance.sum(min_count=1)
        ),
        "net_station_progress_m": number(rows.progress.sum(min_count=1)),
    }
    if "at_steer_rate_limit" in rows:
        result["steer_rate_limit_fraction"] = number(rows.at_steer_rate_limit.mean())
    for axle in ("front", "rear"):
        if (slip := f"{axle}_slip") in rows:
            result[f"{slip}_abs_p95_rad"] = number(rows[slip].abs().quantile(0.95))
        if (utilization := f"{axle}_utilization") in rows:
            values = rows[utilization].dropna()
            result[f"{utilization}_p95"] = number(values.quantile(0.95))
            result[f"{utilization}_near_limit_fraction"] = number(
                values.ge(0.99).mean()
            )
    return result


def load_replays(path, kind, parameters):
    evaluation = json.loads(path.read_text(encoding="utf-8"))
    geometry_path = path.with_name("track.csv")
    track = pd.read_csv(geometry_path) if geometry_path.is_file() else None
    episodes = {
        row["seed"]: row
        for row in evaluation["episodes"]
        if row["episode_kind"] == kind
    }
    if not episodes:
        raise ValueError(f"{path} has no {kind} episodes")
    if len(episodes) != sum(
        row["episode_kind"] == kind for row in evaluation["episodes"]
    ):
        raise ValueError(f"{path} has duplicate seeds for {kind}")
    frames = []
    for seed, row in episodes.items():
        frame = replay(path.parent / row["trajectory_csv"], track, parameters)
        frame["seed"] = seed
        frames.append(frame)
    rows = pd.concat(frames, ignore_index=True)
    by_road_speed = [
        {"road": road, "speed_mps": band, **metrics(group)}
        for (road, band), group in rows.groupby(["road", "speed_band"], observed=True)
    ]
    fast = rows.loc[rows.speed_band.isin(("55-65", "65+"))]
    hotspots = [
        {
            "station_start_m": int(station),
            "road": road,
            "speed_mps": band,
            **metrics(group),
        }
        for (station, road, band), group in fast.groupby(
            ["station_bin_m", "road", "speed_band"], observed=True
        )
        if group.seed.nunique() >= min(3, len(episodes))
        and group.hf_steer.count() >= 20
    ]
    hotspots.sort(key=lambda row: row["hf_steer_rms_rad"], reverse=True)
    report = {
        "evaluation": str(path),
        "geometry_sha256": evaluation.get("geometry_sha256"),
        "curvature_source": "track.csv envelope"
        if track is not None
        else "replay pointwise",
        "episodes": len(episodes),
        "total": metrics(rows),
        "road_and_speed": by_road_speed,
        "worst_high_speed_stations": hotspots[:8],
    }
    context = tuple(
        evaluation.get(key)
        for key in (
            "circuit",
            "circuit_length_m",
            "geometry_sha256",
            "vehicle_profile",
            "time_limit_s",
        )
    )
    provenance = evaluation.get("provenance", {})
    protocol = provenance.get("protocol_sha256")
    if protocol is None and (name := provenance.get("protocol")):
        # Older expert exports keep the scenario hash in their source hash list.
        stem = name.rsplit("-v", 1)[0].replace("-", "_")
        protocol = next(
            (
                value
                for path, value in provenance.get("sha256", {}).items()
                if path.replace("\\", "/").endswith(f"/{stem}.toml")
            ),
            None,
        )
    return report, rows, episodes, (context, protocol, track is not None)


def matched(a, b):
    """Weight common seed/station/road/speed cells by their shared time coverage."""
    report_a, rows_a, episodes_a, context_a = a
    report_b, rows_b, episodes_b, context_b = b
    result = {"reference": report_a["evaluation"], "candidate": report_b["evaluation"]}
    if context_a != context_b:
        return {**result, "reason": "Evaluation context differs."}
    seeds = [
        seed
        for seed in sorted(episodes_a.keys() & episodes_b.keys())
        if all(episodes_a[seed][key] == episodes_b[seed][key] for key in MATCH_FIELDS)
    ]
    group_keys = ["seed", "station_bin_m", "road", "speed_band"]
    columns = ["hf_action", "hf_steer", "hf_yaw", "ax"]
    cells = []
    for rows in (rows_a, rows_b):
        valid = rows.loc[rows.seed.isin(seeds)].dropna(subset=columns).copy()
        for key in columns[:-1]:
            valid[key] = valid[key] ** 2
        valid[columns] = valid[columns].mul(valid.dt, axis=0)
        grouped = valid.groupby(group_keys, observed=True)[["dt", *columns]].sum()
        grouped[columns] = grouped[columns].div(grouped.dt, axis=0)
        cells.append(grouped)
    overlap = cells[0].join(cells[1], how="inner", lsuffix="_a", rsuffix="_b")
    matches = []
    inconclusive = {
        f"{row['road']} {row['speed_mps']}" for row in report_a["road_and_speed"]
    }
    for (road, band), group in overlap.groupby(
        level=["road", "speed_band"], observed=True
    ):
        weights = group[["dt_a", "dt_b"]].min(axis=1)
        reference_time = cells[0].xs((road, band), level=("road", "speed_band")).dt
        reference_by_station = reference_time.groupby(level="station_bin_m").sum()
        shared_by_station = weights.groupby(level="station_bin_m").sum()
        shared, reference = float(weights.sum()), float(reference_time.sum())
        entry = {
            "road": road,
            "speed_mps": band,
            "cells": len(group),
            "shared_seconds": shared,
            "reference_seconds": reference,
            "shared_fraction": shared / reference,
            "coverage_status": "covered"
            if shared >= 0.9 * reference
            else "inconclusive",
            "station_coverage": {
                int(station): {
                    "reference_seconds": float(seconds),
                    "shared_seconds": float(shared_by_station.get(station, 0)),
                }
                for station, seconds in reference_by_station.items()
            },
        }
        for suffix, side in (("a", "reference"), ("b", "candidate")):
            averages = np.average(
                group[[f"{column}_{suffix}" for column in columns]],
                weights=weights,
                axis=0,
            )
            entry[side] = dict(
                zip(
                    (
                        "hf_action_rms",
                        "hf_steer_rms_rad",
                        "hf_yaw_rms_rad_s",
                        "ax_mean_mps2",
                    ),
                    np.r_[np.sqrt(averages[:3]), averages[3]].tolist(),
                    strict=True,
                )
            )
        if entry["coverage_status"] == "covered":
            inconclusive.discard(f"{road} {band}")
        matches.append(entry)

    return {
        **result,
        "matched_seeds": seeds,
        "road_and_speed": matches,
        "inconclusive_bands": sorted(inconclusive),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "evaluations", type=Path, nargs="+", help="Paths to evaluation.json"
    )
    parser.add_argument("--kind", choices=("full_lap", "section"), default="full_lap")
    parser.add_argument(
        "--diagnostic-only", action="store_true", help="Label results as diagnostic."
    )
    parser.add_argument(
        "--vehicle-config", type=Path, help="Archived vehicle TOML for slip estimates"
    )
    parser.add_argument(
        "--output", type=Path, help="Write a new report file instead of stdout"
    )
    args = parser.parse_args()
    parameters = (
        VehicleParameters.load(args.vehicle_config) if args.vehicle_config else None
    )
    runs = [load_replays(path, args.kind, parameters) for path in args.evaluations]
    report = {
        "schema_version": 1,
        "episode_kind": args.kind,
        "high_pass_cutoff_hz": HIGH_PASS_HZ,
        "oscillating_one_second_rms_rad": OSCILLATION_RAD,
        "straight_max_curvature_inv_m": 0.001,
        "corner_min_curvature_inv_m": 0.002,
        "curvature_envelope_half_width_m": 25,
        "station_bin_m": STATION_BIN_M,
        "speed_channel": "body-forward speed",
        "acceleration_method": "planar body-frame finite differences with yaw cross terms",
        "distance_method": "sum of recorded position chords over valid transitions",
        "vehicle_config_sha256": sha256(args.vehicle_config.read_bytes()).hexdigest()
        if args.vehicle_config
        else None,
        "runs": [run[0] for run in runs],
        "matched": [matched(a, b) for a, b in combinations(runs, 2)],
    }
    if args.diagnostic_only:
        report["purpose"] = "diagnostic"
    contents = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(contents + "\n")
    else:
        print(contents)


if __name__ == "__main__":
    main()
