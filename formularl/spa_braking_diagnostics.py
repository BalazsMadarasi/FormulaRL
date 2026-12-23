"""Instantaneous force reconstruction and fixed-station braking-zone diagnostics."""

from itertools import pairwise
from math import hypot

import numpy as np
import pandas as pd

from formularl.vehicle_dynamics import BicycleModel, Control, VehicleState

# Fixed centerline station windows for paired splits, including approaches.
BRAKING_ZONES = {
    "la_source": (70, 375),
    "eau_rouge_raidillon": (850, 1120),
    "kemmel_les_combes": (2040, 2390),
    "les_combes_2400": (2400, 2490),
    "les_combes_2520": (2520, 2620),
    "bruxelles_2750": (2750, 3010),
    "sector_3130": (3130, 3260),
    "sector_3540": (3540, 3810),
    "sector_4180": (4180, 4460),
    "sector_4520": (4520, 4610),
    "sector_4710": (4710, 4910),
    "blanchimont": (5920, 6160),
    "chicane": (6350, 6750),
}
BRAKING_STATIONS = tuple(
    station for window in BRAKING_ZONES.values() for station in window
)
BRAKE_THRESHOLD = 0.03


def requested_utilization(axle):
    if axle.peak_longitudinal_force_n <= 0 or axle.peak_lateral_force_n <= 0:
        return float("inf")
    return hypot(
        axle.requested_fx_n / axle.peak_longitudinal_force_n,
        axle.pure_lateral_force_n / axle.peak_lateral_force_n,
    )


def brake_snapshot(model, road, surface, row, following, reserve):
    # The archived pedal belongs to the transition out of this recorded state.
    state = VehicleState(
        row.x_m,
        row.y_m,
        row.heading_rad,
        row.speed_mps,
        row.lateral_speed_mps,
        row.yaw_rate_rad_s,
        row.steering_rad,
    )
    speed = hypot(state.u_mps, state.v_mps)
    next_speed = hypot(following.speed_mps, following.lateral_speed_mps)

    def evaluate(pedal):
        derivative, forces = model.evaluate(
            state,
            Control(brake=pedal, steering_rad=state.steering_rad),
            road,
            height_derivatives=surface.height_derivatives,
        )
        deceleration = (
            -(state.u_mps * derivative.u_mps + state.v_mps * derivative.v_mps) / speed
        )
        return deceleration, forces

    def maximum_brake(threshold):
        # Recompute load transfer at each pedal while preserving lateral demand.
        low, high = 0.0, 1.0
        for _ in range(12):
            pedal = (low + high) / 2
            _, forces = evaluate(pedal)
            if (
                forces.status == "ok"
                and max(
                    requested_utilization(forces.front),
                    requested_utilization(forces.rear),
                )
                <= threshold
            ):
                low = pedal
            else:
                high = pedal
        return low

    pedal = following.brake
    deceleration, forces = evaluate(pedal)
    tyre_limit = maximum_brake(1.0)
    reserved_limit = maximum_brake(reserve)
    request_n = model.parameters.max_brake_force_n
    return {
        "station_m": row.station_m,
        "release_sample_station_m": following.station_m,
        "speed_mps": speed,
        "next_speed_mps": next_speed,
        "pedal": pedal,
        "measured_deceleration_mps2": (speed - next_speed)
        / (following.elapsed_s - row.elapsed_s),
        "instantaneous_deceleration_mps2": deceleration,
        "requested_brake_n": pedal * request_n,
        "delivered_wheel_brake_n": -(forces.front.fx_n + forces.rear.fx_n),
        "front_longitudinal_peak_n": forces.front.peak_longitudinal_force_n,
        "rear_longitudinal_peak_n": forces.rear.peak_longitudinal_force_n,
        "downforce_n": forces.downforce_n,
        "drag_n": hypot(forces.drag_x_n, forces.drag_y_n),
        "front_utilization": forces.front.utilization,
        "rear_utilization": forces.rear.utilization,
        "physical_headroom_n": max(0, tyre_limit - pedal) * request_n,
        "reserved_headroom_n": max(0, reserved_limit - pedal) * request_n,
        "physical_deceleration_headroom_mps2": (
            max(0, evaluate(tyre_limit)[0] - deceleration) if tyre_limit > pedal else 0
        ),
    }


def main_braking_interval(stations, active, speeds, window):
    """Use the largest speed drop within the window, excluding isolated taps."""
    start, stop = window
    edges = np.flatnonzero(
        np.diff(np.r_[False, active & (stations >= start) & (stations < stop), False])
    )
    intervals = [
        (a, b) for a, b in zip(edges[::2], edges[1::2], strict=True) if b - a >= 2
    ]
    return max(
        intervals, key=lambda span: speeds[span[0]] - speeds[span[1] - 1], default=None
    )


def fastest_lap_braking(frame, plan, env):
    model = BicycleModel(env.parameters)
    reserve = plan.metadata["context"]["expert_limits"]["tyre_capacity_fraction"]
    snapshots = []
    for decision, (row, following) in enumerate(
        pairwise(frame.itertuples(index=False))
    ):
        if (
            following.elapsed_s <= row.elapsed_s
            or not row.projection_valid
            or not following.projection_valid
            or following.physics_status != "ok"
            or not following.brake > BRAKE_THRESHOLD
        ):
            continue
        surface = env.track.surface(row.station_m, row.lateral_m)
        snapshot = brake_snapshot(model, env.road, surface, row, following, reserve)
        snapshots.append({"decision": decision, **snapshot})
    if not snapshots:
        return {}
    samples = pd.DataFrame(snapshots)
    planned_speeds = np.sqrt(plan.speed_squared)
    planned_deceleration = -np.diff(planned_speeds) / np.diff(plan.cumulative_time)
    planned_edges = plan.station[:-1]
    edge = np.searchsorted(planned_edges, samples.station_m, side="right") - 1
    samples["planned_deceleration_mps2"] = planned_deceleration[edge]
    samples["target_speed_mps"] = [plan.target_speed(s) for s in samples.station_m]
    metrics = samples.columns.difference(
        ["decision", "station_m", "release_sample_station_m"]
    )
    zone_reports = {}
    for name, window in BRAKING_ZONES.items():
        start, stop = window
        zone = samples.loc[samples.station_m.between(start, stop, inclusive="left")]
        planned = main_braking_interval(
            planned_edges, planned_deceleration > 2, planned_speeds, window
        )
        if zone.empty or planned is None:
            continue
        a, b = planned
        consecutive = zone.decision.diff().ne(1).cumsum()
        event = max(
            (group for _, group in zone.groupby(consecutive)),
            key=lambda group: group.speed_mps.iloc[0] - group.next_speed_mps.iloc[-1],
        )
        onset, release = (
            event.station_m.iloc[0],
            event.release_sample_station_m.iloc[-1],
        )
        zone_reports[name] = {
            "observed_onset_station_m": float(onset),
            "observed_release_or_clip_station_m": float(release),
            "observed_braking_touches_lap_endpoint": bool(
                event.decision.iloc[0] == 0 or event.decision.iloc[-1] == len(frame) - 2
            ),
            "planned_onset_station_m": float(plan.station[a]),
            "planned_release_station_m": float(plan.station[b]),
            "planned_peak_deceleration_mps2": float(planned_deceleration[a:b].max()),
            "first_25m_median_reserved_headroom_n": float(
                event.loc[event.station_m <= onset + 25, "reserved_headroom_n"].median()
            ),
            "median": event[metrics].median().to_dict(),
            "max": event[metrics].max().to_dict(),
        }
    return {
        "pedal_threshold": BRAKE_THRESHOLD,
        "decisions": len(samples),
        "median": samples[metrics].median().to_dict(),
        "p95": samples[metrics].quantile(0.95).to_dict(),
        "max": samples[metrics].max().to_dict(),
        "zones": zone_reports,
    }


# Milestone 13A windows, including exits. Exclude launches in or near a stop.
HEAVY_STOPS = {
    "la_source": (70, 450),
    "raidillon": (800, 1200),
    "les_combes": (2010, 2430),
    "bruxelles": (2730, 3070),
    "chicane": (6300, 6820),
}


def _stop_metrics(frame, window, length):
    start, end = window
    station = frame.station_m.to_numpy()
    if (station[0] - start) % length < end - start or (
        start - station[0]
    ) % length < 400:
        return None
    # Row i+1 records the brake applied from state i.
    active = frame.brake.to_numpy()[1:] > BRAKE_THRESHOLD
    # A single released decision can split one stop into two at Raidillon.
    # Bridge only for onset detection, retaining raw pedals for force checks.
    active[1:-1] |= active[:-2] & active[2:]
    span = main_braking_interval(
        station[:-1],
        active,
        np.hypot(frame.speed_mps, frame.lateral_speed_mps).to_numpy()[:-1],
        window,
    )
    if span is None:
        return None
    bounds = [(start - station[0]) % length, (end - station[0]) % length]
    times = np.interp(bounds, np.maximum.accumulate(frame.progress_m), frame.elapsed_s)
    return float(station[span[0]]), float(times[1] - times[0])


EXIT_WINDOWS = {
    "la_source": (350, 800),
    "bruxelles": (2950, 3150),
    "sector_4880": (4880, 5500),
    "chicane": (6650, 6940),
}


def exit_metrics(frame, window, length):
    """Use common station crossings and exclude launches within 400 m upstream."""
    lo, hi = window
    origin = frame.station_m.iloc[0]
    if lo <= origin < hi or (lo - origin) % length < 400:
        return None
    bounds = (np.array(window) - origin) % length
    progress = np.maximum.accumulate(frame.progress_m.to_numpy())
    if progress[-1] < bounds[1]:
        return None
    times = np.interp(bounds, progress, frame.elapsed_s)
    speeds = np.interp(
        bounds, progress, np.hypot(frame.speed_mps, frame.lateral_speed_mps)
    )
    mask = frame.station_m.between(lo, hi, inclusive="left")
    throttle = frame.throttle.shift(-1)
    onset = frame.station_m[mask & (throttle > BRAKE_THRESHOLD)]
    dt = frame.elapsed_s.diff().shift(-1)
    return {
        "time_s": float(times[1] - times[0]),
        "entry_mps": float(speeds[0]),
        "exit_mps": float(speeds[1]),
        "throttle_onset_m": None if onset.empty else float(onset.iloc[0]),
        "partial_s": float(dt[mask & throttle.between(0.03, 0.98)].sum()),
        "rear_p95": float(frame.rear_utilization.shift(-1)[mask].quantile(0.95)),
    }


def braking_suite(
    replays, length, *, require_stops, check_exits=False, stability=False
):
    """Compare matched replay directories, including section safety checks."""
    issues, peaks = [], {}
    stops = {key: [] for key in HEAVY_STOPS}
    exits = {key: [] for key in EXIT_WINDOWS}
    tracking = {}
    for path_a, path_b, episode in replays:
        frames = [
            pd.read_csv(path, float_precision="round_trip") for path in (path_a, path_b)
        ]
        seed = episode["seed"]
        if stability:
            tracking[seed] = {}
            for name, margin in (
                ("rms_m", 0.01),
                ("peak_m", 0.05),
                ("recovery_rms_m", 0.02),
            ):
                values = []
                for frame in frames:
                    error = frame.line_tracking_error_m
                    if name == "recovery_rms_m":
                        error = error[frame.elapsed_s.between(2, 3)]
                    value = (
                        error.abs().max()
                        if name == "peak_m"
                        else np.sqrt((error**2).mean())
                    )
                    values.append(float(value) if np.isfinite(value) else None)
                tracking[seed][name] = values
                if None in values or values[1] > values[0] + margin:
                    issues.append(
                        f"{seed} tracking or acquisition regression in {name}"
                    )
        peaks[seed] = {}
        for axle in ("front", "rear"):
            column = axle + "_utilization"
            a, b = [
                float(frame.loc[frame.brake > BRAKE_THRESHOLD, column].max())
                if (frame.brake > BRAKE_THRESHOLD).any()
                else 0.0
                for frame in frames
            ]
            peaks[seed][axle] = [a, b]
            if b - a > 0.02:
                issues.append(f"{seed} {axle} braking peak {a:.6f} -> {b:.6f}")
            # Clipping either force component puts that axle on the ellipse.
            # The replay retains the maximum over accepted physics substeps.
            if frames[1].loc[frames[1].brake > 0, column].ge(0.9999).any():
                issues.append(f"{seed} {axle} saturated under braking")
            if frames[1][column].ge(1 - 1e-10).any():
                issues.append(f"{seed} {axle} possible wheel-force clipping")
            if check_exits or stability:
                # Two acquisition cases already approach unity while coasting.
                prior, current = [f.loc[f[column] >= 0.9999] for f in frames]
                if (
                    len(current) > len(prior)
                    or (current.throttle > 0).any()
                    or (
                        not current.empty
                        and not current.station_m.between(
                            prior.station_m.min(), prior.station_m.max()
                        ).all()
                    )
                ):
                    issues.append(f"{seed} {axle} new near-saturation")
        if episode["episode_kind"] != "full_lap":
            continue
        if check_exits:
            for key, window in EXIT_WINDOWS.items():
                a, b = [exit_metrics(frame, window, length) for frame in frames]
                if a is not None and b is not None:
                    exits[key].append(
                        {
                            "seed": seed,
                            "baseline": a,
                            "candidate": b,
                            "delta_s": b["time_s"] - a["time_s"],
                        }
                    )
                elif a is not None:
                    issues.append(f"{seed} missing exit at {key}")
            continue
        for key, window in HEAVY_STOPS.items():
            a, b = [_stop_metrics(frame, window, length) for frame in frames]
            if a is not None and b is not None:
                stops[key].append((seed, b[0] - a[0], b[1] - a[1]))
            elif a is not None:
                issues.append(f"{seed} missing braking event at {key}")
    if check_exits:
        zones = {
            key: {
                "pairs": pairs,
                "median_delta_s": float(np.median([p["delta_s"] for p in pairs])),
            }
            for key, pairs in exits.items()
            if pairs
        }
        if (
            require_stops
            and sum(z["median_delta_s"] <= -0.010 for z in zones.values()) < 2
        ):
            issues.append(
                "Need a paired median gain of at least 10 ms in two exit zones"
            )
        return {"braking_peaks": peaks, "corner_exits": zones}, issues
    zones = {}
    for key, pairs in stops.items():
        if pairs:
            onset, split = np.median(pairs, axis=0)[1:].tolist()
            zones[key] = {
                "pairs": pairs,
                "onset_delta_m": onset,
                "split_delta_s": split,
            }
    if (
        require_stops
        and sum(
            z["onset_delta_m"] > 0 and z["split_delta_s"] < 0 for z in zones.values()
        )
        < 2
    ):
        issues.append("Need later braking and faster splits at two heavy stops")
    result = {"braking_peaks": peaks, "heavy_stops": zones}
    if stability:
        result["tracking"] = tracking
        for key, zone in zones.items():
            if zone["split_delta_s"] > 0.03:
                issues.append(f"{key} paired median corner loss exceeds 30 ms")
    return result, issues


def braking_quality(report, *, stability=False):
    """The recipe appends the paired control and challenger after historical runs."""
    a, b = report["runs"][-2:]
    match = report["matched"][-1]
    if (match["reference"], match["candidate"]) != (a["evaluation"], b["evaluation"]):
        raise ValueError("Unexpected quality comparison order")
    issues = []
    inconclusive = {f"{r['road']} {r['speed_mps']}" for r in a["road_and_speed"]}
    if len(match["matched_seeds"]) != 10 or report["high_pass_cutoff_hz"] != 2:
        issues.append("Require ten matched laps at 2 Hz")
    bands = {"pooled": (a["total"], b["total"])}
    for row in match["road_and_speed"]:
        label = f"{row['road']} {row['speed_mps']}"
        # Historical reports predate the explicit coverage classification.
        status = row.get("coverage_status")
        if status == "covered" or (
            status is None and row["shared_seconds"] >= 0.9 * row["reference_seconds"]
        ):
            inconclusive.discard(label)
            bands[label] = row["reference"], row["candidate"]
    for label, (control, challenger) in bands.items():
        for metric in ("hf_steer_rms_rad", "hf_yaw_rms_rad_s"):
            if challenger[metric] > 1.10 * control[metric]:
                issues.append(f"{label} {metric} increased over 10%")
    result = {"inconclusive_bands": sorted(inconclusive), "gate_issues": issues}
    if stability:
        targets = ("straight 65+", "transition 65+")
        result["bands"] = {
            f"{row['road']} {row['speed_mps']}": {
                "reference_s": row["reference_seconds"],
                "shared_s": row["shared_seconds"],
                "coverage": row["shared_seconds"] / row["reference_seconds"],
                "reference": row["reference"],
                "candidate": row["candidate"],
            }
            for row in match["road_and_speed"]
        }
        for label in targets:
            if label not in bands:
                issues.append(
                    f"{label} inconclusive, need at least 90% matched exposure"
                )
                continue
            control, challenger = bands[label]
            if challenger["hf_steer_rms_rad"] > 0.8 * control["hf_steer_rms_rad"]:
                issues.append(f"{label} needs 20% lower applied steering RMS")
        for label, (control, challenger) in bands.items():
            if challenger["hf_yaw_rms_rad_s"] > 1.05 * control["hf_yaw_rms_rad_s"]:
                issues.append(f"{label} yaw RMS increased over 5%")
    return result
