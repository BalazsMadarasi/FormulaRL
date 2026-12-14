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
