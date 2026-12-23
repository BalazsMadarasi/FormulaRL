"""Quasi-steady axle-constrained speed profiles for periodic Spa trajectories."""

from dataclasses import dataclass, replace
from functools import partial
from math import ceil, sqrt

import numpy as np

from formularl.spa_controller import MIN_AXLE_LOAD_N, MIN_PLAN_SPEED_MPS, SpaPlanLimits
from formularl.spa_racing_line import LineSamples
from formularl.vehicle_forces import STANDARD_GRAVITY_M_S2, RoadPlane, VehicleParameters

MAX_SPEED_GRID_MPS = 100.0


class ForceEnvelope:
    """Approximate steady yaw balance and longitudinal load transfer in the path frame."""

    def __init__(
        self,
        line: LineSamples,
        w: np.ndarray,
        parameters: VehicleParameters,
        road: RoadPlane,
    ):
        self.parameters = parameters
        self.road = road
        self.lateral_accel = w * line.curvature
        self.lateral_force = parameters.mass_kg * (
            self.lateral_accel + STANDARD_GRAVITY_M_S2 * line.left[:, 2]
        )
        self.weight = parameters.mass_kg * (
            STANDARD_GRAVITY_M_S2 * line.normal[:, 2] + w * line.normal_curvature
        )
        aero = parameters.aero_closed
        q = 0.5 * road.air_density_kg_m3 * w
        self.downforce = q * aero.downforce_area_m2
        self.rolling = parameters.rolling_resistance_coefficient * np.maximum(
            0, self.weight + self.downforce
        )
        self.coast = (
            self.rolling
            + q * aero.drag_area_m2
            + parameters.mass_kg * STANDARD_GRAVITY_M_S2 * line.tangent[:, 2]
        )
        self.drive = np.minimum(
            parameters.max_drive_force_n, parameters.max_wheel_power_w / np.sqrt(w)
        )

    def loads_and_demands(self, acceleration):
        p = self.parameters
        demand = self.coast + p.mass_kg * acceleration
        front_x = p.front_brake_fraction * np.minimum(demand, 0)
        rear_x = demand - front_x
        fraction = p.static_front_fraction
        front_load = (
            fraction * self.weight
            + p.aero_closed.front_fraction * self.downforce
            - p.cg_height_m / p.wheelbase_m * (demand - self.rolling)
        )
        rear_load = self.weight + self.downforce - front_load
        return demand, front_x, rear_x, front_load, rear_load

    def utilization(self, tyre, load, fx, share):
        # Vectorized equivalent of tyre_peak_force and the tyre ellipse.
        peak = (
            self.road.grip
            * tyre.friction_coefficient
            * tyre.reference_load_n
            * (np.maximum(load, 0) / tyre.reference_load_n)
            ** (1 - tyre.load_sensitivity)
        )
        equivalent = np.hypot(
            fx / tyre.longitudinal_grip_ratio, share * self.lateral_force
        )
        return np.divide(
            equivalent, peak, out=np.full_like(equivalent, np.inf), where=peak > 0
        )

    def evaluate(self, acceleration):
        p = self.parameters
        demand, front_x, rear_x, front_load, rear_load = self.loads_and_demands(
            acceleration
        )
        front = self.utilization(
            p.front_tyre, front_load, front_x, p.static_front_fraction
        )
        rear = self.utilization(
            p.rear_tyre, rear_load, rear_x, 1 - p.static_front_fraction
        )
        return front, rear, np.minimum(front_load, rear_load), demand

    def feasible(self, acceleration, limits):
        front, rear, load, demand = self.evaluate(acceleration)
        return (
            (np.maximum(front, rear) <= limits.tyre_capacity_fraction)
            & (load >= MIN_AXLE_LOAD_N)
            & (demand <= self.drive)
            & (demand >= -self.parameters.max_brake_force_n)
            & (np.abs(self.lateral_accel) <= limits.lateral_acceleration_mps2)
        )


class SlipDragEnvelope(ForceEnvelope):
    """Charge the drag of cornering tyres to the longitudinal force budget.

    A tyre's lateral force is perpendicular to its wheel, so holding a slip angle
    opposes motion along the path. Near the limit in fast corners this takes a
    substantial part of the available drive force.
    """

    def evaluate(self, acceleration):
        p = self.parameters
        demand, _, _, front_load, rear_load = self.loads_and_demands(acceleration)
        drag = 0.0
        for tyre, load, share in (
            (p.front_tyre, front_load, p.static_front_fraction),
            (p.rear_tyre, rear_load, 1 - p.static_front_fraction),
        ):
            lateral = np.abs(share * self.lateral_force)
            used = np.minimum(self.utilization(tyre, load, 0.0, share), 0.995)
            peak = lateral / np.maximum(used, 1e-9)
            slip = peak * np.arctanh(used) / tyre.cornering_stiffness_n_per_rad
            drag = drag + lateral * np.sin(np.minimum(slip, 0.5))
        demand = demand + drag
        front_x = p.front_brake_fraction * np.minimum(demand, 0)
        front = self.utilization(
            p.front_tyre, front_load, front_x, p.static_front_fraction
        )
        rear = self.utilization(
            p.rear_tyre, rear_load, demand - front_x, 1 - p.static_front_fraction
        )
        return front, rear, np.minimum(front_load, rear_load), demand


class DrsEnvelope(SlipDragEnvelope):
    """Open the rear wing inside the track's zones unless the car is braking."""

    def __init__(self, line, w, parameters, road, *, track):
        super().__init__(line, w, parameters, road)
        self.zone = track.in_drs_zone(line.station)
        opened = replace(parameters, aero_closed=parameters.aero_open)
        self.opened = SlipDragEnvelope(line, w, opened, road)

    def evaluate(self, acceleration):
        closed = super().evaluate(acceleration)
        opened = self.opened.evaluate(acceleration)
        use = self.zone & (opened[3] >= 0)
        return tuple(np.where(use, a, b) for a, b in zip(opened, closed, strict=True))


def track_envelope(track):
    """The planning envelope for the wing states that ``track`` allows."""
    return partial(DrsEnvelope, track=track) if track.drs_zones else SlipDragEnvelope


@dataclass(frozen=True)
class SpeedProfile:
    speed: np.ndarray
    cap: np.ndarray
    acceleration: np.ndarray
    segment_time: np.ndarray
    sweeps: int

    @property
    def time_s(self):
        return float(self.segment_time.sum())


def _local_reachable(origin, target, grid, envelope, factor, peak):
    """Solve the edge acceleration inequality over the speeds it actually uses."""
    start_limit = np.interp(origin, grid, envelope)
    if start_limit < 0:
        # Full power cannot hold this speed, and a slower car loses less.
        return origin + factor * start_limit
    high = min(target, origin + factor * peak)
    if high <= origin:
        return origin
    start = np.searchsorted(grid, origin, side="right")

    def feasible(end):
        stop = np.searchsorted(grid, end, side="left")
        limit = min(start_limit, np.interp(end, grid, envelope))
        if stop > start:
            limit = min(limit, float(envelope[start:stop].min()))
        return end - origin <= factor * limit + 1e-10

    if feasible(high):
        return high
    low = origin
    for _ in range(18):
        middle = (low + high) / 2
        if feasible(middle):
            low = middle
        else:
            high = middle
    return low


def cyclic_speed_squared(
    caps, acceleration, braking, speeds, distances, *, local=False
):
    """Propagate the conservative speed-dependent edge envelopes through the seam."""
    w = caps.copy()
    step = speeds[1] - speeds[0]
    floor = speeds[0] ** 2
    count = len(w)
    speed_squared_grid = speeds**2
    if local:
        peak_acceleration = acceleration.max(axis=0)
        peak_braking = braking.max(axis=0)
        slowing = acceleration.min(axis=0) < 0
    for sweep in range(1, count + 1):
        change = 0.0
        for direction, edges, envelope in (
            (1, range(count), acceleration),
            (-1, range(count - 1, -1, -1), braking),
        ):
            for edge in edges:
                following = (edge + 1) % count
                origin, target = (
                    (edge, following) if direction == 1 else (following, edge)
                )
                if local:
                    if w[target] <= w[origin] and not (
                        direction == 1 and slowing[edge]
                    ):
                        continue
                    peak = (
                        peak_acceleration[edge]
                        if direction == 1
                        else peak_braking[edge]
                    )
                    bound = _local_reachable(
                        w[origin],
                        w[target],
                        speed_squared_grid,
                        envelope[:, edge],
                        2 * distances[edge],
                        peak,
                    )
                else:
                    index = max(
                        0,
                        min(
                            len(speeds) - 1,
                            ceil(
                                (sqrt(max(w[origin], w[target])) - speeds[0]) / step
                                - 1e-10
                            ),
                        ),
                    )
                    bound = w[origin] + 2 * envelope[index, edge] * distances[edge]
                if bound < w[target]:
                    change = max(change, w[target] - bound)
                    w[target] = max(floor, bound)
        if change < 1e-8:
            return w, sweep
    raise ValueError("Periodic speed envelope did not converge")


def solve_profile(
    line,
    parameters,
    road,
    limits: SpaPlanLimits,
    ceiling,
    speed_step,
    *,
    local=False,
    envelope_type=ForceEnvelope,
    slowing=False,
):
    """Solve on a periodic grid with endpoint and midpoint force envelopes.

    ``slowing`` admits speeds that full power cannot hold, as on a steep climb.
    Without it every speed must be sustainable, which historical plans assume.
    """
    if slowing and not local:
        raise ValueError("Unsustainable speeds require the speed-local envelope")
    if ceiling is None:
        if not local:
            raise ValueError("An unpaced profile requires the speed-local envelope")
        ceiling = MAX_SPEED_GRID_MPS
    if (
        not MIN_PLAN_SPEED_MPS < ceiling <= MAX_SPEED_GRID_MPS
        or not 0 < speed_step <= 2
    ):
        raise ValueError("Invalid speed profile ceiling or speed grid spacing")
    speeds = np.linspace(
        MIN_PLAN_SPEED_MPS,
        ceiling,
        ceil((ceiling - MIN_PLAN_SPEED_MPS) / speed_step) + 1,
    )
    envelope = envelope_type(line, speeds[:, None] ** 2, parameters, road)
    # The acceleration nearest zero that the engine allows at each speed.
    base = 0.0
    if slowing:
        for _ in range(4):
            spare = envelope.drive * (1 - 1e-6) - envelope.evaluate(base)[3]
            base = np.minimum(0.0, base + spare / parameters.mass_kg)
    connected = np.logical_and.accumulate(envelope.feasible(base, limits), axis=0)
    allowed = connected.sum(axis=0) - 1
    if np.any(allowed < 0):
        station = line.station[np.flatnonzero(allowed < 0)[0]]
        raise ValueError(f"No supported cornering speed at station {station:.2f} m")

    def edge_minimum(values):
        start = values[..., ::2]
        return np.minimum(
            start, np.minimum(values[..., 1::2], np.roll(start, -1, axis=-1))
        )

    def edge_acceleration(direction, limit):
        low = np.zeros(connected.shape)
        high = np.full(connected.shape, limit)
        for _ in range(9):
            trial = (low + high) / 2
            feasible = envelope.feasible(base + direction * trial, limits) & connected
            low = np.where(feasible, trial, low)
            high = np.where(feasible, high, trial)
        edges = edge_minimum(direction * base + low)
        # Preserve the historical solver for existing recipes. The local solver
        # checks only the speeds traversed by each edge, including grid knots.
        return edges if local else np.minimum.accumulate(edges, axis=0)

    edge_caps = speeds[edge_minimum(allowed)] ** 2
    caps = np.minimum(edge_caps, np.roll(edge_caps, 1))
    distance = line.segment_lengths
    w, sweeps = cyclic_speed_squared(
        caps,
        edge_acceleration(1, limits.acceleration_mps2),
        edge_acceleration(-1, limits.braking_mps2),
        speeds,
        distance,
        local=local,
    )
    speed = np.sqrt(w)
    return SpeedProfile(
        speed,
        np.sqrt(caps),
        (np.roll(w, -1) - w) / (2 * distance),
        2 * distance / (speed + np.roll(speed, -1)),
        sweeps,
    )


def resample_profile(profile, source_line, check_line):
    """Sample constant-acceleration segments in 3D path distance."""
    source_station = source_line.station[::2]
    period = 2 * source_line.station[1] * len(source_station)
    sta = np.r_[source_station, period]
    w_nodes = profile.speed**2
    # Interpolate squared speed in path metres so acceleration is approximately
    # constant over each segment. Check both sides of each discontinuity in a.
    h = check_line.station[1]
    check_arc = np.r_[
        0.0, np.cumsum(0.5 * h * (check_line.metric + np.roll(check_line.metric, -1)))
    ]
    node_arc = np.interp(sta, np.r_[check_line.station, period], check_arc)
    w = np.interp(check_arc[:-1], node_arc, np.r_[w_nodes, w_nodes[0]])
    segment = np.searchsorted(sta, check_line.station + 1e-8, side="right") - 1
    previous = (np.searchsorted(sta, check_line.station - 1e-8, side="left") - 1) % len(
        w_nodes
    )
    speed = np.sqrt(w)
    time = np.r_[0.0, np.cumsum(2 * np.diff(check_arc) / (speed + np.roll(speed, -1)))]
    return check_arc, speed, time, segment, previous


def profile_report(
    profile,
    source_line,
    check_line,
    parameters,
    road,
    limits,
    envelope_type=ForceEnvelope,
):
    """Recompute forces with achieved segment acceleration on the finer geometry."""
    _, speed, time, segment, previous = resample_profile(
        profile, source_line, check_line
    )
    envelope = envelope_type(check_line, speed**2, parameters, road)
    acceleration = profile.acceleration[segment]
    entry_acceleration = profile.acceleration[previous]
    feasible = (
        envelope.feasible(acceleration, limits)
        & envelope.feasible(entry_acceleration, limits)
        & (np.maximum(acceleration, entry_acceleration) <= limits.acceleration_mps2)
        & (np.minimum(acceleration, entry_acceleration) >= -limits.braking_mps2)
    )
    front, rear, support, _ = envelope.evaluate(acceleration)
    front_in, rear_in, support_in, _ = envelope.evaluate(entry_acceleration)
    bad = np.flatnonzero(~feasible)
    fine_time = float(time[-1])
    return {
        "force_feasible": not len(bad),
        "force_violation_samples": len(bad),
        "first_force_violation_station_m": float(check_line.station[bad[0]])
        if len(bad)
        else None,
        "peak_front_utilization": float(max(front.max(), front_in.max())),
        "peak_rear_utilization": float(max(rear.max(), rear_in.max())),
        "min_axle_load_n": float(min(support.min(), support_in.min())),
        "min_target_speed_mps": float(profile.speed.min()),
        "max_target_speed_mps": float(profile.speed.max()),
        "estimated_lap_time_s": profile.time_s,
        "fine_quadrature_lap_time_s": fine_time,
        "time_discretization_delta_s": fine_time - profile.time_s,
        "cyclic_sweeps": profile.sweeps,
        "seam_segment_acceleration_mps2": float(profile.acceleration[-1]),
    }
