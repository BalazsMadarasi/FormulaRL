"""Vectorized Spa driving: the scalar environment's physics on arrays of cars.

``BatchDynamics`` integrates the same equations as ``BicycleModel`` on the same
road as ``SpaTrack``. ``BatchSpaEnv`` adds the transition semantics, observations
and ``progress-v1`` reward of ``FormulaDrivingEnv``. The scalar environment stays
the reference implementation for evaluation. Tests compare the two directly.
"""

from collections.abc import Sequence
from copy import copy
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from formularl.analytical_track import PROJECTION_TOLERANCE_M
from formularl.driving_env import (
    CONTROL_DT_S,
    LOOKAHEAD_M,
    PHYSICS_DT_S,
    SPA_CURVATURE_LOOKAHEAD_M,
    SPA_OBSERVATION_FIELDS,
    SPA_PLAN_LOOKAHEAD_M,
    SPA_PLAN_OBSERVATION_FIELDS,
    SPA_PREVIEW_SCALES,
    SPA_SURFACE_LOOKAHEAD_M,
    SUBSTEPS,
)
from formularl.spa_racing_plan import RacingPlan
from formularl.spa_track import SpaTrack
from formularl.training_config import TrainingConfig, make_driving_env
from formularl.vehicle_dynamics import MIN_DYNAMIC_SPEED_MPS
from formularl.vehicle_forces import (
    LOAD_TRANSFER_TOLERANCE_N,
    STANDARD_GRAVITY_M_S2,
    AeroForces,
    RoadPlane,
    VehicleParameters,
    contact_forces,
    kerb_effect,
)

Array = np.ndarray
# State rows follow VehicleState: x, y, heading, u, v, yaw rate, steering.
OUTCOMES = (
    None,
    "section_complete",
    "lap_complete",
    "off_track",
    "physics_domain",
    "invalid_geometry",
    "wrong_way",
    "time_limit",
)
RUNNING, SECTION, LAP, OFF_TRACK, DOMAIN, GEOMETRY, WRONG_WAY, TIMEOUT = range(8)


class RoadPoint(NamedTuple):
    """Projected station and lateral offset with local road derivatives."""

    station: Array  # unwrapped, continuous through the seam
    lateral: Array
    tangent_x: Array
    tangent_y: Array
    curvature: Array
    height: tuple[Array, ...]  # HeightDerivatives, with kerb contact where modelled
    left_limit: Array
    right_limit: Array
    valid: Array

    @property
    def clearance(self) -> Array:
        return np.minimum(
            self.left_limit - self.lateral, self.lateral - self.right_limit
        )


def merge(which: Array, new: RoadPoint, old: RoadPoint) -> RoadPoint:
    """``new`` for some cars and ``old`` for the others."""
    return RoadPoint(
        *(
            tuple(
                np.where(which, a, b) for a, b in zip(new_part, old_part, strict=True)
            )
            if type(new_part) is tuple
            else np.where(which, new_part, old_part)
            for new_part, old_part in zip(new, old, strict=True)
        )
    )


class Forces(NamedTuple):
    front_utilization: Array
    rear_utilization: Array
    front_load: Array
    rear_load: Array
    valid: Array


class BatchDynamics:
    """Array counterpart of the varying-road bicycle and its Spa surface."""

    # Grip relative to ``road``, one number or one per car.
    share: Array | float = 1.0
    # Drag and downforce relative to free air, for a car in the wake of another.
    drag: Array | float = 1.0
    downforce: Array | float = 1.0

    def __init__(self, track: SpaTrack, parameters: VehicleParameters, road: RoadPlane):
        self.track, self.parameters, self.road = track, parameters, road
        self.length_m = track.length_m
        self._spacing = track.spacing_m
        self._count = track._count
        self._xyz = np.asarray(track._xyz).reshape(self._count, 18)
        self._limits = np.asarray(track._profiles)[:, :2].reshape(self._count, 8)
        self._bank = (
            np.asarray(track._profiles)[:, 2] if track.historical_bank else None
        )

    def with_share(self, share: Array | float) -> "BatchDynamics":
        """The same car and road with other grip."""
        other = copy(self)
        other.share = share
        return other

    @property
    def banked(self) -> bool:
        return self._bank is not None

    def _span(self, station: Array) -> tuple[Array, Array]:
        wrapped = np.mod(station, self.length_m)
        index = np.minimum((wrapped / self._spacing).astype(np.int64), self._count - 1)
        return index, wrapped - index * self._spacing

    def limits(self, station: Array) -> tuple[Array, Array]:
        index, t = self._span(station)
        c = self._limits.take(index, axis=0).T
        return (
            ((c[0] * t + c[1]) * t + c[2]) * t + c[3],
            ((c[4] * t + c[5]) * t + c[6]) * t + c[7],
        )

    def centerline(self, station: Array):
        """Position, unit tangent, curvature, metric, metric rate and raw polynomials."""
        index, t = self._span(station)
        c = self._xyz.take(index, axis=0).T
        a, b, d, e, f, g = c[0:6]
        h, i, j, k, m, n = c[6:12]
        vx = (((5 * a * t + 4 * b) * t + 3 * d) * t + 2 * e) * t + f
        vy = (((5 * h * t + 4 * i) * t + 3 * j) * t + 2 * k) * t + m
        ax = ((20 * a * t + 12 * b) * t + 6 * d) * t + 2 * e
        ay = ((20 * h * t + 12 * i) * t + 6 * j) * t + 2 * k
        metric = np.sqrt(vx * vx + vy * vy)
        tx, ty = vx / metric, vy / metric
        return (
            ((((a * t + b) * t + d) * t + e) * t + f) * t + g,
            ((((h * t + i) * t + j) * t + k) * t + m) * t + n,
            tx,
            ty,
            (tx * ay - ty * ax) / (metric * metric),
            metric,
            tx * ax + ty * ay,
            c,
            t,
        )

    @staticmethod
    def _elevation(c: Array, t: Array) -> tuple[Array, Array]:
        a, b, d, e, f = c[12:17]
        return (
            (((5 * a * t + 4 * b) * t + 3 * d) * t + 2 * e) * t + f,
            ((20 * a * t + 12 * b) * t + 6 * d) * t + 2 * e,
        )

    def _crossfall(self, station: Array) -> tuple[Array, Array, Array]:
        """Crossfall slope with its first two station derivatives."""
        index, t = self._span(station)
        a, b, d, e = self._bank.take(index, axis=0).T
        return (
            ((a * t + b) * t + d) * t + e,
            (3 * a * t + 2 * b) * t + d,
            6 * a * t + 2 * b,
        )

    def project(self, x: Array, y: Array, station: Array) -> RoadPoint:
        """Newton projection from a nearby station, then the local height graph."""
        for _ in range(10):
            xc, yc, tx, ty, curvature, metric, metric_rate, c, t = self.centerline(
                station
            )
            dx, dy = x - xc, y - yc
            along = dx * tx + dy * ty
            lateral = dy * tx - dx * ty
            scale = metric * (1 - curvature * lateral)
            pending = np.abs(along) > PROJECTION_TOLERANCE_M
            if not pending.any():
                break
            station = np.where(pending, station + along / scale, station)
        valid = ~pending & (scale > 1e-9)
        z1, z2 = self._elevation(c, t)
        x3 = (60 * c[0] * t + 24 * c[1]) * t + 6 * c[2]
        y3 = (60 * c[6] * t + 24 * c[7]) * t + 6 * c[8]
        curvature_rate = (tx * y3 - ty * x3) / (metric * metric) - (
            3 * curvature * metric_rate / metric
        )
        scale_rate = metric_rate * (1 - curvature * lateral) - (
            metric * curvature_rate * lateral
        )
        if not self.banked:
            slope = z1 / scale
            htt = (z2 - slope * scale_rate) / (scale * scale)
            htl = slope * metric * curvature / scale
            gradient = slope * tx, slope * ty
        else:
            bank, bank1, bank2 = self._crossfall(station)
            slope = (z1 + lateral * bank1) / scale
            slope_rate = (z2 + lateral * bank2 - slope * scale_rate) / scale
            htt = (slope_rate - bank * metric * curvature) / scale
            htl = (bank1 + slope * metric * curvature) / scale
            gradient = slope * tx - bank * ty, slope * ty + bank * tx
        height = (
            *gradient,
            htt * tx * tx - 2 * htl * tx * ty,
            htt * tx * ty + htl * (tx * tx - ty * ty),
            htt * ty * ty + 2 * htl * tx * ty,
        )
        if self.track.has_kerb_surface:
            height += self.track.kerb_contact(station, lateral)
        left, right = self.limits(station)
        return RoadPoint(
            station, lateral, tx, ty, curvature, height, left, right, valid
        )

    def _peak(self, tyre, load: Array) -> Array:
        relative = np.maximum(load, 0.0) / tyre.reference_load_n
        return (
            self.share
            * self.road.grip
            * tyre.friction_coefficient
            * tyre.reference_load_n
            * relative ** (1 - tyre.load_sensitivity)
        )

    def wing_open(self, station: Array, pedal: Array) -> Array:
        """DRS state for one decision: open in a zone unless braking."""
        if not self.track.drs_zones:
            return np.zeros(len(station), dtype=bool)
        return self.track.in_drs_zone(station) & (pedal >= 0)

    def rates(
        self, state: Array, pedal: Array, height, wing: Array
    ) -> tuple[Array, Forces]:
        """Time derivatives, excluding the prescribed steering slew."""
        p = self.parameters
        drag_area, downforce_area, front_fraction = (
            np.where(wing, getattr(p.aero_open, name), getattr(p.aero_closed, name))
            for name in ("drag_area_m2", "downforce_area_m2", "front_fraction")
        )
        drag_area = drag_area * self.drag
        downforce_area = downforce_area * self.downforce
        g = STANDARD_GRAVITY_M_S2
        heading, u, v, r, steer = state[2:7]
        zx, zy, zxx, zxy, zyy = height[:5]
        c, s = np.cos(heading), np.sin(heading)
        slope, cross = c * zx + s * zy, -s * zx + c * zy
        forward_sq = 1 + slope * slope
        forward = np.sqrt(forward_sq)
        normal = np.sqrt(forward_sq + cross * cross)
        across = normal * forward
        vx = u * c / forward + v * (-s * forward_sq - c * slope * cross) / across
        vy = u * s / forward + v * (c * forward_sq - s * slope * cross) / across
        rate_x, rate_y = zxx * vx + zxy * vy, zxy * vx + zyy * vy
        heading_rate = (
            r * forward_sq - cross * (c * rate_x + s * rate_y) / normal
        ) / normal
        inward = g / normal + (vx * rate_x + vy * rate_y) / normal
        speed_sq = u * u + v * v
        speed = np.sqrt(speed_sq)
        q = 0.5 * self.road.air_density_kg_m3 * speed_sq
        downforce = q * downforce_area
        weight = p.mass_kg * inward
        total = weight + downforce
        gravity_y = -g * cross / across
        kerb_factor = 1.0
        if len(height) > 5:
            push, kerb_factor = kerb_effect(
                height[5:],
                r * u - gravity_y,
                total / p.mass_kg,
                p.cg_height_m,
                self.track.kerb_grip,
            )
            gravity_y = gravity_y + push
        rolling = p.rolling_resistance_coefficient * np.maximum(total, 0.0)
        resist = (rolling + q * drag_area) / speed

        cs, sn = np.cos(steer), np.sin(steer)
        front_v = v + p.front_axle_distance_m * r
        front_u = cs * u + sn * front_v
        front_slip = np.arctan2(sn * u - cs * front_v, front_u)
        rear_slip = np.arctan2(p.rear_axle_distance_m * r - v, u)
        brake = np.minimum(pedal, 0.0) * p.max_brake_force_n
        drive = np.minimum(
            p.max_drive_force_n, p.max_wheel_power_w / np.maximum(u, 1e-9)
        )
        front_request = brake * p.front_brake_fraction
        rear_request = brake - front_request + np.maximum(pedal, 0.0) * drive
        rolling_x = -rolling * u / speed
        front_static = p.static_front_fraction * weight + front_fraction * downforce
        transfer = p.cg_height_m / p.wheelbase_m

        def tyre(spec, load, slip, request):
            peak_y = np.maximum(kerb_factor * self._peak(spec, load), 1e-12)
            peak_x = spec.longitudinal_grip_ratio * peak_y
            fx = np.minimum(peak_x, np.maximum(-peak_x, request))
            pure = peak_y * np.tanh(spec.cornering_stiffness_n_per_rad * slip / peak_y)
            used = np.abs(fx) / peak_x
            available = peak_y * np.sqrt((1 - used) * (1 + used))
            fy = np.minimum(available, np.maximum(-available, pure))
            return fx, fy, peak_x, peak_y

        def solve(front_load):
            front = tyre(p.front_tyre, front_load, front_slip, front_request)
            rear = tyre(p.rear_tyre, total - front_load, rear_slip, rear_request)
            fx = cs * front[0] - sn * front[1] + rear[0]
            return (
                front,
                rear,
                fx,
                front_load - front_static + transfer * (fx + rolling_x),
            )

        # Safeguarded secant iteration on front load, as in contact_forces.
        previous = np.clip(front_static, 0.0, np.maximum(total, 0.0))
        front, rear, fx, previous_residual = solve(previous)
        load = np.clip(previous - previous_residual, 0.0, np.maximum(total, 0.0))
        done = np.abs(previous_residual) <= LOAD_TRANSFER_TOLERANCE_N
        load = np.where(done, previous, load)
        for _ in range(10):
            front, rear, fx, residual = solve(load)
            done = np.abs(residual) <= LOAD_TRANSFER_TOLERANCE_N
            if done.all():
                break
            delta = residual - previous_residual
            step = residual * (load - previous) / np.where(delta == 0, np.inf, delta)
            proposal = np.clip(load - step, 0.0, np.maximum(total, 0.0))
            previous, previous_residual = load, residual
            load = np.where(done, load, proposal)
        valid = done & (load > 0) & (load < total)
        front_fx, front_fy, rear_fx, rear_fy = front[0], front[1], rear[0], rear[1]
        fy = sn * front_fx + cs * front_fy + rear_fy
        # Unresolved cars are rare. The scalar solver decides contact loss there.
        for i in np.flatnonzero(~valid & np.isfinite(total) & (total > 0)):
            factor = float(np.broadcast_to(kerb_factor * self.share, total.shape)[i])
            exact = contact_forces(
                p,
                replace(self.road, grip=self.road.grip * factor),
                AeroForces(0.0, downforce[i], front_fraction[i] * downforce[i]),
                inward[i],
                steer[i],
                front_slip[i],
                rear_slip[i],
                front_request[i],
                rear_request[i],
                rolling_x[i],
            )
            if exact.status == "ok":
                valid[i] = True
                load[i] = exact.front.normal_load_n
                front_fx[i], front_fy[i] = exact.front.fx_n, exact.front.fy_n
                rear_fx[i], rear_fy[i] = exact.rear.fx_n, exact.rear.fy_n
                fx[i], fy[i] = exact.body_fx_n, exact.body_fy_n
        gravity_x = -g * slope / forward
        rates = np.empty_like(state)
        rates[0], rates[1], rates[2] = vx, vy, heading_rate
        rates[3] = (fx - resist * u) / p.mass_kg + gravity_x + r * v
        rates[4] = (fy - resist * v) / p.mass_kg + gravity_y - r * u
        rates[5] = (
            p.front_axle_distance_m * (sn * front_fx + cs * front_fy)
            - p.rear_axle_distance_m * rear_fy
        ) / p.yaw_inertia_kg_m2
        rates[6] = 0.0
        valid &= (u >= MIN_DYNAMIC_SPEED_MPS) & (front_u > 0)
        return rates, Forces(
            np.hypot(front_fx / front[2], front_fy / front[3]),
            np.hypot(rear_fx / rear[2], rear_fy / rear[3]),
            load,
            total - load,
            valid,
        )

    def _rk4(self, state, pedal, point, target, rate, start, h, wing, first=None):
        """One RK4 interval on the exact steering path from ``state``."""
        steer0 = state[6]
        direction = np.sign(target - steer0)
        slew = np.abs(target - steer0) / rate

        def steering(elapsed):
            return np.where(
                elapsed >= slew, target, steer0 + direction * rate * elapsed
            )

        def stage(derivative, delta):
            trial = state + delta * derivative
            trial[6] = steering(start + delta)
            local = self.project(trial[0], trial[1], point.station)
            rates, forces = self.rates(trial, pedal, local.height, wing)
            return trial, local, rates, forces, local.valid & forces.valid

        if first is None:
            first = self.rates(state, pedal, point.height, wing)
        k1, forces = first
        valid = forces.valid.copy()
        _, _, k2, _, ok = stage(k1, h / 2)
        valid &= ok
        _, _, k3, _, ok = stage(k2, h / 2)
        valid &= ok
        _, _, k4, _, ok = stage(k3, h)
        valid &= ok
        end, local, rates, forces, ok = stage((k1 + 2 * k2 + 2 * k3 + k4) / 6, h)
        return end, local, (rates, forces), valid & ok

    def step(self, state, pedal, target, point, wing, dt=PHYSICS_DT_S, first=None):
        """Advance one physics substep. Invalid cars must be discarded by the caller."""
        rate = self.parameters.max_steering_rate_rad_s
        slew = np.abs(target - state[6]) / rate
        h = np.where((slew > 0) & (slew < dt), slew, dt)
        end, local, last, valid = self._rk4(
            state, pedal, point, target, rate, 0.0, h, wing, first
        )
        split = np.flatnonzero(h < dt)
        if len(split):
            part = RoadPoint(
                *(
                    tuple(v[split] for v in value)
                    if type(value) is tuple
                    else value[split]
                    for value in local
                )
            )
            start = (last[0][:, split], Forces(*(v[split] for v in last[1])))
            some = copy(self)
            for name in ("share", "drag", "downforce"):
                if np.ndim(value := getattr(self, name)):
                    setattr(some, name, value[split])
            end2, local2, last2, valid2 = some._rk4(
                end[:, split],
                pedal[split],
                part,
                target[split],
                rate,
                0.0,
                dt - h[split],
                wing[split],
                start,
            )
            end[:, split] = end2
            valid[split] &= valid2
            for whole, piece in zip(local, local2, strict=True):
                if type(whole) is tuple:
                    for a, b in zip(whole, piece, strict=True):
                        a[split] = b
                else:
                    whole[split] = piece
            last[0][:, split] = last2[0]
            for whole, piece in zip(last[1], last2[1], strict=True):
                whole[split] = piece
        return end, local, last, valid


class BatchSpaEnv(VecEnv):
    """SB3 vector environment over ``BatchDynamics`` with automatic resets."""

    def __init__(
        self,
        track: SpaTrack,
        parameters: VehicleParameters,
        road: RoadPlane,
        count: int,
        *,
        plan: RacingPlan | None = None,
        time_limit_s: float = 300.0,
        section_length_m: float | None = None,
        plan_speed_starts: float = 0.0,
    ):
        """``plan_speed_starts`` is the share of resets drawn near the plan state."""
        if plan is None and plan_speed_starts:
            raise ValueError("Plan-speed starts require a racing plan.")
        self.dynamics = BatchDynamics(track, parameters, road)
        self.track, self.parameters, self.plan = track, parameters, plan
        self.time_limit_s = time_limit_s
        self.section_length_m = section_length_m
        self.plan_speed_starts = plan_speed_starts
        # Speeds of the starts that are not near the plan state.
        self.start_speeds = (13.5, 16.5)
        self.rng = np.random.default_rng()
        fields = SPA_OBSERVATION_FIELDS if plan is None else SPA_PLAN_OBSERVATION_FIELDS
        low = np.full(len(fields), -np.finfo(np.float32).max, dtype=np.float32)
        high = -low
        low[[3, 5, 6, 15]] = [-1, -1, -1, 0]
        high[[3, 5, 6, 15]] = 1
        super().__init__(
            count,
            spaces.Box(low, high, dtype=np.float32),
            spaces.Box(-1, 1, shape=(2,), dtype=np.float32),
        )
        self.state = np.zeros((7, count))
        self.start = np.zeros(count)
        self.goal = np.full(count, section_length_m or track.length_m)
        self.progress = np.zeros(count)
        self.steps = np.zeros(count, dtype=np.int64)
        self.elapsed = np.zeros(count)
        self.returns = np.zeros(count)
        # Grip of every car's road relative to ``dynamics.road``. Drivers are not told.
        self.grip = np.ones(count)
        # Grip along the road for all cars at their stations.
        self.grip_at = track.grip_at
        # Speed sum and peak, lateral square sum and peak, axle utilization peaks.
        self.metrics = np.zeros((6, count))
        self.point: RoadPoint | None = None

    @classmethod
    def from_config(cls, config: TrainingConfig) -> "BatchSpaEnv":
        # The scalar factory validates geometry, vehicle, road and plan identity.
        with make_driving_env(config) as env:
            return cls(
                env.track,
                env.parameters,
                env.road,
                config.n_envs,
                plan=env.racing_plan,
                time_limit_s=env.time_limit_s,
                section_length_m=config.section_length_m,
                plan_speed_starts=config.plan_start_fraction,
            )

    def place(
        self, which: Array, station: Array, lateral: Array, heading: Array, speed: Array
    ) -> None:
        """Start episodes at explicit poses, matching the scalar reset options."""
        x, y, tx, ty, *_ = self.dynamics.centerline(station)
        self.state[:, which] = 0.0
        self.state[0, which] = x - ty * lateral
        self.state[1, which] = y + tx * lateral
        self.state[2, which] = np.arctan2(ty, tx) + heading
        self.state[3, which] = speed
        self.start[which] = station
        self.progress[which] = 0.0
        self.steps[which] = 0
        self.elapsed[which] = 0.0
        self.returns[which] = 0.0
        stations = station if self.point is None else self.point.station
        if self.point is not None:
            stations = stations.copy()
            stations[which] = station
        self.point = self.dynamics.project(self.state[0], self.state[1], stations)
        self.metrics[:, which] = 0.0

    def _spawn(self, which: Array) -> None:
        n = len(which)
        rng = self.rng
        station = rng.uniform(0, self.track.length_m, n)
        left, right = self.dynamics.limits(station)
        middle = np.where((right < 0) & (left > 0), 0.0, (left + right) / 2)
        radius = np.minimum(0.75, np.minimum(middle - right, left - middle) / 2)
        lateral = middle + rng.uniform(-1, 1, n) * radius
        heading = rng.uniform(-0.03, 0.03, n)
        speed = rng.uniform(*self.start_speeds, n)
        if self.plan_speed_starts:
            plan = self.plan
            near = rng.random(n) < self.plan_speed_starts
            offset = np.interp(station, plan.station, plan.offset)
            offset = np.clip(offset + rng.normal(0, 0.4, n), right + 1.0, left - 1.0)
            course = np.interp(station, plan.station, plan.heading)
            _, _, tx, ty, *_ = self.dynamics.centerline(station)
            along = course - np.arctan2(ty, tx) + rng.normal(0, 0.01, n)
            target = np.sqrt(np.interp(station, plan.station, plan.speed_squared))
            lateral = np.where(near, offset, lateral)
            heading = np.where(near, along, heading)
            speed = np.where(near, target * rng.uniform(0.75, 0.98, n), speed)
        self.place(which, station, lateral, heading, np.maximum(speed, 10.0))

    def keep(self, cars: Array) -> None:
        """Drop retired cars from a finite rollout without resets."""
        self.num_envs = int(np.count_nonzero(cars))
        for name in (
            "start",
            "goal",
            "progress",
            "steps",
            "elapsed",
            "returns",
            "grip",
        ):
            setattr(self, name, getattr(self, name)[cars])
        self.state, self.metrics = self.state[:, cars], self.metrics[:, cars]
        self.point = RoadPoint(
            *(
                tuple(v[cars] for v in value) if type(value) is tuple else value[cars]
                for value in self.point
            )
        )

    def reset(self) -> Array:
        if self._seeds[0] is not None:
            self.rng = np.random.default_rng(self._seeds[0])
            self._reset_seeds()
        self.point = None
        self._spawn(np.arange(self.num_envs))
        return self.observe()

    def observe(self) -> Array:
        state, point = self.state, self.point
        s, dyn = point.station, self.dynamics
        half = (point.left_limit - point.right_limit) / 2
        error = state[2] - np.arctan2(point.tangent_y, point.tangent_x)

        def curvature(distance):
            return dyn.centerline(s + distance)[4] / 0.02

        columns = [
            state[3] / 80,
            state[4] / 20,
            state[5] / 2,
            state[6] / self.parameters.max_steering_angle_rad,
            point.lateral / half,
            np.sin(error),
            np.cos(error),
            (point.left_limit - point.lateral) / half,
            (point.lateral - point.right_limit) / half,
            *(curvature(d) for d in LOOKAHEAD_M),
            self.progress / self.goal,
            1 - self.elapsed / self.time_limit_s,
            *(curvature(d) for d in SPA_CURVATURE_LOOKAHEAD_M),
        ]
        for distance in SPA_SURFACE_LOOKAHEAD_M:
            *_, bent, metric, metric_rate, c, t = dyn.centerline(s + distance)
            z1, z2 = dyn._elevation(c, t)
            grade = z1 / metric
            bend = (z2 - grade * metric_rate) / metric**2
            if dyn.banked:
                bank = dyn._crossfall(s + distance)[0]
                bend = (bend - bank * bent) / np.sqrt(1 + grade**2 + bank**2)
                bend = bend / (1 + grade**2)
            else:
                bank, bend = np.zeros_like(s), bend / (1 + grade**2) ** 1.5
            row = (grade, bend, bank, *dyn.limits(s + distance))
            columns += [v / k for v, k in zip(row, SPA_PREVIEW_SCALES, strict=True)]
        if self.plan is not None:
            columns += self._plan_columns(s)
        return np.stack(columns, axis=1).astype(np.float32)

    def _plan_columns(self, s: Array) -> list[Array]:
        plan, point, state = self.plan, self.point, self.state
        station = np.mod(s, plan.period)
        offset = np.interp(station, plan.station, plan.offset)
        heading = np.interp(station, plan.station, plan.heading)
        c, sn = np.cos(state[2]), np.sin(state[2])
        zx, zy, *_ = point.height
        slope, cross = c * zx + sn * zy, -sn * zx + c * zy
        fsq = 1 + slope * slope
        f = np.sqrt(fsq)
        across = f * np.sqrt(fsq + cross * cross)
        vx = state[3] * c / f + state[4] * (-sn * fsq - c * slope * cross) / across
        vy = state[3] * sn / f + state[4] * (c * fsq - sn * slope * cross) / across
        target = np.sqrt(np.interp(station, plan.station, plan.speed_squared))
        along = np.cos(heading) * vx + np.sin(heading) * vy
        segment = np.searchsorted(plan.station, station, side="right") - 1
        frame_heading = np.arctan2(point.tangent_y, point.tangent_x)
        columns = [
            offset / 6,
            (point.lateral - offset) * np.cos(heading - frame_heading) / 6,
            np.sin(state[2] - heading),
            np.cos(state[2] - heading),
            np.interp(station, plan.station, plan.curvature) / 0.02,
            target / 80,
            (target - along) / 80,
            plan.segment_acceleration[segment] / 15,
            (point.left_limit - offset) / 6,
            (offset - point.right_limit) / 6,
        ]
        for distance in SPA_PLAN_LOOKAHEAD_M:
            ahead = np.mod(station + distance, plan.period)
            future = np.interp(ahead, plan.station, plan.offset)
            delta = np.interp(ahead, plan.station, plan.heading) - heading
            left, right = self.dynamics.limits(ahead)
            columns += [
                (future - offset) / 6,
                np.sin(delta),
                np.cos(delta),
                np.interp(ahead, plan.station, plan.curvature) / 0.02,
                np.sqrt(np.interp(ahead, plan.station, plan.speed_squared)) / 80,
                (left - future) / 6,
                (future - right) / 6,
            ]
        return columns

    def world(self) -> BatchDynamics:
        """The true physics of every car during the next decision."""
        return self.dynamics.with_share(self.grip * self.grip_at(self.point.station))

    def advance(self, actions: Array) -> tuple[Array, Array, Array]:
        """Apply one 50 ms decision without resets. Return reward, outcome and finish time."""
        action = np.asarray(actions, dtype=np.float64).T
        target = action[0] * self.parameters.max_steering_angle_rad
        pedal = action[1]
        world = self.world()
        wing = world.wing_open(self.point.station, pedal)
        outcome = np.zeros(self.num_envs, dtype=np.int64)
        finish = np.full(self.num_envs, np.nan)
        begin = self.progress.copy()
        elapsed = np.zeros(self.num_envs)
        self.peak_front = np.zeros(self.num_envs)
        self.peak_rear = np.zeros(self.num_envs)
        first = None
        with np.errstate(all="ignore"):
            for _ in range(SUBSTEPS):
                live = outcome == RUNNING
                end, point, last, valid = world.step(
                    self.state, pedal, target, self.point, wing, first=first
                )
                failed = live & ~(valid & np.isfinite(end).all(axis=0))
                outcome[failed] = DOMAIN
                moved = live & ~failed
                self._accept(moved, end, point)
                first = last if moved.all() else None
                self.peak_front = np.fmax(
                    self.peak_front, np.where(moved, last[1][0], 0)
                )
                self.peak_rear = np.fmax(self.peak_rear, np.where(moved, last[1][1], 0))
                before = elapsed.copy()
                elapsed[moved] += PHYSICS_DT_S
                off = moved & (self.point.clearance < 0)
                outcome[off] = OFF_TRACK
                moved &= ~off
                progress = self.point.station - self.start
                outcome[moved & (progress <= -self.goal)] = WRONG_WAY
                won = moved & (progress >= self.goal)
                if won.any():
                    fraction = (self.goal - self.progress) / (progress - self.progress)
                    finish[won] = (before + fraction * PHYSICS_DT_S)[won]
                    finish[won] += self.elapsed[won]
                    outcome[won] = np.where(
                        self.goal[won] < self.track.length_m, SECTION, LAP
                    )
                self.progress = np.where(
                    moved, np.minimum(progress, self.goal), self.progress
                )
                if (outcome != RUNNING).all():
                    break
        self.steps += 1
        self.elapsed += elapsed
        out_of_time = self.steps * CONTROL_DT_S >= self.time_limit_s - 1e-9
        outcome[(outcome == RUNNING) & out_of_time] = TIMEOUT
        success = (outcome == SECTION) | (outcome == LAP)
        failure = (outcome != RUNNING) & ~success & (outcome != TIMEOUT)
        reward = (
            0.1 * (self.progress - begin)
            - 0.5 * elapsed
            + 5.0 * success
            - 5.0 * failure
        )
        self.returns += reward
        speed, lateral = self.state[3], np.abs(self.point.lateral)
        self.metrics[0] += speed
        self.metrics[2] += lateral**2
        for row, value in (
            (1, speed),
            (3, lateral),
            (4, self.peak_front),
            (5, self.peak_rear),
        ):
            np.maximum(self.metrics[row], value, out=self.metrics[row])
        return reward, outcome, finish

    def _accept(self, moved: Array, end: Array, point: RoadPoint) -> None:
        if moved.all():
            self.state, self.point = end, point
            return
        self.state = np.where(moved, end, self.state)
        self.point = merge(moved, point, self.point)

    def step_async(self, actions: Array) -> None:
        self._actions = np.clip(actions, -1.0, 1.0)

    def step_wait(self):
        reward, outcome, finish = self.advance(self._actions)
        observation = self.observe()
        done = outcome != RUNNING
        infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        ended = np.flatnonzero(done)
        if len(ended):
            for i in ended:
                infos[i] = {
                    "terminal_observation": observation[i],
                    "TimeLimit.truncated": bool(outcome[i] == TIMEOUT),
                    "outcome": OUTCOMES[outcome[i]],
                    "finish_time_s": None if np.isnan(finish[i]) else float(finish[i]),
                    "episode": {
                        "r": float(self.returns[i]),
                        "l": int(self.steps[i]),
                        "outcome": OUTCOMES[outcome[i]],
                        "lap_time_s": float(finish[i]) if outcome[i] == LAP else None,
                        "progress_fraction": float(self.progress[i] / self.goal[i]),
                        "low_speed_exit": bool(
                            outcome[i] == DOMAIN
                            and self.state[3, i] < MIN_DYNAMIC_SPEED_MPS + 1
                        ),
                        "mean_speed_mps": float(self.metrics[0, i] / self.steps[i]),
                        "max_speed_mps": float(self.metrics[1, i]),
                        "rms_lateral_m": float(
                            np.sqrt(self.metrics[2, i] / self.steps[i])
                        ),
                        "max_abs_lateral_m": float(self.metrics[3, i]),
                        "peak_front_utilization": float(self.metrics[4, i]),
                        "peak_rear_utilization": float(self.metrics[5, i]),
                    },
                }
            self._spawn(ended)
            observation = observation.copy()
            observation[ended] = self.observe()[ended]
        return observation, reward.astype(np.float32), done, infos

    def close(self) -> None:
        pass

    def get_attr(self, attr_name: str, indices=None) -> list[Any]:
        value = getattr(self, attr_name)
        return [value for _ in self._get_indices(indices)]

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        setattr(self, attr_name, value)

    def env_method(self, method_name: str, *args, indices=None, **kwargs) -> list[Any]:
        raise NotImplementedError("Cars in a batch share one simulator.")

    def env_is_wrapped(self, wrapper_class, indices: Sequence[int] | None = None):
        return [False for _ in self._get_indices(indices)]
