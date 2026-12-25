"""Track a racing plan near peak tyre force with gains from the simulator itself.

At every station and at several fractions of planned speed the controller solves
the vehicle's cornering trim, linearizes one 50 ms simulator step around it and
solves a periodic Riccati recursion for steering. Pedal demand follows the plan
within the tyre force left over by cornering. All methods accept arrays of cars.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d

from formularl.batch_env import BatchDynamics, RoadPoint
from formularl.driving_env import SUBSTEPS
from formularl.spa_racing_line import LineSamples
from formularl.spa_racing_plan import RacingPlan
from formularl.spa_speed_profile import track_envelope
from formularl.vehicle_dynamics import MIN_DYNAMIC_SPEED_MPS

Array = np.ndarray
# Planned-speed fractions at which trims and gains are tabulated.
LEVELS = np.array([0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0])
GRID_SPACING_M = 4.0
# Trims are differentiated along the lap over the car's yaw response distance.
SMOOTHING_M = 10.0
MIN_TRIM_SPEED_MPS = MIN_DYNAMIC_SPEED_MPS + 1.0
# Errors tolerated by the regulator: line offset (m), heading (rad), lateral
# velocity (m/s), yaw rate (rad/s), steering (rad) and steering command (rad).
STATE_SCALE = np.array([0.5, 0.05, 1.5, 0.3, 0.2])
COMMAND_SCALE = 0.03
RICCATI_STEPS = 160
# Front slip limit, in units of peak force over stiffness. tanh(2.3) is 0.98.
PEAK_SLIP = 2.3
TRIM_STEPS = 20
# Share of peak force at which the starting slip angles of a trim are cut off.
FIRST_TRIM_USE = 0.97
# Slow down when the drift predicted this far ahead takes these shares of the room
# between the planned line and the nearest edge: none at the first, all at the second.
DRIFT_PREVIEW_S = 0.5
DRIFT_SHARES = (0.4, 0.8)
LIFT_MPS2 = 12.0
# Slowing down stops helping well below the planned speed.
LIFT_SPEEDS = (0.6, 0.8)
# A car too fast for its corner cannot hold the line with cornering force alone. From
# this overspeed on, a growing share of tyre force brakes, up to a largest share.
SPLIT_FROM, SPLIT_GAIN, SPLIT_MOST = 0.03, 4.0, 0.8
CHUNK = 2048


def _wrap(angle: Array) -> Array:
    return np.arctan2(np.sin(angle), np.cos(angle))


def road_point(info: dict[str, Any], track) -> RoadPoint:
    """One public transition of ``FormulaDrivingEnv`` as a batch of one car."""
    frame = info["surface"].frame
    return RoadPoint(
        *(
            np.array([value])
            for value in (
                info["station_m"],
                info["lateral_m"],
                frame.tangent_x,
                frame.tangent_y,
                frame.curvature_inv_m,
            )
        ),
        tuple(
            np.array([v])
            for v in (
                *info["surface"].height_derivatives,
                *track.kerb_at(frame, info["lateral_m"]),
            )
        ),
        np.array([frame.left_limit_m]),
        np.array([frame.right_limit_m]),
        np.array([True]),
    )


class LimitController:
    def __init__(
        self,
        dynamics: BatchDynamics,
        plan: RacingPlan,
        *,
        tyre_fraction: float | None = None,
        speed_gain: float = 3.0,
        speed_preview_s: float = 0.05,
        state_scale: Array = STATE_SCALE,
        command_scale: float = COMMAND_SCALE,
    ):
        """``tyre_fraction`` caps combined pedal and cornering force on each axle."""
        planned = plan.metadata["context"]["expert_limits"]["tyre_capacity_fraction"]
        self.dynamics, self.plan = dynamics, plan
        self.fraction = (
            min(0.99, planned + 0.03) if tyre_fraction is None else tyre_fraction
        )
        self.state_scale, self.command_scale = np.asarray(state_scale), command_scale
        self.speed_gain, self.speed_preview_s = speed_gain, speed_preview_s
        count = int(np.ceil(plan.period / GRID_SPACING_M))
        self.spacing = plan.period / count
        self.station = np.arange(count) * self.spacing
        self._build()

    # Offline construction -------------------------------------------------

    def _line(self, station: Array):
        plan = self.plan
        s = np.mod(station, plan.period)
        return (
            np.interp(s, plan.station, plan.offset),
            np.interp(s, plan.station, plan.heading),
            np.interp(s, plan.station, plan.curvature),
        )

    def _pose(self, station: Array):
        offset, heading, _ = self._line(station)
        x, y, tx, ty, *_ = self.dynamics.centerline(station)
        return x - ty * offset, y + tx * offset, heading

    def _build(self) -> None:
        dyn = self.dynamics
        n, m = len(self.station), len(LEVELS)
        station = np.repeat(self.station, m)
        planned = np.sqrt(
            np.interp(station, self.plan.station, self.plan.speed_squared)
        )
        speed = np.maximum(planned * np.tile(LEVELS, n), MIN_TRIM_SPEED_MPS)
        x, y, heading = self._pose(station)
        curvature = self._line(station)[2]
        point = dyn.project(x, y, station)
        self.room = self._room(
            planned[::m], point.left_limit[::m], point.right_limit[::m]
        )
        segment = np.searchsorted(self.plan.station, station, side="right") - 1
        acceleration = np.where(
            np.tile(LEVELS, n) >= 1.0,
            self.plan.segment_acceleration[segment],
            self._available(station, speed, point, heading, curvature),
        )

        def along(values):
            """Time rate of a tabulated quantity for a car following the line."""
            table = gaussian_filter1d(
                values.reshape(n, m), SMOOTHING_M / self.spacing, axis=0, mode="wrap"
            )
            slope = (np.roll(table, -1, 0) - np.roll(table, 1, 0)) / (2 * self.spacing)
            return slope.ravel() * speed

        # Trims are lateral velocity, heading offset, steer and pedal.
        slip_rate = np.zeros(n * m)
        for _ in range(3):
            yaw = speed * curvature - slip_rate
            motion = x, y, heading, speed, yaw, along(yaw), acceleration, point
            trim = self._trim(self._first_trim(*motion), *motion)
            slip_rate = along(np.arcsin(np.clip(trim[0] / speed, -0.5, 0.5)))
        yaw = speed * curvature - slip_rate
        self.trim = np.stack((trim[1], trim[0], yaw, trim[2]), axis=-1).reshape(n, m, 4)
        self._regulator(station, speed, trim[3])

    def _room(self, speed, left, right) -> Array:
        """Least distance from the line to the left and right edge in the next second."""
        offset = self._line(self.station)[0]
        now = np.column_stack((left - offset, offset - right))
        reach = np.ceil(speed / self.spacing).astype(int)
        least = now.copy()
        for ahead in range(1, reach.max() + 1):
            inside = (ahead <= reach)[:, None]
            least = np.where(inside, np.minimum(least, np.roll(now, -ahead, 0)), least)
        return least

    def _drift_risk(self, state, point) -> Array:
        """How urgently a car leaving the line must slow down to stay on the road."""
        offset, heading, _ = self._line(point.station)
        course = state[2] + np.arctan2(state[4], state[3])
        rate = np.hypot(state[3], state[4]) * np.sin(_wrap(course - heading))
        error = point.lateral - offset
        drift = error + DRIFT_PREVIEW_S * rate
        index = np.mod(point.station, self.plan.period) / self.spacing
        room = self.room[np.minimum(index.astype(int), len(self.station) - 1)]
        room = np.maximum(np.where(drift > 0, room[:, 0], room[:, 1]), 0.1)
        low, high = DRIFT_SHARES
        share = np.clip((np.abs(drift) / room - low) / (high - low), 0, 1)
        # A car already returning to its line needs grip for that, not braking.
        return np.where(error * rate > 0, share, 0.0)

    def _available(self, station, speed, point, heading, curvature) -> Array:
        """Largest planned acceleration that keeps both axles within the budget."""
        zx, zy, zxx, zxy, zyy = point.height[:5]
        c, s = np.cos(heading), np.sin(heading)
        slope, cross = c * zx + s * zy, -s * zx + c * zy
        forward, normal = np.sqrt(1 + slope**2), np.sqrt(1 + slope**2 + cross**2)
        zeros = np.zeros_like(speed)
        bend = (zxx * c * c + 2 * zxy * c * s + zyy * s * s) / normal / forward**2
        line = LineSamples(
            station,
            point.lateral,
            zeros,
            np.column_stack((c / forward, s / forward, slope / forward)),
            np.column_stack((zeros, zeros, cross / normal / forward)),
            np.column_stack((zeros, zeros, 1 / normal)),
            zeros,
            zeros,
            curvature,
            bend,
        )
        envelope = track_envelope(self.dynamics.track)(
            line, speed**2, self.dynamics.parameters, self.dynamics.road
        )
        low, high = np.zeros_like(speed), np.full_like(speed, 40.0)
        for _ in range(14):
            middle = (low + high) / 2
            front, rear, _, demand = envelope.evaluate(middle)
            good = (np.maximum(front, rear) <= self.fraction - 0.03) & (
                demand <= envelope.drive
            )
            low, high = np.where(good, middle, low), np.where(good, high, middle)
        return low

    def _first_trim(
        self, x, y, heading, speed, yaw, yaw_rate, acceleration, point
    ) -> Array:
        """Trim from inverted tyre curves, close enough for Newton to converge.

        Started without slip, the solve stalls at the kink of the force ellipse or
        ends at full lock. In hairpins that left most stations without a trim.
        """
        p, dyn = self.dynamics.parameters, self.dynamics
        zero = np.zeros_like(speed)
        straight = np.stack((x, y, heading, speed, zero, zero, zero))
        wing = dyn.wing_open(point.station, acceleration)
        coast, _ = dyn.rates(straight, zero, point.height, wing)
        demand = p.mass_kg * (acceleration - coast[3])
        drive = np.minimum(p.max_drive_force_n, p.max_wheel_power_w / speed)
        side = self._line(np.repeat(self.station, len(LEVELS)))[2] * speed**2
        lateral = p.mass_kg * (side - coast[4])
        moment = p.yaw_inertia_kg_m2 * yaw_rate / p.wheelbase_m
        share = p.static_front_fraction
        forces = share * lateral + moment, (1 - share) * lateral - moment
        drag = 0.0
        for _ in range(3):
            force = demand + drag
            pedal = np.where(force > 0, force / drive, force / p.max_brake_force_n)
            pedal = np.clip(pedal, -1, 1)
            _, axles = dyn.rates(straight, pedal, point.height, wing)
            slips = []
            for tyre, load, needed in (
                (p.front_tyre, axles.front_load, forces[0]),
                (p.rear_tyre, axles.rear_load, forces[1]),
            ):
                peak = np.maximum(dyn._peak(tyre, load), 1.0)
                used = np.clip(needed / peak, -FIRST_TRIM_USE, FIRST_TRIM_USE)
                slips.append(
                    peak * np.arctanh(used) / tyre.cornering_stiffness_n_per_rad
                )
            drag = sum(np.abs(f * np.sin(a)) for f, a in zip(forces, slips))
        v = p.rear_axle_distance_m * yaw - speed * np.tan(slips[1])
        v = np.clip(v, -0.3 * speed, 0.3 * speed)
        u = np.sqrt(speed**2 - v**2)
        steer = np.arctan2(v + p.front_axle_distance_m * yaw, u) + slips[0]
        return np.stack((v, -np.arcsin(v / speed), np.clip(steer, -0.34, 0.34), pedal))

    def _trim(
        self, z, x, y, heading, speed, yaw, yaw_rate, acceleration, point
    ) -> Array:
        """Newton solve for motion along the line at the requested accelerations."""
        # Fixed within one solve, so the residual stays continuous in the pedal.
        wing = self.dynamics.wing_open(point.station, z[3])
        side = self._line(np.repeat(self.station, len(LEVELS)))[2] * speed**2

        def residual(z):
            v = np.clip(z[0], -0.4 * speed, 0.4 * speed)
            u = np.sqrt(speed**2 - v**2)
            state = np.stack((x, y, heading + z[1], u, v, yaw, z[2]))
            rates, _ = self.dynamics.rates(state, z[3], point.height, wing)
            return np.stack(
                (
                    100 * _wrap(np.arctan2(rates[1], rates[0]) - heading),
                    (u * rates[4] - v * rates[3]) / speed + yaw * speed - side,
                    (u * rates[3] + v * rates[4]) / speed - acceleration,
                    rates[5] - yaw_rate,
                )
            )

        def bounded(z):
            return np.stack(
                (z[0], z[1], np.clip(z[2], -0.34, 0.34), np.clip(z[3], -1, 1))
            )

        # The force ellipse has a kink that full steps jump across, so each car
        # shortens its own step until the residual falls.
        limit = np.array([1.0, 0.05, 0.05, 0.3])[:, None]
        base = residual(z)
        for _ in range(TRIM_STEPS):
            jacobian = np.empty((len(speed), 4, 4))
            for i, h in enumerate((1e-4, 1e-6, 1e-6, 1e-6)):
                moved = z.copy()
                moved[i] += h
                jacobian[:, :, i] = ((residual(moved) - base) / h).T
            # Levenberg damping covers cars whose tyres are already saturated.
            transposed = np.swapaxes(jacobian, 1, 2)
            normal = transposed @ jacobian + 1e-3 * np.eye(4)
            step = np.linalg.solve(normal, transposed @ base.T[..., None])[..., 0].T
            step = np.clip(step, -limit, limit)
            size, merit = np.ones(len(speed)), (base**2).sum(axis=0)
            for _ in range(7):
                trial = bounded(z - size * step)
                after = residual(trial)
                worse = (after**2).sum(axis=0) >= merit
                if not worse.any():
                    break
                size[worse] /= 2
            z = np.where(worse, z, trial)
            base = np.where(worse, base, after)
        self.trim_residual = np.abs(base).max(axis=0)
        return z

    def _regulator(self, station, speed, pedal) -> None:
        """Periodic LQR on the 50 ms map from line-relative errors to errors."""
        n, m = len(self.station), len(LEVELS)
        size = n * m
        trim = self.trim.reshape(size, 4)
        level = np.tile(np.arange(m, dtype=float), n)
        steps = np.array([0.02, 0.002, 0.05, 0.01, 0.005, 0.005])
        after = np.empty((size, 7, 5))
        arrival = np.empty(size)
        for column in range(7):
            error = np.zeros((size, 6))
            if column < 6:
                error[:, column] = steps[column]
            for start in range(0, size, CHUNK):
                part = slice(start, start + CHUNK)
                after[part, column], reached = self._one_step(
                    station[part],
                    speed[part],
                    trim[part],
                    pedal[part],
                    level[part],
                    error[part],
                )
                if column == 6:
                    arrival[part] = reached
        affine = after[:, 6]
        maps = np.swapaxes((after[:, :6] - affine[:, None]) / steps[:, None], 1, 2)
        a, b = maps[:, :, :5], maps[:, :, 5:]
        q = np.diag(self.state_scale**-2.0)
        r = self.command_scale**-2.0
        cost, linear = np.broadcast_to(q, (size, 5, 5)).copy(), np.zeros((size, 5))
        index = np.mod(arrival, self.plan.period) / self.spacing
        low = index.astype(int) % n
        high, weight = (low + 1) % n, index - np.floor(index)
        lane = np.tile(np.arange(m), n)
        low, high = low * m + lane, high * m + lane
        weight3 = weight[:, None, None]
        for _ in range(RICCATI_STEPS):
            following = (1 - weight3) * cost[low] + weight3 * cost[high]
            slope = (1 - weight3[..., 0]) * linear[low] + weight3[..., 0] * linear[high]
            slope = slope + (following @ affine[..., None])[..., 0]
            bp = np.swapaxes(b, 1, 2) @ following
            curvature = r + (bp @ b)[:, 0, 0]
            gain = (bp @ a)[:, 0] / curvature[:, None]
            bias = (b[:, :, 0] * slope).sum(axis=1) / curvature
            closed = a - b @ gain[:, None]
            linear = (np.swapaxes(closed, 1, 2) @ slope[..., None])[..., 0]
            cost = q + np.swapaxes(a, 1, 2) @ following @ closed
            cost = (cost + np.swapaxes(cost, 1, 2)) / 2
        # Columns: trim (heading offset, v, yaw, steering), command bias, gains.
        self.table = np.concatenate(
            (self.trim, (trim[:, 3] - bias).reshape(n, m, 1), gain.reshape(n, m, 5)),
            axis=2,
        )

    def _one_step(self, station, speed, trim, pedal, level, error):
        """Simulate one decision from an offset trim and measure the new error."""
        dyn = self.dynamics
        x, y, heading = self._pose(station)
        x = x - np.sin(heading) * error[:, 0]
        y = y + np.cos(heading) * error[:, 0]
        v = trim[:, 1] + error[:, 2]
        u = np.sqrt(np.maximum(speed**2 - trim[:, 1] ** 2, 1.0))
        state = np.stack(
            (
                x,
                y,
                heading + trim[:, 0] + error[:, 1],
                u,
                v,
                trim[:, 2] + error[:, 3],
                trim[:, 3] + error[:, 4],
            )
        )
        point = dyn.project(x, y, station)
        begin = point.station
        wing = dyn.wing_open(begin, pedal)
        first = None
        for _ in range(SUBSTEPS):
            state, point, first, _ = dyn.step(
                state, pedal, trim[:, 3] + error[:, 5], point, wing, first=first
            )
        reference = self._lookup(self.trim, point.station, level)
        result = self._errors(state, point, reference)
        return result, station + (point.station - begin)

    # Online law -----------------------------------------------------------

    def _target(self, station: Array) -> tuple[Array, Array]:
        """Planned speed and acceleration."""
        plan = self.plan
        s = np.mod(station, plan.period)
        segment = np.searchsorted(plan.station, s, side="right") - 1
        return (
            np.sqrt(np.interp(s, plan.station, plan.speed_squared)),
            plan.segment_acceleration[segment],
        )

    def _gains(self, station: Array, level: Array) -> Array:
        return self._lookup(self.table, station, level)

    def _lookup(self, table: Array, station: Array, level: Array) -> Array:
        index = np.mod(station, self.plan.period) / self.spacing
        low = np.minimum(index.astype(int), len(self.station) - 1)
        ws = (index - low)[:, None]
        high = (low + 1) % len(self.station)
        level = np.clip(level, 0, len(LEVELS) - 1)
        bottom = np.minimum(level.astype(int), len(LEVELS) - 2)
        wl = (level - bottom)[:, None]
        return (1 - ws) * (
            (1 - wl) * table[low, bottom] + wl * table[low, bottom + 1]
        ) + ws * ((1 - wl) * table[high, bottom] + wl * table[high, bottom + 1])

    def _errors(self, state: Array, point: RoadPoint, reference: Array) -> Array:
        offset, heading, _ = self._line(point.station)
        frame = np.arctan2(point.tangent_y, point.tangent_x)
        return np.column_stack(
            (
                (point.lateral - offset) * np.cos(heading - frame),
                _wrap(state[2] - heading - reference[:, 0]),
                state[4] - reference[:, 1],
                state[5] - reference[:, 2],
                state[6] - reference[:, 3],
            )
        )

    def act(self, state: Array, point: RoadPoint) -> NDArray[np.float32]:
        """Normalized steering and signed pedal for every car."""
        p, station = self.dynamics.parameters, point.station
        speed = np.hypot(state[3], state[4])
        planned = self._target(station)[0]
        level = np.interp(speed / planned, LEVELS, np.arange(len(LEVELS)))
        row = self._gains(station, level)
        error = self._errors(state, point, row)
        # Saturate the offset term so a distant line is approached at an angle
        # the tyres can hold instead of with full lock.
        error[:, 0] = 1.5 * np.tanh(error[:, 0] / 1.5)
        steering = row[:, 4] - (row[:, 5:] * error).sum(axis=1)
        split = np.clip(
            SPLIT_GAIN * (speed / planned - 1 - SPLIT_FROM), 0.0, SPLIT_MOST
        )
        steering = self._within_peak(state, point, steering, split)
        steering = np.clip(
            steering, -p.max_steering_angle_rad, p.max_steering_angle_rad
        )
        pedal = self._pedal(state, point, speed, steering, split)
        return np.column_stack((steering / p.max_steering_angle_rad, pedal)).astype(
            np.float32
        )

    def _within_peak(self, state, point, steering, split) -> Array:
        """Limit front slip to the angle beyond which the tyre gives no more force.

        ``split`` is the share of tyre force that brakes and is missing for cornering.
        """
        p, dyn = self.dynamics.parameters, self.dynamics
        free = np.zeros_like(state[3])
        wing = dyn.wing_open(point.station, free)
        _, forces = dyn.rates(state, free, point.height, wing)
        travel = np.arctan2(state[4] + p.front_axle_distance_m * state[5], state[3])
        peak = dyn._peak(p.front_tyre, forces.front_load)
        most = np.arctanh(np.tanh(PEAK_SLIP) * np.sqrt(1 - split**2))
        slip = most * peak / p.front_tyre.cornering_stiffness_n_per_rad
        return np.clip(steering, travel - slip, travel + slip)

    def _pedal(self, state, point, speed, steering, split) -> Array:
        p, dyn = self.dynamics.parameters, self.dynamics
        target, planned = self._target(point.station + speed * self.speed_preview_s)
        acceleration = planned + self.speed_gain * (target - speed)
        low, high = LIFT_SPEEDS
        risk = self._drift_risk(state, point) * np.clip(
            (speed / target - low) / (high - low), 0, 1
        )
        acceleration = np.minimum(
            acceleration, (1 - risk) * acceleration - risk * LIFT_MPS2
        )

        # Coasting forces at the present state give the speed-hold demand.
        free = np.zeros_like(speed)
        wing = dyn.wing_open(point.station, free)
        while True:
            rates, forces = dyn.rates(state, free, point.height, wing)
            coast = (state[3] * rates[3] + state[4] * rates[4]) / speed
            demand = p.mass_kg * (acceleration - coast)
            closing = wing & (demand < 0)
            if not closing.any():
                break
            # Braking closes the wing, so budget with the loads that follow.
            wing = wing & ~closing
        drive = np.minimum(p.max_drive_force_n, p.max_wheel_power_w / speed)
        # Cornering has priority over the pedal. Its force follows from the present
        # slip, stored as the linear force the tyre would give without saturation.
        axles = [
            (tyre, dyn._peak(tyre, load) * np.arctanh(np.minimum(used, 1 - 1e-9)))
            for tyre, load, used in (
                (p.front_tyre, forces.front_load, forces.front_utilization),
                (p.rear_tyre, forces.rear_load, forces.rear_utilization),
            )
        ]
        total = forces.front_load + forces.rear_load
        share = p.front_brake_fraction
        force = demand
        for _ in range(3):
            # Budget with the axle loads that this pedal force itself creates.
            shift = p.cg_height_m / p.wheelbase_m * force
            front = np.clip(forces.front_load - shift, 0.0, total)
            spare, whole = [], []
            for (tyre, linear), load in zip(axles, (front, total - front)):
                peak = np.maximum(dyn._peak(tyre, load), 1e-9)
                used = np.tanh(linear / peak)
                whole.append(tyre.longitudinal_grip_ratio * peak)
                spare.append(
                    whole[-1] * np.sqrt(np.maximum(self.fraction**2 - used**2, 0))
                )
            spare = [np.maximum(a, split * b) for a, b in zip(spare, whole)]
            braking = np.minimum(spare[0] / share, spare[1] / (1 - share))
            force = np.clip(demand, -braking, np.minimum(spare[1], drive))
        return np.clip(
            np.where(force > 0, force / drive, force / p.max_brake_force_n), -1.0, 1.0
        )

    def action(self, info: dict[str, Any]) -> NDArray[np.float32]:
        """Act on one public transition of ``FormulaDrivingEnv``."""
        point = road_point(info, self.dynamics.track)
        return self.act(np.array(info["state"], dtype=float)[:, None], point)[0]
