"""Drive with the grip that the car shows instead of the grip that was planned.

The driver keeps the racing line of a certified plan and a library of speed profiles
for that line, one per road grip, each with its own ``LimitController``. After every
decision it compares the measured change of speed, side slip and yaw rate with what
the vehicle model predicts at each grip. A Bayes filter turns this into a belief over
grip levels that expects sudden changes, and remembers it for every stretch of the lap.
It never sees the true grip.

Braking points follow from the grip believed ahead. A car that is too fast or drifting
out also looks ahead. It simulates its own driving, and if that leaves the road it
compares openings with other steering and braking.

A learned policy can take the place of the controller. It reads target speeds from its
observation, so it drives for the believed grip when those speeds are replaced. The
controller takes over while a car is too fast or drifting out.
"""

import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from itertools import repeat
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from formularl.batch_env import BatchDynamics, RoadPoint
from formularl.driving_env import (
    CONTROL_DT_S,
    PHYSICS_DT_S,
    SPA_PLAN_LOOKAHEAD_M,
    SPA_PLAN_OBSERVATION_FIELDS,
)
from formularl.limit_controller import LimitController, road_point
from formularl.spa_controller import MIN_PLAN_SPEED_MPS
from formularl.spa_minimum_time import envelope_limits
from formularl.spa_racing_line import Footprint, StationGrid, station_count
from formularl.spa_racing_plan import RacingPlan
from formularl.spa_speed_profile import (
    BLOCK_SAMPLES,
    resample_profile,
    solve_profile,
    track_envelope,
)
from formularl.vehicle_forces import VehicleParameters

Array = np.ndarray
# Grip of the library, as a share of the planned grip. The plan is the fastest entry,
# so the driver slows down on a poor road and never exceeds its certified plan.
SHARES = np.array([0.64, 0.70, 0.76, 0.82, 0.88, 0.94, 1.0])
# Raise when the profile solver or the controller gains change.
LIBRARY_VERSION = 3
CACHE = Path(__file__).resolve().parents[1] / "cache/adaptive"
PROFILE_SPACING_M = 2.0
SPEED_STEP_MPS = 0.5

# Grip levels that the belief tells apart.
LEVELS = np.linspace(SHARES[0], SHARES[-1], 19)
# Assumed error of one 50 ms prediction of forward speed, side slip speed and yaw rate.
PREDICTION_ERROR = np.array([0.1, 0.1, 0.03])
SEE_SUBSTEPS = 2
# Tyres softer than modelled look like poor grip below the limit, so the cornering
# stiffness is estimated along with it. Shares of the modelled stiffness that are
# simulated, the finer levels of the belief and how far off it is expected to be.
STIFFNESS = np.array([0.7, 0.9, 1.1])
STIFF_LEVELS = np.linspace(STIFFNESS[0], STIFFNESS[-1], 9)
STIFF_DEVIATION = 0.1
# Drift of the predicted state in one decision that the state filter allows for: x, y
# (m), heading (rad), u, v (m/s), yaw rate (rad/s) and steering (rad).
STATE_DRIFT = np.array([0.02, 0.02, 0.002, 0.05, 0.05, 0.015, 0.001])
# Mean length of road with one grip, and of the stretches that are remembered.
PATCH_M, STRETCH_M = 250.0, 20.0
# Before driving, what is assumed about the road counts as much as this distance of
# experience. Of that, the doubted share is spread over all levels of grip.
EXPERIENCE_M, DOUBT = 400.0, 0.9
# How far the memory of the last lap outweighs what the present road suggests.
MEMORY = 0.8
# Stay so many standard deviations below the believed grip. Differences from the plan
# below the first bound are noise, above the second they count in full.
CAUTION, NOTICE = 1.2, (0.02, 0.06)
# Distance ahead for which braking is planned, and its resolution.
SIGHT_M, NODE_M = 320.0, 4.0
# Look ahead above this share of the target speed, for so many 50 ms decisions, with
# a coarser physics step than the simulator, and decide again after so many.
# Keep looking for so many decisions afterwards.
OVERSPEED, WATCH = 1.04, 40
HORIZON, LOOK_SUBSTEPS, LOOK_EVERY = 50, 1, 8
# Openings: share of the controller's steering, pedal, and for how many decisions.
OPENINGS = np.array(
    [(1.0, 0.0, 0)]
    + [(s, b, n) for s in (0.0, 0.5, 1.0) for b in (-1.0, 0.0) for n in (6, 16)]
)


def library_entry(path: Path, plan: RacingPlan, dynamics: BatchDynamics, share: float):
    """Squared speeds, accelerations, controller gains and braking table for one grip.

    The speeds are the fastest on the unchanged line of ``plan``. The table holds the
    braking that this grip allows by speed and by stretch of ``PROFILE_SPACING_M``.
    """
    track, context = dynamics.track, plan.metadata["context"]
    footprint = Footprint(**plan.metadata["footprint"])
    with np.load(path, allow_pickle=False) as archive:
        coefficients = archive["offset_coefficients_m"]
    count = station_count(track.length_m, PROFILE_SPACING_M)
    line, fine = (
        StationGrid(track, n, len(coefficients), footprint).line(coefficients)
        for n in (count, (len(plan.station) - 1) // 2)
    )
    tables = {}
    profile = solve_profile(
        line,
        dynamics.parameters,
        dynamics.road,
        envelope_limits(context["expert_limits"]["tyre_capacity_fraction"]),
        None,
        SPEED_STEP_MPS,
        local=True,
        envelope_type=track_envelope(track),
        slowing=True,
        cache=tables,
    )
    blocks = sorted(tables)
    assert [key[0] for key in blocks] == list(
        range(0, len(line.station), BLOCK_SAMPLES)
    )
    braking = np.concatenate([tables[key][2] for key in blocks], axis=1)
    braking = np.minimum(braking[:, ::2], braking[:, 1::2]).astype(np.float32)
    if share == 1:
        # The plan itself is the entry for the grip it was made for.
        squared, push = plan.speed_squared, plan.segment_acceleration
    else:
        _, speed, _, segment, _ = resample_profile(profile, line, fine)
        squared = np.r_[speed, speed[0]] ** 2
        push = np.r_[profile.acceleration[segment], profile.acceleration[0]]
    slower = replace(plan, speed_squared=squared, segment_acceleration=push)
    return squared, push, LimitController(dynamics, slower).table, braking


def load_library(path: Path, plan: RacingPlan, dynamics: BatchDynamics):
    """Entries for all ``SHARES`` of the nominal grip, solved once and then cached."""
    road = dynamics.road
    models = [
        BatchDynamics(
            dynamics.track,
            dynamics.parameters,
            replace(road, grip=road.grip * share),
        )
        for share in SHARES
    ]
    settings = (
        LIBRARY_VERSION,
        plan.metadata["plan_sha256"],
        repr(models[0].parameters),
        [repr(model.road) for model in models],
        PROFILE_SPACING_M,
        SPEED_STEP_MPS,
    )
    name = sha256(repr(settings).encode()).hexdigest()[:20]
    file = CACHE / f"{name}.npz"
    names = "speeds", "pushes", "tables", "braking"
    if not file.is_file():
        with ProcessPoolExecutor(min(4, len(models))) as pool:
            entries = pool.map(
                library_entry, repeat(path), repeat(plan), models, SHARES
            )
            values = map(np.stack, zip(*entries, strict=True))
        CACHE.mkdir(parents=True, exist_ok=True)
        partial = file.with_suffix(f".{os.getpid()}.npz")
        np.savez(partial, **dict(zip(names, values, strict=True)))
        partial.replace(file)
    with np.load(file, allow_pickle=False) as archive:
        return tuple(archive[key] for key in names)


def _place(value: Array, grid: Array) -> tuple[Array, Array]:
    """Entry of ``grid`` below each value, and the weight of the one above."""
    entry = np.clip(np.searchsorted(grid, value), 1, len(grid) - 1) - 1
    return entry, (value - grid[entry]) / (grid[entry + 1] - grid[entry])


def _with_stiffness(car: VehicleParameters, share: float) -> VehicleParameters:
    tyres = {name: getattr(car, name) for name in ("front_tyre", "rear_tyre")}
    return replace(
        car,
        **{
            name: replace(
                tyre,
                cornering_stiffness_n_per_rad=share
                * tyre.cornering_stiffness_n_per_rad,
            )
            for name, tyre in tyres.items()
        },
    )


class _LookModel(BatchDynamics):
    """The nominal model, for predictions."""

    def step(self, state, pedal, target, point, wing, dt=PHYSICS_DT_S, first=None):
        """Like the simulator's step, without its exact split where steering arrives."""
        rate = self.parameters.max_steering_rate_rad_s
        return self._rk4(state, pedal, point, target, rate, 0.0, dt, wing, first)


class ScheduledController(LimitController):
    """One controller between the entries of a library built for several grips.

    Targets, gains and tyre limits are interpolated. Averaging the finished actions of
    two controllers instead loses the car in hairpins.
    """

    def __init__(self, dynamics: BatchDynamics, plan: RacingPlan, library):
        super().__init__(
            _LookModel(dynamics.track, dynamics.parameters, dynamics.road), plan
        )
        self.speeds, self.pushes, self.tables, self.braking = library
        self.nodes = round(SIGHT_M / NODE_M) + 1
        self.stretch = plan.period / self.braking.shape[2]

    def expect(self, station: Array, shares: Array) -> None:
        """Plan braking from ``station`` for the grip expected at every node ahead.

        The library profile of the local grip is lowered until every car can brake
        from it for what follows. An even road leaves the library unchanged.
        """
        self.origin, self.shares = station, shares
        nodes = station[:, None] + NODE_M * np.arange(self.nodes)
        entry, weight = _place(shares, SHARES)
        squared = self._mix(entry, weight, lambda k: self._plain(k, nodes)[0])
        free = squared.copy()
        uneven = np.ptp(shares, axis=1) > 1e-3
        if uneven.any():
            edge = (np.mod(nodes, self.plan.period) / self.stretch).astype(int)
            edge = np.minimum(edge, self.braking.shape[2] - 1)
            following = (edge + 1) % self.braking.shape[2]
            for i in range(self.nodes - 2, -1, -1):
                after = squared[:, i + 1]
                level = (np.sqrt(after) - MIN_PLAN_SPEED_MPS) / SPEED_STEP_MPS
                level = np.clip(np.ceil(level).astype(int), 0, len(self.braking[0]) - 1)
                k, w = entry[:, i], weight[:, i]
                brake = sum(
                    share
                    * np.minimum(
                        self.braking[j, level, edge[:, i]],
                        self.braking[j, level, following[:, i]],
                    )
                    for j, share in ((k, 1 - w), (k + 1, w))
                )
                reachable = np.where(uneven, after + 2 * NODE_M * brake, np.inf)
                squared[:, i] = np.minimum(squared[:, i], reachable)
        self.cut = squared / free

    def take(self, cars: Array) -> tuple:
        """What this controller expects, for some of the cars."""
        return self.origin[cars], self.shares[cars], self.cut[cars]

    def restore(self, expected: tuple) -> None:
        self.origin, self.shares, self.cut = expected

    @staticmethod
    def _mix(entry: Array, weight: Array, evaluate) -> Array:
        low, high = evaluate(entry), evaluate(entry + 1)
        weight = weight.reshape(weight.shape + (1,) * (low.ndim - weight.ndim))
        return low + weight * (high - low)

    def _plain(self, entry: Array, station: Array) -> tuple[Array, Array]:
        """Squared speed and acceleration of library entries at stations."""
        grid = self.plan.station
        s = np.mod(station, self.plan.period)
        segment = np.clip(np.searchsorted(grid, s, side="right") - 1, 0, len(grid) - 2)
        part = (s - grid[segment]) / (grid[segment + 1] - grid[segment])
        low, high = self.speeds[entry, segment], self.speeds[entry, segment + 1]
        return low + part * (high - low), self.pushes[entry, segment]

    def _ahead(self, station: Array) -> tuple[Array, Array, Array]:
        """Grip share, speed cut and its slope at stations within sight."""
        place = np.clip((station - self.origin) / NODE_M, 0, self.nodes - 1.001)
        low = place.astype(int)
        part, cars = place - low, np.arange(len(station))
        a, b = self.cut[cars, low], self.cut[cars, low + 1]
        return self.shares[cars, low], a + part * (b - a), (b - a) / NODE_M

    def adopt(self, station: Array) -> None:
        """Assume the grip expected at ``station`` for the tyres."""
        self.dynamics.share = self._ahead(station)[0]

    def _target(self, station: Array) -> tuple[Array, Array]:
        share, cut, slope = self._ahead(station)
        entry, weight = _place(share, SHARES)
        squared = self._mix(entry, weight, lambda k: self._plain(k, station)[0])
        push = self._mix(entry, weight, lambda k: self._plain(k, station)[1])
        return np.sqrt(cut * squared), cut * push + slope * squared / 2

    def _gains(self, station: Array, level: Array) -> Array:
        entry, weight = _place(self._ahead(station)[0], SHARES)
        index = np.mod(station, self.plan.period) / self.spacing
        low = np.minimum(index.astype(int), len(self.station) - 1)
        high, along = (low + 1) % len(self.station), index - low
        level = np.clip(level, 0, self.tables.shape[2] - 1)
        bottom = np.minimum(level.astype(int), self.tables.shape[2] - 2)
        up = level - bottom
        total = 0.0
        for k, w in ((entry, 1 - weight), (entry + 1, weight)):
            for i, wi in ((low, 1 - along), (high, along)):
                for j, wj in ((bottom, 1 - up), (bottom + 1, up)):
                    total = total + (w * wi * wj)[:, None] * self.tables[k, i, j]
        return total

    def retarget(self, observation: Array, point: RoadPoint) -> Array:
        """Observations with the target speeds for the grip expected ahead."""
        observation, column = np.array(observation), SPA_PLAN_OBSERVATION_FIELDS.index
        target, push = self._target(point.station)
        now = column("plan_target_speed")
        change = target / 80 - observation[:, now]
        observation[:, now] += change
        observation[:, column("plan_speed_error")] += change
        observation[:, column("plan_acceleration")] = push / 15
        for distance in SPA_PLAN_LOOKAHEAD_M:
            observation[:, column(f"plan_target_speed_{distance}m")] = (
                self._target(point.station + distance)[0] / 80
            )
        return observation


class GripBelief:
    """Probability of every grip level under each car and for each stretch ahead."""

    def __init__(self, cars: int, period: float, doubt: float):
        self.period, self.stretches = period, int(np.ceil(period / STRETCH_M))
        usual = np.full(len(LEVELS), doubt / len(LEVELS))
        usual[-1] += 1 - doubt
        self.start = usual
        self.now = np.tile(usual, (cars, 1))
        likely = np.exp(-0.5 * ((STIFF_LEVELS - 1) / STIFF_DEVIATION) ** 2)
        self.modelled = likely / likely.sum()
        self.stiffness = np.tile(self.modelled, (cars, 1))
        self.lived = np.tile(EXPERIENCE_M * usual, (cars, 1))
        self.memory = np.zeros((cars, self.stretches, len(LEVELS)), dtype=np.float32)

    def forget(self, cars: Array) -> None:
        self.now[cars], self.stiffness[cars] = self.start, self.modelled
        self.lived[cars] = EXPERIENCE_M * self.start
        self.memory[cars] = 0

    def move(self, station: Array, distance: Array) -> None:
        """The road may have changed since the last decision."""
        change = (1 - np.exp(-np.maximum(distance, 0) / PATCH_M))[:, None]
        usual = self.lived / self.lived.sum(axis=1, keepdims=True)
        self.now = (1 - change) * self.now + change * usual

    def see(self, station: Array, distance: Array, misfit: Array) -> None:
        """Weigh levels of stiffness and grip by how badly they explain a decision."""
        least = misfit.min(axis=(1, 2), keepdims=True)
        both = np.exp(-0.5 * (misfit - least)) * self.stiffness[:, :, None]
        both *= self.now[:, None]
        both /= both.sum(axis=(1, 2), keepdims=True)
        # Tyres change slowly, so a little doubt about them always remains.
        self.stiffness = 0.999 * both.sum(axis=2) + 0.001 * self.modelled
        after = both.sum(axis=1)
        # Only a decision that told something about the grip counts as experience.
        told = 1 - self._spread(after) / np.maximum(self._spread(self.now), 1e-9)
        self.now = after
        gain = np.maximum(distance, 0) * np.clip(5 * told, 0, 1)
        self.lived += gain[:, None] * after
        stretch = self._stretch(station)
        self.memory[np.arange(len(station)), stretch] = after

    @staticmethod
    def _spread(belief: Array) -> Array:
        mean = belief @ LEVELS
        return np.sqrt(np.maximum(belief @ LEVELS**2 - mean**2, 0))

    def _stretch(self, station: Array) -> Array:
        index = (np.mod(station, self.period) / STRETCH_M).astype(int)
        return np.minimum(index, self.stretches - 1)

    def share(self, belief: Array) -> Array:
        """Grip to drive for: as planned unless there is reason to doubt it."""
        lack = 1 - belief @ LEVELS + CAUTION * self._spread(belief)
        low, high = NOTICE
        return np.clip(1 - lack * np.clip((lack - low) / (high - low), 0, 1), 0, 1)

    def ahead(self, station: Array, nodes: int) -> Array:
        """Grip to plan for at each node ahead of the cars."""
        count = int(np.ceil(NODE_M * nodes / STRETCH_M)) + 2
        usual = self.lived / self.lived.sum(axis=1, keepdims=True)
        away = STRETCH_M * np.arange(count)
        same = np.exp(-away / PATCH_M)[:, None]
        guess = same * self.now[:, None] + (1 - same) * usual[:, None]
        begin = self._stretch(station)
        index = (begin[:, None] + np.arange(count)) % self.stretches
        known = self.memory[np.arange(len(station))[:, None], index]
        seen = known.sum(axis=2, keepdims=True) > 0
        weight = MEMORY * seen * (1 - same)
        shares = self.share((1 - weight) * guess + weight * known)
        # The belief lags behind the road, so a poor stretch begins one earlier.
        shares[:, 1:-1] = np.minimum(shares[:, 1:-1], shares[:, 2:])
        place = (np.mod(station, STRETCH_M)[:, None] + NODE_M * np.arange(nodes)) / (
            STRETCH_M
        )
        return np.take_along_axis(shares, np.minimum(place.astype(int), count - 1), 1)


def _take(point: RoadPoint, cars: Array) -> RoadPoint:
    return RoadPoint(
        *(tuple(v[cars] for v in q) if type(q) is tuple else q[cars] for q in point)
    )


def _open(action: Array, opening: Array, elapsed: int = 0) -> Array:
    """Replace the actions of cars whose opening still runs."""
    share, pedal, left = opening.T
    runs = left > elapsed
    return np.column_stack(
        (
            np.where(runs, share * action[:, 0], action[:, 0]),
            np.where(runs, pedal, action[:, 1]),
        )
    )


class AdaptiveDriver:
    """Speed profiles for several grips, a belief about the grip, and a look ahead."""

    def __init__(
        self,
        dynamics: BatchDynamics,
        plan: RacingPlan,
        path: Path,
        *,
        sensor_noise: Array | None = None,
        doubt: float = DOUBT,
        policy: Callable[[Array], Array] | None = None,
    ):
        """``sensor_noise`` is the known standard deviation of each measured state.

        ``doubt`` is how likely the road is to differ from the plan before driving. A
        doubtful driver starts slower and gains speed where it has found grip.

        ``policy`` maps plan-conditioned observations to actions and drives unless the
        car is in trouble. ``act`` then needs the observations.
        """
        self.doubt, self.policy = doubt, policy
        noise = np.zeros(7) if sensor_noise is None else np.asarray(sensor_noise)
        drift = STATE_DRIFT**2
        # Steady gain of a scalar Kalman filter per state. Exact sensors give one.
        ahead = (drift + np.sqrt(drift**2 + 4 * drift * noise**2)) / 2
        self.trust = (ahead / (ahead + noise**2))[:, None]
        self.misfit_scale = np.sqrt(PREDICTION_ERROR**2 + 2 * noise[3:6] ** 2)
        nominal = dynamics.road
        library = load_library(path, plan, dynamics)
        self.controller = ScheduledController(dynamics, plan, library)
        self.model = _LookModel(dynamics.track, dynamics.parameters, nominal)
        self.stiff = [
            _LookModel(dynamics.track, _with_stiffness(dynamics.parameters, x), nominal)
            for x in STIFFNESS
        ]
        self.reset(1)

    def reset(self, cars: int) -> None:
        self.belief = GripBelief(cars, self.controller.plan.period, self.doubt)
        self.before = None
        self.opening = np.zeros((cars, 3))
        self.watched = np.zeros(cars, dtype=int)
        self.step = 0

    def park(self, cars: Array) -> None:
        """Forget everything about some cars, which start again elsewhere."""
        self.belief.forget(cars)
        self.opening[cars], self.watched[cars] = 0, 0

    @property
    def grip(self) -> Array:
        """Mean of the believed grip under every car, relative to the plan."""
        return self.belief.now @ LEVELS

    def observe(self, state: Array, point: RoadPoint) -> tuple[Array, RoadPoint]:
        """Update the belief from the state that the last decision led to.

        Returns the filtered state and its place on the road.
        """
        if self.before is None:
            return state, point
        old, old_point, _ = self.before
        cars = old.shape[1]
        size = len(STIFFNESS), len(SHARES), cars
        after = np.stack([self._predict(model) for model in self.stiff]).reshape(
            size[0], 7, *size[1:]
        )
        error = state[3:6][:, None] - after[:, 3:6]
        error = error / self.misfit_scale[:, None, None]
        entry, weight = _place(LEVELS, SHARES)
        weight = weight[:, None]
        error = error[:, :, entry] * (1 - weight) + error[:, :, entry + 1] * weight
        entry, weight = _place(STIFF_LEVELS, STIFFNESS)
        weight = weight[:, None, None, None]
        error = error[entry] * (1 - weight) + error[entry + 1] * weight
        misfit = np.moveaxis((error**2).sum(axis=1), 2, 0)
        # Impacts and contact changes are no evidence about grip.
        good = np.isfinite(misfit).all(axis=(1, 2)) & (misfit.min(axis=(1, 2)) < 16)
        distance = point.station - old_point.station
        distance = np.where((distance < 0) | (distance > 10), 0.0, distance)
        self.belief.move(point.station, distance)
        misfit = np.where(good[:, None, None], misfit, 0.0)
        self.belief.see(old_point.station, distance, misfit)
        if (self.trust == 1).all():
            return state, point
        which = np.arange(cars)
        entry, weight = _place(np.clip(self.grip, SHARES[0], 1), SHARES)
        stiff, share = _place(self.belief.stiffness @ STIFF_LEVELS, STIFFNESS)
        expected = sum(
            ws * wg * after[i, :, j, which].T
            for i, ws in ((stiff, 1 - share), (stiff + 1, share))
            for j, wg in ((entry, 1 - weight), (entry + 1, weight))
        )
        surprise = state - expected
        surprise[2] = np.arctan2(np.sin(surprise[2]), np.cos(surprise[2]))
        # A car that was moved elsewhere starts from what is measured.
        lost = ~np.isfinite(surprise).all(axis=0) | (np.abs(surprise[:2]) > 3).any(0)
        filtered = np.where(lost, state, expected + self.trust * surprise)
        return filtered, self.model.project(filtered[0], filtered[1], point.station)

    def _predict(self, model: "_LookModel") -> Array:
        """States after the last decision for every grip of the library."""
        old, old_point, action = self.before
        cars = np.tile(np.arange(old.shape[1]), len(SHARES))
        model = model.with_share(np.repeat(SHARES, old.shape[1]))
        target = action[cars, 0] * model.parameters.max_steering_angle_rad
        state, point, pedal = old[:, cars], _take(old_point, cars), action[cars, 1]
        wing, dt = model.wing_open(point.station, pedal), CONTROL_DT_S / SEE_SUBSTEPS
        with np.errstate(all="ignore"):
            for _ in range(SEE_SUBSTEPS):
                state, point, *_ = model.step(state, pedal, target, point, wing, dt=dt)
        return state

    def act(
        self, state: Array, point: RoadPoint, observation: Array | None = None
    ) -> NDArray[np.float32]:
        state, point = self.observe(state, point)
        controller = self.controller
        shares = self.belief.ahead(point.station, controller.nodes)
        controller.expect(point.station, np.maximum(shares, SHARES[0]))
        controller.adopt(point.station)
        action = controller.act(state, point)
        if self.step % LOOK_EVERY == 0:
            target = controller._target(point.station)[0]
            fast = np.hypot(state[3], state[4]) > OVERSPEED * target
            fast |= controller._drift_risk(state, point) > 0
            self.watched = np.where(fast, WATCH, self.watched - LOOK_EVERY)
            cars = np.flatnonzero(self.watched > 0)
            if len(cars):
                self._look_ahead(state, point, cars)
        action = _open(action, self.opening)
        if self.policy is not None:
            learned = self.policy(controller.retarget(observation, point))
            action = np.where((self.watched > 0)[:, None], action, learned)
        action = action.astype(np.float32)
        self.opening[:, 2] = np.maximum(self.opening[:, 2] - 1, 0)
        self.step += 1
        self.before = state.copy(), point, action.astype(float)
        return action

    def _look_ahead(self, state, point, cars) -> None:
        """Change the opening of cars that are about to leave the road."""
        everyone = self.controller.take(np.arange(state.shape[1]))
        safe, _ = self._simulate(state, point, everyone, cars, self.opening[cars])
        cars, safe = cars[safe < HORIZON], safe[safe < HORIZON]
        if len(cars):
            count = len(OPENINGS)
            openings = np.tile(OPENINGS, (len(cars), 1))
            longer, score = (
                values.reshape(len(cars), count)
                for values in self._simulate(
                    state, point, everyone, np.repeat(cars, count), openings
                )
            )
            best = score.argmax(axis=1)
            better = longer[np.arange(len(cars)), best] > safe
            self.opening[cars[better]] = OPENINGS[best[better]]
        self.controller.restore(everyone)
        self.controller.adopt(point.station)

    def _simulate(self, state, point, expected, cars, opening) -> tuple[Array, Array]:
        """Decisions survived on the road, and a score that also likes room and pace."""
        controller = self.controller
        lock = controller.dynamics.parameters.max_steering_angle_rad
        state, point, begin = state[:, cars], _take(point, cars), point.station[cars]
        safe, travelled = np.zeros(len(cars)), np.zeros(len(cars))
        room = np.full(len(cars), np.inf)
        alive = np.arange(len(cars))
        for elapsed in range(HORIZON):
            controller.restore(tuple(v[cars[alive]] for v in expected))
            controller.adopt(point.station)
            action = _open(controller.act(state, point), opening[alive], elapsed)
            wing = controller.dynamics.wing_open(point.station, action[:, 1])
            good = np.ones(len(alive), dtype=bool)
            with np.errstate(all="ignore"):
                for _ in range(LOOK_SUBSTEPS):
                    state, point, _, valid = controller.dynamics.step(
                        state,
                        action[:, 1],
                        lock * action[:, 0],
                        point,
                        wing,
                        dt=CONTROL_DT_S / LOOK_SUBSTEPS,
                    )
                    good &= valid & np.isfinite(state).all(axis=0)
                    good &= point.clearance >= 0
            alive, state, point = alive[good], state[:, good], _take(point, good)
            if not len(alive):
                break
            safe[alive] += 1
            room[alive] = np.minimum(room[alive], point.clearance)
            travelled[alive] = point.station - begin[alive]
        # Survival first, then up to 0.4 m of room, then distance.
        return safe, 100 * safe + 50 * np.minimum(room, 0.4) + 0.05 * travelled

    def action(
        self, info: dict[str, Any], observation: Array | None = None
    ) -> NDArray[np.float32]:
        """Act on one public transition of ``FormulaDrivingEnv``."""
        if not info["progress_m"] and self.before is not None:
            self.reset(1)
        point = road_point(info, self.model.track)
        state = np.array(info["state"], dtype=float)[:, None]
        if observation is not None:
            observation = np.asarray(observation)[None]
        return self.act(state, point, observation)[0]
