"""Drive with the grip that the car shows instead of the grip that was planned.

The driver keeps the racing line of a certified plan and a library of speed profiles
for that line, one per road grip, each with its own ``LimitController``. After every
decision it compares the measured change of speed, side slip and yaw rate with what
the vehicle model predicts at each grip. A scalar Kalman filter turns this into a grip
estimate, which selects the speed profile. It never sees the true grip.

A car that is too fast for its profile also looks ahead. It simulates its own driving,
and if that leaves the road it compares openings with other steering and braking.
"""

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from itertools import repeat
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from formularl.batch_env import BatchDynamics, RoadPoint
from formularl.driving_env import CONTROL_DT_S, PHYSICS_DT_S
from formularl.limit_controller import LimitController, road_point
from formularl.spa_minimum_time import envelope_limits
from formularl.spa_racing_line import Footprint, StationGrid, station_count
from formularl.spa_racing_plan import RacingPlan
from formularl.spa_speed_profile import resample_profile, solve_profile, track_envelope

Array = np.ndarray
# Grip of the library, as a share of the planned grip. The plan is the fastest entry,
# so the driver slows down on a poor road and never exceeds its certified plan.
SHARES = np.array([0.76, 0.82, 0.88, 0.94, 1.0])
# Raise when the profile solver or the controller gains change.
LIBRARY_VERSION = 1
CACHE = Path(__file__).resolve().parents[1] / "cache/adaptive"
PROFILE_SPACING_M = 2.0
SPEED_STEP_MPS = 0.5
# Assumed error of one 50 ms prediction of forward speed, side slip speed and yaw rate.
# A third of it lets the estimate wander within corners, which loses the car.
PREDICTION_ERROR = np.array([0.25, 0.25, 0.06])
START_DEVIATION = 0.05
DRIFT_PER_STEP = 0.0005  # How fast grip may change, one standard deviation.
# Stay this far below an estimate that differs from the plan by RAMP or more.
MARGIN, RAMP = 0.02, 0.03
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


def library_entry(
    path: Path, plan: RacingPlan, dynamics: BatchDynamics
) -> tuple[Array, Array, Array]:
    """Squared speeds, accelerations and controller gains for the grip of ``dynamics``.

    The speeds are the fastest on the unchanged line of ``plan``.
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
    )
    _, speed, _, segment, _ = resample_profile(profile, line, fine)
    squared = np.r_[speed, speed[0]] ** 2
    push = np.r_[profile.acceleration[segment], profile.acceleration[0]]
    slower = replace(plan, speed_squared=squared, segment_acceleration=push)
    return squared, push, LimitController(dynamics, slower).table


def load_library(path: Path, plan: RacingPlan, models: list[BatchDynamics]):
    """Entries for all but the last model, solved once per plan and then cached."""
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
    if not file.is_file():
        rest = models[:-1]
        with ProcessPoolExecutor(len(rest)) as pool:
            entries = pool.map(library_entry, repeat(path), repeat(plan), rest)
            speeds, pushes, tables = map(np.stack, zip(*entries, strict=True))
        CACHE.mkdir(parents=True, exist_ok=True)
        partial = file.with_suffix(f".{os.getpid()}.npz")
        np.savez(partial, speeds=speeds, pushes=pushes, tables=tables)
        partial.replace(file)
    with np.load(file, allow_pickle=False) as archive:
        return tuple(archive[key] for key in ("speeds", "pushes", "tables"))


class _SharedGrip(BatchDynamics):
    """The nominal model with a separate share of its grip for every car."""

    share: Array | float = 1.0

    def _peak(self, tyre, load: Array) -> Array:
        return super()._peak(tyre, load) * self.share

    def step(self, state, pedal, target, point, wing, dt=PHYSICS_DT_S, first=None):
        """Like the simulator's step, without its exact split where steering arrives."""
        rate = self.parameters.max_steering_rate_rad_s
        return self._rk4(state, pedal, point, target, rate, 0.0, dt, wing, first)


class _Scheduled(LimitController):
    """One controller between the entries of a library built for several grips.

    Targets, gains and tyre limits are interpolated. Averaging the finished actions of
    two controllers instead loses the car in hairpins.
    """

    def __init__(self, dynamics: BatchDynamics, plan: RacingPlan, library):
        super().__init__(
            _SharedGrip(dynamics.track, dynamics.parameters, dynamics.road), plan
        )
        nominal = plan.speed_squared, plan.segment_acceleration, self.table
        self.speeds, self.pushes, self.tables = (
            np.concatenate((slower, own[None]))
            for slower, own in zip(library, nominal, strict=True)
        )

    def select(self, share: Array) -> None:
        self.dynamics.share = share
        self.upper = np.clip(np.searchsorted(SHARES, share), 1, len(SHARES) - 1)
        below = SHARES[self.upper - 1]
        self.weight = (share - below) / (SHARES[self.upper] - below)

    def _between(self, evaluate) -> Array:
        """Interpolate ``evaluate(entry, cars)`` between the entries around each car."""
        result = None
        for entry in range(len(SHARES)):
            for index, weight in (
                (self.upper - 1, 1 - self.weight),
                (self.upper, self.weight),
            ):
                cars = np.flatnonzero(index == entry)
                if len(cars):
                    value = evaluate(entry, cars)
                    if result is None:
                        result = np.zeros((len(self.upper), *value.shape[1:]))
                    result[cars] += (weight[cars] * value.T).T
        return result

    def _target(self, station: Array) -> tuple[Array, Array]:
        grid = self.plan.station
        s = np.mod(station, self.plan.period)
        segment = np.searchsorted(grid, s, side="right") - 1
        return (
            np.sqrt(
                self._between(lambda k, cars: np.interp(s[cars], grid, self.speeds[k]))
            ),
            self._between(lambda k, cars: self.pushes[k][segment[cars]]),
        )

    def _gains(self, station: Array, level: Array) -> Array:
        return self._between(
            lambda k, cars: self._lookup(self.tables[k], station[cars], level[cars])
        )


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
    """Speed profiles for several grips, an estimate of the grip, and a look ahead."""

    def __init__(self, dynamics: BatchDynamics, plan: RacingPlan, path: Path):
        nominal = dynamics.road
        self.models = [
            BatchDynamics(
                dynamics.track,
                dynamics.parameters,
                replace(nominal, grip=nominal.grip * share),
            )
            for share in SHARES
        ]
        library = load_library(path, plan, self.models)
        self.controller = _Scheduled(dynamics, plan, library)
        self.reset(1)

    def reset(self, cars: int) -> None:
        self.grip = np.ones(cars)
        self.variance = np.full(cars, START_DEVIATION**2)
        self.before = None
        self.opening = np.zeros((cars, 3))
        self.watched = np.zeros(cars, dtype=int)
        self.step = 0

    def observe(self, state: Array, point: RoadPoint) -> None:
        """Update the estimate from the state that the last decision led to."""
        if self.before is None:
            return
        old, old_point, pedal = self.before
        # Both ends of the step weigh equally, as in the trapezoidal rule.
        rates = np.array(
            [
                (
                    model.rates(old, pedal, old_point.height, wing)[0][3:6]
                    + model.rates(state, pedal, point.height, wing)[0][3:6]
                )
                / 2
                for model in self.models
                for wing in [model.wing_open(old_point.station, pedal)]
            ]
        )
        cars = np.arange(state.shape[1])
        upper = np.clip(np.searchsorted(SHARES, self.grip), 1, len(SHARES) - 1)
        low, high = rates[upper - 1, :, cars].T, rates[upper, :, cars].T
        slope = (high - low) / (SHARES[upper] - SHARES[upper - 1])
        expected = low + slope * (self.grip - SHARES[upper - 1])
        error = (state[3:6] - old[3:6]) - CONTROL_DT_S * expected
        slope = CONTROL_DT_S * slope / PREDICTION_ERROR[:, None]
        error = error / PREDICTION_ERROR[:, None]
        # Impacts and contact changes are no evidence about grip.
        good = np.isfinite(error).all(axis=0) & (np.abs(error) < 8).all(axis=0)
        slope, error = np.where(good, slope, 0.0), np.where(good, error, 0.0)
        variance = self.variance + DRIFT_PER_STEP**2
        self.variance = np.minimum(
            1 / (1 / variance + (slope**2).sum(axis=0)), START_DEVIATION**2
        )
        self.grip = np.clip(
            self.grip + self.variance * (slope * error).sum(axis=0), SHARES[0], 1.0
        )

    def act(self, state: Array, point: RoadPoint) -> NDArray[np.float32]:
        self.observe(state, point)
        margin = MARGIN * np.clip((1 - self.grip) / RAMP, 0, 1)
        share = np.clip(self.grip - margin, SHARES[0], 1.0)
        self.controller.select(share)
        action = self.controller.act(state, point)
        if self.step % LOOK_EVERY == 0:
            target = self.controller._target(point.station)[0]
            fast = np.hypot(state[3], state[4]) > OVERSPEED * target
            self.watched = np.where(fast, WATCH, self.watched - LOOK_EVERY)
            cars = np.flatnonzero(self.watched > 0)
            if len(cars):
                self._look_ahead(state, point, share, cars)
        action = _open(action, self.opening).astype(np.float32)
        self.opening[:, 2] = np.maximum(self.opening[:, 2] - 1, 0)
        self.step += 1
        self.before = state.copy(), point, action[:, 1].astype(float)
        return action

    def _look_ahead(self, state, point, share, cars) -> None:
        """Change the opening of cars that are about to leave the road."""
        safe, _ = self._simulate(state, point, share, cars, self.opening[cars])
        cars, safe = cars[safe < HORIZON], safe[safe < HORIZON]
        if len(cars):
            count = len(OPENINGS)
            openings = np.tile(OPENINGS, (len(cars), 1))
            longer, score = (
                values.reshape(len(cars), count)
                for values in self._simulate(
                    state, point, share, np.repeat(cars, count), openings
                )
            )
            best = score.argmax(axis=1)
            better = longer[np.arange(len(cars)), best] > safe
            self.opening[cars[better]] = OPENINGS[best[better]]
        self.controller.select(share)

    def _simulate(self, state, point, share, cars, opening) -> tuple[Array, Array]:
        """Decisions survived on the road, and a score that also likes room and pace."""
        controller = self.controller
        lock = controller.dynamics.parameters.max_steering_angle_rad
        state, point, begin = state[:, cars], _take(point, cars), point.station[cars]
        safe, travelled = np.zeros(len(cars)), np.zeros(len(cars))
        room = np.full(len(cars), np.inf)
        alive = np.arange(len(cars))
        for elapsed in range(HORIZON):
            controller.select(share[cars[alive]])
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

    def action(self, info: dict[str, Any]) -> NDArray[np.float32]:
        """Act on one public transition of ``FormulaDrivingEnv``."""
        if not info["progress_m"] and self.before is not None:
            self.reset(1)
        point = road_point(info, self.models[-1].track)
        return self.act(np.array(info["state"], dtype=float)[:, None], point)[0]
