"""Two cars on the same road: wake, contact, and a driver that looks for a way past.

A small experiment on top of the vectorized simulator. Drivers see the position and
speed of the other car, nothing about its intentions.
"""

import numpy as np

from formularl.adaptive_driver import _take
from formularl.batch_env import BatchDynamics, BatchSpaEnv, RoadPoint, merge
from formularl.driving_env import CONTROL_DT_S
from formularl.limit_controller import LimitController
from formularl.spa_racing_line import Footprint
from formularl.spa_racing_plan import RacingPlan

Array = np.ndarray
BODY = Footprint()
LENGTH_M, WIDTH_M = BODY.front_m + BODY.rear_m, 2 * BODY.half_width_m
# Drag lost one car length behind another car, and its decay with the root of the gap.
# Fits the simulated 21% and 14.2% at one and two lengths behind a 2017 car (Guerrero
# and Castilla, Energies 2020, 5183). No figure for a 2022 car was found.
WAKE_DRAG, WAKE_LENGTH_M = 0.21, 5.3
# Downforce lost 10 m behind the original design of 2022, and the power of its decay to
# 5% at 20 m, from simulations by the FIA that The Race published. The cars of 2025 lose
# 35% and 20%, so this wake is weaker than theirs. Below 10 m it is extrapolated.
WAKE_DOWNFORCE, WAKE_POWER = 0.15, 1.58
# Assumed: half width of the wake, and the gaps between which it fades out.
WAKE_WIDTH_M, WAKE_FADE_M = 1.5, (50.0, 100.0)

# A driver plans for cars up to this far ahead, for so many 50 ms decisions, and again
# after so many.
SIGHT_M, HORIZON, PLAN_EVERY = 60.0, 60, 8
# Space left beside a passed car, room to the edges, and sideways speed.
BESIDE_M, EDGE_M, SPARE_M, SIDEWAYS_MPS = 0.8, 1.6, 0.3, 3.0
PACES = (1.0, 0.95, 0.85, 0.6)
# Planned braking, now or so many seconds ahead, that rules out a change of side.
BRAKING_MPS2, SETTLED_S = 5.0, 0.7
# How much of its lowest pace a rival is forgiven every time a driver plans.
FORGIVE = 0.01
# Straights where a faster car can brake back to its plan, at a rate well within grip.
SURPLUS, SURPLUS_BRAKING_MPS2, STRAIGHT_MPS2 = 1.12, 15.0, 8.0


def wake(gap: Array, side: Array) -> tuple[Array, Array]:
    """Drag and downforce shares ``gap`` metres behind and ``side`` metres beside."""
    distance = np.maximum(gap, 1.3)
    low, high = WAKE_FADE_M
    within = np.exp(-((side / WAKE_WIDTH_M) ** 2)) * (gap > 0)
    within = within * np.clip((high - gap) / (high - low), 0, 1)
    drag = WAKE_DRAG * np.sqrt(WAKE_LENGTH_M / distance)
    downforce = WAKE_DOWNFORCE * (10 / np.maximum(distance, 5.0)) ** WAKE_POWER
    return 1 - within * drag, 1 - within * downforce


def touching(a: Array, b: Array, spare: tuple[float, float] = (0.0, 0.0)) -> Array:
    """Whether car bodies at poses (x, y, heading) overlap, with ``spare`` metres."""
    half = np.array([LENGTH_M + spare[0], WIDTH_M + spare[1]]) / 2
    dx, dy = b[0] - a[0], b[1] - a[1]
    turn = b[2] - a[2]
    c, s = np.abs(np.cos(turn)), np.abs(np.sin(turn))
    apart = np.zeros(np.shape(dx), dtype=bool)
    for heading in (a[2], b[2]):
        along = np.abs(dx * np.cos(heading) + dy * np.sin(heading))
        across = np.abs(dy * np.cos(heading) - dx * np.sin(heading))
        apart |= along > half[0] + c * half[0] + s * half[1]
        apart |= across > half[1] + s * half[0] + c * half[1]
    return ~apart


class Race(BatchSpaEnv):
    """Races between two cars each. Cars 2n and 2n + 1 share a road.

    Drive it with ``advance``. The automatic resets of ``step`` would move one car of a
    race alone. The scalar simulator has no wake.
    """

    # Whether cars disturb the air behind them.
    slipstream = True

    @property
    def rival(self) -> Array:
        return np.arange(self.num_envs) ^ 1

    def gap(self) -> Array:
        """Distance along the road to the rival, positive if it is ahead."""
        length = self.track.length_m
        ahead = self.point.station[self.rival] - self.point.station
        return np.mod(ahead + length / 2, length) - length / 2

    def world(self) -> BatchDynamics:
        world = super().world()
        if self.slipstream:
            side = self.point.lateral[self.rival] - self.point.lateral
            world.drag, world.downforce = wake(self.gap() - LENGTH_M, side)
        return world

    def contact(self) -> Array:
        """Cars that touch their rival now. Nothing happens to them by itself."""
        return touching(self.state[:3], self.state[:3, self.rival])


class RaceDriver(LimitController):
    """Follows its plan, and goes around or waits behind a car that is in the way.

    It simulates itself against the rival, which it expects to keep its distance from
    the racing line. A rival that was slow in a corner may be as fast as the plan on
    a straight, so a way past has to work for its present and for its lowest pace.
    """

    def __init__(self, dynamics: BatchDynamics, plan: RacingPlan, **options):
        self.shift = self.rate = None
        super().__init__(dynamics, plan, **options)
        self._build_surplus()

    def reset(self, cars: int, pace: Array | float = 1.0) -> None:
        """``pace`` limits the speed of each car relative to the plan."""
        self.ability = np.broadcast_to(np.asarray(pace, dtype=float), cars)
        self.shift, self.rate, self.wanted = np.zeros((3, cars))
        self.pace, self.speed = self.ability.copy(), np.full(cars, 50.0)
        self.slowest = np.full(cars, 1.0)
        self.step = 0

    def _build_surplus(self) -> None:
        """Highest squared speed from which the car can still brake for its plan."""
        plan = self.plan
        planned, step = plan.speed_squared[:-1], np.diff(plan.station)
        side = np.abs(plan.curvature[:-1]) * planned
        push = plan.segment_acceleration[: len(planned)]
        free = (side < STRAIGHT_MPS2) & (push > -2)
        most = np.where(free, SURPLUS**2 * planned, planned)
        for i in range(2 * len(most) - 1, -1, -1):
            i, after = i % len(most), (i + 1) % len(most)
            reach = most[after] + 2 * SURPLUS_BRAKING_MPS2 * step[i]
            most[i] = max(planned[i], min(most[i], reach))
        self.surplus = np.r_[most, most[0]]

    def _line(self, station: Array):
        offset, heading, curvature = super()._line(station)
        if self.shift is None:
            return offset, heading, curvature
        left, right = self.dynamics.limits(station)
        # The plan itself may come closer to an edge than a car beside its line.
        right = np.minimum(right + EDGE_M, offset)
        left = np.maximum(left - EDGE_M, offset)
        moved = np.clip(offset + self.shift, right, left)
        return moved, heading + self.rate / self.speed, curvature

    def _target(self, station: Array) -> tuple[Array, Array]:
        plan = self.plan
        s = np.mod(station, plan.period)
        planned, push = super()._target(station)
        squared = np.interp(s, plan.station, self.surplus)
        # The inside of a corner is tighter than the racing line.
        bend = np.interp(s, plan.station, plan.curvature) * self.shift
        pace = self.pace * np.sqrt(np.clip(1 - bend, 0.5, 1.0))
        return pace * np.maximum(planned, np.sqrt(squared)), pace**2 * push

    def act(self, state: Array, point: RoadPoint):
        self.speed = np.maximum(np.hypot(state[3], state[4]), 10.0)
        if self.step % PLAN_EVERY == 0:
            self._decide(state, point)
        self.step += 1
        self._move()
        return super().act(state, point)

    def _move(self) -> None:
        aim = (self.wanted - self.shift) / 0.5
        self.rate = np.clip(aim, -SIDEWAYS_MPS, SIDEWAYS_MPS)
        self.shift = self.shift + CONTROL_DT_S * self.rate

    def _decide(self, state: Array, point: RoadPoint) -> None:
        cars, period = np.arange(state.shape[1]), self.plan.period
        rival = cars ^ 1
        ahead = np.mod(point.station[rival] - point.station + period / 2, period)
        ahead -= period / 2
        near = (ahead > -LENGTH_M) & (ahead < SIGHT_M)
        self.wanted = np.where(near, self.wanted, 0.0)
        self.pace = np.where(near, self.pace, self.ability)
        cars = np.flatnonzero(near)
        if not len(cars):
            return
        rival = rival[cars]
        start = point.station[cars] + ahead[cars]
        line = LimitController._line(self, start)[0]
        beside = point.lateral[rival] - line
        planned = LimitController._target(self, start)[0]
        ratio = np.clip(np.hypot(*state[3:5, rival]) / planned, 0.3, 1.15)
        lowest = np.minimum(ratio, self.slowest[cars] + FORGIVE)
        self.slowest[:] = 1.0
        self.slowest[cars] = lowest
        lane = WIDTH_M + BESIDE_M
        shifts = np.stack((np.zeros(len(cars)), beside + lane, beside - lane), axis=1)
        options = [(k, pace) for pace in PACES for k in range(shifts.shape[1])]
        count, which = len(options), np.repeat(np.arange(len(cars)), len(options))
        wanted = np.stack([shifts[:, k] for k, _ in options], axis=1)
        pace = self.ability[cars][:, None] * np.array([p for _, p in options])
        # Changing its mind has a price, and so has leaving the racing line.
        price = 0.4 * np.abs(wanted - self.wanted[cars][:, None])
        price += 0.2 * np.abs(wanted)
        # Nor does a car change its side once it brakes.
        soon = point.station[cars] + SETTLED_S * self.speed[cars]
        braking = LimitController._target(self, soon)[1] < -BRAKING_MPS2
        braking |= LimitController._target(self, point.station[cars])[1] < -BRAKING_MPS2
        swerve = np.abs(wanted - self.wanted[cars][:, None]) > WIDTH_M / 2
        price += 500.0 * (swerve & braking[:, None])
        # Every option twice, against the rival's present and its lowest pace.
        both = np.tile(which, 2)
        score = self._simulate(
            state[:, cars[both]],
            _take(point, cars[both]),
            (
                self.shift[cars[both]],
                np.tile(wanted.ravel(), 2),
                np.tile(pace.ravel(), 2),
            ),
            (start[both], beside[both], np.r_[ratio[which], lowest[which]]),
        ).reshape(2, len(cars), count)
        score = score.min(axis=0)
        best = (score - price).argmax(axis=1)
        self.wanted[cars] = wanted[np.arange(len(cars)), best]
        self.pace[cars] = pace[np.arange(len(cars)), best]

    def _simulate(self, state, point, own, other) -> Array:
        """Distance driven, or how long it takes until a car touches or leaves."""
        names = "shift", "rate", "wanted", "pace", "speed"
        kept = [getattr(self, name) for name in names]
        self.shift, self.wanted, self.pace = own
        station, beside, ratio = other
        begin, lock = point.station, self.dynamics.parameters.max_steering_angle_rad
        failed = np.full(len(begin), HORIZON)
        world = self.dynamics.with_share(1.0)
        with np.errstate(all="ignore"):
            for step in range(HORIZON):
                self.speed = np.maximum(np.hypot(state[3], state[4]), 10.0)
                self._move()
                action = super().act(state, point)
                offset, heading, _ = LimitController._line(self, station)
                gap = station - point.station - LENGTH_M
                world.drag, world.downforce = wake(gap, offset + beside - point.lateral)
                wing = world.wing_open(point.station, action[:, 1])
                after, reached, _, valid = world.step(
                    state, action[:, 1], lock * action[:, 0], point, wing, CONTROL_DT_S
                )
                speed = ratio * LimitController._target(self, station)[0]
                station = station + CONTROL_DT_S * speed
                offset, heading, _ = LimitController._line(self, station)
                x, y, tx, ty, *_ = world.centerline(station)
                left, right = world.limits(station)
                place = np.clip(offset + beside, right + 1, left - 1)
                rival = np.stack((x - ty * place, y + tx * place, heading))
                good = valid & np.isfinite(after).all(axis=0) & (failed == HORIZON)
                state = np.where(good, after, state)
                point = merge(good, reached, point)
                bad = ~good | (point.clearance < SPARE_M)
                bad |= touching(state[:3], rival, (1.0, 0.4))
                failed = np.where(bad, np.minimum(failed, step), failed)
        for name, value in zip(names, kept, strict=True):
            setattr(self, name, value)
        distance = point.station - begin
        return np.where(failed < HORIZON, 10.0 * failed - 1000, distance)
