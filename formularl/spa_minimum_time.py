"""Joint minimum-time line and speed optimization under the full force envelope.

The lateral offset spline and squared speed are optimized together with a
sequence of sparse linear programs. Each linearizes travel time and the axle
utilization, drive and braking limits of ``SlipDragEnvelope``. The result is then
re-solved and certified by the same audits as every other racing plan.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from formularl.batch_env import BatchDynamics
from formularl.spa_controller import MIN_PLAN_SPEED_MPS, SpaPlanLimits
from formularl.spa_racing_line import (
    Footprint,
    LineSamples,
    StationGrid,
    geometry_report,
    minimum_curvature,
    seam_report,
    smoothest_line,
    station_count,
)
from formularl.spa_racing_plan import (
    PlannerSettings,
    RacingPlan,
    _audited_profile,
    _context,
    _json,
    _write_plan,
)
from formularl.spa_speed_profile import (
    MAX_SPEED_GRID_MPS,
    solve_profile,
    track_envelope,
)

# The certified speed is the worst case over each segment, so its error falls only
# linearly with spacing. At 2 m it costs about 0.7 s per lap, at 1 m half of that.
PLANNER = PlannerSettings(profile_spacing_m=1.0, speed_step_mps=0.25)
FORCE_SCALE_N = 1e4
JERK_SCALE_MPS3 = 100.0
VIOLATION_PENALTY = 0.2
CORRIDOR_PENALTY_S_PER_M = 1.0
REPAIRS = 20
REPAIR_ITERATIONS = 6
REPAIR_REACH_M = 4.0
# In hairpins the front wheels need up to 0.15 rad more lock than the curve alone.
# Curvature beyond the lock less this reserve cannot be driven.
STEERING_RESERVE_RAD = 0.12
CURVATURE_TOLERANCE = 1.02


def steerable_curvature(parameters) -> float:
    """Tightest line curvature that leaves lock to correct understeer, per metre."""
    lock = parameters.max_steering_angle_rad - STEERING_RESERVE_RAD
    return float(np.tan(lock) / parameters.wheelbase_m)


def envelope_limits(tyre_fraction: float) -> SpaPlanLimits:
    """Leave tyres, power and brakes as the only active limits of a plan."""
    return SpaPlanLimits(60.0, 60.0, 60.0, tyre_fraction)


@dataclass(frozen=True)
class MinimumTimeSettings:
    sample_spacing_m: float = 3.0
    iterations: int = 30
    # The envelope is quasi-steady. Bound how fast it may ask the car to yaw and
    # charge changes of lateral jerk, in seconds per m/s^3 of total variation.
    lateral_jerk_mps3: float = 120.0
    jerk_variation_s: float = 1e-4
    offset_step_m: float = 0.6
    speed_step_fraction: float = 0.10


class _Problem:
    def __init__(
        self, track, grid, parameters, road, fraction, settings, corridor, tightest=None
    ):
        self.tightest = tightest
        self.grid, self.parameters, self.road = grid, parameters, road
        self.fraction, self.settings = fraction, settings
        self.lower, self.upper = corridor
        self.envelope = track_envelope(track)
        self.count = len(grid.station)
        ones = np.ones(self.count)
        index = np.arange(self.count)
        self.difference = sp.csr_matrix(
            (ones, (index, (index + 1) % self.count))
        ) - sp.eye(self.count, format="csr")

    def jerk(self, w):
        """Matrix from sampled curvature to lateral jerk at the present speed."""
        return (sp.diags(w**1.5 / self.grid.station[1]) @ self.difference).tocsr()

    def roughness(self, curvature, w):
        jerk = self.jerk(w) @ curvature
        return self.settings.jerk_variation_s * (
            np.abs(self.difference @ jerk).sum()
            + 10 * np.maximum(np.abs(jerk) - self.settings.lateral_jerk_mps3, 0).sum()
        )

    def local(self, offsets, w, dw):
        """Signed constraint violations, segment lengths and path curvature."""
        line = LineSamples(
            self.grid.station, offsets[0], np.empty(0), *self.grid.geometry(*offsets)
        )
        length = line.metric * self.grid.station[1]
        envelope = self.envelope(line, w, self.parameters, self.road)
        front, rear, _, demand = envelope.evaluate(dw / (2 * length))
        limits = np.array(
            (
                front - self.fraction,
                rear - self.fraction,
                (demand - envelope.drive) / FORCE_SCALE_N,
                (-demand - self.parameters.max_brake_force_n) / FORCE_SCALE_N,
            )
        )
        if self.tightest is not None:
            excess = np.abs(line.curvature) / self.tightest - 1
            limits = np.vstack((limits, 10 * excess))
        return limits, length, line.curvature

    def merit(self, coefficients, w):
        offsets = [b @ coefficients for b in self.grid.basis]
        limits, length, curvature = self.local(offsets, w, self.difference @ w)
        outside = np.maximum(offsets[0] - self.upper, self.lower - offsets[0])
        speed = np.sqrt(w)
        return (
            (2 * length / (speed + np.roll(speed, -1))).sum()
            + VIOLATION_PENALTY * np.maximum(limits, 0).max(axis=0).sum()
            + CORRIDOR_PENALTY_S_PER_M * np.maximum(outside, 0).sum()
            + self.roughness(curvature, w)
        )

    def step(self, coefficients, w, offset_step, speed_step):
        """Solve one linearized program inside the trust region."""
        basis, n = self.grid.basis, self.count
        offsets = [b @ coefficients for b in basis]
        dw = self.difference @ w
        limits, length, curvature = self.local(offsets, w, dw)
        count = len(limits)
        by_offset = [0] * (count + 2)
        for i, delta in enumerate((1e-4, 1e-5, 1e-6)):
            high, low = list(offsets), list(offsets)
            high[i], low[i] = offsets[i] + delta, offsets[i] - delta
            a, b = self.local(high, w, dw), self.local(low, w, dw)
            slopes = (*(a[0] - b[0]), a[1] - b[1], a[2] - b[2])
            for j, slope in enumerate(slopes):
                by_offset[j] = by_offset[j] + sp.diags(slope / (2 * delta)) @ basis[i]
        h = 1e-2
        by_w = (
            self.local(offsets, w + h, dw)[0] - self.local(offsets, w - h, dw)[0]
        ) / (2 * h)
        by_dw = (
            self.local(offsets, w, dw + h)[0] - self.local(offsets, w, dw - h)[0]
        ) / (2 * h)
        speed = np.sqrt(w)
        pair = speed + np.roll(speed, -1)
        share = 2 * length / pair**2
        identity, empty = sp.eye(n), sp.csr_matrix((n, n))
        rows = [
            sp.hstack(
                (
                    by_offset[j],
                    sp.diags(by_w[j]) + sp.diags(by_dw[j]) @ self.difference,
                    -identity,
                    empty,
                    empty,
                )
            )
            for j in range(count)
        ]
        jerk = self.jerk(w) / JERK_SCALE_MPS3
        change = self.difference @ jerk
        limit = self.settings.lateral_jerk_mps3 / JERK_SCALE_MPS3
        rows += [
            sp.hstack((s * change @ by_offset[-1], empty, empty, -identity, empty))
            for s in (1, -1)
        ] + [
            sp.hstack((s * jerk @ by_offset[-1], empty, empty, empty, -identity))
            for s in (1, -1)
        ]
        change, jerk = change @ curvature, jerk @ curvature
        rows += [sp.hstack((s * basis[0], empty, empty, empty, empty)) for s in (1, -1)]
        size = len(coefficients)
        box = np.concatenate(
            (
                np.tile((-offset_step, offset_step), (size, 1)),
                np.column_stack(
                    (
                        np.maximum(-speed_step * w, MIN_PLAN_SPEED_MPS**2 - w),
                        np.minimum(speed_step * w, MAX_SPEED_GRID_MPS**2 - w),
                    )
                ),
                np.column_stack((np.zeros(3 * n), np.full(3 * n, np.inf))),
            )
        )
        result = linprog(
            np.r_[
                by_offset[-2].T @ (2 / pair),
                -(share + np.roll(share, 1)) / (2 * speed),
                np.full(n, VIOLATION_PENALTY),
                np.full(n, JERK_SCALE_MPS3 * self.settings.jerk_variation_s),
                np.full(n, 10 * JERK_SCALE_MPS3 * self.settings.jerk_variation_s),
            ],
            A_ub=sp.vstack(rows).tocsr(),
            b_ub=np.r_[
                (-limits).ravel(),
                -change,
                change,
                limit - jerk,
                limit + jerk,
                self.upper - offsets[0],
                offsets[0] - self.lower,
            ],
            bounds=box,
            method="highs-ipm",
        )
        if result.x is None:
            return None
        return result.x[:size], result.x[size : size + n]


def footprint_residuals(grid, line, footprint, dynamics):
    """Spare room of the car body beyond its margin at the left and right edges."""
    heading = np.arctan2(line.tangent[:, 1], line.tangent[:, 0])
    c, s = np.cos(heading), np.sin(heading)
    left = np.full(len(heading), np.inf)
    right = left.copy()
    for along in (-footprint.rear_m, 0.0, footprint.front_m):
        for across in (-footprint.half_width_m, footprint.half_width_m):
            point = dynamics.project(
                line.position[:, 0] + along * c - across * s,
                line.position[:, 1] + along * s + across * c,
                grid.station,
            )
            index = np.mod(point.station / grid.station[1], len(grid.station))
            near = index.astype(int)
            margin = np.maximum(
                grid.margins,
                np.maximum(
                    grid.margins[near], grid.margins[(near + 1) % len(grid.margins)]
                ),
            )
            left = np.minimum(left, point.left_limit - point.lateral - margin[:, 1])
            right = np.minimum(right, point.lateral - point.right_limit - margin[:, 0])
    return left, right


def optimize_line(
    track,
    parameters,
    road,
    fraction,
    coefficients,
    footprint,
    settings,
    fine,
    tightest=None,
):
    """Improve a feasible spline and return it with the merit history.

    The corridor bounds the centre of the car. Where the body still crosses its
    margin on the ``fine`` grid, the corridor is tightened and the line improved again.
    """
    grid = StationGrid(
        track,
        station_count(track.length_m, 2 * settings.sample_spacing_m),
        len(coefficients),
        footprint,
    )
    corridor = grid.corridor(footprint)
    problem = _Problem(
        track, grid, parameters, road, fraction, settings, corridor, tightest
    )
    line = grid.line(coefficients)
    start = solve_profile(
        line,
        parameters,
        road,
        envelope_limits(fraction),
        None,
        1.0,
        local=True,
        envelope_type=track_envelope(track),
        slowing=True,
    )
    w = np.interp(
        grid.station,
        np.r_[grid.station[::2], track.length_m],
        np.r_[start.speed, start.speed[0]] ** 2,
    )
    dynamics = BatchDynamics(track, parameters, road)
    history = []
    for repair in range(REPAIRS + 1):
        count = REPAIR_ITERATIONS if repair else settings.iterations
        coefficients, w = _improve(problem, coefficients, w, count, history)
        rooms = footprint_residuals(fine, fine.line(coefficients), footprint, dynamics)
        if min(room.min() for room in rooms) >= 0:
            break
        for room, edge, sign in zip(
            rooms, (problem.upper, problem.lower), (-1, 1), strict=True
        ):
            bad = np.flatnonzero(room < 0)
            if len(bad):
                away = grid.station - fine.station[bad][:, None]
                period = track.length_m
                away = np.abs((away + period / 2) % period - period / 2)
                needed = np.where(
                    away <= REPAIR_REACH_M, 0.01 - 1.2 * room[bad][:, None], 0
                )
                edge += sign * needed.max(axis=0)
    return coefficients, history, repair


def _improve(problem, coefficients, w, iterations, history):
    """Sequential linear programs from one iterate until the merit settles."""
    settings = problem.settings
    offset_step, speed_step = settings.offset_step_m, settings.speed_step_fraction
    merit = problem.merit(coefficients, w)
    history.append(merit)
    for _ in range(iterations):
        step = problem.step(coefficients, w, offset_step, speed_step)
        if step is None:
            # Interior point failures are numerical. A smaller region changes scaling.
            offset_step, speed_step = offset_step / 2, speed_step / 2
            continue
        dc, dw = step
        for halving in range(6):
            trial = problem.merit(coefficients + dc, w + dw)
            if trial < merit:
                break
            dc, dw = dc / 2, dw / 2
        else:
            break
        scale = 1.5 if halving == 0 else 0.5**halving
        offset_step = min(1.0, offset_step * scale)
        speed_step = min(0.2, speed_step * scale)
        coefficients, w = coefficients + dc, w + dw
        history.append(trial)
        if merit - trial < 1e-3:
            break
        merit = trial
    return coefficients, w


def minimum_time_plan(
    track,
    parameters,
    road,
    fraction: float,
    output: Path,
    *,
    planner: PlannerSettings | None = None,
    footprint: Footprint | None = None,
    settings: MinimumTimeSettings | None = None,
) -> RacingPlan:
    """Optimize, certify and write one plan at a fraction of peak tyre force."""
    planner = planner or PLANNER
    footprint = footprint or Footprint()
    settings = settings or MinimumTimeSettings()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Use a new empty plan directory: {output}")
    limits = envelope_limits(fraction)
    coarse_count = station_count(track.length_m, planner.profile_spacing_m)
    fine_count = max(
        2 * coarse_count, station_count(track.length_m, 2 * planner.audit_spacing_m)
    )
    knots = station_count(track.length_m, planner.knot_spacing_m)
    coarse = StationGrid(track, coarse_count, knots, footprint)
    fine = StationGrid(track, fine_count, knots, footprint)
    seam = StationGrid(
        track,
        coarse_count,
        knots,
        footprint,
        stations=track.length_m + 1e-4 * np.array([-2, -1, 1, 2]),
    )
    try:
        bounds = fine.coefficient_bounds(footprint)
    except ValueError:
        start = smoothest_line(fine, footprint)
    else:
        start = minimum_curvature(coarse, bounds, planner.curvature_iterations)[1].x
    coefficients, history, repairs = optimize_line(
        track, parameters, road, fraction, start, footprint, settings, fine
    )
    # A second pass keeps plans that never needed the limit exactly reproducible.
    tightest = steerable_curvature(parameters)
    if np.abs(fine.line(coefficients).curvature).max() > CURVATURE_TOLERANCE * tightest:
        coefficients, more, repairs = optimize_line(
            track,
            parameters,
            road,
            fraction,
            coefficients,
            footprint,
            settings,
            fine,
            tightest,
        )
        history += more
        sharpest = np.abs(fine.line(coefficients).curvature).max()
        if sharpest > CURVATURE_TOLERANCE * tightest:
            raise ValueError(
                f"The line needs a radius of {1 / sharpest:.1f} m, and the car can "
                f"steer {1 / tightest:.1f} m"
            )
    line, audit_line = coarse.line(coefficients), fine.line(coefficients)
    geometry = geometry_report(fine, audit_line, footprint)
    geometry.update(seam_report(seam.line(coefficients)))
    geometry["feasible"] = geometry["feasible"] and geometry["seam_continuous"]
    if not geometry["feasible"]:
        raise ValueError(
            f"The optimized line failed the dense geometry audit: {geometry}"
        )
    profile, stats = _audited_profile(
        line,
        audit_line,
        parameters,
        road,
        limits,
        None,
        planner.speed_step_mps,
        local=True,
        envelope_type=track_envelope(track),
        slowing=True,
    )
    length_delta = geometry["path_length_m"] - float(line.segment_lengths.sum())
    geometry["coarse_to_fine_length_delta_m"] = length_delta
    geometry["discretization_checks_passed"] = bool(
        abs(stats["time_discretization_delta_s"]) <= 0.10 and abs(length_delta) <= 0.10
    )
    if not geometry["discretization_checks_passed"]:
        raise ValueError("The optimized line failed the discretization audit")
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    metadata = {
        "context": _context(track, parameters, road, limits, MAX_SPEED_GRID_MPS),
        "variant": "minimum-time-slp",
        "settings": {**asdict(planner), **asdict(settings)},
        "footprint": asdict(footprint),
        "geometry": geometry,
        "profile": stats,
        "corridor_repairs": repairs,
        "merit_history_s": history,
    }
    folder = output / f"tyre-{round(100 * fraction)}"
    _write_plan(folder, track, coefficients, line, audit_line, profile, metadata)
    _json(
        folder / "expert-settings.json",
        {"limits": asdict(limits), "speed_ceiling_mps": MAX_SPEED_GRID_MPS},
    )
    return RacingPlan.load(folder / "plan.npz")
