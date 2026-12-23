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

from formularl.spa_controller import MIN_PLAN_SPEED_MPS, SpaPlanLimits
from formularl.spa_racing_line import (
    Footprint,
    LineSamples,
    StationGrid,
    geometry_report,
    minimum_curvature,
    seam_report,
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

FORCE_SCALE_N = 1e4
JERK_SCALE_MPS3 = 100.0
VIOLATION_PENALTY = 0.2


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
    def __init__(self, track, grid, parameters, road, fraction, settings):
        self.grid, self.parameters, self.road = grid, parameters, road
        self.fraction, self.settings = fraction, settings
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
        return limits, length, line.curvature

    def merit(self, coefficients, w):
        limits, length, curvature = self.local(
            [b @ coefficients for b in self.grid.basis], w, self.difference @ w
        )
        speed = np.sqrt(w)
        return (
            (2 * length / (speed + np.roll(speed, -1))).sum()
            + VIOLATION_PENALTY * np.maximum(limits, 0).max(axis=0).sum()
            + self.roughness(curvature, w)
        )

    def step(self, coefficients, w, bounds, offset_step, speed_step):
        """Solve one linearized program inside the trust region."""
        basis, n = self.grid.basis, self.count
        offsets = [b @ coefficients for b in basis]
        dw = self.difference @ w
        limits, length, curvature = self.local(offsets, w, dw)
        by_offset = [0] * 6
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
            for j in range(4)
        ]
        jerk = self.jerk(w) / JERK_SCALE_MPS3
        change = self.difference @ jerk
        limit = self.settings.lateral_jerk_mps3 / JERK_SCALE_MPS3
        rows += [
            sp.hstack((s * change @ by_offset[5], empty, empty, -identity, empty))
            for s in (1, -1)
        ] + [
            sp.hstack((s * jerk @ by_offset[5], empty, empty, empty, -identity))
            for s in (1, -1)
        ]
        change, jerk = change @ curvature, jerk @ curvature
        lower, upper = bounds
        size = len(coefficients)
        box = np.concatenate(
            (
                np.column_stack(
                    (
                        np.maximum(lower - coefficients, -offset_step),
                        np.minimum(upper - coefficients, offset_step),
                    )
                ),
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
                by_offset[4].T @ (2 / pair),
                -(share + np.roll(share, 1)) / (2 * speed),
                np.full(n, VIOLATION_PENALTY),
                np.full(n, JERK_SCALE_MPS3 * self.settings.jerk_variation_s),
                np.full(n, 10 * JERK_SCALE_MPS3 * self.settings.jerk_variation_s),
            ],
            A_ub=sp.vstack(rows).tocsr(),
            b_ub=np.r_[(-limits).ravel(), -change, change, limit - jerk, limit + jerk],
            bounds=box,
            method="highs-ipm",
        )
        if result.x is None:
            return None
        return result.x[:size], result.x[size : size + n]


def optimize_line(
    track, parameters, road, fraction, coefficients, bounds, footprint, settings
):
    """Improve a feasible spline and return it with the merit history."""
    grid = StationGrid(
        track,
        station_count(track.length_m, 2 * settings.sample_spacing_m),
        len(coefficients),
        footprint,
    )
    problem = _Problem(track, grid, parameters, road, fraction, settings)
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
    offset_step, speed_step = settings.offset_step_m, settings.speed_step_fraction
    merit = problem.merit(coefficients, w)
    history = [merit]
    for _ in range(settings.iterations):
        step = problem.step(coefficients, w, bounds, offset_step, speed_step)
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
    return coefficients, history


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
    planner = planner or PlannerSettings()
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
    bounds = fine.coefficient_bounds(footprint)
    _, fit = minimum_curvature(coarse, bounds, planner.curvature_iterations)
    optimized, history = optimize_line(
        track, parameters, road, fraction, fit.x, bounds, footprint, settings
    )
    # Back off toward the minimum-curvature line until the dense audit passes.
    for blend in (1.0, 0.9, 0.75, 0.5):
        coefficients = fit.x + blend * (optimized - fit.x)
        line, audit_line = coarse.line(coefficients), fine.line(coefficients)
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
        geometry = geometry_report(fine, audit_line, footprint)
        geometry.update(seam_report(seam.line(coefficients)))
        length_delta = geometry["path_length_m"] - float(line.segment_lengths.sum())
        geometry["feasible"] = geometry["feasible"] and geometry["seam_continuous"]
        geometry["coarse_to_fine_length_delta_m"] = length_delta
        geometry["discretization_checks_passed"] = bool(
            abs(stats["time_discretization_delta_s"]) <= 0.10
            and abs(length_delta) <= 0.10
        )
        if geometry["feasible"] and geometry["discretization_checks_passed"]:
            break
    else:
        raise ValueError("No optimized line passed the dense geometry audit")
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    metadata = {
        "context": _context(track, parameters, road, limits, MAX_SPEED_GRID_MPS),
        "variant": "minimum-time-slp",
        "settings": {**asdict(planner), **asdict(settings)},
        "footprint": asdict(footprint),
        "geometry": geometry,
        "profile": stats,
        "line_blend": blend,
        "merit_history_s": history,
    }
    folder = output / f"tyre-{round(100 * fraction)}"
    _write_plan(folder, track, coefficients, line, audit_line, profile, metadata)
    _json(
        folder / "expert-settings.json",
        {"limits": asdict(limits), "speed_ceiling_mps": MAX_SPEED_GRID_MPS},
    )
    return RacingPlan.load(folder / "plan.npz")
