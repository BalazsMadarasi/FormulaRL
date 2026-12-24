"""Fit, certify and serialize independent Spa racing plans."""

import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from io import BytesIO
from math import floor
from pathlib import Path

import numpy as np

from formularl.spa_controller import MIN_PLAN_SPEED_MPS, SpaPlanLimits
from formularl.spa_racing_line import (
    Footprint,
    StationGrid,
    geometry_report,
    minimum_curvature,
    seam_report,
    station_count,
)
from formularl.spa_speed_profile import (
    MAX_SPEED_GRID_MPS,
    ForceEnvelope,
    SpeedProfile,
    profile_report,
    resample_profile,
    solve_profile,
)

PLAN_FILES = ("plan.npz", "plan.manifest.json", "trajectory.csv")
RESERVE_TRIALS = 12
RESERVE_REACH_M = 6.0
RESERVE_STEP = 0.001


@dataclass(frozen=True)
class PlannerSettings:
    knot_spacing_m: float = 10.0
    profile_spacing_m: float = 2.0
    audit_spacing_m: float = 0.5
    speed_step_mps: float = 0.5
    curvature_iterations: int = 100
    time_trials: int = 8
    time_step_m: float = 0.30

    def __post_init__(self):
        sizes = (
            self.knot_spacing_m,
            self.profile_spacing_m,
            self.audit_spacing_m,
            self.speed_step_mps,
            self.time_step_m,
        )
        if (
            not np.isfinite(sizes).all()
            or min(sizes) <= 0
            or self.audit_spacing_m > 1
            or type(self.curvature_iterations) is not int
            or self.curvature_iterations < 1
            or type(self.time_trials) is not int
            or self.time_trials < 0
        ):
            raise ValueError("Invalid Spa planner spacing or search budget")


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _context(track, parameters, road, limits, ceiling):
    context = {
        "geometry_sha256": track.geometry_sha256,
        "historical_bank": track.historical_bank,
        "vehicle_parameters_sha256": _digest(asdict(parameters)),
        "road_parameters_sha256": _digest(asdict(road)),
        "expert_limits": asdict(limits),
        "speed_ceiling_mps": ceiling,
    }
    if track.drs_zones:
        context["drs_zones_m"] = [list(zone) for zone in track.drs_zones]
    return context


@dataclass(frozen=True)
class RacingPlan:
    station: np.ndarray
    offset: np.ndarray
    heading: np.ndarray
    curvature: np.ndarray
    speed_squared: np.ndarray
    cumulative_time: np.ndarray
    metadata: dict
    segment_acceleration: np.ndarray

    @classmethod
    def load(cls, path: Path):
        manifest = path.with_suffix(".manifest.json")
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        with path.open("rb") as stream:
            data = stream.read()
        if (
            metadata["schema_version"] != 1
            or sha256(data).hexdigest() != metadata["plan_sha256"]
        ):
            raise ValueError("Invalid Spa racing plan version or checksum")
        if (
            not metadata["geometry"]["feasible"]
            or not metadata["geometry"]["discretization_checks_passed"]
            or not metadata["profile"]["force_feasible"]
        ):
            raise ValueError("Spa racing plan failed its geometry or force audit")
        with np.load(BytesIO(data), allow_pickle=False) as archive:
            station = archive["station_m"]
            offset = archive["offset_m"]
            heading = archive["heading_rad"]
            curvature = archive["curvature_inv_m"]
            speed = archive["speed_mps"]
            speed_squared = speed**2
            cumulative_time = archive["cumulative_time_s"]
            segment_acceleration = archive["segment_acceleration_mps2"]
        fields = (
            offset,
            heading,
            curvature,
            speed_squared,
            cumulative_time,
            segment_acceleration,
        )
        if (
            station.ndim != 1
            or len(station) < 5
            or station[0] != 0
            or not np.isfinite(station).all()
            or np.any(np.diff(station) <= 0)
            or any(v.shape != station.shape or not np.isfinite(v).all() for v in fields)
            or any(v[0] != v[-1] for v in (offset, curvature, speed_squared))
            or abs(np.sin((heading[-1] - heading[0]) / 2)) > 1e-9
            or np.any(speed < MIN_PLAN_SPEED_MPS - 1e-8)
            or np.any(speed > metadata["context"]["speed_ceiling_mps"] + 1e-8)
            or cumulative_time[0] != 0
            or np.any(np.diff(cumulative_time) <= 0)
        ):
            raise ValueError("Invalid Spa racing plan station or trajectory samples")
        return cls(
            station,
            offset,
            heading,
            curvature,
            speed_squared,
            cumulative_time,
            metadata,
            segment_acceleration,
        )

    @property
    def period(self):
        return float(self.station[-1])

    def check_context(self, track, parameters, road, limits, ceiling):
        if (
            self.metadata["context"]
            != _context(track, parameters, road, limits, ceiling)
            or self.period != track.length_m
        ):
            raise ValueError(
                "Spa racing plan geometry, surface, vehicle or expert settings differ"
            )

    def target_speed(self, station):
        return float(
            np.sqrt(np.interp(station % self.period, self.station, self.speed_squared))
        )

    def course(self, station):
        s = station % self.period
        return (
            float(np.interp(s, self.station, self.offset)),
            float(np.interp(s, self.station, self.heading)),
        )

    def acceleration_at(self, station):
        index = np.searchsorted(self.station, station % self.period, side="right") - 1
        return float(self.segment_acceleration[index])

    def time_at(self, station):
        return floor(station / self.period) * self.cumulative_time[-1] + float(
            np.interp(station % self.period, self.station, self.cumulative_time)
        )


def _json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _write_plan(folder, track, coefficients, line, fine_line, profile, metadata):
    folder.mkdir()
    station = np.r_[fine_line.station, track.length_m]
    offset = np.r_[fine_line.offset, fine_line.offset[0]]
    heading = np.arctan2(fine_line.tangent[:, 1], fine_line.tangent[:, 0])
    heading = np.unwrap(np.r_[heading, heading[0]])
    curvature = np.r_[fine_line.curvature, fine_line.curvature[0]]
    xyz = np.vstack((fine_line.position, fine_line.position[0]))
    arc, speed, time, segment, _ = resample_profile(profile, line, fine_line)
    acceleration = np.r_[profile.acceleration[segment], profile.acceleration[0]]
    coarse_station = np.r_[line.station[::2], track.length_m]
    cap = np.interp(station, coarse_station, np.r_[profile.cap, profile.cap[0]])
    clearance = []
    for s, e in zip(station, offset, strict=True):
        frame = track.frame(float(s))
        clearance.append(min(frame.left_limit_m - e, e - frame.right_limit_m))
    data = {
        "station_m": station,
        "offset_m": offset,
        "xyz_m": xyz,
        "arc_length_m": arc,
        "heading_rad": heading,
        "curvature_inv_m": curvature,
        "speed_mps": np.r_[speed, speed[0]],
        "speed_cap_mps": cap,
        "normal_curvature_inv_m": np.r_[
            fine_line.normal_curvature, fine_line.normal_curvature[0]
        ],
        "segment_acceleration_mps2": acceleration,
        "cumulative_time_s": time,
        "cg_clearance_m": np.asarray(clearance),
        "offset_coefficients_m": coefficients,
    }
    path = folder / PLAN_FILES[0]
    np.savez_compressed(path, **data)
    _json(
        folder / PLAN_FILES[1],
        {
            **metadata,
            "schema_version": 1,
            "plan_sha256": sha256(path.read_bytes()).hexdigest(),
        },
    )
    columns = {
        key: values
        for key, values in data.items()
        if key not in {"xyz_m", "offset_coefficients_m"}
    }
    columns.update(zip(("x_m", "y_m", "z_m"), xyz.T, strict=True))
    np.savetxt(
        folder / PLAN_FILES[2],
        np.column_stack(list(columns.values())),
        delimiter=",",
        header=",".join(columns),
        comments="",
        fmt="%.12g",
    )


def _scaled_profile(profile, line, scale):
    speed = profile.speed * scale
    return SpeedProfile(
        speed,
        profile.cap,
        profile.acceleration * scale**2,
        2 * line.segment_lengths / (speed + np.roll(speed, -1)),
        profile.sweeps,
    )


def _audited_profile(
    line,
    audit_line,
    parameters,
    road,
    limits,
    ceiling,
    step,
    *,
    local=False,
    envelope_type=ForceEnvelope,
    slowing=False,
):
    reserve, cache = np.zeros(len(line.station)), {}
    period = len(line.station) * line.station[1]
    for _ in range(RESERVE_TRIALS if slowing else 1):
        profile = solve_profile(
            line,
            parameters,
            road,
            limits,
            ceiling,
            step,
            local=local,
            envelope_type=envelope_type,
            slowing=slowing,
            reserve=reserve,
            cache=cache,
        )
        if not slowing:
            break
        # A few dense samples exceed the solver's coarser ones by a fraction of a
        # percent. Hold force back around them instead of slowing the whole lap.
        stats = profile_report(
            profile, line, audit_line, parameters, road, limits, envelope_type
        )
        if stats["force_feasible"]:
            stats["peak_local_force_reserve"] = float(reserve.max())
            stats["local_force_reserve_share"] = float((reserve > 0).mean())
            return profile, {**stats, "speed_reserve_factor": 1.0}
        bad = np.array(stats["force_violation_stations_m"])[:, None]
        excess = np.maximum(stats["force_violation_excess"], 0)[:, None]
        away = np.abs((line.station - bad + period / 2) % period - period / 2)
        reserve += np.where(
            away <= RESERVE_REACH_M, 1.5 * excess + RESERVE_STEP, 0
        ).max(axis=0)
    for scale in (1.0, 0.998, 0.995, 0.99, 0.98, 0.96):
        candidate = _scaled_profile(profile, line, scale)
        if candidate.speed.min() < MIN_PLAN_SPEED_MPS - 1e-8:
            break
        stats = profile_report(
            candidate, line, audit_line, parameters, road, limits, envelope_type
        )
        if stats["force_feasible"]:
            return candidate, {**stats, "speed_reserve_factor": scale}
    raise ValueError("No speed profile passed the finer-grid force audit")


def reprofile_plans(
    track,
    parameters,
    road,
    limits,
    source_path,
    ceilings,
    output,
    *,
    braking_mps2=None,
    acceleration_mps2=None,
):
    """Recompute speed envelopes on an already certified, unchanged spline."""
    source = RacingPlan.load(source_path)
    old_context = source.metadata["context"]
    source.check_context(
        track, parameters, road, limits, old_context["speed_ceiling_mps"]
    )
    if braking_mps2 is not None:
        limits = replace(limits, braking_mps2=braking_mps2)
    if acceleration_mps2 is not None:
        limits = replace(limits, acceleration_mps2=acceleration_mps2)
    settings = PlannerSettings(**source.metadata["settings"])
    footprint = Footprint(**source.metadata["footprint"])
    with np.load(source_path, allow_pickle=False) as archive:
        coefficients = archive["offset_coefficients_m"]
        xyz = archive["xyz_m"]
    coarse_count = station_count(track.length_m, settings.profile_spacing_m)
    fine_count = max(
        2 * coarse_count, station_count(track.length_m, 2 * settings.audit_spacing_m)
    )
    line = StationGrid(track, coarse_count, len(coefficients), footprint).line(
        coefficients
    )
    fine_line = StationGrid(track, fine_count, len(coefficients), footprint).line(
        coefficients
    )
    if not np.array_equal(
        source.station, np.r_[fine_line.station, track.length_m]
    ) or not np.allclose(
        xyz, np.vstack((fine_line.position, fine_line.position[0])), rtol=0, atol=1e-8
    ):
        raise ValueError("Reprofiled geometry differs from the certified source line")

    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Use a new empty reprofile directory: {output}")
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    report_path = output / "optimization-report.json"
    report = {
        "mode": "fixed-line",
        "source_plan_sha256": source.metadata["plan_sha256"],
        "speed_grid_max_mps": MAX_SPEED_GRID_MPS,
        "plans": {},
    }
    _json(report_path, report)
    for pace in ceilings:
        name = f"pace-{pace:g}" if pace is not None else "unpaced"
        ceiling = None if pace is None else pace / 3.6
        if name in report["plans"]:
            raise ValueError(f"Duplicate requested pace profile: {name}")
        profile, stats = _audited_profile(
            line,
            fine_line,
            parameters,
            road,
            limits,
            ceiling,
            settings.speed_step_mps,
            local=True,
        )
        if abs(stats["time_discretization_delta_s"]) > 0.10:
            raise ValueError(
                f"The finer-grid travel time differs by more than 0.10 s: {name}"
            )
        safety_bound = MAX_SPEED_GRID_MPS if ceiling is None else ceiling
        stats["effective_upper_speed_binding_samples"] = int(
            np.isclose(profile.speed, safety_bound, rtol=0, atol=1e-7).sum()
        )
        metadata = {
            "context": _context(track, parameters, road, limits, safety_bound),
            "variant": name,
            "settings": source.metadata["settings"],
            "footprint": source.metadata["footprint"],
            "geometry": source.metadata["geometry"],
            "profile": stats,
            "pace_ceiling_kmh": pace,
            "source_plan_sha256": source.metadata["plan_sha256"],
        }
        folder = output / name
        _write_plan(folder, track, coefficients, line, fine_line, profile, metadata)
        _json(
            folder / "expert-settings.json",
            {
                "limits": asdict(limits),
                "speed_ceiling_mps": safety_bound,
            },
        )
        report["plans"][name] = {
            "artifact": f"{name}/plan.npz",
            "pace_ceiling_kmh": pace,
            "geometry": metadata["geometry"],
            "profile": stats,
        }
        _json(report_path, report)
    return report


def optimize_plans(
    track,
    parameters,
    road,
    limits: SpaPlanLimits,
    ceiling,
    settings,
    footprint,
    output,
):
    """Export the reference, curvature and bounded time-search plans in a fresh directory."""
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Use a new empty plan directory: {output}")
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    coarse_count = station_count(track.length_m, settings.profile_spacing_m)
    fine_count = max(
        2 * coarse_count, station_count(track.length_m, 2 * settings.audit_spacing_m)
    )
    knots = station_count(track.length_m, settings.knot_spacing_m)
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
    initial, fit = minimum_curvature(coarse, bounds, settings.curvature_iterations)
    context = _context(track, parameters, road, limits, ceiling)
    common = {
        "context": context,
        "settings": asdict(settings),
        "footprint": asdict(footprint),
    }
    report = {
        **common,
        "minimum_curvature_solver": {
            "success": bool(fit.success),
            "message": str(fit.message),
            "iterations": int(fit.nit),
            "objective": float(fit.fun),
        },
        "plans": {},
        "time_trials": [],
    }
    report_path = output / "optimization-report.json"

    def speed_for(coefficients):
        line = coarse.line(coefficients)
        audit_line = fine.line(coefficients)
        profile, stats = _audited_profile(
            line, audit_line, parameters, road, limits, ceiling, settings.speed_step_mps
        )
        return line, audit_line, profile, stats

    def check(coefficients, speed_result, require_margin=True):
        line, audit_line, profile, stats = speed_result
        geometry = geometry_report(
            fine, audit_line, footprint, require_margin=require_margin
        )
        geometry.update(seam_report(seam.line(coefficients)))
        geometry["feasible"] = geometry["feasible"] and geometry["seam_continuous"]
        geometry["coarse_to_fine_length_delta_m"] = geometry["path_length_m"] - float(
            line.segment_lengths.sum()
        )
        geometry["coarse_to_fine_peak_curvature_delta_inv_m"] = geometry[
            "peak_abs_curvature_inv_m"
        ] - float(np.abs(line.curvature).max())
        geometry["discretization_checks_passed"] = bool(
            abs(stats["time_discretization_delta_s"]) <= 0.10
            and abs(geometry["coarse_to_fine_length_delta_m"]) <= 0.10
        )
        return geometry, (
            line,
            audit_line,
            profile,
            {**common, "geometry": geometry, "profile": stats},
        )

    def save(name, coefficients, checked):
        line, audit_line, profile, metadata = checked
        _write_plan(
            output / name,
            track,
            coefficients,
            line,
            audit_line,
            profile,
            {**metadata, "variant": name},
        )
        report["plans"][name] = {
            "artifact": f"{name}/plan.npz",
            "geometry": metadata["geometry"],
            "profile": metadata["profile"],
        }
        _json(report_path, report)

    _json(report_path, report)
    reference = np.zeros(knots)
    # Arm B isolates the speed-profile change. Report its uncertainty-margin
    # shortfall separately from physical footprint clearance.
    try:
        geometry, checked = check(reference, speed_for(reference), require_margin=False)
    except ValueError as error:
        report["reference_error"] = str(error)
        _json(report_path, report)
        raise
    if not geometry["feasible"] or not geometry["discretization_checks_passed"]:
        report["reference_rejection"] = geometry
        _json(report_path, report)
        raise ValueError("The fixed reference line failed its dense audit")
    save("reference", reference, checked)

    history = report["minimum_curvature_attempts"] = []
    for fraction in (1.0, 0.5, 0.25, 0.0):
        coefficients = initial + fraction * (fit.x - initial)
        try:
            geometry, checked = check(coefficients, speed_for(coefficients))
        except ValueError as error:
            history.append({"solver_step_fraction": fraction, "error": str(error)})
            continue
        history.append({"solver_step_fraction": fraction, "geometry": geometry})
        if geometry["feasible"] and geometry["discretization_checks_passed"]:
            break
    else:
        _json(report_path, report)
        raise ValueError("No minimum-curvature iterate passed the dense audit")
    save("minimum-curvature", coefficients, checked)

    # Use low-speed regions to propose localized changes. Accept on full
    # lap traversal time with a newly solved speed envelope, never on this proxy.
    line, _, profile, _ = checked
    incumbent_time = profile.time_s
    centers = []
    for index in np.argsort(profile.speed):
        station = float(line.station[2 * index])
        if all(
            abs(
                (station - s + track.length_m / 2) % track.length_m - track.length_m / 2
            )
            > 160
            for s in centers
        ):
            centers.append(station)
        if len(centers) >= max(1, (settings.time_trials + 1) // 2):
            break
    knot_station = np.linspace(0, track.length_m, knots, endpoint=False)
    for trial in range(settings.time_trials):
        station = centers[(trial // 2) % len(centers)]
        distance = (
            knot_station - station + track.length_m / 2
        ) % track.length_m - track.length_m / 2
        bump = np.maximum(0, 1 - (distance / 65.0) ** 2) ** 2
        step = settings.time_step_m * (1 if trial % 2 == 0 else -1)
        proposal = np.clip(coefficients + step * bump, *bounds)
        entry = {
            "trial": trial + 1,
            "station_m": station,
            "step_m": step,
            "accepted": False,
        }
        report["time_trials"].append(entry)
        try:
            result = speed_for(proposal)
        except ValueError as error:
            entry["error"] = str(error)
        else:
            time = result[2].time_s
            entry["estimated_lap_time_s"] = time
            if time < incumbent_time - 0.001:
                geometry, candidate = check(proposal, result)
                entry["geometry"] = geometry
                if geometry["feasible"] and geometry["discretization_checks_passed"]:
                    coefficients, checked, incumbent_time = proposal, candidate, time
                    entry.update(
                        accepted=True, offset_coefficients_m=coefficients.tolist()
                    )
        _json(report_path, report)
    report["minimum_time_status"] = (
        "improved feasible incumbent"
        if any(item["accepted"] for item in report["time_trials"])
        else "retained minimum-curvature incumbent"
    )
    save("minimum-time", coefficients, checked)
    return report
