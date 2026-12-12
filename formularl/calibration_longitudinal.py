"""Group-weighted longitudinal envelopes from native timing and car speed."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import minimize

from formularl.calibration_data import CalibrationLap
from formularl.vehicle_dynamics import Control, PointMassModel, PointMassState
from formularl.vehicle_forces import (
    STANDARD_GRAVITY_M_S2,
    RoadPlane,
    VehicleParameters,
    drive_force,
)

THROTTLE_MIN_PCT = 98.0
FIT_SPEED_MIN_MPS = 60.0
MAX_GAP_S = 0.60
FIT_LATERAL_MAX_MPS2 = 0.5 * STANDARD_GRAVITY_M_S2
WINDOW_HALF_S = 0.65
SHIFT_GUARD_S = 0.20
# Dry-air estimate for the Belgian GP qualifying pressure and temperature.
RHO_KG_M3 = 1.14
POWER_BOUNDS_W = (600_000.0, 760_000.0)
DRAG_CLOSED_BOUNDS_M2 = (1.10, 1.70)
DRAG_OPEN_BOUNDS_M2 = (0.85, 1.30)
ROBUST_SCALE_MPS2 = 0.75
ENVELOPE_QUANTILE = 0.85
MIN_TRACE_S = 1.0
SPEED_BINS_KMH = (0, 140, 180, 216, 240, 270, 300, 330, 380)


@dataclass(frozen=True, slots=True)
class LongitudinalData:
    samples: pd.DataFrame
    selection: dict


@dataclass(frozen=True, slots=True)
class LongitudinalFit:
    candidates: dict[str, VehicleParameters]
    summary: dict


@dataclass(frozen=True, slots=True)
class LongitudinalEvaluation:
    summary: dict
    samples: pd.DataFrame
    traces: pd.DataFrame


def _runs(mask: NDArray, time: NDArray, drs: NDArray) -> NDArray[np.int64]:
    """Label contiguous native qualifying intervals, separated at any DRS edge."""
    elapsed = np.diff(time)
    starts = (
        mask
        & np.r_[
            True,
            (~mask[:-1])
            | (elapsed <= 0)
            | (elapsed > MAX_GAP_S)
            | (drs[1:] != drs[:-1]),
        ]
    )
    return np.where(mask, np.cumsum(starts), 0)


def _lap_samples(lap: CalibrationLap, demand: NDArray | None) -> pd.DataFrame:
    native = lap.car
    within = native["within_recorded_lap"].to_numpy(dtype=bool)
    car = native.loc[within].copy().reset_index(drop=True)
    if car.empty:
        raise ValueError(f"{lap.key} has no native car samples inside the lap.")
    car.insert(0, "lap", lap.key)
    time = car["lap_time_s"].to_numpy(dtype=float)
    speed = car["speed_mps"].to_numpy(dtype=float)
    if not np.isfinite(time).all() or (np.diff(time) <= 0).any():
        raise ValueError(f"{lap.key} has an invalid native car time axis.")
    throttle = car["throttle_pct"].to_numpy(dtype=float)
    brake = car["brake"].to_numpy(dtype=bool, na_value=False)
    drs = car["drs_open"].astype("Float64").to_numpy(dtype=float, na_value=np.nan)
    gear = car["gear"].to_numpy(dtype=float)
    if demand is None:
        lateral = np.full(time.shape, np.nan)
    else:
        lateral = np.abs(np.asarray(demand, dtype=float)[within])
    valid_speed = np.isfinite(speed) & (speed > 0)
    full_throttle = (throttle >= THROTTLE_MIN_PCT) & ~brake
    known_drs = np.isin(drs, (0.0, 1.0))
    known_gear = np.isfinite(gear) & (gear > 0)
    stable_base = valid_speed & known_drs & known_gear
    wot_run = _runs(full_throttle & stable_base, time, drs)
    lateral_low = np.isfinite(lateral) & (lateral <= FIT_LATERAL_MAX_MPS2)
    grade_known = np.isfinite(car["grade"].to_numpy(dtype=float))
    trace_run = _runs(
        full_throttle & stable_base & lateral_low & grade_known, time, drs
    )

    n = len(car)
    supported = np.zeros(n, dtype=bool)
    wot_stable = np.zeros(n, dtype=bool)
    brake_stable = np.zeros(n, dtype=bool)
    gear_stable = np.zeros(n, dtype=bool)
    window_lateral = np.full(n, np.nan)
    lower = np.searchsorted(time, time - WINDOW_HALF_S, side="right") - 1
    upper = np.searchsorted(time, time + WINDOW_HALF_S)
    lower_gear = (
        np.searchsorted(time, time - WINDOW_HALF_S - SHIFT_GUARD_S, side="right") - 1
    )
    upper_gear = np.searchsorted(time, time + WINDOW_HALF_S + SHIFT_GUARD_S)
    for row in np.flatnonzero((lower >= 0) & (upper < n)):
        start, stop = lower[row], upper[row] + 1
        span = slice(start, stop)
        supported[row] = (np.diff(time[span]) <= MAX_GAP_S).all() and valid_speed[
            span
        ].all()
        wot_stable[row] = wot_run[row] > 0 and (wot_run[span] == wot_run[row]).all()
        brake_stable[row] = (
            brake[span].all() and known_drs[row] and (drs[span] == drs[row]).all()
        )
        if lower_gear[row] >= 0 and upper_gear[row] < n:
            guard = slice(lower_gear[row], upper_gear[row] + 1)
            gear_stable[row] = known_gear[row] and (gear[guard] == gear[row]).all()
        if np.isfinite(lateral[span]).all():
            window_lateral[row] = lateral[span].max()

    car["full_throttle"] = full_throttle
    car["wot_event"] = wot_run
    car["trace_event"] = trace_run
    car["lateral_demand_mps2"] = lateral
    car["window_lateral_max_mps2"] = window_lateral
    car["grade_supported"] = grade_known
    car["window_supported"] = supported & np.isfinite(car["acceleration_mps2"])
    car["stable_wot"] = wot_stable
    car["stable_brake"] = brake_stable
    car["stable_gear"] = gear_stable
    car["drs_known"] = known_drs
    car["drs_open"] = drs
    return car


def prepare_longitudinal(
    laps: Sequence[CalibrationLap],
    lateral_demand_mps2: Mapping[str, NDArray] | None = None,
) -> LongitudinalData:
    """Select power-limited windows and retain excluded native rows for diagnostics."""
    if not laps:
        raise ValueError("Longitudinal preparation requires at least one complete lap.")
    demands = lateral_demand_mps2 if lateral_demand_mps2 is not None else {}
    samples = pd.concat(
        [_lap_samples(lap, demands.get(lap.key)) for lap in laps], ignore_index=True
    )
    selection: dict = {
        "throttle_min_pct": THROTTLE_MIN_PCT,
        "fit_speed_min_mps": FIT_SPEED_MIN_MPS,
        "lateral_demand_max_mps2": FIT_LATERAL_MAX_MPS2,
        "native_gap_limit_s": MAX_GAP_S,
        "window_half_s": WINDOW_HALF_S,
        "shift_guard_s": SHIFT_GUARD_S,
        "by_lap": {},
    }
    criteria = {
        "near_full_throttle_no_brake": samples["full_throttle"],
        "supported_acceleration_window": samples["window_supported"],
        "stable_throttle_brake_gear_and_drs": samples["stable_wot"],
        "gear_constant_with_guard": samples["stable_gear"],
        "power_limited_speed_band": samples["speed_mps"] >= FIT_SPEED_MIN_MPS,
        "supported_grade": samples["grade_supported"],
        "low_supported_lateral_demand": (
            samples["window_lateral_max_mps2"] <= FIT_LATERAL_MAX_MPS2
        ),
    }
    kept = np.ones(len(samples), dtype=bool)
    counts = {"native_rows_in_lap": len(samples)}
    for name, criterion in criteria.items():
        excluded = kept & ~criterion.to_numpy(dtype=bool)
        counts[f"excluded_{name}"] = int(excluded.sum())
        kept &= ~excluded
    samples["fit_eligible"] = kept
    counts["fit_rows"] = int(kept.sum())
    selection["counts"] = counts
    for lap_key, group in samples.groupby("lap", sort=False):
        good = group.loc[group["fit_eligible"]]
        by_drs = good.groupby("drs_open", sort=False)["wot_event"].nunique()
        selection["by_lap"][lap_key] = {
            "native_rows": len(group),
            "fit_rows": len(good),
            "closed_fit_events": int(by_drs.get(0.0, 0)),
            "open_fit_events": int(by_drs.get(1.0, 0)),
            "braking_windows": int(
                (group["stable_brake"] & group["window_supported"]).sum()
            ),
            "gear_transient_full_throttle_rows": int(
                (
                    group["full_throttle"]
                    & ~group["stable_gear"]
                    & group["window_supported"]
                ).sum()
            ),
        }
    return LongitudinalData(samples, selection)


def _weights(samples: pd.DataFrame) -> NDArray:
    """Equalize DRS mode, lap within mode, and event within lap."""
    mode = samples.groupby("drs_open", sort=False)
    lap = samples.groupby(["drs_open", "lap"], sort=False)
    event = samples.groupby(["drs_open", "lap", "wot_event"], sort=False)
    return 1.0 / (
        mode.ngroups
        * mode["lap"].transform("nunique").to_numpy()
        * lap["wot_event"].transform("nunique").to_numpy()
        * event["wot_event"].transform("size").to_numpy()
    )


@dataclass(frozen=True, slots=True)
class _Envelope:
    observation: NDArray
    power: NDArray
    drag: NDArray
    fixed: NDArray
    weights: NDArray

    def prediction(self, power_ratio: float, drag_scale: float) -> NDArray:
        return self.fixed + self.power * power_ratio + self.drag * drag_scale

    def loss(self, residual: NDArray, quantile: float) -> tuple[float, NDArray]:
        asymmetry = 2 * np.where(residual < 0, quantile, 1 - quantile)
        radius = np.hypot(1.0, residual / ROBUST_SCALE_MPS2)
        derivative = self.weights * asymmetry * residual / radius
        energy = self.weights * asymmetry * residual**2 / (radius + 1)
        return float(energy.sum()), derivative


def _envelope(
    rows: pd.DataFrame,
    p: VehicleParameters,
    *,
    rho: float = RHO_KG_M3,
    flat: bool = False,
) -> _Envelope:
    """Power-limited straight branch of the point-mass force balance, vectorized."""
    speed = rows["speed_mps"].to_numpy()
    grade = np.zeros(len(rows)) if flat else np.arctan(rows["grade"].to_numpy())
    dynamic_pressure = 0.5 * rho * speed**2
    drs_open = rows["drs_open"].to_numpy(dtype=bool)
    drag = np.where(drs_open, p.aero_open.drag_area_m2, p.aero_closed.drag_area_m2)
    downforce = np.where(
        drs_open, p.aero_open.downforce_area_m2, p.aero_closed.downforce_area_m2
    )
    coast = -STANDARD_GRAVITY_M_S2 * np.sin(grade)
    rolling = -p.rolling_resistance_coefficient * (
        STANDARD_GRAVITY_M_S2 * np.cos(grade) + dynamic_pressure * downforce / p.mass_kg
    )
    return _Envelope(
        rows["acceleration_mps2"].to_numpy(),
        p.max_wheel_power_w / (p.mass_kg * speed),
        -dynamic_pressure * drag / p.mass_kg,
        coast + rolling,
        _weights(rows),
    )


def _drag_bounds(nominal: VehicleParameters) -> tuple[float, float]:
    closed, opened = nominal.aero_closed.drag_area_m2, nominal.aero_open.drag_area_m2
    return (
        max(DRAG_CLOSED_BOUNDS_M2[0] / closed, DRAG_OPEN_BOUNDS_M2[0] / opened),
        min(DRAG_CLOSED_BOUNDS_M2[1] / closed, DRAG_OPEN_BOUNDS_M2[1] / opened),
    )


def _solve(
    envelope: _Envelope,
    nominal: VehicleParameters,
    *,
    fixed_drag: float | None = None,
    quantile: float = ENVELOPE_QUANTILE,
) -> dict:
    powers = tuple(x / nominal.max_wheel_power_w for x in POWER_BOUNDS_W)
    bounds = [powers] if fixed_drag is not None else [powers, _drag_bounds(nominal)]
    basis = envelope.power[:, None]
    if fixed_drag is None:
        basis = np.column_stack((envelope.power, envelope.drag))
    history = []

    def loss(ratios: NDArray) -> tuple[float, NDArray]:
        power_ratio = float(ratios[0])
        drag_scale = float(ratios[1]) if fixed_drag is None else fixed_drag
        residual = envelope.prediction(power_ratio, drag_scale) - envelope.observation
        cost, derivative = envelope.loss(residual, quantile)
        history.append(
            {
                "power_w": power_ratio * nominal.max_wheel_power_w,
                "drag_scale": drag_scale,
                "score_mps2": float(np.sqrt(2 * cost)),
            }
        )
        return cost, derivative @ basis

    fit = minimize(
        loss,
        np.ones(len(bounds)),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 200, "maxls": 60},
    )
    active_bounds = {}
    for label, value, (lower, upper) in zip(
        ("power_w", "drag_scale"), fit.x, bounds, strict=False
    ):
        if abs(value - lower) < 1e-8:
            active_bounds[label] = "lower"
        elif abs(value - upper) < 1e-8:
            active_bounds[label] = "upper"
    fitted = {
        "power_w": float(fit.x[0] * nominal.max_wheel_power_w),
        "drag_scale": float(fit.x[1]) if fixed_drag is None else fixed_drag,
        "score_mps2": float(np.sqrt(2 * fit.fun)),
        "success": bool(fit.success),
        "message": str(fit.message),
        "iterations": int(fit.nit),
        "evaluations": int(fit.nfev),
        "active_bounds": active_bounds,
        "history": history,
    }
    if not fit.success:
        raise RuntimeError(f"Longitudinal fit failed: {fit.message}")
    return fitted


def _profile(nominal: VehicleParameters, fit: dict) -> VehicleParameters:
    scale = fit["drag_scale"]
    return replace(
        nominal,
        max_wheel_power_w=fit["power_w"],
        aero_closed=replace(
            nominal.aero_closed, drag_area_m2=scale * nominal.aero_closed.drag_area_m2
        ),
        aero_open=replace(
            nominal.aero_open, drag_area_m2=scale * nominal.aero_open.drag_area_m2
        ),
    )


def _check_power_branch(
    rows: pd.DataFrame, nominal: VehicleParameters, envelope: _Envelope
) -> float:
    """Verify speed, traction and contact assumptions against the force model."""
    maximum = replace(nominal, max_wheel_power_w=POWER_BOUNDS_W[1])
    model = PointMassModel(maximum)
    power_ratio = maximum.max_wheel_power_w / nominal.max_wheel_power_w
    predicted = envelope.prediction(power_ratio, 1.0)
    difference = []
    for sample, expected in zip(rows.itertuples(index=False), predicted, strict=True):
        derivative, forces = model.evaluate(
            PointMassState(speed_mps=sample.speed_mps),
            Control(throttle=1.0, drs_open=bool(sample.drs_open)),
            RoadPlane(
                grade_rad=float(np.arctan(sample.grade)), air_density_kg_m3=RHO_KG_M3
            ),
        )
        if forces.status != "ok":
            raise RuntimeError(f"Unsupported point-mass contact in {sample.lap}.")
        difference.append(abs(derivative.speed_mps - expected))
    max_difference = max(difference)
    if max_difference > 1e-8:
        raise RuntimeError(
            "Selected windows include a non-power-limited point-mass state."
        )
    return max_difference


def _sensitivity(
    rows: pd.DataFrame, nominal: VehicleParameters, envelope: _Envelope
) -> dict:
    speed = rows["speed_mps"].to_numpy()
    opened = rows["drs_open"].to_numpy(dtype=bool)
    q_pa = 0.5 * RHO_KG_M3 * speed**2
    downforce = np.where(
        opened,
        nominal.aero_open.downforce_area_m2,
        nominal.aero_closed.downforce_area_m2,
    )
    aero_rolling = q_pa * downforce / nominal.mass_kg
    slopes = {
        "power_ratio": envelope.power,
        "shared_drag_scale": envelope.drag,
        "closed_drag_ratio": np.where(opened, 0, envelope.drag),
        "open_drag_ratio": np.where(opened, envelope.drag, 0),
        "mass_ratio": -(
            envelope.power
            + envelope.drag
            - nominal.rolling_resistance_coefficient * aero_rolling
        ),
        "deployment_ratio": envelope.power,
        "rolling_ratio": -nominal.rolling_resistance_coefficient
        * (
            STANDARD_GRAVITY_M_S2 / np.sqrt(1 + rows["grade"].to_numpy() ** 2)
            + aero_rolling
        ),
    }
    columns = (
        np.column_stack(list(slopes.values())) * np.sqrt(envelope.weights)[:, None]
    )
    rms = np.linalg.norm(columns, axis=0)
    unit_columns = np.divide(columns, rms, out=np.zeros_like(columns), where=rms > 0)
    sv = np.linalg.svd(unit_columns, compute_uv=False)
    free = columns[:, :2]
    free_sv = np.linalg.svd(free, compute_uv=False)
    return {
        "parameters": list(slopes),
        "weighted_rms_mps2_per_1pct": (rms / 100).tolist(),
        "weighted_unit_column_cosines": (unit_columns.T @ unit_columns).tolist(),
        "all_unit_column_singular_values": sv.tolist(),
        "all_unit_column_numerical_rank": int(np.linalg.matrix_rank(unit_columns)),
        "power_shared_drag_singular_values_mps2": free_sv.tolist(),
        "power_shared_drag_condition_number": (
            float(free_sv[0] / free_sv[-1])
            if len(free_sv) == 2 and free_sv[-1] > 0
            else None
        ),
    }


def _blocked_refits(
    rows: pd.DataFrame, nominal: VehicleParameters, seed: int, replicates: int
) -> dict:
    laps = [group for _, group in rows.groupby("lap", sort=False)]
    unit = "whole lap"
    if len(laps) < 3:
        unit = "contiguous WOT/DRS event, stratified by observed DRS mode"
        strata = [
            [event for _, event in mode.groupby(["lap", "wot_event"], sort=False)]
            for _, mode in rows.groupby("drs_open", sort=False)
        ]
    else:
        strata = [laps]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replicates):
        resampled = []
        for blocks in strata:
            for index in rng.integers(len(blocks), size=len(blocks)):
                block = blocks[index].copy()
                draw = len(resampled)
                if unit == "whole lap":
                    block["lap"] = f"{block['lap'].iloc[0]}|draw{draw}"
                else:
                    block["wot_event"] = draw
                resampled.append(block)
        envelope = _envelope(pd.concat(resampled, ignore_index=True), nominal)
        fits = {
            "power_only": _solve(envelope, nominal, fixed_drag=1.0),
            "power_shared_drag": _solve(envelope, nominal),
        }
        draws.append(
            {
                name: {key: value for key, value in fit.items() if key != "history"}
                for name, fit in fits.items()
            }
        )

    percentiles = (5, 50, 95)
    boundaries = {}
    if draws:
        boundaries = {
            name: {
                field: np.percentile(
                    [draw[name][field] for draw in draws], percentiles
                ).tolist()
                for field in ("power_w", "drag_scale")
            }
            for name in draws[0]
        }
    return {
        "unit": unit,
        "blocks_by_stratum": [len(blocks) for blocks in strata],
        "seed": seed,
        "replicates": replicates,
        "percentiles": list(percentiles),
        "empirical_spread": boundaries,
        "fits": draws,
    }


def fit_longitudinal(
    data: LongitudinalData,
    nominal: VehicleParameters,
    *,
    seed: int = 1171,
    bootstrap_replicates: int = 32,
) -> LongitudinalFit:
    """Fit a fixed-drag and a common-DRS-drag-scale effective power envelope."""
    rows = data.samples.loc[data.samples["fit_eligible"]]
    events = rows.groupby(["lap", "wot_event"], sort=False).ngroups
    if len(rows) < 6 or events < 2:
        raise ValueError(
            f"Longitudinal fit needs six windows and two WOT events, found {len(rows)} and {events}."
        )
    base = _envelope(rows, nominal)
    force_model_defect = _check_power_branch(rows, nominal, base)
    fits = {
        "power_only": _solve(base, nominal, fixed_drag=1.0),
        "power_shared_drag": _solve(base, nominal),
    }
    candidates = {
        "nominal": nominal,
        **{name: _profile(nominal, fit) for name, fit in fits.items()},
    }
    nominal_loss, _ = base.loss(
        base.prediction(1.0, 1.0) - base.observation, ENVELOPE_QUANTILE
    )
    profiles = [
        _solve(base, nominal, fixed_drag=float(scale))
        for scale in np.linspace(*_drag_bounds(nominal), num=11)
    ]
    scenarios = {
        "flat_grade": (_envelope(rows, nominal, flat=True), nominal, ENVELOPE_QUANTILE),
        "low_air_density": (
            _envelope(rows, nominal, rho=1.11),
            nominal,
            ENVELOPE_QUANTILE,
        ),
        "high_air_density": (
            _envelope(rows, nominal, rho=1.18),
            nominal,
            ENVELOPE_QUANTILE,
        ),
        "lower_envelope_quantile": (base, nominal, 0.70),
        "higher_envelope_quantile": (base, nominal, 0.95),
    }
    for name, assumptions in {
        "lower_running_mass": replace(nominal, mass_kg=800.0),
        "higher_running_mass": replace(nominal, mass_kg=825.0),
        "lower_rolling_resistance": replace(
            nominal, rolling_resistance_coefficient=0.008
        ),
        "higher_rolling_resistance": replace(
            nominal, rolling_resistance_coefficient=0.025
        ),
    }.items():
        scenarios[name] = (_envelope(rows, assumptions), assumptions, ENVELOPE_QUANTILE)
    strict = rows.loc[rows["window_lateral_max_mps2"] <= 0.30 * STANDARD_GRAVITY_M_S2]
    if len(strict) >= 6 and strict.groupby(["lap", "wot_event"]).ngroups >= 2:
        scenarios["lateral_demand_below_0_30g"] = (
            _envelope(strict, nominal),
            nominal,
            ENVELOPE_QUANTILE,
        )
    alternative_fits = {
        name: {
            "rows": len(envelope.observation),
            "asymmetry_quantile": quantile,
            "mass_kg": profile.mass_kg,
            "rolling_resistance_coefficient": profile.rolling_resistance_coefficient,
            "power_only": _solve(envelope, profile, fixed_drag=1.0, quantile=quantile),
            "power_shared_drag": _solve(envelope, profile, quantile=quantile),
        }
        for name, (envelope, profile, quantile) in scenarios.items()
    }
    return LongitudinalFit(
        candidates,
        {
            "power_bounds_w": list(POWER_BOUNDS_W),
            "shared_drag_scale_bounds": list(_drag_bounds(nominal)),
            "air_density_kg_m3": RHO_KG_M3,
            "air_density_sensitivity_values_kg_m3": [1.11, 1.18],
            "nominal_score_mps2": float(np.sqrt(2 * nominal_loss)),
            "robust_loss_scale_mps2": ROBUST_SCALE_MPS2,
            "envelope_asymmetry_quantile": ENVELOPE_QUANTILE,
            "objective": "DRS, lap and contiguous-event balanced asymmetric pseudo-Huber acceleration residual",
            "optimizer": "L-BFGS-B with exact gradient, initial power and drag ratios both 1",
            "force_model_max_defect_mps2": force_model_defect,
            "fits": fits,
            "drag_profiles": profiles,
            "scenarios": alternative_fits,
            "sensitivity": _sensitivity(rows, nominal, base),
            "blocked_refits": _blocked_refits(
                rows, nominal, seed, bootstrap_replicates
            ),
        },
    )


def _statistics(values: NDArray | pd.Series) -> dict:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return {"rows": 0}
    q05, q50, q95 = np.percentile(finite, [5, 50, 95])
    return {
        "rows": len(finite),
        "mean": float(finite.mean()),
        "rmse": float(np.sqrt(np.mean(finite**2))),
        "p05": float(q05),
        "median": float(q50),
        "p95": float(q95),
        "min": float(finite.min()),
        "max": float(finite.max()),
    }


def _model_samples(
    samples: pd.DataFrame, parameters: VehicleParameters
) -> pd.DataFrame:
    rows = samples.copy()
    speed = rows["speed_mps"].to_numpy(dtype=float)
    finite = np.isfinite(speed) & (speed > 0) & rows["drs_known"].to_numpy(dtype=bool)
    model = PointMassModel(parameters)
    predicted = np.full((len(rows), 6), np.nan)
    acceleration_bound_limiter = np.full(len(rows), "unsupported", dtype=object)
    for idx, row in enumerate(rows.itertuples(index=False)):
        if not finite[idx]:
            continue
        road = RoadPlane(
            grade_rad=float(np.arctan(row.grade)) if row.grade_supported else 0.0,
            air_density_kg_m3=RHO_KG_M3,
        )
        state = PointMassState(speed_mps=row.speed_mps)
        demand = Control(throttle=1.0, drs_open=bool(row.drs_open))
        drive, drive_force_diag = model.evaluate(state, demand, road)
        demand = Control(brake=1.0, drs_open=bool(row.drs_open))
        brake, brake_force_diag = model.evaluate(state, demand, road)
        if drive_force_diag.status != "ok" or brake_force_diag.status != "ok":
            raise RuntimeError(
                f"Unsupported point-mass contact in {row.lap} at {row.lap_time_s} s."
            )
        passive_fx_n = drive_force_diag.net_body_fx_n - drive_force_diag.tyre_body_fx_n
        tyre_demand_n = parameters.mass_kg * row.acceleration_mps2 - passive_fx_n
        brake_demand_fraction = np.maximum(0.0, -tyre_demand_n) / max(
            1e-10, -brake_force_diag.tyre_body_fx_n
        )
        predicted[idx] = (
            drive.speed_mps,
            brake.speed_mps,
            tyre_demand_n,
            tyre_demand_n * row.speed_mps if row.full_throttle else np.nan,
            brake_demand_fraction if row.stable_brake else np.nan,
            drive_force_diag.tyre_body_fx_n,
        )
        requested_force = drive_force(parameters, row.speed_mps)
        if drive_force_diag.rear.fx_n < requested_force - 1e-7:
            acceleration_bound_limiter[idx] = "rear_traction"
        elif requested_force == parameters.max_drive_force_n:
            acceleration_bound_limiter[idx] = "drive_force_ceiling"
        else:
            acceleration_bound_limiter[idx] = "wheel_power"
    columns = (
        "model_drive_acceleration_mps2",
        "model_brake_acceleration_mps2",
        "inferred_tyre_longitudinal_demand_n",
        "inferred_wheel_power_w",
        "inferred_brake_fraction_of_tyre_force_ceiling",
        "model_drive_tyre_force_n",
    )
    rows[list(columns)] = predicted
    rows["model_drive_limiter"] = acceleration_bound_limiter
    rows["drive_residual_mps2"] = (
        rows["model_drive_acceleration_mps2"] - rows["acceleration_mps2"]
    )
    rows["brake_margin_mps2"] = (
        rows["acceleration_mps2"] - rows["model_brake_acceleration_mps2"]
    )
    rows["speed_kmh"] = speed * 3.6
    return rows


def _speed_traces(samples: pd.DataFrame, parameters: VehicleParameters) -> pd.DataFrame:
    model = PointMassModel(parameters)
    rows = []
    supported = samples.loc[samples["trace_event"] > 0]
    for (lap_key, event), group in supported.groupby(
        ["lap", "trace_event"], sort=False
    ):
        time = group["lap_time_s"].to_numpy(dtype=float)
        if time[-1] - time[0] < MIN_TRACE_S:
            continue
        speeds = group["speed_mps"].to_numpy(dtype=float)
        grades = group["grade"].to_numpy(dtype=float)
        drs_open = bool(group["drs_open"].iloc[0])
        stage = PointMassState(speed_mps=speeds[0])
        trace = np.r_[speeds[0], np.zeros(len(time) - 1)]
        control = Control(throttle=1.0, drs_open=drs_open)
        for i, dt in enumerate(np.diff(time), start=1):
            road = RoadPlane(
                grade_rad=float(np.arctan((grades[i - 1] + grades[i]) / 2)),
                air_density_kg_m3=RHO_KG_M3,
            )
            substeps = int(np.ceil(dt / 0.05))
            for _ in range(substeps):
                step = model.step(stage, control, road, dt=dt / substeps)
                if step.status != "ok":
                    raise RuntimeError(
                        f"Point-mass trace failed on {lap_key} event {event}: {step.status}."
                    )
                stage = step.state
            trace[i] = stage.speed_mps
        rows.append(
            pd.DataFrame(
                {
                    "lap": lap_key,
                    "trace_event": event,
                    "lap_time_s": time,
                    "elapsed_s": time - time[0],
                    "drs_open": drs_open,
                    "observed_speed_kmh": speeds * 3.6,
                    "model_speed_kmh": trace * 3.6,
                    "speed_residual_kmh": (trace - speeds) * 3.6,
                }
            )
        )
    if rows:
        return pd.concat(rows, ignore_index=True)
    return pd.DataFrame(
        columns=[
            "lap",
            "trace_event",
            "lap_time_s",
            "elapsed_s",
            "drs_open",
            "observed_speed_kmh",
            "model_speed_kmh",
            "speed_residual_kmh",
        ]
    )


def _by_speed(rows: pd.DataFrame, residual: str) -> list[dict]:
    output = []
    for drs, group in rows.groupby("drs_open", sort=True):
        for lo, hi in pairwise(SPEED_BINS_KMH):
            band = group.loc[group["speed_kmh"].between(lo, hi, inclusive="left")]
            if not band.empty:
                output.append(
                    {
                        "drs_open": bool(drs),
                        "speed_band_kmh": [lo, hi],
                        "observed_acceleration_mps2": _statistics(
                            band["acceleration_mps2"]
                        ),
                        residual: _statistics(band[residual]),
                    }
                )
    return output


def evaluate_longitudinal(
    data: LongitudinalData, parameters: VehicleParameters
) -> LongitudinalEvaluation:
    """Evaluate unchanged criteria, full model limits and open-loop speed traces."""
    samples = _model_samples(data.samples, parameters)
    traces = _speed_traces(samples, parameters)
    fit = samples.loc[samples["fit_eligible"]]
    score = None
    if not fit.empty:
        residual = fit["drive_residual_mps2"].to_numpy()
        loss, _ = _envelope(fit, parameters).loss(residual, ENVELOPE_QUANTILE)
        score = float(np.sqrt(2 * loss))
    native_supported = samples["window_supported"] & samples["drs_known"]
    braking = samples.loc[native_supported & samples["stable_brake"]]
    braking_straight = braking.loc[
        braking["window_lateral_max_mps2"] <= FIT_LATERAL_MAX_MPS2
    ]
    powered = samples.loc[native_supported & samples["full_throttle"]]
    low_speed = powered["speed_mps"] < FIT_SPEED_MIN_MPS
    mode_powered = {
        name: _statistics(fit.loc[fit["drs_open"] == mode, "drive_residual_mps2"])
        for name, mode in (("closed", 0.0), ("open", 1.0))
    }
    endings = traces.groupby(["lap", "trace_event"], sort=False).tail(1)
    trace_summary = {
        "traces": len(endings),
        "duration_s": _statistics(endings["elapsed_s"]),
        "error_kmh": _statistics(traces["speed_residual_kmh"]),
        "end_error_kmh": _statistics(endings["speed_residual_kmh"]),
    }
    by_lap = {}
    for lap_key, group in samples.groupby("lap", sort=False):
        by_lap[lap_key] = {
            "powered_selected": _statistics(
                group.loc[group["fit_eligible"], "drive_residual_mps2"]
            ),
            "braking_margin": _statistics(
                braking.loc[braking["lap"] == lap_key, "brake_margin_mps2"]
            ),
            "trace_end_error_kmh": _statistics(
                endings.loc[endings["lap"] == lap_key, "speed_residual_kmh"]
            ),
        }
    return LongitudinalEvaluation(
        {
            "fit_score_mps2": score,
            "powered": {
                "selected_drive_residual_mps2": _statistics(fit["drive_residual_mps2"]),
                "selected_by_drs": mode_powered,
                "selected_speed_bins": _by_speed(fit, "drive_residual_mps2"),
                "full_throttle_speed_bins": _by_speed(powered, "drive_residual_mps2"),
                "all_supported_full_throttle_drive_residual_mps2": _statistics(
                    powered["drive_residual_mps2"]
                ),
                "gear_transient_full_throttle_drive_residual_mps2": _statistics(
                    powered.loc[~powered["stable_gear"], "drive_residual_mps2"]
                ),
                "low_speed_full_throttle_drive_residual_mps2": _statistics(
                    powered.loc[low_speed, "drive_residual_mps2"]
                ),
                "low_speed_limiters": {
                    str(name): int(count)
                    for name, count in powered.loc[low_speed, "model_drive_limiter"]
                    .value_counts()
                    .items()
                },
                "selected_inferred_wheel_power_w": _statistics(
                    fit["inferred_wheel_power_w"]
                ),
            },
            "braking": {
                "stable_brake_margin_mps2": _statistics(braking["brake_margin_mps2"]),
                "stable_brake_inferred_demand_fraction": _statistics(
                    braking["inferred_brake_fraction_of_tyre_force_ceiling"]
                ),
                "stable_brake_model_limit_exceedance_rows": int(
                    (braking["brake_margin_mps2"] < 0).sum()
                ),
                "stable_brake_flat_grade_fallback_rows": int(
                    (~braking["grade_supported"]).sum()
                ),
                "near_straight_stable_brake_margin_mps2": _statistics(
                    braking_straight["brake_margin_mps2"]
                ),
                "speed_bins": _by_speed(braking, "brake_margin_mps2"),
            },
            "measurement_sensitivity": {
                "acceleration_window_delta_mps2": _statistics(
                    samples["acceleration_window_delta_mps2"]
                ),
                "selected_acceleration_window_delta_mps2": _statistics(
                    fit["acceleration_window_delta_mps2"]
                ),
                "grade_window_delta": _statistics(samples["grade_window_delta"]),
                "selected_grade_window_delta": _statistics(fit["grade_window_delta"]),
            },
            "speed_traces": trace_summary,
            "by_lap": by_lap,
        },
        samples,
        traces,
    )
