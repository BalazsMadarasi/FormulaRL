"""Run independent vehicle-model checks on reproducible analytical roads."""

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import atan2, cos, hypot, radians, sin
from pathlib import Path

import matplotlib
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq, least_squares

from formularl.vehicle_dynamics import (
    BicycleModel,
    Control,
    ForceDiagnostics,
    PointMassModel,
    PointMassState,
    RoadPlane,
    VehicleParameters,
    VehicleState,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "vehicle_dynamics"
CONFIG = ROOT / "configs" / "formula_vehicle.toml"
DT = 0.01
WORK_DT = DT / 4  # Bound the independent trapezoidal work quadrature error.
G = 9.80665
FLAT = RoadPlane()
COAST = Control()
FULL_BRAKE = Control(brake=1.0)

# Absolute thresholds chosen from the scale of each fixture and its sampling.
TOLERANCES = {
    "drag_speed_mps": 2e-6,
    "drag_position_m": 2e-5,
    "drag_work_j": 0.5,
    "rolling_speed_mps": 2e-7,
    "rolling_position_m": 2e-6,
    "straight_speed_mps": 1e-6,
    "terminal_speed_mps": 0.02,
    "constant_brake_time_s": 0.00005,
    "constant_brake_distance_m": 0.0005,
    "grade_accel_mps2": 1e-8,
    "grade_normal_n": 1e-6,
    "bank_accel_mps2": 1e-8,
    "bank_normal_n": 1e-6,
    "bank_lateral_tyre_force_n": 1e-8,
    "bank_zero_lateral_accel_mps2": 0.04,
    "corner_equilibrium_mps2": 1e-6,
    "corner_rollout_drift": 1e-5,
    "ellipse_excess": 1e-12,
    "combined_nonmonotonic_force_n": 1e-8,
    "mirror_residual": 1e-9,
    "lateral_work_defect_j": 2.0,
    "yaw_balance_nm": 1e-8,
    "rk4_10ms_position_m": 0.002,
    "rk4_10ms_yaw_rate_rad_s": 0.0002,
    "near_floor_rk4_terminal_yaw_rate_rad_s": 1e-8,
}


def at_crossing(t: np.ndarray, signal: np.ndarray, target: float) -> float:
    """Interpolate the first increasing threshold crossing on a sampled trace."""
    reached = np.flatnonzero(signal >= target)
    if not reached.size:
        raise ValueError(f"Trace never reached {target:g}.")
    i = int(reached[0])
    if i == 0:
        return float(t[0])
    fraction = (target - signal[i - 1]) / (signal[i] - signal[i - 1])
    return float(t[i - 1] + fraction * (t[i] - t[i - 1]))


def save_figure(fig: plt.Figure, output: Path, name: str) -> None:
    for ax in fig.axes:
        ax.grid(alpha=0.25)
    fig.savefig(output / f"{name}.png", dpi=145)
    plt.close(fig)


def checks(results: dict[str, float]) -> dict[str, dict]:
    if results.keys() != TOLERANCES.keys():
        raise ValueError(
            f"Validation metric mismatch: {results.keys() ^ TOLERANCES.keys()}"
        )
    return {
        key: {
            "error": float(error),
            "limit": TOLERANCES[key],
            "passed": bool(error <= TOLERANCES[key]),
        }
        for key, error in results.items()
    }


@dataclass
class Trace:
    time: np.ndarray
    states: list[VehicleState]
    forces: list[ForceDiagnostics]
    stop_time: float | None

    def state(self, name: str) -> np.ndarray:
        return np.array([getattr(state, name) for state in self.states])

    def force(self, name: str) -> np.ndarray:
        return np.array([getattr(force, name) for force in self.forces])

    def axle(self, end: str, name: str) -> np.ndarray:
        return np.array([getattr(getattr(force, end), name) for force in self.forces])


def rollout(
    model: BicycleModel,
    initial: VehicleState,
    command: Control | Callable[[float], Control],
    duration: float,
    *,
    road: RoadPlane = FLAT,
    dt: float = DT,
    method: str = "rk4",
    record_forces: bool = True,
    stop_at_rest: bool = False,
) -> Trace:
    states = [initial]
    times = [0.0]
    forces = []
    stop_time = None
    state = initial
    for i in range(round(duration / dt)):
        time = i * dt
        control = command(time) if callable(command) else command
        if record_forces:
            forces.append(model.evaluate(state, control, road)[1])
        result = model.step(state, control, road, dt=dt, method=method)
        if result.status not in {"ok", "stationary", "stopped"}:
            raise RuntimeError(f"{result.status} during {method} rollout at {time:g} s")
        state = result.state
        states.append(state)
        times.append((i + 1) * dt)
        if result.stop_time_s is not None:
            stop_time = time + result.stop_time_s
            if stop_at_rest:
                times[-1] = stop_time
                break
    if record_forces:
        control = command(times[-1]) if callable(command) else command
        forces.append(model.evaluate(state, control, road)[1])
    return Trace(np.array(times), states, forces, stop_time)


def neutral_aero(parameters: VehicleParameters) -> VehicleParameters:
    aero = replace(parameters.aero_closed, drag_area_m2=0.0, downforce_area_m2=0.0)
    return replace(parameters, aero_closed=aero, aero_open=aero)


def drag_and_rolling(
    p: VehicleParameters, errors: dict[str, float], output: Path
) -> dict:
    p = replace(p, rolling_resistance_coefficient=0.0)
    model = BicycleModel(p)
    initial = VehicleState(u_mps=80.0)
    trace = rollout(model, initial, COAST, 12.0, dt=WORK_DT)
    u = trace.state("u_mps")
    q = FLAT.air_density_kg_m3 * p.aero_closed.drag_area_m2 / (2 * p.mass_kg)
    closed_speed = initial.u_mps / (1 + q * initial.u_mps * trace.time)
    closed_position = np.log1p(q * initial.u_mps * trace.time) / q
    energy_change = p.mass_kg * (u**2 - initial.u_mps**2) / 2
    work = cumulative_trapezoid(trace.force("drag_x_n") * u, trace.time, initial=0)
    errors["drag_speed_mps"] = float(np.max(np.abs(u - closed_speed)))
    errors["drag_position_m"] = float(
        np.max(np.abs(trace.state("x_m") - closed_position))
    )
    errors["drag_work_j"] = float(np.max(np.abs(energy_change - work)))

    rolling_coefficient = 0.018
    rolling_params = replace(
        neutral_aero(p), rolling_resistance_coefficient=rolling_coefficient
    )
    roll = rollout(BicycleModel(rolling_params), initial, COAST, 12.0)
    accel = -rolling_coefficient * G
    errors["rolling_speed_mps"] = float(
        np.max(np.abs(roll.state("u_mps") - (initial.u_mps + accel * roll.time)))
    )
    errors["rolling_position_m"] = float(
        np.max(
            np.abs(
                roll.state("x_m")
                - (initial.u_mps * roll.time + accel * roll.time**2 / 2)
            )
        )
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].plot(trace.time, u, label="Quadratic drag")
    axes[0].plot(trace.time[::400], closed_speed[::400], ".", label="Closed form")
    axes[0].plot(roll.time, roll.state("u_mps"), label="Rolling only")
    axes[0].set(xlabel="Time (s)", ylabel="Speed (m/s)")
    axes[0].legend()
    axes[1].plot(trace.time, energy_change / 1000, label="Change in kinetic energy")
    axes[1].plot(
        trace.time[::400], work[::400] / 1000, ".", label="Integrated drag work"
    )
    axes[1].set(xlabel="Time (s)", ylabel="Energy (kJ)")
    axes[1].legend()
    save_figure(fig, output, "coasting_energy")
    np.savez_compressed(
        output / "coasting_energy.npz",
        time_s=trace.time,
        speed_mps=u,
        exact_speed_mps=closed_speed,
        rolling_time_s=roll.time,
        rolling_speed_mps=roll.state("u_mps"),
        energy_change_j=energy_change,
        drag_work_j=work,
    )
    return {"drag_final_mps": float(u[-1]), "rolling_final_mps": roll.states[-1].u_mps}


def terminal_speed(p: VehicleParameters, drs: bool) -> float:
    """Independent quadratic resistance balance under the wheel-power cap."""
    aero = p.aero_open if drs else p.aero_closed
    linear = p.rolling_resistance_coefficient * p.mass_kg * G
    cubic = (
        FLAT.air_density_kg_m3
        * (
            aero.drag_area_m2
            + p.rolling_resistance_coefficient * aero.downforce_area_m2
        )
        / 2
    )
    return brentq(
        lambda speed: cubic * speed**3 + linear * speed - p.max_wheel_power_w, 1, 180
    )


def acceleration(p: VehicleParameters, errors: dict[str, float], output: Path) -> dict:
    model = BicycleModel(p)
    point_model = PointMassModel(p)
    results = {}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for mode, drs in (("closed", False), ("open", True)):
        control = Control(throttle=1.0, drs_open=drs)
        trace = rollout(model, VehicleState(), control, 25.0)
        speed = trace.state("u_mps")
        delivered = trace.axle("rear", "fx_n")
        requested = trace.axle("rear", "requested_fx_n")
        capped = np.flatnonzero(requested < p.max_drive_force_n * (1 - 1e-8))
        grip_limited = np.flatnonzero(delivered < requested - 1e-6)
        power_limited = np.flatnonzero(
            (requested * speed >= p.max_wheel_power_w - 1e-4)
            & (delivered >= requested - 1e-6)
        )
        if not (capped.size and grip_limited.size and power_limited.size):
            raise RuntimeError(f"Missing expected propulsion regimes with DRS {mode}.")
        predicted = terminal_speed(p, drs)
        equilibrium_trace = rollout(
            model, VehicleState(u_mps=75), control, 50.0, dt=0.02, record_forces=False
        )
        measured = equilibrium_trace.states[-1].u_mps
        results[mode] = {
            **{
                f"time_to_{kph}_kph_s": at_crossing(trace.time, speed, kph / 3.6)
                for kph in (100, 200, 300)
            },
            "first_power_cap_mps": float(speed[capped[0]]),
            "last_traction_limited_mps": float(speed[grip_limited[-1]]),
            "first_unimpeded_power_limited_mps": float(speed[power_limited[0]]),
            "terminal_closed_form_balance_mps": predicted,
            "terminal_simulated_mps": measured,
            "drag_at_80_mps_n": -model.evaluate(VehicleState(u_mps=80), control)[
                1
            ].drag_x_n,
            "downforce_at_80_mps_n": model.evaluate(VehicleState(u_mps=80), control)[
                1
            ].downforce_n,
        }
        errors["terminal_speed_mps"] = max(
            errors.get("terminal_speed_mps", 0), abs(predicted - measured)
        )
        axes[0, 0].plot(trace.time, speed * 3.6, label=f"DRS {mode}")
        axes[0, 1].plot(speed * 3.6, delivered / 1000, label=f"Delivered, DRS {mode}")
        axes[1, 0].plot(
            speed * 3.6, -trace.force("drag_x_n") / 1000, label=f"DRS {mode}"
        )
        axes[1, 1].plot(
            speed * 3.6, trace.force("downforce_n") / 1000, label=f"DRS {mode}"
        )
        if not drs:
            point = PointMassState()
            baseline = [point.speed_mps]
            for _ in trace.time[1:]:
                point = point_model.step(point, control, dt=DT).state
                baseline.append(point.speed_mps)
            errors["straight_speed_mps"] = float(np.max(np.abs(speed - baseline)))
            axes[0, 0].plot(
                trace.time[::200],
                np.asarray(baseline)[::200] * 3.6,
                ".",
                label="Point mass, DRS closed",
            )
            axes[0, 1].plot(speed * 3.6, requested / 1000, "--", label="Rear request")
        np.savez_compressed(
            output / f"acceleration_{mode}.npz",
            time_s=trace.time,
            speed_mps=speed,
            rear_requested_n=requested,
            rear_delivered_n=delivered,
            drag_n=-trace.force("drag_x_n"),
            downforce_n=trace.force("downforce_n"),
        )
    axes[0, 0].set(xlabel="Time (s)", ylabel="Speed (km/h)")
    axes[0, 1].set(xlabel="Speed (km/h)", ylabel="Rear wheel force (kN)")
    axes[1, 0].set(xlabel="Speed (km/h)", ylabel="Drag (kN)")
    axes[1, 1].set(xlabel="Speed (km/h)", ylabel="Downforce (kN)")
    for ax in axes.flat:
        ax.legend()
    save_figure(fig, output, "acceleration_aerodynamics")
    return results


def braking(p: VehicleParameters, errors: dict[str, float], output: Path) -> dict:
    model = BicycleModel(p)
    results = {}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for kph in (100, 200, 300):
        u0 = kph / 3.6
        initial = VehicleState(u_mps=u0)
        trace = rollout(model, initial, FULL_BRAKE, 15, stop_at_rest=True)
        if trace.stop_time is None or trace.states[-1].u_mps != 0:
            raise RuntimeError(f"Failed to stop from {kph} km/h.")
        force_x = sum(
            trace.force(name) for name in ("tyre_body_fx_n", "drag_x_n", "rolling_x_n")
        )
        decel = -force_x / p.mass_kg
        front_sat = trace.axle("front", "saturated")[:-1]
        rear_sat = trace.axle("rear", "saturated")[:-1]
        results[str(kph)] = {
            "stop_time_s": trace.stop_time,
            "stop_distance_m": trace.states[-1].x_m,
            "peak_decel_mps2": float(decel.max()),
            "mean_decel_mps2": u0 / trace.stop_time,
            "front_saturated_sample_fraction": float(np.mean(front_sat)),
            "rear_saturated_sample_fraction": float(np.mean(rear_sat)),
        }
        label = f"{kph} km/h"
        axes[0, 0].plot(trace.time, trace.state("u_mps") * 3.6, label=label)
        axes[0, 1].plot(trace.state("x_m"), trace.state("u_mps") * 3.6, label=label)
        axes[1, 0].plot(trace.time, decel, label=label)
        axes[1, 1].plot(
            trace.time[:-1],
            trace.axle("front", "utilization")[:-1],
            label=f"Front, {label}",
        )
        axes[1, 1].plot(
            trace.time[:-1],
            trace.axle("rear", "utilization")[:-1],
            "--",
            label=f"Rear, {label}",
        )
        np.savez_compressed(
            output / f"braking_{kph}.npz",
            time_s=trace.time,
            speed_mps=trace.state("u_mps"),
            distance_m=trace.state("x_m"),
            deceleration_mps2=decel,
            front_utilization=trace.axle("front", "utilization"),
            rear_utilization=trace.axle("rear", "utilization"),
            front_saturated=trace.axle("front", "saturated"),
            rear_saturated=trace.axle("rear", "saturated"),
        )
    axes[0, 0].set(xlabel="Time (s)", ylabel="Speed (km/h)")
    axes[0, 1].set(xlabel="Distance (m)", ylabel="Speed (km/h)")
    axes[1, 0].set(xlabel="Time (s)", ylabel="Deceleration (m/s²)")
    axes[1, 1].set(xlabel="Time (s)", ylabel="Axle friction utilization")
    for ax in axes.flat:
        ax.legend(fontsize=8)
    save_figure(fig, output, "braking")

    decel = 0.55 * G
    u0 = 31.7  # The exact stop lies inside a step.
    ideal = replace(
        neutral_aero(p),
        cg_height_m=0,
        max_brake_force_n=p.mass_kg * decel,
        rolling_resistance_coefficient=0,
    )
    exact = rollout(
        BicycleModel(ideal), VehicleState(u_mps=u0), FULL_BRAKE, 10, stop_at_rest=True
    )
    if exact.stop_time is None:
        raise RuntimeError("The analytical braking fixture did not stop.")
    expected_time = u0 / decel
    expected_distance = u0**2 / (2 * decel)
    errors["constant_brake_time_s"] = abs(exact.stop_time - expected_time)
    errors["constant_brake_distance_m"] = abs(exact.states[-1].x_m - expected_distance)
    results["constant_force_fixture"] = {
        "actual_time_s": exact.stop_time,
        "expected_time_s": expected_time,
        "actual_distance_m": exact.states[-1].x_m,
        "expected_distance_m": expected_distance,
    }
    return results


def inclined_and_banked(p: VehicleParameters, errors: dict[str, float]) -> dict:
    neutral = neutral_aero(p)
    grades = {}
    start = VehicleState(u_mps=30)
    crr = 0.018
    model = BicycleModel(replace(neutral, rolling_resistance_coefficient=crr))
    for angle in (-8, 8):
        theta = radians(angle)
        road = RoadPlane(grade_rad=theta)
        derivative, force = model.evaluate(start, COAST, road)
        actual = derivative.u_mps
        expected = -G * (sin(theta) + crr * cos(theta))
        normal = force.front.normal_load_n + force.rear.normal_load_n
        exact_normal = p.mass_kg * G * cos(theta)
        trace = rollout(model, start, COAST, 4, road=road, record_forces=False)
        avg_accel = (trace.states[-1].u_mps - start.u_mps) / trace.time[-1]
        errors["grade_accel_mps2"] = max(
            errors.get("grade_accel_mps2", 0),
            abs(actual - expected),
            abs(avg_accel - expected),
        )
        errors["grade_normal_n"] = max(
            errors.get("grade_normal_n", 0), abs(normal - exact_normal)
        )
        grades[str(angle)] = {
            "accel_mps2": actual,
            "rollout_mean_mps2": avg_accel,
            "normal_load_n": normal,
        }

    sides = {}
    model = BicycleModel(replace(neutral, rolling_resistance_coefficient=0))
    for angle in (-10, 10):
        bank = radians(angle)
        road = RoadPlane(bank_rad=bank)
        derivative, force = model.evaluate(start, COAST, road)
        accel = -G * sin(bank)
        normal = p.mass_kg * G * cos(bank)
        errors["bank_accel_mps2"] = max(
            errors.get("bank_accel_mps2", 0), abs(derivative.v_mps - accel)
        )
        errors["bank_normal_n"] = max(
            errors.get("bank_normal_n", 0),
            abs(normal - force.front.normal_load_n - force.rear.normal_load_n),
        )
        errors["bank_lateral_tyre_force_n"] = max(
            errors.get("bank_lateral_tyre_force_n", 0), abs(force.tyre_body_fy_n)
        )

        def lateral_and_yaw(
            x: np.ndarray, road: RoadPlane = road
        ) -> tuple[float, float]:
            offset = start._replace(v_mps=float(x[0]), steering_rad=float(x[1]))
            value, _ = model.evaluate(
                offset, Control(steering_rad=offset.steering_rad), road
            )
            return value.v_mps, value.yaw_rate_rad_s

        solved = least_squares(
            lateral_and_yaw, (0.0, 0.0), ftol=1e-12, xtol=1e-12, gtol=1e-12
        )
        side_velocity, steer = map(float, solved.x)
        offset = start._replace(v_mps=side_velocity, steering_rad=steer)
        balance, force_balance = model.evaluate(
            offset, Control(steering_rad=steer), road
        )
        errors["bank_zero_lateral_accel_mps2"] = max(
            errors.get("bank_zero_lateral_accel_mps2", 0), abs(balance.v_mps)
        )
        sides[str(angle)] = {
            "gravity_only_lateral_accel_mps2": derivative.v_mps,
            "normal_load_n": force.front.normal_load_n + force.rear.normal_load_n,
            "zero_lateral_accel_fixture_mps2": balance.v_mps,
            "balancing_tyre_lateral_force_n": force_balance.tyre_body_fy_n,
            "balanced_sideslip_rad": atan2(side_velocity, start.u_mps),
            "balanced_steer_rad": steer,
        }
    return {"grade_deg": grades, "bank_deg": sides}


def circular_equilibrium(
    model: BicycleModel, p: VehicleParameters, radius: float, speed: float
) -> tuple[VehicleState, Control, float]:
    yaw_rate = speed / radius

    def unpack(x: np.ndarray) -> tuple[VehicleState, Control]:
        beta, steer, pedal = map(float, x)
        state = VehicleState(
            u_mps=speed * cos(beta),
            v_mps=speed * sin(beta),
            yaw_rate_rad_s=yaw_rate,
            steering_rad=steer,
        )
        return state, Control(
            throttle=max(pedal, 0), brake=max(-pedal, 0), steering_rad=steer
        )

    def residual(x: np.ndarray) -> tuple[float, float, float]:
        state, control = unpack(x)
        derivative, _ = model.evaluate(state, control)
        return (
            derivative.u_mps,
            derivative.v_mps,
            p.wheelbase_m * derivative.yaw_rate_rad_s,
        )

    resistance_power_fraction = (speed / terminal_speed(p, False)) ** 3
    found = least_squares(
        residual,
        (0.0, p.wheelbase_m / radius, resistance_power_fraction),
        bounds=(
            (-0.3, -p.max_steering_angle_rad, -1),
            (0.3, p.max_steering_angle_rad, 1),
        ),
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    state, control = unpack(found.x)
    return state, control, float(np.linalg.norm(found.fun, ord=np.inf))


def corners(p: VehicleParameters, errors: dict[str, float], output: Path) -> list[dict]:
    model = BicycleModel(p)
    point = PointMassModel(p)
    rows = []
    for radius, speed in ((35, 18), (35, 25), (80, 27), (80, 39), (160, 41), (160, 56)):
        state, control, residual = circular_equilibrium(model, p, radius, speed)
        errors["corner_equilibrium_mps2"] = max(
            errors.get("corner_equilibrium_mps2", 0), residual
        )
        if residual > TOLERANCES["corner_equilibrium_mps2"]:
            raise RuntimeError(
                f"Circular equilibrium infeasible at R={radius} m, v={speed} m/s; residual {residual:g}."
            )
        trace = rollout(model, state, control, 2.5)
        drift = max(
            np.max(np.abs(trace.state("u_mps") - state.u_mps)),
            np.max(np.abs(trace.state("v_mps") - state.v_mps)),
            radius
            * np.max(np.abs(trace.state("yaw_rate_rad_s") - state.yaw_rate_rad_s)),
        )
        errors["corner_rollout_drift"] = max(
            errors.get("corner_rollout_drift", 0), float(drift)
        )
        envelope = point.cornering_envelope(speed, FLAT)
        long_speed, lat_speed, yaw_rate = state.u_mps, state.v_mps, state.yaw_rate_rad_s
        forces = trace.forces[0]
        rows.append(
            {
                "radius_m": radius,
                "speed_mps": speed,
                "yaw_rate_rad_s": yaw_rate,
                "lateral_accel_body_mps2": long_speed * yaw_rate,
                "centripetal_accel_mps2": hypot(long_speed, lat_speed) * yaw_rate,
                "steering_rad": state.steering_rad,
                "body_sideslip_rad": atan2(lat_speed, long_speed),
                "front_slip_rad": forces.front.slip_angle_rad,
                "rear_slip_rad": forces.rear.slip_angle_rad,
                "front_utilization": forces.front.utilization,
                "rear_utilization": forces.rear.utilization,
                "point_mass_max_accel_mps2": speed**2 * envelope.max_curvature_m_inv,
                "max_force_balance_residual_mps2": residual,
            }
        )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    speeds = np.linspace(10, 85, 151)
    for bank, lbl in (
        (0, "Flat"),
        (-10, "Left edge down 10°"),
        (10, "Left edge up 10°"),
    ):
        road = RoadPlane(bank_rad=radians(bank))
        envelope = np.array(
            [
                s**2 * point.cornering_envelope(float(s), road).max_curvature_m_inv
                for s in speeds
            ]
        )
        axes[0].plot(speeds, envelope, label=lbl)
    for radius in (35, 80, 160):
        sampled = [r for r in rows if r["radius_m"] == radius]
        axes[0].plot(
            [r["speed_mps"] for r in sampled],
            [r["centripetal_accel_mps2"] for r in sampled],
            "o",
            label=f"Bicycle R = {radius} m",
        )
    axes[0].set(
        xlabel="Speed (m/s)", ylabel="Left-turn centripetal acceleration (m/s²)"
    )
    axes[0].legend(fontsize=8, loc="upper left")
    for side, marker in (("front", "o"), ("rear", "s")):
        axes[1].plot(
            [r["centripetal_accel_mps2"] for r in rows],
            [r[f"{side}_utilization"] for r in rows],
            marker,
            label=side.title(),
        )
    axes[1].axhline(1.0, color="0.5", linestyle="--")
    axes[1].set(
        xlabel="Centripetal acceleration (m/s²)",
        ylabel="Axle friction utilization",
        ylim=(0, 1.08),
    )
    axes[1].legend()
    save_figure(fig, output, "cornering_envelope")
    return rows


def ellipse_utilization(fx: float, fy: float, peak_x: float, peak_y: float) -> float:
    return hypot(fx / peak_x if peak_x else 0.0, fy / peak_y if peak_y else 0.0)


def combined_forces(
    p: VehicleParameters, errors: dict[str, float], output: Path
) -> dict:
    model = BicycleModel(replace(p, cg_height_m=0))
    brakes = np.linspace(0, 1, 101)
    state = VehicleState(u_mps=40, v_mps=-3, yaw_rate_rad_s=0.25, steering_rad=0.12)
    diag = [
        model.evaluate(state, Control(brake=float(x), steering_rad=state.steering_rad))[
            1
        ]
        for x in brakes
    ]
    nominal = BicycleModel(p)
    nominal_diag = [
        nominal.evaluate(
            state, Control(brake=float(x), steering_rad=state.steering_rad)
        )[1]
        for x in brakes
    ]
    steer_end = min(0.30, p.max_steering_angle_rad)
    steer = np.linspace(-steer_end, steer_end, 121)
    steer_diag = [
        model.evaluate(
            VehicleState(u_mps=40, steering_rad=float(delta)),
            Control(steering_rad=float(delta)),
        )[1].front
        for delta in steer
    ]
    results = {}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    for side in ("front", "rear"):
        samples = [getattr(row, side) for row in diag]
        nominal_samples = [getattr(row, side) for row in nominal_diag]
        lateral = np.abs([row.fy_n for row in samples])
        nominal_lateral = np.abs([row.fy_n for row in nominal_samples])
        utilization = np.array(
            [
                ellipse_utilization(
                    row.fx_n,
                    row.fy_n,
                    row.peak_longitudinal_force_n,
                    row.peak_lateral_force_n,
                )
                for row in samples + nominal_samples
            ]
        )
        errors["ellipse_excess"] = max(
            errors.get("ellipse_excess", 0), float(max(utilization.max() - 1, 0))
        )
        errors["combined_nonmonotonic_force_n"] = max(
            errors.get("combined_nonmonotonic_force_n", 0),
            float(max(np.diff(lateral).max(), 0)),
        )
        axes[0].plot(brakes, lateral / 1000, label=f"{side.title()}, fixed load")
        axes[0].plot(
            brakes, nominal_lateral / 1000, "--", label=f"{side.title()}, with transfer"
        )
        nominal_fx = np.asarray(
            [row.fx_n / row.peak_longitudinal_force_n for row in nominal_samples]
        )
        nominal_fy = np.asarray(
            [row.fy_n / row.peak_lateral_force_n for row in nominal_samples]
        )
        axes[1].plot(nominal_fx, nominal_fy, label=side.title())
        results[side] = {
            "fixed_load_unbraked_lateral_n": float(lateral[0]),
            "fixed_load_full_brake_lateral_n": float(lateral[-1]),
            "nominal_unbraked_lateral_n": float(nominal_lateral[0]),
            "nominal_full_brake_lateral_n": float(nominal_lateral[-1]),
            "max_utilization": float(utilization.max()),
        }
    theta = np.linspace(0, np.pi / 2, 100)
    axes[1].plot(
        -np.cos(theta), np.sin(theta), "--", color="0.4", label="Friction limit"
    )
    axes[2].plot(
        np.degrees([row.slip_angle_rad for row in steer_diag]),
        np.array([row.fy_n for row in steer_diag]) / 1000,
        label="Front axle",
    )
    small_slip = np.array([-0.06, 0.06])
    axes[2].plot(
        np.degrees(small_slip),
        small_slip * p.front_tyre.cornering_stiffness_n_per_rad / 1000,
        "--",
        color="0.4",
        label="Small-slip tangent",
    )
    axes[0].set(
        xlabel="Normalized brake command", ylabel="Lateral tyre force magnitude (kN)"
    )
    axes[1].set(
        xlabel="Longitudinal force / peak",
        ylabel="Lateral force / peak",
        aspect="equal",
        xlim=(-1.06, 0.06),
        ylim=(-0.03, 1.08),
    )
    axes[2].set(xlabel="Slip angle (deg)", ylabel="Lateral tyre force (kN)")
    for ax in axes:
        ax.legend(fontsize=8)
    save_figure(fig, output, "tyre_combined_forces")
    return results


def steer_transients(
    p: VehicleParameters, errors: dict[str, float], output: Path
) -> dict:
    model = BicycleModel(p)
    state = VehicleState(u_mps=50)

    def command(t: float, sign: int) -> Control:
        return Control(throttle=0.25, steering_rad=sign * 0.04 if 0.2 <= t < 2 else 0)

    left = rollout(model, state, lambda t: command(t, 1), 5, dt=WORK_DT)
    right = rollout(model, state, lambda t: command(t, -1), 5, dt=WORK_DT)
    even = ("x_m", "u_mps")
    odd = ("y_m", "v_mps", "yaw_rate_rad_s", "heading_rad", "steering_rad")
    errors["mirror_residual"] = float(
        max(
            *(np.max(np.abs(left.state(key) - right.state(key))) for key in even),
            *(np.max(np.abs(left.state(key) + right.state(key))) for key in odd),
        )
    )

    u = left.state("u_mps")
    v = left.state("v_mps")
    yaw = left.state("yaw_rate_rad_s")
    delta = left.state("steering_rad")
    front_v = v + p.front_axle_distance_m * yaw
    rear_v = v - p.rear_axle_distance_m * yaw
    front_fx = left.axle("front", "fx_n")
    front_fy = left.axle("front", "fy_n")
    rear_fx = left.axle("rear", "fx_n")
    rear_fy = left.axle("rear", "fy_n")
    front_long = u * np.cos(delta) + front_v * np.sin(delta)
    front_lat = -u * np.sin(delta) + front_v * np.cos(delta)
    power = (
        front_fx * front_long + front_fy * front_lat + rear_fx * u + rear_fy * rear_v
    )
    power += u * (left.force("drag_x_n") + left.force("rolling_x_n"))
    power += v * (left.force("drag_y_n") + left.force("rolling_y_n"))
    work = cumulative_trapezoid(power, left.time, initial=0)
    energy = (p.mass_kg * (u**2 + v**2) + p.yaw_inertia_kg_m2 * yaw**2) / 2
    change = energy - energy[0]
    yaw_moment = (
        p.front_axle_distance_m * (front_fx * np.sin(delta) + front_fy * np.cos(delta))
        - p.rear_axle_distance_m * rear_fy
    )
    errors["yaw_balance_nm"] = float(
        np.max(np.abs(yaw_moment - left.force("yaw_moment_nm")))
    )
    errors["lateral_work_defect_j"] = float(np.max(np.abs(change - work)))

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for label, trace in (("Left", left), ("Right", right)):
        axes[0, 0].plot(trace.time, trace.state("yaw_rate_rad_s"), label=label)
        axes[0, 1].plot(
            trace.time,
            np.degrees(np.arctan2(trace.state("v_mps"), trace.state("u_mps"))),
            label=label,
        )
        axes[1, 0].plot(
            trace.time, np.degrees(trace.state("steering_rad")), label=label
        )
    axes[0, 0].set(xlabel="Time (s)", ylabel="Yaw rate (rad/s)")
    axes[0, 1].set(xlabel="Time (s)", ylabel="Body sideslip (deg)")
    axes[1, 0].set(xlabel="Time (s)", ylabel="Steering angle (deg)")
    axes[1, 1].plot(left.time, change / 1000, label="Change in kinetic energy")
    axes[1, 1].plot(
        left.time[::80], work[::80] / 1000, ".", label="Integrated external work"
    )
    axes[1, 1].set(xlabel="Time (s)", ylabel="Energy (kJ)")
    for ax in axes.flat:
        ax.legend()
    save_figure(fig, output, "steering_response")
    np.savez_compressed(
        output / "steering_response.npz",
        time_s=left.time,
        left_yaw_rad_s=yaw,
        right_yaw_rad_s=right.state("yaw_rate_rad_s"),
        left_sideslip_rad=np.arctan2(v, u),
        left_steer_rad=delta,
        energy_change_j=change,
        external_work_j=work,
    )
    return {
        "peak_abs_yaw_rate_rad_s": float(np.max(np.abs(yaw))),
        "peak_abs_body_sideslip_rad": float(np.max(np.abs(np.arctan2(v, u)))),
        "peak_abs_steer_rate_rad_s": float(np.max(np.abs(np.diff(delta) / WORK_DT))),
        "work_timestep_s": WORK_DT,
        "final_yaw_rate_rad_s": float(yaw[-1]),
        "max_abs_load_transfer_residual_n": float(
            np.max(np.abs(left.force("load_transfer_residual_n")))
        ),
    }


def convergence(
    p: VehicleParameters, errors: dict[str, float], output: Path
) -> list[dict]:
    model = BicycleModel(p)
    initial = VehicleState(u_mps=50, steering_rad=0.024)
    control = Control(throttle=0.18, steering_rad=initial.steering_rad)
    reference_dt = 0.00125
    reference = rollout(
        model, initial, control, 2.4, dt=reference_dt, record_forces=False
    )
    rows = []
    for method in ("euler", "rk4"):
        for dt in (0.02, 0.01, 0.005):
            trace = rollout(
                model, initial, control, 2.4, dt=dt, method=method, record_forces=False
            )
            stride = round(dt / reference_dt)
            dx = trace.state("x_m") - reference.state("x_m")[::stride]
            dy = trace.state("y_m") - reference.state("y_m")[::stride]
            dr = (
                trace.state("yaw_rate_rad_s")
                - reference.state("yaw_rate_rad_s")[::stride]
            )
            max_pos_err = float(np.max(np.hypot(dx, dy)))
            max_yaw_err = float(np.max(np.abs(dr)))
            rows.append(
                {
                    "method": method,
                    "dt_s": dt,
                    "reference_dt_s": reference_dt,
                    "max_position_error_m": max_pos_err,
                    "max_yaw_rate_error_rad_s": max_yaw_err,
                }
            )
            if method == "rk4" and dt == 0.01:
                errors["rk4_10ms_position_m"] = max_pos_err
                errors["rk4_10ms_yaw_rate_rad_s"] = max_yaw_err
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for method in ("euler", "rk4"):
        subset = [row for row in rows if row["method"] == method]
        x = [r["dt_s"] for r in subset]
        axes[0].loglog(
            x, [r["max_position_error_m"] for r in subset], "o-", label=method.upper()
        )
        axes[1].loglog(
            x,
            [r["max_yaw_rate_error_rad_s"] for r in subset],
            "o-",
            label=method.upper(),
        )
    axes[0].set(xlabel="Integration timestep (s)", ylabel="Maximum position error (m)")
    axes[1].set(
        xlabel="Integration timestep (s)", ylabel="Maximum yaw-rate error (rad/s)"
    )
    for ax in axes:
        ax.legend()
    save_figure(fig, output, "timestep_convergence")
    return rows


def near_floor(p: VehicleParameters, errors: dict[str, float], output: Path) -> dict:
    model = BicycleModel(replace(p, rolling_resistance_coefficient=0.0))
    road = RoadPlane(air_density_kg_m3=0.0)
    start = VehicleState(u_mps=8.05, v_mps=0.02, yaw_rate_rad_s=0.001)
    cf = p.front_tyre.cornering_stiffness_n_per_rad
    cr = p.rear_tyre.cornering_stiffness_n_per_rad
    a = p.front_axle_distance_m
    b = p.rear_axle_distance_m
    mu = p.mass_kg * start.u_mps
    iu = p.yaw_inertia_kg_m2 * start.u_mps
    cross = cr * b - cf * a
    jacobian = [
        [-(cf + cr) / mu, cross / mu - start.u_mps],
        [cross / iu, -(cf * a**2 + cr * b**2) / iu],
    ]
    eigenvalues = np.linalg.eigvals(jacobian)
    rows = []
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for method in ("euler", "rk4"):
        for dt in (0.02, 0.01, 0.005):
            trace = rollout(
                model,
                start,
                COAST,
                2,
                road=road,
                dt=dt,
                method=method,
                record_forces=False,
            )
            z = dt * eigenvalues
            gain = (
                1 + z if method == "euler" else 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24
            )
            yaw = trace.state("yaw_rate_rad_s")
            rows.append(
                {
                    "method": method,
                    "dt_s": dt,
                    "linearized_max_amplification": float(max(abs(gain))),
                    "final_yaw_rate_rad_s": float(yaw[-1]),
                    "final_speed_change_mps": float(
                        trace.states[-1].u_mps - start.u_mps
                    ),
                }
            )
            if dt >= 0.01:
                ax.semilogy(
                    trace.time,
                    np.maximum(np.abs(yaw), 1e-16),
                    label=f"{method.upper()} {dt * 1000:g} ms",
                )
            if method == "rk4" and dt == 0.01:
                errors["near_floor_rk4_terminal_yaw_rate_rad_s"] = float(abs(yaw[-1]))
    ax.set(xlabel="Time (s)", ylabel="Absolute yaw rate (rad/s)")
    ax.legend()
    save_figure(fig, output, "near_floor_stability")
    return {
        "initial_forward_speed_mps": start.u_mps,
        "linearized_eigenvalues_per_s": [
            {"real": float(value.real), "imaginary": float(value.imag)}
            for value in sorted(eigenvalues, key=lambda value: (value.real, value.imag))
        ],
        "runs": rows,
    }


def sensitivity(p: VehicleParameters, output: Path) -> dict:
    def observables(parameters: VehicleParameters) -> dict[str, float]:
        model = BicycleModel(parameters)
        drive = rollout(
            model, VehicleState(), Control(throttle=1), 13, record_forces=False
        )
        brake = rollout(
            model,
            VehicleState(u_mps=200 / 3.6),
            FULL_BRAKE,
            10,
            record_forces=False,
            stop_at_rest=True,
        )
        circle, _, residual = circular_equilibrium(
            model, parameters, radius=80, speed=36
        )
        if residual > TOLERANCES["corner_equilibrium_mps2"] or brake.stop_time is None:
            raise RuntimeError(
                "Sensitivity fixture failed to solve for this parameter set."
            )
        return {
            "zero_to_200_s": at_crossing(drive.time, drive.state("u_mps"), 200 / 3.6),
            "braking_from_200_m": brake.states[-1].x_m,
            "equilibrium_speed_mps": terminal_speed(parameters, False),
            "steady_steering_rad": circle.steering_rad,
        }

    base = observables(p)
    radius = {
        "mass": (0.08, "relative"),
        "front_aero_fraction": (0.05, "absolute"),
        "drag_area": (0.15, "relative"),
        "downforce_area": (0.2, "relative"),
        "tyre_grip": (0.10, "relative"),
        "cornering_stiffness": (0.20, "relative"),
        "cg_height": (0.25, "relative"),
    }
    rows = {}
    aero = p.aero_closed
    for sign, side in ((-1, "low"), (1, "high")):
        variations = {
            "mass": replace(p, mass_kg=p.mass_kg * (1 + sign * radius["mass"][0])),
            "front_aero_fraction": replace(
                p,
                aero_closed=replace(
                    aero,
                    front_fraction=aero.front_fraction
                    + sign * radius["front_aero_fraction"][0],
                ),
            ),
            "drag_area": replace(
                p,
                aero_closed=replace(
                    aero,
                    drag_area_m2=aero.drag_area_m2
                    * (1 + sign * radius["drag_area"][0]),
                ),
            ),
            "downforce_area": replace(
                p,
                aero_closed=replace(
                    aero,
                    downforce_area_m2=aero.downforce_area_m2
                    * (1 + sign * radius["downforce_area"][0]),
                ),
            ),
            "tyre_grip": replace(
                p,
                front_tyre=replace(
                    p.front_tyre,
                    friction_coefficient=p.front_tyre.friction_coefficient
                    * (1 + sign * radius["tyre_grip"][0]),
                ),
                rear_tyre=replace(
                    p.rear_tyre,
                    friction_coefficient=p.rear_tyre.friction_coefficient
                    * (1 + sign * radius["tyre_grip"][0]),
                ),
            ),
            "cornering_stiffness": replace(
                p,
                front_tyre=replace(
                    p.front_tyre,
                    cornering_stiffness_n_per_rad=p.front_tyre.cornering_stiffness_n_per_rad
                    * (1 + sign * radius["cornering_stiffness"][0]),
                ),
                rear_tyre=replace(
                    p.rear_tyre,
                    cornering_stiffness_n_per_rad=p.rear_tyre.cornering_stiffness_n_per_rad
                    * (1 + sign * radius["cornering_stiffness"][0]),
                ),
            ),
            "cg_height": replace(
                p, cg_height_m=p.cg_height_m * (1 + sign * radius["cg_height"][0])
            ),
        }
        for name, variant in variations.items():
            rows.setdefault(
                name, {"perturbation": radius[name][0], "kind": radius[name][1]}
            )[side] = observables(variant)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, (metric, ylabel) in zip(
        axes.flat,
        (
            ("zero_to_200_s", "0–200 km/h time"),
            ("braking_from_200_m", "200 km/h stopping distance"),
            ("equilibrium_speed_mps", "Straight-line equilibrium speed"),
            ("steady_steering_rad", "Steering angle at 36 m/s, R = 80 m"),
        ),
        strict=True,
    ):
        for side, marker in (("low", "<"), ("high", ">")):
            changes = [
                100 * (r[side][metric] / base[metric] - 1) for r in rows.values()
            ]
            ax.plot(changes, list(rows), marker, label=side.title())
        ax.axvline(0, color="0.5", linewidth=0.8)
        ax.set(title=ylabel, xlabel="Change from nominal (%)")
        ax.legend()
    save_figure(fig, output, "parameter_sensitivity")
    return {"nominal": base, "variants": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    p = VehicleParameters.load(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    errors = {}
    results = {
        "integration_timestep_s": DT,
        "work_timestep_s": WORK_DT,
        "drag_and_rolling": drag_and_rolling(p, errors, args.output),
        "acceleration": acceleration(p, errors, args.output),
        "braking": braking(p, errors, args.output),
        "inclined_and_banked": inclined_and_banked(p, errors),
        "cornering": corners(p, errors, args.output),
        "combined_forces": combined_forces(p, errors, args.output),
        "steering": steer_transients(p, errors, args.output),
        "convergence": convergence(p, errors, args.output),
        "near_floor": near_floor(p, errors, args.output),
        "sensitivity": sensitivity(p, args.output),
        "checks": checks(errors),
    }
    report = args.output / "validation.json"
    report.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    failed = [
        name for name, result in results["checks"].items() if not result["passed"]
    ]
    if failed:
        raise SystemExit(f"Failed analytical checks: {', '.join(failed)}. See {report}")
    print(f"Passed {len(errors)} analytical and numerical checks. Results: {report}")


if __name__ == "__main__":
    main()
