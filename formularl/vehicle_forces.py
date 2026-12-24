"""SI parameters and tyre, aerodynamic, and road-frame force calculations."""

import tomllib
from dataclasses import dataclass, field, fields
from math import cos, hypot, isfinite, pi, sin, sqrt, tanh
from numbers import Real
from pathlib import Path
from typing import Literal, TypeVar

import numpy as np

STANDARD_GRAVITY_M_S2 = 9.80665
LOAD_TRANSFER_TOLERANCE_N = 1e-5
# Distance between tyre centres of a 2.0 m wide car, for the cornering load transfer.
TRACK_WIDTH_M = 1.645


def _check_range(
    name: str,
    value: float,
    lower: float,
    upper: float = float("inf"),
    *,
    strict: bool = False,
) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    valid = lower < value < upper if strict else lower <= value <= upper
    if not valid:
        interval = f"({lower}, {upper})" if strict else f"[{lower}, {upper}]"
        raise ValueError(f"{name} must be in {interval}.")


@dataclass(frozen=True, slots=True)
class AeroParameters:
    """Coefficient-area products and front fraction of positive downforce."""

    drag_area_m2: float
    downforce_area_m2: float
    front_fraction: float

    def __post_init__(self) -> None:
        _check_range("drag_area_m2", self.drag_area_m2, 0)
        _check_range("downforce_area_m2", self.downforce_area_m2, 0)
        _check_range("front_fraction", self.front_fraction, 0, 1)


@dataclass(frozen=True, slots=True)
class TyreParameters:
    """One lumped axle's tyre characteristics at a specified reference load."""

    cornering_stiffness_n_per_rad: float
    friction_coefficient: float
    reference_load_n: float
    load_sensitivity: float = 0.10
    longitudinal_grip_ratio: float = 1.0

    def __post_init__(self) -> None:
        _check_range(
            "cornering_stiffness_n_per_rad", self.cornering_stiffness_n_per_rad, 0
        )
        _check_range("friction_coefficient", self.friction_coefficient, 0)
        _check_range("reference_load_n", self.reference_load_n, 0, strict=True)
        _check_range("load_sensitivity", self.load_sensitivity, 0, 1)
        if self.load_sensitivity == 1:
            raise ValueError(
                "load_sensitivity must be below 1 for zero-load continuity."
            )
        _check_range(
            "longitudinal_grip_ratio", self.longitudinal_grip_ratio, 0, strict=True
        )


@dataclass(frozen=True, slots=True)
class VehicleParameters:
    """Generic Formula-style vehicle parameters, in SI units."""

    mass_kg: float = 810.0
    wheelbase_m: float = 3.60
    static_front_fraction: float = 0.46
    cg_height_m: float = 0.30
    yaw_inertia_kg_m2: float = 1000.0
    max_wheel_power_w: float = 700_000.0
    max_drive_force_n: float = 13_000.0
    max_brake_force_n: float = 30_000.0
    front_brake_fraction: float = 0.58
    rolling_resistance_coefficient: float = 0.015
    max_steering_angle_rad: float = 0.35
    max_steering_rate_rad_s: float = 1.5
    aero_closed: AeroParameters = AeroParameters(1.40, 4.50, 0.46)
    aero_open: AeroParameters = AeroParameters(1.10, 3.80, 0.49)
    front_tyre: TyreParameters = TyreParameters(120_000.0, 1.70, 3654.0)
    rear_tyre: TyreParameters = TyreParameters(145_000.0, 1.70, 4289.0)

    def __post_init__(self) -> None:
        for name in (
            "mass_kg",
            "wheelbase_m",
            "yaw_inertia_kg_m2",
            "max_steering_rate_rad_s",
        ):
            _check_range(name, getattr(self, name), 0, strict=True)
        for name in (
            "cg_height_m",
            "max_wheel_power_w",
            "max_drive_force_n",
            "max_brake_force_n",
        ):
            _check_range(name, getattr(self, name), 0)
        _check_range(
            "static_front_fraction", self.static_front_fraction, 0, 1, strict=True
        )
        _check_range("front_brake_fraction", self.front_brake_fraction, 0, 1)
        _check_range(
            "rolling_resistance_coefficient", self.rolling_resistance_coefficient, 0, 1
        )
        _check_range("max_steering_angle_rad", self.max_steering_angle_rad, 0, pi / 2)
        if self.max_steering_angle_rad == pi / 2:
            raise ValueError("max_steering_angle_rad must be below pi/2.")
        for name, cls in (
            ("aero_closed", AeroParameters),
            ("aero_open", AeroParameters),
            ("front_tyre", TyreParameters),
            ("rear_tyre", TyreParameters),
        ):
            if not isinstance(getattr(self, name), cls):
                raise TypeError(f"{name} must be an instance of {cls.__name__}.")

    @property
    def front_axle_distance_m(self) -> float:
        return (1 - self.static_front_fraction) * self.wheelbase_m

    @property
    def rear_axle_distance_m(self) -> float:
        return self.static_front_fraction * self.wheelbase_m

    @classmethod
    def load(cls, path: str | Path) -> "VehicleParameters":
        """Read a complete TOML profile and reject misspelled or omitted fields."""
        with Path(path).open("rb") as handle:
            config = tomllib.load(handle)
        for name, component in (
            ("aero_closed", AeroParameters),
            ("aero_open", AeroParameters),
            ("front_tyre", TyreParameters),
            ("rear_tyre", TyreParameters),
        ):
            config[name] = _from_config(component, config.get(name))
        return _from_config(cls, config)


_Parameter = TypeVar("_Parameter", AeroParameters, TyreParameters, VehicleParameters)


def _from_config(cls: type[_Parameter], config: dict | None) -> _Parameter:
    expected = {field.name for field in fields(cls)}
    if not isinstance(config, dict) or set(config) != expected:
        raise ValueError(f"{cls.__name__} profile fields must be {sorted(expected)}.")
    return cls(**config)


@dataclass(frozen=True, slots=True)
class RoadPlane:
    """Constant tangent plane with positive uphill grade and left-up bank."""

    grade_rad: float = 0.0
    bank_rad: float = 0.0
    grip: float = 1.0
    air_density_kg_m3: float = 1.225
    _gravity: tuple[float, float, float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _check_range("grade_rad", self.grade_rad, -pi / 2, pi / 2, strict=True)
        _check_range("bank_rad", self.bank_rad, -pi / 2, pi / 2, strict=True)
        _check_range("grip", self.grip, 0)
        _check_range("air_density_kg_m3", self.air_density_kg_m3, 0)
        grade_normal = STANDARD_GRAVITY_M_S2 * cos(self.grade_rad)
        object.__setattr__(
            self,
            "_gravity",
            (
                -STANDARD_GRAVITY_M_S2 * sin(self.grade_rad),
                -grade_normal * sin(self.bank_rad),
                grade_normal * cos(self.bank_rad),
            ),
        )

    def gravity(self, heading_rad: float = 0.0) -> tuple[float, float, float]:
        """Body forward, body left, and positive inward normal gravity (m/s²)."""
        gx, gy, inward = self._gravity
        if heading_rad == 0 or (gx == 0 and gy == 0):
            return self._gravity
        c, s = cos(heading_rad), sin(heading_rad)
        return c * gx + s * gy, -s * gx + c * gy, inward


@dataclass(frozen=True, slots=True)
class AeroForces:
    drag_n: float
    downforce_n: float
    front_downforce_n: float


def aerodynamics(
    p: VehicleParameters, road: RoadPlane, speed_m_s: float, drs_open: bool = False
) -> AeroForces:
    """Positive magnitudes. Drag opposes air-relative motion, downforce acts inward."""
    spec = p.aero_open if drs_open else p.aero_closed
    q_pa = 0.5 * road.air_density_kg_m3 * speed_m_s * speed_m_s
    downforce_n = q_pa * spec.downforce_area_m2
    return AeroForces(
        q_pa * spec.drag_area_m2, downforce_n, spec.front_fraction * downforce_n
    )


def drive_force(p: VehicleParameters, rear_forward_speed_m_s: float) -> float:
    """Maximum RWD wheel force for a finite constant-force/constant-power envelope."""
    if p.max_wheel_power_w == 0:
        return 0.0
    speed = abs(rear_forward_speed_m_s)
    if speed * p.max_drive_force_n <= p.max_wheel_power_w:
        return p.max_drive_force_n
    return p.max_wheel_power_w / speed


def normal_loads(
    p: VehicleParameters,
    aero: AeroForces,
    normal_gravity_m_s2: float,
    ground_fx_n: float = 0.0,
) -> tuple[float, float]:
    """Unconstrained axle targets for inward gravity plus signed normal acceleration."""
    weight_n = p.mass_kg * normal_gravity_m_s2
    front_n = (
        p.static_front_fraction * weight_n
        + aero.front_downforce_n
        - (p.cg_height_m / p.wheelbase_m) * ground_fx_n
    )
    return front_n, weight_n + aero.downforce_n - front_n


def kerb_effect(kerb, lateral_mps2, normal_mps2, cg_height_m, kerb_grip=1.0):
    """Lateral push (m/s²) and grip factor of wheels standing on kerbs.

    ``kerb`` holds the outward-rising slopes and covers at the right and left wheels.
    A slope tilts the support force of the wheels on it. Those wheels carry the load
    left by steady cornering at ``lateral_mps2`` of tyre force. Works on arrays.
    """
    right_slope, left_slope, right_cover, left_cover = kerb
    shift = cg_height_m / TRACK_WIDTH_M * lateral_mps2 / np.maximum(normal_mps2, 1e-6)
    right = np.clip(0.5 + shift, 0.0, 1.0)
    left = 1.0 - right
    push = normal_mps2 * (right * right_slope - left * left_slope)
    return push, 1 - (1 - kerb_grip) * (right * right_cover + left * left_cover)


def tyre_peak_force(
    tyre: TyreParameters, normal_load_n: float, road_grip: float
) -> float:
    """Pure lateral peak force (N) for a compressive axle load."""
    if normal_load_n <= 0 or road_grip == 0 or tyre.friction_coefficient == 0:
        return 0.0
    relative_load = normal_load_n / tyre.reference_load_n
    return (
        road_grip
        * tyre.friction_coefficient
        * tyre.reference_load_n
        * relative_load ** (1 - tyre.load_sensitivity)
    )


@dataclass(frozen=True, slots=True)
class AxleForces:
    """Wheel-frame tyre forces, with positive slip requesting a leftward force."""

    fx_n: float
    fy_n: float
    normal_load_n: float
    slip_angle_rad: float
    requested_fx_n: float
    pure_lateral_force_n: float
    peak_lateral_force_n: float
    peak_longitudinal_force_n: float

    @property
    def utilization(self) -> float:
        if self.peak_lateral_force_n == 0:
            return 0.0
        return hypot(
            self.fx_n / self.peak_longitudinal_force_n,
            self.fy_n / self.peak_lateral_force_n,
        )

    @property
    def saturated(self) -> bool:
        return (
            self.fx_n != self.requested_fx_n
            or self.fy_n != self.pure_lateral_force_n
            or self.utilization >= 1
        )


def tyre_force(
    tyre: TyreParameters,
    normal_load_n: float,
    slip_angle_rad: float,
    requested_fx_n: float,
    road_grip: float,
) -> AxleForces:
    """Clip longitudinal request first, then restrict lateral force to the ellipse."""
    peak_y = tyre_peak_force(tyre, normal_load_n, road_grip)
    peak_x = tyre.longitudinal_grip_ratio * peak_y
    if peak_x == 0:
        return AxleForces(
            0.0, 0.0, normal_load_n, slip_angle_rad, requested_fx_n, 0.0, 0.0, 0.0
        )
    fx = min(peak_x, max(-peak_x, requested_fx_n))
    pure_y = peak_y * tanh(tyre.cornering_stiffness_n_per_rad * slip_angle_rad / peak_y)
    fx_fraction = abs(fx) / peak_x
    available_y = peak_y * sqrt((1 - fx_fraction) * (1 + fx_fraction))
    fy = min(available_y, max(-available_y, pure_y))
    return AxleForces(
        fx, fy, normal_load_n, slip_angle_rad, requested_fx_n, pure_y, peak_y, peak_x
    )


ContactStatus = Literal["ok", "loss_of_contact", "load_transfer_unresolved"]


@dataclass(frozen=True, slots=True)
class ContactForces:
    front: AxleForces
    rear: AxleForces
    body_fx_n: float
    body_fy_n: float
    load_transfer_residual_n: float
    status: ContactStatus


def contact_forces(
    p: VehicleParameters,
    road: RoadPlane,
    aero: AeroForces,
    normal_gravity: float,
    steering_rad: float,
    front_slip_rad: float,
    rear_slip_rad: float,
    front_requested_n: float,
    rear_requested_n: float,
    rolling_x_n: float,
) -> ContactForces:
    """Solve pitch equilibrium coupled to axle loads and delivered forces.

    Use a safeguarded secant iteration on front load within the nonnegative
    support interval. Retain the signed residual at unilateral contact limits.
    """
    front_static, rear_static = normal_loads(p, aero, normal_gravity)
    total_n = front_static + rear_static
    if total_n <= 0:
        front = tyre_force(
            p.front_tyre, 0.0, front_slip_rad, front_requested_n, road.grip
        )
        rear = tyre_force(p.rear_tyre, 0.0, rear_slip_rad, rear_requested_n, road.grip)
        return ContactForces(front, rear, 0.0, 0.0, -front_static, "loss_of_contact")
    c, s = cos(steering_rad), sin(steering_rad)
    transfer_ratio = p.cg_height_m / p.wheelbase_m

    def evaluate(front_n: float) -> ContactForces:
        rear_n = total_n - front_n
        front = tyre_force(
            p.front_tyre, front_n, front_slip_rad, front_requested_n, road.grip
        )
        rear = tyre_force(
            p.rear_tyre, rear_n, rear_slip_rad, rear_requested_n, road.grip
        )
        fx = c * front.fx_n - s * front.fy_n + rear.fx_n
        fy = s * front.fx_n + c * front.fy_n + rear.fy_n
        residual = front_n - front_static + transfer_ratio * (fx + rolling_x_n)
        if front_n == 0 and residual >= 0 or rear_n == 0 and residual <= 0:
            status = "loss_of_contact"
        elif 0 < front_n < total_n and abs(residual) <= LOAD_TRANSFER_TOLERANCE_N:
            status = "ok"
        else:
            status = "load_transfer_unresolved"
        return ContactForces(front, rear, fx, fy, residual, status)

    # With unsteered wheels, unsaturated longitudinal requests determine the
    # pitch load directly. Only the residual test decides whether to iterate.
    prior_n = min(total_n, max(0.0, front_static))
    if s == 0:
        requested_x = c * front_requested_n + rear_requested_n + rolling_x_n
        prior_n = min(total_n, max(0.0, front_static - transfer_ratio * requested_x))
    prior = evaluate(prior_n)
    if prior.status == "ok":
        return prior

    front_n = min(total_n, max(0.0, prior_n - prior.load_transfer_residual_n))
    lo_n, hi_n = 0.0, total_n
    for _ in range(10):
        result = evaluate(front_n)
        if result.status == "ok":
            return result
        if front_n == 0 or front_n == total_n:
            break
        residual = result.load_transfer_residual_n
        if residual > 0:
            hi_n = front_n
        else:
            lo_n = front_n
        delta = residual - prior.load_transfer_residual_n
        if delta:
            candidate_n = front_n - residual * (front_n - prior_n) / delta
        else:
            candidate_n = (lo_n + hi_n) / 2
        if not lo_n < candidate_n < hi_n:
            candidate_n = (lo_n + hi_n) / 2
        prior_n, prior = front_n, result
        front_n = candidate_n

    # Certify loss of support at the boundary, or bisect a root bracket over
    # the full support interval if the secant iterations did not resolve it.
    lo_n, hi_n = 0.0, total_n
    lo_result, hi_result = evaluate(lo_n), evaluate(hi_n)
    if lo_result.status == "loss_of_contact":
        return lo_result
    if hi_result.status == "loss_of_contact":
        return hi_result
    for _ in range(64):
        front_n = (lo_n + hi_n) / 2
        result = evaluate(front_n)
        if result.status == "ok" or front_n in (lo_n, hi_n):
            return result
        if result.load_transfer_residual_n > 0:
            hi_n = front_n
        else:
            lo_n = front_n
    return result
