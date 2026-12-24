"""Forward-only vehicle models for constant planes and varying road surfaces."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from math import atan2, cos, hypot, isfinite, sin, sqrt
from typing import Generic, Literal, NamedTuple, TypeVar

from formularl.vehicle_forces import (
    STANDARD_GRAVITY_M_S2,
    AxleForces,
    ContactForces,
    RoadPlane,
    VehicleParameters,
    aerodynamics,
    contact_forces,
    drive_force,
    kerb_effect,
)

DEFAULT_DT_S = 0.01
_FLAT_ROAD = RoadPlane()
MIN_DYNAMIC_SPEED_MPS = 8.0
ROLLING_TRANSITION_SPEED_MPS = 0.5
_FORCE_TOLERANCE_N = 1e-6
Method = Literal["euler", "rk4"]
# z_x, z_y, z_xx, z_xy, z_yy. Four values of a kerb under the wheels may follow, as
# returned by ``SpaTrack.kerb_at``.
HeightDerivatives = tuple[float, ...]
_Vector3 = tuple[float, float, float]


class PointMassState(NamedTuple):
    distance_m: float = 0.0
    speed_mps: float = 0.0


class VehicleState(NamedTuple):
    """Pose in XY and motion in the rotating tangent body frame.

    XY and heading are horizontal on varying roads and lie in the road plane
    on the fixed-plane model. Yaw rate is the spin about the road normal.
    """

    x_m: float = 0.0
    y_m: float = 0.0
    heading_rad: float = 0.0
    u_mps: float = 0.0
    v_mps: float = 0.0
    yaw_rate_rad_s: float = 0.0
    steering_rad: float = 0.0


@dataclass(frozen=True, slots=True)
class SurfaceMotion:
    forward: _Vector3
    left: _Vector3
    normal: _Vector3
    velocity_xyz: _Vector3
    heading_rate_rad_s: float
    normal_acceleration_mps2: float

    @property
    def gravity_mps2(self) -> _Vector3:
        g = STANDARD_GRAVITY_M_S2
        return -g * self.forward[2], -g * self.left[2], g * self.normal[2]


def surface_motion(
    state: VehicleState, derivatives: HeightDerivatives
) -> SurfaceMotion:
    """Lift an XY heading onto z(x, y), then resolve tangent motion.

    Derivatives are (z_x, z_y, z_xx, z_xy, z_yy) at the current XY position.
    The normal acceleration is the second fundamental form evaluated along
    the actual XY velocity. Heading rate includes the tangent frame's rotation
    due to its changing surface slopes even at fixed horizontal azimuth.
    """
    zx, zy, zxx, zxy, zyy = derivatives[:5]
    c, s = cos(state.heading_rad), sin(state.heading_rad)
    p, q = c * zx + s * zy, -s * zx + c * zy
    forward_scale_sq = 1 + p * p
    forward_scale = sqrt(forward_scale_sq)
    normal_scale = sqrt(forward_scale_sq + q * q)
    forward = (c / forward_scale, s / forward_scale, p / forward_scale)
    across_scale = normal_scale * forward_scale
    left = (
        (-s * forward_scale_sq - c * p * q) / across_scale,
        (c * forward_scale_sq - s * p * q) / across_scale,
        q / across_scale,
    )
    normal = (-zx / normal_scale, -zy / normal_scale, 1 / normal_scale)
    u, v = state.u_mps, state.v_mps
    vx = u * forward[0] + v * left[0]
    vy = u * forward[1] + v * left[1]
    vz = u * forward[2] + v * left[2]
    grad_rate_x = zxx * vx + zxy * vy
    grad_rate_y = zxy * vx + zyy * vy
    slope_rate = c * grad_rate_x + s * grad_rate_y
    heading_rate = (
        state.yaw_rate_rad_s * forward_scale_sq - q * slope_rate / normal_scale
    ) / normal_scale
    an = (vx * grad_rate_x + vy * grad_rate_y) / normal_scale
    return SurfaceMotion(forward, left, normal, (vx, vy, vz), heading_rate, an)


@dataclass(frozen=True, slots=True)
class Control:
    """Normalized pedal inputs, target road-wheel angle and external DRS mode."""

    throttle: float = 0.0
    brake: float = 0.0
    steering_rad: float = 0.0
    drs_open: bool = False

    def __post_init__(self) -> None:
        if not (0 <= self.throttle <= 1 and 0 <= self.brake <= 1):
            raise ValueError("Throttle and brake must be in [0, 1].")
        if not isfinite(self.steering_rad) or not isinstance(self.drs_open, bool):
            raise ValueError("Steering must be finite and DRS must be a boolean.")


@dataclass(frozen=True, slots=True)
class ForceDiagnostics:
    front: AxleForces
    rear: AxleForces
    tyre_body_fx_n: float
    tyre_body_fy_n: float
    gravity_x_n: float
    gravity_y_n: float
    drag_x_n: float
    drag_y_n: float
    rolling_x_n: float
    rolling_y_n: float
    downforce_n: float
    normal_gravity_n: float
    yaw_moment_nm: float
    load_transfer_residual_n: float
    status: str
    normal_acceleration_mps2: float = 0.0
    normal_inertia_n: float = 0.0

    @property
    def required_normal_load_n(self) -> float:
        """Signed compressive support demanded by the surface constraint."""
        return self.normal_gravity_n + self.normal_inertia_n + self.downforce_n

    @property
    def net_body_fx_n(self) -> float:
        return self.tyre_body_fx_n + self.gravity_x_n + self.drag_x_n + self.rolling_x_n

    @property
    def net_body_fy_n(self) -> float:
        return self.tyre_body_fy_n + self.gravity_y_n + self.drag_y_n + self.rolling_y_n


@dataclass(frozen=True, slots=True)
class CorneringEnvelope:
    min_curvature_m_inv: float | None
    max_curvature_m_inv: float | None
    lateral_capacity_n: float
    status: str


State = TypeVar("State", PointMassState, VehicleState)


@dataclass(frozen=True, slots=True)
class StepResult(Generic[State]):
    state: State
    status: str
    elapsed_s: float
    diagnostics: ForceDiagnostics | None = None
    stop_time_s: float | None = None


def _requests(
    p: VehicleParameters, control: Control, rear_speed: float
) -> tuple[float, float]:
    if control.brake:
        brake_n = -control.brake * p.max_brake_force_n
        return brake_n * p.front_brake_fraction, brake_n * (1 - p.front_brake_fraction)
    return 0.0, control.throttle * drive_force(p, rear_speed)


def _resistance(
    p: VehicleParameters, normal_g: float, downforce_n: float, speed: float
) -> float:
    return (
        p.rolling_resistance_coefficient
        * (p.mass_kg * normal_g + downforce_n)
        * min(speed / ROLLING_TRANSITION_SPEED_MPS, 1.0)
    )


def _trim_brake(
    p: VehicleParameters,
    target_n: float,
    limit_n: float,
    contacts: Callable[[float, float], ContactForces],
) -> ContactForces:
    """Find the pedal request for a signed longitudinal holding force."""
    direction = -1.0 if target_n < 0 else 1.0
    target = abs(target_n)

    def apply(magnitude: float) -> ContactForces:
        total = direction * magnitude
        front = p.front_brake_fraction * total
        return contacts(front, total - front)

    low = min(target, limit_n)
    contact = apply(low)
    if abs(target_n - contact.body_fx_n) <= _FORCE_TOLERANCE_N or low == limit_n:
        return contact
    # One axle can saturate before the other, increasing total pedal demand.
    high = limit_n
    contact = apply(high)
    if direction * contact.body_fx_n <= target:
        return contact
    for _ in range(40):
        mid = (low + high) / 2
        trial = apply(mid)
        if abs(trial.body_fx_n - target_n) <= _FORCE_TOLERANCE_N:
            return trial
        if direction * trial.body_fx_n < target:
            low = mid
        else:
            high = mid
            contact = trial
        if high - low <= _FORCE_TOLERANCE_N:
            break
    return contact


def _forces(
    p: VehicleParameters,
    control: Control,
    road: RoadPlane,
    u: float,
    v: float,
    heading: float,
    steer: float = 0.0,
    front_slip: float = 0.0,
    rear_slip: float = 0.0,
    *,
    parked: bool = False,
    gravity_mps2: _Vector3 | None = None,
    normal_acceleration_mps2: float = 0.0,
) -> ForceDiagnostics:
    gx, gy, normal_g = road.gravity(heading) if gravity_mps2 is None else gravity_mps2
    effective_normal_g = normal_g + normal_acceleration_mps2
    speed = hypot(u, v)
    forward, left = (u / speed, v / speed) if speed else (0.0, 0.0)
    aero = aerodynamics(p, road, speed, control.drs_open)
    rolling = max(0.0, _resistance(p, effective_normal_g, aero.downforce_n, speed))
    front_req, rear_req = _requests(p, control, u)

    def contacts(front_n: float, rear_n: float) -> ContactForces:
        return contact_forces(
            p,
            road,
            aero,
            effective_normal_g,
            steer,
            front_slip,
            rear_slip,
            front_n,
            rear_n,
            -rolling * forward,
        )

    if parked and control.brake:
        # Only the force needed to hold the slope is requested at rest. The
        # service brake can oppose either impending direction without driving.
        contact = _trim_brake(
            p, -p.mass_kg * gx, control.brake * p.max_brake_force_n, contacts
        )
    else:
        contact = contacts(front_req, rear_req)

    status = contact.status
    if parked and status == "ok":
        residual = contact.body_fx_n + p.mass_kg * gx
        if residual < -_FORCE_TOLERANCE_N:
            status = "reverse_required"
        elif abs(residual) <= _FORCE_TOLERANCE_N:
            status = "stationary"
    a, b = p.front_axle_distance_m, p.rear_axle_distance_m
    front_body_fy = sin(steer) * contact.front.fx_n + cos(steer) * contact.front.fy_n
    return ForceDiagnostics(
        contact.front,
        contact.rear,
        contact.body_fx_n,
        contact.body_fy_n,
        p.mass_kg * gx,
        p.mass_kg * gy,
        -aero.drag_n * forward,
        -aero.drag_n * left,
        -rolling * forward,
        -rolling * left,
        aero.downforce_n,
        p.mass_kg * normal_g,
        a * front_body_fy - b * contact.rear.fy_n,
        contact.load_transfer_residual_n,
        status,
        normal_acceleration_mps2,
        p.mass_kg * normal_acceleration_mps2,
    )


class _DomainExit(Exception):
    """Abort an attempted stage without advancing the caller's state."""

    def __init__(self, status: str, diagnostics: ForceDiagnostics | None = None):
        self.status = status
        self.diagnostics = diagnostics


def _advance(
    initial: State,
    control: Control,
    road: RoadPlane,
    dt: float,
    method: Method,
    diagnostics: bool,
    speed_index: int,
    evaluate: Callable[
        [State, Control, RoadPlane, bool], tuple[State, ForceDiagnostics]
    ],
    steering_at: Callable[[float], float] | None = None,
    slew_time: float = 0.0,
) -> StepResult[State]:
    if not isfinite(dt) or dt <= 0 or method not in ("euler", "rk4"):
        raise ValueError("Use a positive finite timestep and method 'euler' or 'rk4'.")
    state_type = type(initial)

    def state_at(values: tuple[float, ...], time: float) -> State:
        if steering_at is not None:
            values = (*values[:-1], steering_at(time))
        if not all(map(isfinite, values)):
            raise _DomainExit("nonfinite_state")
        return state_type(*values)

    def checked(state: State, moving: bool) -> tuple[State, ForceDiagnostics]:
        derivative, forces = evaluate(state, control, road, moving)
        if forces.status not in ("ok", "stationary"):
            raise _DomainExit(forces.status, forces)
        if not all(map(isfinite, derivative)):
            raise _DomainExit("nonfinite_state", forces)
        return derivative, forces

    def integrate(state: State, start: float, h: float, k1: State) -> State:
        def shifted(rate: State, delta: float, t: float) -> State:
            return state_at(tuple(x + delta * dx for x, dx in zip(state, rate)), t)

        if method == "euler":
            return shifted(k1, h, start + h)
        half = h / 2
        moving = state[speed_index] > 0
        k2, _ = checked(shifted(k1, half, start + half), moving)
        k3, _ = checked(shifted(k2, half, start + half), moving)
        k4, _ = checked(shifted(k3, h, start + h), moving)
        return state_at(
            tuple(
                x + h / 6 * (a + 2 * b + 2 * c + d)
                for x, a, b, c, d in zip(state, k1, k2, k3, k4)
            ),
            start + h,
        )

    try:
        # An internal split puts the exact steering target on a stage boundary.
        ends = (slew_time, dt) if 0 < slew_time < dt else (dt,)
        state = initial
        start = 0.0
        for end in ends:
            derivative, _ = checked(state, False)
            interval = end - start
            candidate = integrate(state, start, interval, derivative)
            if state[speed_index] > 0 and candidate[speed_index] <= 0:
                # The moving force law is continued solely to bracket the
                # zero-velocity event. The returned state never uses reverse.
                low, high = 0.0, interval
                for _ in range(32):
                    mid = (low + high) / 2
                    candidate = integrate(state, start, mid, derivative)
                    if candidate[speed_index] > 0:
                        low = mid
                    else:
                        high = mid
                stop = start + (low + high) / 2
                candidate = integrate(state, start, stop - start, derivative)
                stopped = state_at(
                    (*candidate[:speed_index], 0.0, *candidate[speed_index + 1 :]),
                    stop,
                )
                _, at_rest = evaluate(stopped, control, road, False)
                status = at_rest.status
                if status == "ok":
                    raise _DomainExit("stop_event_unresolved", at_rest)
                if status != "stationary":
                    return StepResult(
                        stopped, status, stop, at_rest if diagnostics else None, stop
                    )
                final = state_at(stopped, dt)
                _, at_rest = checked(final, False)
                return StepResult(
                    final, "stopped", dt, at_rest if diagnostics else None, stop
                )
            state = candidate
            start = end
        _, forces = checked(state, False)
        return StepResult(state, forces.status, dt, forces if diagnostics else None)
    except _DomainExit as error:
        return StepResult(
            initial, error.status, 0.0, error.diagnostics if diagnostics else None
        )


class PointMassModel:
    """Straight-line motion and a quasi-steady combined-force cornering bound."""

    def __init__(self, parameters: VehicleParameters):
        self.parameters = parameters

    def _evaluate(
        self, state: PointMassState, control: Control, road: RoadPlane, moving: bool
    ) -> tuple[PointMassState, ForceDiagnostics]:
        p = self.parameters
        speed = state.speed_mps
        forces = _forces(
            p,
            control,
            road,
            max(0.0, speed),
            0.0,
            0.0,
            parked=speed == 0 and not moving,
        )
        if speed < 0 and not moving:
            forces = replace(forces, status="reverse_required")
        if road.bank_rad != 0:
            forces = replace(forces, status="unsupported_banked_straight")
        acceleration = forces.net_body_fx_n / p.mass_kg
        if forces.status == "stationary":
            acceleration = 0.0
        return PointMassState(speed, acceleration), forces

    def evaluate(
        self, state: PointMassState, control: Control, road: RoadPlane = _FLAT_ROAD
    ) -> tuple[PointMassState, ForceDiagnostics]:
        """Return state derivatives and diagnostics at the supplied state."""
        _validate_point_state(state, control)
        return self._evaluate(state, control, road, False)

    def step(
        self,
        state: PointMassState,
        control: Control,
        road: RoadPlane = _FLAT_ROAD,
        *,
        dt: float = DEFAULT_DT_S,
        method: Method = "rk4",
        diagnostics: bool = False,
    ) -> StepResult[PointMassState]:
        _validate_point_state(state, control)
        return _advance(
            state, control, road, dt, method, diagnostics, 1, self._evaluate
        )

    def cornering_envelope(
        self,
        speed_mps: float,
        road: RoadPlane = _FLAT_ROAD,
        *,
        drs_open: bool = False,
    ) -> CorneringEnvelope:
        """Signed local curvature bound at zero tangential acceleration.

        Front and rear lateral headrooms add without a yaw moment constraint.
        At the requested speed, this is a force envelope, not a steer solution.
        """
        p = self.parameters
        mv2 = p.mass_kg * speed_mps * speed_mps
        if speed_mps <= 0 or not 0 < mv2 < float("inf"):
            raise ValueError("Cornering curvature requires a positive finite speed.")
        gx, gy, normal_g = road.gravity(0.0)
        aero = aerodynamics(p, road, speed_mps, drs_open)
        rolling = _resistance(p, normal_g, aero.downforce_n, speed_mps)
        demand = aero.drag_n + rolling - p.mass_kg * gx

        def contacts(front_n: float, rear_n: float) -> ContactForces:
            return contact_forces(
                p, road, aero, normal_g, 0.0, 0.0, 0.0, front_n, rear_n, -rolling
            )

        if demand >= 0:
            contact = contacts(0.0, min(demand, drive_force(p, speed_mps)))
        else:
            contact = _trim_brake(p, demand, p.max_brake_force_n, contacts)
        if contact.status != "ok":
            return CorneringEnvelope(None, None, 0.0, contact.status)
        if abs(contact.body_fx_n - demand) > _FORCE_TOLERANCE_N:
            return CorneringEnvelope(None, None, 0.0, "longitudinal_trim_unavailable")
        capacity = sum(
            axle.peak_lateral_force_n * sqrt(max(0.0, 1 - axle.utilization**2))
            for axle in (contact.front, contact.rear)
        )
        lateral_gravity = p.mass_kg * gy
        return CorneringEnvelope(
            (lateral_gravity - capacity) / mv2,
            (lateral_gravity + capacity) / mv2,
            capacity,
            "ok",
        )


def _validate_point_state(state: PointMassState, control: Control) -> None:
    if not all(map(isfinite, state)) or control.steering_rad != 0:
        raise ValueError("The point mass requires a finite state and zero steering.")


class BicycleModel:
    """Nonlinear single-track dynamics with front steering and rear drive."""

    def __init__(self, parameters: VehicleParameters, kerb_grip: float = 1.0):
        self.parameters, self.kerb_grip = parameters, kerb_grip

    def _validate(self, state: VehicleState, control: Control) -> None:
        limit = self.parameters.max_steering_angle_rad
        if not all(map(isfinite, state)):
            raise ValueError("Vehicle state must be finite.")
        if abs(control.steering_rad) > limit or abs(state.steering_rad) > limit:
            raise ValueError(
                "Steering state and target must be within the angle limit."
            )

    def _evaluate(
        self,
        state: VehicleState,
        control: Control,
        road: RoadPlane,
        moving: bool,
        height_derivatives: HeightDerivatives | None = None,
    ) -> tuple[VehicleState, ForceDiagnostics]:
        p = self.parameters
        _, _, heading, u, v, r, steer = state
        c, s = cos(steer), sin(steer)
        front_axle_v = v + p.front_axle_distance_m * r
        rear_axle_v = v - p.rear_axle_distance_m * r
        front_u = c * u + s * front_axle_v
        front_v = -s * u + c * front_axle_v
        motion = (
            surface_motion(state, height_derivatives)
            if height_derivatives is not None
            else None
        )
        gravity = road.gravity(heading) if motion is None else motion.gravity_mps2
        _, lateral_g, _ = gravity
        aligned = abs(lateral_g) <= 1e-14 and v == 0 and r == 0
        straight = aligned and steer == 0
        if height_derivatives is not None and len(height_derivatives) > 5:
            aero = aerodynamics(p, road, hypot(u, v), control.drs_open)
            assert motion is not None
            normal = gravity[2] + motion.normal_acceleration_mps2
            normal += aero.downforce_n / p.mass_kg
            push, grip = kerb_effect(
                height_derivatives[5:],
                r * u - lateral_g,
                normal,
                p.cg_height_m,
                self.kerb_grip,
            )
            gravity = (gravity[0], lateral_g + float(push), gravity[2])
            if grip != 1:
                road = replace(road, grip=road.grip * float(grip))
        parked = u == 0 and v == 0 and r == 0 and not moving
        front_slip = atan2(-front_v, front_u) if u > 0 else 0.0
        rear_slip = atan2(-rear_axle_v, u) if u > 0 else 0.0
        forces = _forces(
            p,
            control,
            road,
            max(0.0, u),
            v,
            heading,
            steer,
            front_slip,
            rear_slip,
            parked=parked,
            gravity_mps2=gravity,
            normal_acceleration_mps2=0.0
            if motion is None
            else motion.normal_acceleration_mps2,
        )
        status = forces.status
        if u < 0 and not moving:
            status = "reverse_required"
        elif (
            u < MIN_DYNAMIC_SPEED_MPS
            and motion is not None
            and status
            in (
                "ok",
                "stationary",
            )
        ):
            status = "unsupported_low_speed"
        elif u < MIN_DYNAMIC_SPEED_MPS and not straight:
            # At rest a parked car can slew steering if no side force is needed.
            can_park = (
                parked
                and aligned
                and status == "stationary"
                and abs(forces.net_body_fy_n) <= _FORCE_TOLERANCE_N
                and abs(forces.yaw_moment_nm) <= _FORCE_TOLERANCE_N * p.wheelbase_m
            )
            if status in ("ok", "stationary") and not can_park:
                status = "unsupported_low_speed"
        elif u > 0 and front_u <= 0:
            status = "unsupported_axle_flow"
        if status != forces.status:
            forces = replace(forces, status=status)
        if motion is None:
            ch, sh = cos(heading), sin(heading)
            vx, vy, heading_rate = ch * u - sh * v, sh * u + ch * v, r
        else:
            vx, vy, _ = motion.velocity_xyz
            heading_rate = motion.heading_rate_rad_s
        delta = control.steering_rad - steer
        steer_rate = p.max_steering_rate_rad_s * ((delta > 0) - (delta < 0))
        speed_rate = forces.net_body_fx_n / p.mass_kg + r * v
        lateral_rate = forces.net_body_fy_n / p.mass_kg - r * u
        return VehicleState(
            vx,
            vy,
            heading_rate,
            0.0 if status == "stationary" else speed_rate,
            0.0 if straight or status == "stationary" else lateral_rate,
            forces.yaw_moment_nm / p.yaw_inertia_kg_m2,
            steer_rate,
        ), forces

    def evaluate(
        self,
        state: VehicleState,
        control: Control,
        road: RoadPlane = _FLAT_ROAD,
        *,
        height_derivatives: HeightDerivatives | None = None,
    ) -> tuple[VehicleState, ForceDiagnostics]:
        """Return instantaneous derivatives and forces on a plane or height graph."""
        self._validate(state, control)
        if height_derivatives is not None and not all(
            map(isfinite, height_derivatives)
        ):
            raise ValueError("Road height derivatives must be finite.")
        return self._evaluate(state, control, road, False, height_derivatives)

    def step(
        self,
        state: VehicleState,
        control: Control,
        road: RoadPlane = _FLAT_ROAD,
        *,
        dt: float = DEFAULT_DT_S,
        method: Method = "rk4",
        diagnostics: bool = False,
        surface_at: Callable[[VehicleState], HeightDerivatives | None] | None = None,
    ) -> StepResult[VehicleState]:
        """Advance and validate every stage, including each queried road frame."""
        self._validate(state, control)
        delta = control.steering_rad - state.steering_rad
        rate = self.parameters.max_steering_rate_rad_s
        slew_time = abs(delta) / rate
        direction = 1.0 if delta > 0 else -1.0

        def steering_at(t: float) -> float:
            if t >= slew_time:
                return control.steering_rad
            return state.steering_rad + direction * rate * t

        def evaluate_on_surface(
            trial: VehicleState, command: Control, plane: RoadPlane, moving: bool
        ) -> tuple[VehicleState, ForceDiagnostics]:
            derivatives = surface_at(trial)
            if derivatives is None or not all(map(isfinite, derivatives)):
                raise _DomainExit("surface_query_failed")
            return self._evaluate(trial, command, plane, moving, derivatives)

        return _advance(
            state,
            control,
            road,
            dt,
            method,
            diagnostics,
            3,
            self._evaluate if surface_at is None else evaluate_on_surface,
            steering_at,
            slew_time,
        )
