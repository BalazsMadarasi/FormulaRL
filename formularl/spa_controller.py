"""Surface-aware speed planning and tracking through Gymnasium actions."""

import json
from dataclasses import dataclass
from math import atan, atan2, cos, hypot, isfinite, sin, sqrt, tan
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from formularl.spa_track import SpaTrack
from formularl.track_controller import (
    ACCEL_LIMIT_MPS2,
    BRAKING_LIMIT_MPS2,
    LATERAL_ACCEL_LIMIT_MPS2,
    LATERAL_CAPACITY_FRACTION,
    MAX_PROFILE_SPEED_MPS,
)
from formularl.vehicle_dynamics import MIN_DYNAMIC_SPEED_MPS, surface_motion
from formularl.vehicle_forces import (
    STANDARD_GRAVITY_M_S2,
    RoadPlane,
    TyreParameters,
    VehicleParameters,
    aerodynamics,
    drive_force,
    normal_loads,
    tyre_force,
)

if TYPE_CHECKING:
    from formularl.spa_racing_plan import RacingPlan

MIN_PLAN_SPEED_MPS = MIN_DYNAMIC_SPEED_MPS + 2.5
MIN_AXLE_LOAD_N = 250.0
PROFILE_SPACING_M = 2.0


@dataclass(frozen=True)
class SpaPlanLimits:
    """Controller margins within the calibrated vehicle's force envelope."""

    acceleration_mps2: float = ACCEL_LIMIT_MPS2
    braking_mps2: float = BRAKING_LIMIT_MPS2
    lateral_acceleration_mps2: float = LATERAL_ACCEL_LIMIT_MPS2
    tyre_capacity_fraction: float = LATERAL_CAPACITY_FRACTION

    def __post_init__(self) -> None:
        accelerations = (
            self.acceleration_mps2,
            self.braking_mps2,
            self.lateral_acceleration_mps2,
        )
        if any(not isfinite(value) or value <= 0 for value in accelerations):
            raise ValueError(
                "Spa plan acceleration limits must be finite and positive."
            )
        if not 0 < self.tyre_capacity_fraction <= 1:
            raise ValueError("Spa plan tyre capacity fraction must be in (0, 1].")


def load_expert_settings(path: Path) -> dict[str, Any]:
    settings = json.loads(path.read_text(encoding="utf-8"))
    if set(settings) - {"speed_ceiling_mps", "limits"}:
        raise ValueError("Unknown Spa expert profile setting")
    return {
        "speed_ceiling_mps": settings.get("speed_ceiling_mps", MAX_PROFILE_SPEED_MPS),
        "limits": SpaPlanLimits(**settings.get("limits", {})),
    }


class SpaController:
    """Track a periodic geometry-based plan using only public transition state."""

    def __init__(
        self,
        track: SpaTrack,
        parameters: VehicleParameters,
        road: RoadPlane,
        *,
        speed_ceiling_mps: float = MAX_PROFILE_SPEED_MPS,
        limits: SpaPlanLimits = SpaPlanLimits(),
        racing_plan: "RacingPlan | None" = None,
        traction_reserve: bool = False,
    ) -> None:
        if not MIN_PLAN_SPEED_MPS < speed_ceiling_mps <= 100:
            raise ValueError(
                "The controller speed ceiling is outside its planning range."
            )
        if parameters.max_steering_angle_rad == 0:
            raise ValueError("The Spa controller requires steering authority.")
        if traction_reserve and racing_plan is None:
            raise ValueError("The Spa traction reserve requires a racing plan.")
        self.track = track
        self.parameters = parameters
        self.road = road
        self.speed_ceiling_mps = speed_ceiling_mps
        self.limits = limits
        self.racing_plan = racing_plan
        self.traction_reserve = traction_reserve
        if racing_plan is not None:
            racing_plan.check_context(
                track, parameters, road, limits, speed_ceiling_mps
            )
            self.stations_m = racing_plan.station
            self.target_speeds_mps = np.sqrt(racing_plan.speed_squared)
            self.curvature_inv_m = racing_plan.curvature
            return
        count = int(np.ceil(track.length_m / PROFILE_SPACING_M))
        station = np.linspace(0.0, track.length_m, count + 1)
        samples = [track.surface(float(s)) for s in station[:-1]]
        gravity = STANDARD_GRAVITY_M_S2
        tangent_z = np.array([s.longitudinal[2] for s in samples])
        inward = gravity * np.array([s.normal[2] for s in samples])
        longitudinal_g = -gravity * tangent_z
        center_curvature = np.empty(count)
        normal_curvature = np.empty(count)
        lateral_g = np.empty(count)
        for i, sample in enumerate(samples):
            frame = sample.frame
            x, y = frame.tangent_x, frame.tangent_y
            normal_curvature[i] = sample.normal_curvature(x, y)
            zx, zy, zxx, zxy, zyy = sample.height_derivatives
            k = frame.curvature_inv_m
            dx, dy = -k * y, k * x
            d2z = zxx * x * x + 2 * zxy * x * y + zyy * y * y + zx * dx + zy * dy
            nx, ny, nz = sample.normal
            tx, ty, tz = sample.longitudinal
            lx, ly, lz = ny * tz - nz * ty, nz * tx - nx * tz, nx * ty - ny * tx
            lateral_g[i] = -gravity * lz
            denominator = 1 + (zx * x + zy * y) ** 2
            center_curvature[i] = (lx * dx + ly * dy + lz * d2z) / denominator
        spacing_surface = np.diff(station) / np.sqrt(1 - tangent_z**2)
        speeds = np.linspace(
            MIN_PLAN_SPEED_MPS,
            speed_ceiling_mps,
            int(np.ceil((speed_ceiling_mps - MIN_PLAN_SPEED_MPS) / 0.25)) + 1,
        )
        u2 = speeds[:, None] ** 2
        lateral_accel = u2 * center_curvature
        lateral_force = parameters.mass_kg * (lateral_accel - lateral_g)
        effective_normal = inward + u2 * normal_curvature
        aero = parameters.aero_closed
        q = 0.5 * road.air_density_kg_m3 * u2
        downforce = q * aero.downforce_area_m2
        weight = parameters.mass_kg * effective_normal
        rolling = parameters.rolling_resistance_coefficient * (weight + downforce)
        drag = q * aero.drag_area_m2
        coast_force = drag + rolling - parameters.mass_kg * longitudinal_g
        drive = np.array([drive_force(parameters, float(v)) for v in speeds])[:, None]

        def utilization_ok(
            tyre: TyreParameters,
            load: NDArray,
            requested_x: NDArray,
            requested_y: NDArray,
        ) -> NDArray[np.bool_]:
            # Evaluate the model's axle peak and ellipse in vectorized form.
            peak_y = (
                road.grip
                * tyre.friction_coefficient
                * tyre.reference_load_n
                * (np.maximum(load, 0) / tyre.reference_load_n)
                ** (1 - tyre.load_sensitivity)
            )
            equivalent = np.hypot(
                requested_x / tyre.longitudinal_grip_ratio, requested_y
            )
            return (load >= MIN_AXLE_LOAD_N) & (
                equivalent <= limits.tyre_capacity_fraction * peak_y
            )

        def feasible(acceleration: float | NDArray) -> NDArray[np.bool_]:
            demand = coast_force + parameters.mass_kg * acceleration
            front_x = parameters.front_brake_fraction * np.minimum(demand, 0)
            rear_x = demand - front_x
            front_fraction = parameters.static_front_fraction
            front_load = (
                front_fraction * weight
                + aero.front_fraction * downforce
                - parameters.cg_height_m / parameters.wheelbase_m * (demand - rolling)
            )
            rear_load = weight + downforce - front_load
            return (
                (demand <= drive)
                & (demand >= -parameters.max_brake_force_n)
                & utilization_ok(
                    parameters.front_tyre,
                    front_load,
                    front_x,
                    front_fraction * lateral_force,
                )
                & utilization_ok(
                    parameters.rear_tyre,
                    rear_load,
                    rear_x,
                    (1 - front_fraction) * lateral_force,
                )
            )

        valid_speed = feasible(0) & (
            abs(lateral_accel) <= limits.lateral_acceleration_mps2
        )
        # Restrict caps to the admissible band connected to the plan's floor.
        allowed = np.logical_and.accumulate(valid_speed, axis=0).sum(axis=0)
        if (allowed == 0).any():
            invalid = station[:-1][allowed == 0]
            raise ValueError(f"No supported plan speed at stations {invalid[:12]} m.")

        def feasible_limit(bound: float) -> NDArray[np.float64]:
            lower = np.zeros(valid_speed.shape)
            upper = np.full(valid_speed.shape, abs(bound))
            for _ in range(8):
                middle = (lower + upper) / 2
                good = feasible(middle if bound > 0 else -middle) & valid_speed
                lower = np.where(good, middle, lower)
                upper = np.where(good, upper, middle)
            return lower

        acceleration = feasible_limit(limits.acceleration_mps2)
        braking = feasible_limit(-limits.braking_mps2)
        cap_squared = speeds[allowed - 1] ** 2
        # Use the caps at both interval endpoints to limit acceleration/deceleration.
        # Reductions are monotone and wrap through the seam.
        speed_floor_squared = speeds[0] ** 2
        speed_grid_step = speeds[1] - speeds[0]
        for _ in range(count):
            largest_reduction = 0.0
            for indices, acceleration_grid, direction in (
                (range(count - 1, -1, -1), braking, -1),
                (range(count), acceleration, 1),
            ):
                for i in indices:
                    j = (i + direction) % count
                    segment = i if direction == 1 else j
                    speed = np.sqrt(max(cap_squared[i], cap_squared[j]))
                    index = min(
                        len(speeds) - 1, int((speed - speeds[0]) / speed_grid_step)
                    )
                    available = min(
                        acceleration_grid[min(index, allowed[i] - 1), i],
                        acceleration_grid[min(index, allowed[j] - 1), j],
                    )
                    candidate = (
                        cap_squared[i] + 2 * available * spacing_surface[segment]
                    )
                    if candidate < cap_squared[j]:
                        largest_reduction = max(
                            largest_reduction, cap_squared[j] - candidate
                        )
                        cap_squared[j] = max(speed_floor_squared, candidate)
            if largest_reduction < 1e-8:
                break
        else:
            raise RuntimeError("The periodic speed-profile passes did not converge.")

        self.stations_m = station
        self.target_speeds_mps = np.sqrt(np.r_[cap_squared, cap_squared[0]])
        self.curvature_inv_m = np.r_[center_curvature, center_curvature[0]]

    def target_speed(self, station_m: float) -> float:
        if self.racing_plan is not None:
            return self.racing_plan.target_speed(station_m)
        return float(
            np.interp(
                station_m % self.track.length_m, self.stations_m, self.target_speeds_mps
            )
        )

    def _rear_drive_limit(self, state, motion, aero, normal_g, rolling, steering):
        """Reserve rear lateral force using both steering intent and actual axle slip."""
        p = self.parameters
        # Ignore acceleration load transfer when budgeting drive force. This
        # uses the load available before throttle can transfer weight rearward.
        _, rear_load = normal_loads(p, aero, normal_g, -rolling)
        rear_slip = atan2(
            p.rear_axle_distance_m * state.yaw_rate_rad_s - state.v_mps, state.u_mps
        )
        rear = tyre_force(p.rear_tyre, rear_load, rear_slip, 0.0, self.road.grip)
        speed_squared = state.u_mps**2 + state.v_mps**2
        lateral_gravity = motion.gravity_mps2[1]
        rear_share = p.front_axle_distance_m / p.wheelbase_m
        lateral = max(
            abs(rear.pure_lateral_force_n),
            *(
                rear_share
                * p.mass_kg
                * abs(speed_squared * tan(angle) / p.wheelbase_m - lateral_gravity)
                for angle in (steering, state.steering_rad)
            ),
        )
        lateral_budget = self.limits.tyre_capacity_fraction * rear.peak_lateral_force_n
        return p.rear_tyre.longitudinal_grip_ratio * sqrt(
            max(0.0, lateral_budget**2 - lateral**2)
        )

    def action(self, info: dict[str, Any]) -> NDArray[np.float32]:
        state = info["state"]
        if not info["projection_valid"] or state.u_mps < MIN_DYNAMIC_SPEED_MPS:
            raise ValueError("Controller requires a supported driving transition.")
        station = info["station_m"]
        lateral = info["lateral_m"]
        surface = info["surface"]
        motion = surface_motion(state, surface.height_derivatives)
        u, v, r = state.u_mps, state.v_mps, state.yaw_rate_rad_s
        velocity = hypot(u, v)
        vx, vy, _ = motion.velocity_xyz
        frame = surface.frame
        station_rate = (frame.tangent_x * vx + frame.tangent_y * vy) / (
            1 - frame.curvature_inv_m * lateral
        )
        cross_track, desired_heading = -lateral, frame.heading_rad
        if self.racing_plan is not None:
            station_rate /= self.track.station_derivatives(station)[0]
            desired_lateral, desired_heading = self.racing_plan.course(station)
            cross_track = (desired_lateral - lateral) * cos(
                desired_heading - frame.heading_rad
            )
        desired_course = atan2(cross_track, 9.0 + 0.18 * velocity)
        course_error = desired_heading + desired_course - atan2(vy, vx)
        preview = (station + max(0.0, station_rate) * 0.12) % self.track.length_m
        curvature = float(np.interp(preview, self.stations_m, self.curvature_inv_m))
        p = self.parameters
        steering = (
            atan(p.wheelbase_m * curvature)
            + 1.15 * atan2(sin(course_error), cos(course_error))
            - 0.08 * (r - velocity * curvature)
        )

        target = self.target_speed(station)
        next_target = self.target_speed(station + 2.0)
        acceleration_ff = (next_target - target) * station_rate / 2.0
        acceleration = min(
            self.limits.acceleration_mps2,
            max(-self.limits.braking_mps2, acceleration_ff + 1.6 * (target - velocity)),
        )
        aero = aerodynamics(p, self.road, velocity)
        normal_g = (
            STANDARD_GRAVITY_M_S2 * motion.normal[2] + motion.normal_acceleration_mps2
        )
        normal = p.mass_kg * normal_g + aero.downforce_n
        rolling = p.rolling_resistance_coefficient * normal
        gravity_x = -STANDARD_GRAVITY_M_S2 * motion.forward[2]
        force = (
            p.mass_kg * (acceleration - gravity_x - r * v)
            + (aero.drag_n + rolling) * u / velocity
        )
        if self.traction_reserve and force > 0.0:
            applied_target = min(
                p.max_steering_angle_rad, max(-p.max_steering_angle_rad, steering)
            )
            force = min(
                force,
                self._rear_drive_limit(
                    state, motion, aero, normal_g, rolling, applied_target
                ),
            )
        limit = drive_force(p, u) if force >= 0 else p.max_brake_force_n
        pedal = force / limit if limit > 0 else 0.0
        return np.clip([steering / p.max_steering_angle_rad, pedal], -1, 1).astype(
            np.float32
        )
