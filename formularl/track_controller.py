"""Curvature-based speed planning and conventional centreline tracking."""

from math import atan, atan2, cos, hypot, sin, sqrt
from typing import Any

import numpy as np
from numpy.typing import NDArray

from formularl.analytical_track import AnalyticalTrack
from formularl.vehicle_dynamics import MIN_DYNAMIC_SPEED_MPS, PointMassModel
from formularl.vehicle_forces import (
    RoadPlane,
    VehicleParameters,
    aerodynamics,
    drive_force,
)

MAX_PROFILE_SPEED_MPS = 50.0
LATERAL_ACCEL_LIMIT_MPS2 = 8.5
LATERAL_CAPACITY_FRACTION = 0.60
ACCEL_LIMIT_MPS2 = 3.8
BRAKING_LIMIT_MPS2 = 5.5


class TrackController:
    """Track a periodic, acceleration-limited speed plan through public actions."""

    def __init__(
        self, track: AnalyticalTrack, parameters: VehicleParameters, road: RoadPlane
    ) -> None:
        self.track = track
        self.parameters = parameters
        self.road = road
        point_mass = PointMassModel(parameters)
        speeds = np.linspace(MIN_DYNAMIC_SPEED_MPS, MAX_PROFILE_SPEED_MPS, 169)
        envelopes = [
            point_mass.cornering_envelope(float(speed), road) for speed in speeds
        ]
        available = np.array(
            [
                min(
                    LATERAL_ACCEL_LIMIT_MPS2,
                    LATERAL_CAPACITY_FRACTION
                    * bound.lateral_capacity_n
                    / parameters.mass_kg,
                )
                if bound.status == "ok"
                else 0
                for bound in envelopes
            ]
        )
        count = max(16, int(np.ceil(track.length_m / 2)))
        self.spacing_m = track.length_m / count
        self.stations_m = np.arange(count + 1, dtype=float) * self.spacing_m
        curve = np.array(
            [abs(track.frame(s).curvature_inv_m) for s in self.stations_m[:-1]]
        )
        feasible = speeds[:, None] ** 2 * curve <= available[:, None]
        feasible &= available[:, None] > 0
        # The plan stays in the feasible speed band connected to the driving floor.
        allowed = np.logical_and.accumulate(feasible, axis=0).sum(axis=0)
        if (allowed == 0).any():
            raise ValueError(
                "The controller has no supported conservative corner speed."
            )
        cap = speeds[allowed - 1]
        for _ in range(2):
            for i in range(count - 1, -1, -1):
                cap[i] = min(
                    cap[i],
                    sqrt(
                        cap[(i + 1) % count] ** 2
                        + 2 * BRAKING_LIMIT_MPS2 * self.spacing_m
                    ),
                )
            for i in range(count):
                successor = (i + 1) % count
                cap[successor] = min(
                    cap[successor],
                    sqrt(cap[i] ** 2 + 2 * ACCEL_LIMIT_MPS2 * self.spacing_m),
                )
        self.target_speeds_mps = np.r_[cap, cap[0]]

    def target_speed(self, station_m: float) -> float:
        return float(
            np.interp(
                station_m % self.track.length_m, self.stations_m, self.target_speeds_mps
            )
        )

    def action(self, info: dict[str, Any]) -> NDArray[np.float32]:
        """Use only the public transition diagnostics and the known synthetic track."""
        state = info["state"]
        station, lateral, error = (
            info["station_m"],
            info["lateral_m"],
            info["heading_error_rad"],
        )
        speed = state.u_mps
        if not info["projection_valid"] or speed < MIN_DYNAMIC_SPEED_MPS:
            raise ValueError("Controller requires a supported driving transition.")
        parameters = self.parameters
        desired_course = atan2(-lateral, 9.0 + 0.18 * speed)
        course_error = desired_course - error - atan2(state.v_mps, speed)
        preview_k = self.track.frame(station + speed * 0.12).curvature_inv_m
        target_angle = (
            atan(parameters.wheelbase_m * preview_k)
            + 1.15 * atan2(sin(course_error), cos(course_error))
            - 0.08 * (state.yaw_rate_rad_s - speed * preview_k)
        )

        target = self.target_speed(station)
        velocity = hypot(speed, state.v_mps)
        lateral_scale = 1 - info["curvature_inv_m"] * lateral
        station_rate = (speed * cos(error) - state.v_mps * sin(error)) / lateral_scale
        next_target = self.target_speed(station + 2.0)
        acceleration_ff = (next_target - target) * station_rate / 2.0
        acceleration = float(
            np.clip(
                acceleration_ff + 1.6 * (target - speed),
                -BRAKING_LIMIT_MPS2,
                ACCEL_LIMIT_MPS2,
            )
        )
        aero = aerodynamics(parameters, self.road, velocity)
        resistance = aero.drag_n + parameters.rolling_resistance_coefficient * (
            parameters.mass_kg * self.road.gravity()[2] + aero.downforce_n
        )
        force = parameters.mass_kg * acceleration + resistance
        limit = (
            drive_force(parameters, speed)
            if force >= 0
            else parameters.max_brake_force_n
        )
        pedal = force / limit if limit > 0 else 0.0
        steer = (
            target_angle / parameters.max_steering_angle_rad
            if parameters.max_steering_angle_rad > 0
            else 0.0
        )
        return np.clip([steer, pedal], -1, 1).astype(np.float32)
