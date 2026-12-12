"""Gymnasium environment for one lap of an analytical flat circuit."""

from math import atan2, cos, hypot, isfinite, sin
from pathlib import Path
from sysconfig import get_path
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from formularl.analytical_track import AnalyticalTrack, TrackPosition
from formularl.vehicle_dynamics import (
    DEFAULT_DT_S,
    MIN_DYNAMIC_SPEED_MPS,
    BicycleModel,
    Control,
    ForceDiagnostics,
    VehicleState,
)
from formularl.vehicle_forces import (
    LOAD_TRANSFER_TOLERANCE_N,
    RoadPlane,
    VehicleParameters,
)

PHYSICS_DT_S = DEFAULT_DT_S
SUBSTEPS = 5
CONTROL_DT_S = PHYSICS_DT_S * SUBSTEPS
LOOKAHEAD_M = (0.0, 15.0, 35.0, 70.0, 120.0)
AIR_DENSITY_KG_M3 = 1.14
OBSERVATION_FIELDS = (
    "forward_speed",
    "lateral_speed",
    "yaw_rate",
    "steering",
    "lateral_offset",
    "heading_error_sin",
    "heading_error_cos",
    "left_clearance",
    "right_clearance",
    "curvature_now",
    "curvature_15m",
    "curvature_35m",
    "curvature_70m",
    "curvature_120m",
    "lap_progress",
    "time_remaining",
)
DOMAIN_FAILURES = {
    "loss_of_contact",
    "unsupported_low_speed",
    "unsupported_axle_flow",
    "reverse_required",
    "stopped",
    "stationary",
}


def calibrated_parameters() -> VehicleParameters:
    """Load the original calibrated configuration in a checkout or installed wheel."""
    filename = "formula_vehicle_calibrated_spa.toml"
    checkout = Path(__file__).resolve().parents[1] / "configs" / filename
    installed = Path(get_path("data")) / "share" / "formularl" / "configs" / filename
    return VehicleParameters.load(checkout if checkout.is_file() else installed)


class FormulaDrivingEnv(gym.Env[NDArray[np.float32], NDArray[np.float32]]):
    """Drive one net forward lap with CG-based track limits and 10 ms RK4."""

    metadata: ClassVar[dict[str, Any]] = {"render_modes": [], "render_fps": 20}
    render_mode = None

    def __init__(
        self,
        track: AnalyticalTrack | None = None,
        parameters: VehicleParameters | None = None,
        *,
        air_density_kg_m3: float = AIR_DENSITY_KG_M3,
        time_limit_s: float = 120.0,
        time_cost_m_per_s: float = 1.0,
        failure_penalty_m: float = 25.0,
    ) -> None:
        if (
            not all(map(isfinite, (time_limit_s, time_cost_m_per_s, failure_penalty_m)))
            or time_limit_s <= 0
            or time_cost_m_per_s < 0
            or failure_penalty_m <= 0
        ):
            raise ValueError(
                "Use a positive time limit and failure penalty and nonnegative time cost."
            )
        self.track = track if track is not None else AnalyticalTrack.circuit()
        if not isfinite(
            self.track.length_m + failure_penalty_m + time_cost_m_per_s * time_limit_s
        ):
            raise ValueError("The configured episode reward must remain finite.")
        self.parameters = (
            parameters if parameters is not None else calibrated_parameters()
        )
        self.road = RoadPlane(air_density_kg_m3=air_density_kg_m3)
        self.time_limit_s = float(time_limit_s)
        self.time_cost_m_per_s = float(time_cost_m_per_s)
        self.failure_penalty_m = float(failure_penalty_m)
        self.model = BicycleModel(self.parameters)
        self.action_space = spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
        # Exact encoding bounds for trigonometric and actuator features. Other
        # features retain valid out-of-envelope values in terminal observations.
        low = np.full(
            len(OBSERVATION_FIELDS), -np.finfo(np.float32).max, dtype=np.float32
        )
        high = -low
        low[[3, 5, 6, 15]] = [-1, -1, -1, 0]
        high[[3, 5, 6, 15]] = 1
        self.observation_space = spaces.Box(low, high, dtype=np.float32)
        self._active = False

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        options = {} if options is None else dict(options)
        unknown = set(options) - {
            "randomize",
            "lateral_offset_m",
            "heading_error_rad",
            "speed_mps",
        }
        if unknown:
            raise ValueError(f"Unknown reset options: {sorted(unknown)}")
        if options.get("randomize", False):
            lateral = float(self.np_random.uniform(-0.75, 0.75))
            heading = float(self.np_random.uniform(-0.03, 0.03))
            speed = float(self.np_random.uniform(13.5, 16.5))
        else:
            lateral, heading, speed = 0.0, 0.0, 15.0
        lateral = float(options.get("lateral_offset_m", lateral))
        heading = float(options.get("heading_error_rad", heading))
        speed = float(options.get("speed_mps", speed))
        frame = self.track.frame(0.0)
        if (
            not all(map(isfinite, (lateral, heading, speed)))
            or abs(lateral) >= frame.half_width_m
            or speed < MIN_DYNAMIC_SPEED_MPS
        ):
            raise ValueError(
                "A spawn must be finite, inside the track and within the driving speed domain."
            )
        x, y = frame.offset_xy(lateral)
        self._state = VehicleState(x, y, frame.heading_rad + heading, speed)
        self._position = TrackPosition(
            frame, 0.0, lateral, atan2(sin(heading), cos(heading))
        )
        self._progress_m = 0.0
        self._elapsed_s = 0.0
        self._active = True
        return self._observation(), self._info()

    def control_for(self, action: NDArray[np.float32]) -> Control:
        values = np.asarray(action, dtype=np.float64)
        if (
            values.shape != (2,)
            or not np.isfinite(values).all()
            or (np.abs(values) > 1).any()
        ):
            raise ValueError("Expected two finite normalized actions in [-1, 1].")
        steer, pedal = map(float, values)
        return Control(
            throttle=max(0.0, pedal),
            brake=max(0.0, -pedal),
            steering_rad=steer * self.parameters.max_steering_angle_rad,
        )

    def _observation(self) -> NDArray[np.float32]:
        state, position = self._state, self._position
        half_width = position.frame.half_width_m
        observation = np.array(
            (
                state.u_mps / 80,
                state.v_mps / 20,
                state.yaw_rate_rad_s / 2,
                state.steering_rad / (self.parameters.max_steering_angle_rad or 1.0),
                position.lateral_m / half_width,
                sin(position.heading_error_rad),
                cos(position.heading_error_rad),
                position.left_clearance_m / half_width,
                position.right_clearance_m / half_width,
                *(
                    k / 0.02
                    for k in self.track.lookahead_curvatures(
                        position.frame.station_m, LOOKAHEAD_M
                    )
                ),
                self._progress_m / self.track.length_m,
                (self.time_limit_s - self._elapsed_s) / self.time_limit_s,
            ),
            dtype=np.float32,
        )
        if not np.isfinite(observation).all():
            raise RuntimeError("The driving state produced a nonfinite observation.")
        return observation

    def _info(self) -> dict[str, Any]:
        state, pos = self._state, self._position
        return {
            "state": state,
            "station_m": pos.frame.station_m,
            "unwrapped_station_m": pos.unwrapped_station_m,
            "progress_m": self._progress_m,
            "lateral_m": pos.lateral_m,
            "heading_error_rad": pos.heading_error_rad,
            "left_clearance_m": pos.left_clearance_m,
            "right_clearance_m": pos.right_clearance_m,
            "curvature_inv_m": pos.frame.curvature_inv_m,
            "elapsed_s": self._elapsed_s,
            "projection_valid": True,
            "lap_count": 0,
            "lap_time_s": None,
        }

    def _reward_components(
        self, progress: float, elapsed: float, failed: bool
    ) -> dict[str, float]:
        components = {
            "progress": progress,
            "time": -self.time_cost_m_per_s * elapsed,
            "failure": 0.0,
        }
        if failed:
            # Remove banked forward credit and pay the unused horizon cost.
            # The extra lap-length debit places failure below any valid timeout.
            components["failure"] = -(
                self.track.length_m
                + self.failure_penalty_m
                + max(0.0, self._progress_m)
                + self.time_cost_m_per_s * (self.time_limit_s - self._elapsed_s)
            )
        return components

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        if not self._active:
            raise gym.error.ResetNeeded("Reset before stepping a new driving episode.")
        control = self.control_for(action)
        # A partial integration that raises cannot be resumed as a valid transition.
        self._active = False
        start_time, start_progress = self._elapsed_s, self._progress_m
        outcome, projection_status, physics_status = None, "ok", "ok"
        step_count = attempts = 0
        lap_time = None
        force: ForceDiagnostics | None = None
        max_front = max_rear = max_pitch_error = 0.0
        min_front = min_rear = None
        for _ in range(SUBSTEPS):
            prev_state, prev_position = self._state, self._position
            previous_time = self._elapsed_s
            remaining = self.time_limit_s - previous_time
            dt = min(PHYSICS_DT_S, remaining)
            result = self.model.step(
                prev_state, control, self.road, dt=dt, diagnostics=True
            )
            attempts += 1
            physics_status = result.status
            force = result.diagnostics
            if physics_status not in DOMAIN_FAILURES and physics_status != "ok":
                raise RuntimeError(
                    f"Bicycle step failed numerically at {previous_time:.6f} s: {physics_status}"
                )
            self._state = result.state
            self._elapsed_s = (
                self.time_limit_s
                if dt == remaining and result.elapsed_s == dt
                else previous_time + result.elapsed_s
            )
            step_count += int(result.elapsed_s > 0)
            if physics_status in DOMAIN_FAILURES and result.elapsed_s == 0:
                outcome = "physics_domain"
                break
            if force is None:
                raise RuntimeError("The bicycle returned no requested diagnostics.")
            if physics_status == "ok":
                f, r = force.front, force.rear
                if (
                    not all(
                        map(
                            isfinite,
                            (
                                f.normal_load_n,
                                r.normal_load_n,
                                f.utilization,
                                r.utilization,
                                force.load_transfer_residual_n,
                            ),
                        )
                    )
                    or min(f.normal_load_n, r.normal_load_n) <= 0
                    or max(f.utilization, r.utilization) > 1 + 1e-10
                    or abs(force.load_transfer_residual_n) > LOAD_TRANSFER_TOLERANCE_N
                ):
                    raise RuntimeError(
                        "The bicycle reported an invalid accepted force state."
                    )
                max_front = max(max_front, f.utilization)
                max_rear = max(max_rear, r.utilization)
                min_front = (
                    f.normal_load_n
                    if min_front is None
                    else min(min_front, f.normal_load_n)
                )
                min_rear = (
                    r.normal_load_n
                    if min_rear is None
                    else min(min_rear, r.normal_load_n)
                )
                max_pitch_error = max(
                    max_pitch_error, abs(force.load_transfer_residual_n)
                )
            if (
                physics_status in DOMAIN_FAILURES
                or self._state.u_mps < MIN_DYNAMIC_SPEED_MPS
            ):
                physics_status = (
                    "unsupported_low_speed"
                    if physics_status == "ok"
                    else physics_status
                )
                outcome = "physics_domain"
                break

            displacement = hypot(
                self._state.x_m - prev_state.x_m, self._state.y_m - prev_state.y_m
            )
            max_offset = abs(prev_position.lateral_m) + displacement
            metric = 1 - self.track.max_curvature_inv_m * max_offset
            travel_bound = displacement / metric + 1e-5 if metric > 0 else float("inf")
            if (
                travel_bound >= self.track.length_m / 4
                or travel_bound * self.track.max_curvature_inv_m >= 0.5
            ):
                projection_status = "travel_bound_exceeded"
                outcome = "invalid_geometry"
                break
            projected = self.track.project(
                *self._state[:3],
                previous_station_m=prev_position.unwrapped_station_m,
                max_station_change_m=travel_bound,
            )
            projection_status = projected.status
            position = projected.position
            if position is None:
                outcome = "invalid_geometry"
                break
            self._position = position
            if not position.on_track:
                outcome = "off_track"
                break
            progress = position.unwrapped_station_m
            if progress <= -self.track.length_m:
                outcome = "wrong_way"
                break
            if progress >= self.track.length_m:
                fraction = (self.track.length_m - self._progress_m) / (
                    progress - self._progress_m
                )
                lap_time = previous_time + fraction * result.elapsed_s
                self._progress_m = self.track.length_m
                outcome = "lap_complete"
                break
            self._progress_m = progress
            if self._elapsed_s >= self.time_limit_s:
                outcome = "time_limit"
                break

        terminated = outcome is not None and outcome != "time_limit"
        truncated = outcome == "time_limit"
        elapsed = self._elapsed_s - start_time
        components = self._reward_components(
            self._progress_m - start_progress, elapsed, terminated and lap_time is None
        )
        info = self._info()
        info.update(
            outcome=outcome,
            projection_status=projection_status,
            projection_valid=projection_status == "ok" and outcome != "physics_domain",
            lap_count=int(lap_time is not None),
            lap_time_s=lap_time,
            physics_status=physics_status,
            physics_substeps=step_count,
            physics_attempts=attempts,
            step_elapsed_s=elapsed,
            throttle=control.throttle,
            brake=control.brake,
            steering_request_rad=control.steering_rad,
            reward_components=components,
            peak_front_utilization=max_front,
            peak_rear_utilization=max_rear,
            min_front_normal_n=min_front,
            min_rear_normal_n=min_rear,
            max_pitch_residual_n=max_pitch_error,
        )
        observation = self._observation()
        self._active = outcome is None
        return (
            observation,
            sum(components.values()),
            terminated,
            truncated,
            info,
        )

    def close(self) -> None:
        self._active = False
