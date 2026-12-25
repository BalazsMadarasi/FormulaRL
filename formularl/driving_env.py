"""Gymnasium environment for closed-circuit driving."""

from dataclasses import replace
from math import atan2, cos, hypot, isclose, isfinite, sin
from pathlib import Path
from sysconfig import get_path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, runtime_checkable

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from formularl.analytical_track import (
    AnalyticalTrack,
    DrivingTrack,
    Projection,
    TrackPosition,
)
from formularl.vehicle_dynamics import (
    DEFAULT_DT_S,
    MIN_DYNAMIC_SPEED_MPS,
    BicycleModel,
    Control,
    ForceDiagnostics,
    VehicleState,
    surface_motion,
)
from formularl.vehicle_forces import (
    LOAD_TRANSFER_TOLERANCE_N,
    RoadPlane,
    VehicleParameters,
)

if TYPE_CHECKING:
    from formularl.spa_racing_plan import RacingPlan

PHYSICS_DT_S = DEFAULT_DT_S
SUBSTEPS = 5
CONTROL_DT_S = PHYSICS_DT_S * SUBSTEPS
LOOKAHEAD_M = (0.0, 15.0, 35.0, 70.0, 120.0)
SPA_CURVATURE_LOOKAHEAD_M = (180.0, 260.0)
SPA_SURFACE_LOOKAHEAD_M = (0.0, 30.0, 90.0, 180.0)
ANALYTICAL_OBSERVATION_SCHEMA = "analytical-v1"
SPA_OBSERVATION_SCHEMA = "spa-v1"
SPA_PLAN_OBSERVATION_SCHEMA = "spa-plan-v1"
RewardMode = Literal["legacy", "progress-v1"]
REWARD_MODES: tuple[RewardMode, ...] = ("legacy", "progress-v1")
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
SPA_OBSERVATION_FIELDS = (
    *OBSERVATION_FIELDS,
    *(f"curvature_{d:g}m" for d in SPA_CURVATURE_LOOKAHEAD_M),
    *(
        f"{feature}_{d:g}m"
        for d in SPA_SURFACE_LOOKAHEAD_M
        for feature in (
            "grade_slope",
            "normal_curvature",
            "crossfall_slope",
            "left_limit",
            "right_limit",
        )
    ),
)
SPA_PLAN_LOOKAHEAD_M = (15, 35, 70, 120, 180, 260, 360)
SPA_PLAN_CURRENT_FIELDS = (
    "plan_offset",
    "line_lateral_error",
    "line_heading_error_sin",
    "line_heading_error_cos",
    "plan_curvature",
    "plan_target_speed",
    "plan_speed_error",
    "plan_acceleration",
    "plan_left_clearance",
    "plan_right_clearance",
)
SPA_PLAN_PREVIEW_FIELDS = (
    "plan_offset_delta",
    "plan_heading_delta_sin",
    "plan_heading_delta_cos",
    "plan_curvature",
    "plan_target_speed",
    "plan_left_clearance",
    "plan_right_clearance",
)
SPA_PLAN_OBSERVATION_FIELDS = (
    *SPA_OBSERVATION_FIELDS,
    *SPA_PLAN_CURRENT_FIELDS,
    *(
        f"{name}_{distance}m"
        for distance in SPA_PLAN_LOOKAHEAD_M
        for name in SPA_PLAN_PREVIEW_FIELDS
    ),
)
SPA_PREVIEW_SCALES = (0.15, 0.01, 0.08, 6.0, 6.0)
DOMAIN_FAILURES = {
    "loss_of_contact",
    "unsupported_low_speed",
    "unsupported_axle_flow",
    "reverse_required",
    "stopped",
    "stationary",
}


class RoadSurface(Protocol):
    @property
    def position(self) -> tuple[float, float, float]: ...

    @property
    def height_derivatives(self) -> tuple[float, float, float, float, float]: ...


@runtime_checkable
class SurfaceTrack(DrivingTrack, Protocol):
    def surface(self, station_m: float, lateral_m: float = 0.0) -> RoadSurface: ...

    def surface_preview(
        self, station_m: float, distances_m: tuple[float, ...]
    ) -> tuple[tuple[float, float, float, float, float], ...]: ...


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
        track: DrivingTrack | None = None,
        parameters: VehicleParameters | None = None,
        *,
        air_density_kg_m3: float = AIR_DENSITY_KG_M3,
        time_limit_s: float | None = None,
        time_cost_m_per_s: float = 1.0,
        failure_penalty_m: float = 25.0,
        physics_dt_s: float = PHYSICS_DT_S,
        start_station_m: float = 0.0,
        section_length_m: float | None = None,
        reward_mode: RewardMode = "legacy",
        racing_plan: "RacingPlan | None" = None,
    ) -> None:
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}")
        self.track = track if track is not None else AnalyticalTrack.circuit()
        self._surface_track = (
            self.track if isinstance(self.track, SurfaceTrack) else None
        )
        varying = self._surface_track is not None
        if time_limit_s is None:
            time_limit_s = 300.0 if varying else 120.0
        if (
            not all(map(isfinite, (time_limit_s, time_cost_m_per_s, failure_penalty_m)))
            or time_limit_s <= 0
            or time_cost_m_per_s < 0
            or failure_penalty_m <= 0
        ):
            raise ValueError(
                "Use a positive time limit and failure penalty and nonnegative time cost."
            )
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
        self.reward_mode = reward_mode
        ratio = CONTROL_DT_S / physics_dt_s if physics_dt_s > 0 else float("inf")
        if (
            not isfinite(ratio)
            or ratio < 1
            or not isclose(ratio, round(ratio), rel_tol=0, abs_tol=1e-12)
        ):
            raise ValueError("Physics timestep must divide the 50 ms control interval.")
        if not isfinite(start_station_m):
            raise ValueError("Start station must be finite.")
        self.physics_dt_s = float(physics_dt_s)
        self._substeps = round(ratio)
        self.start_station_m = float(start_station_m)
        self.section_length_m = self._section_length(section_length_m)
        self.observation_schema = (
            SPA_OBSERVATION_SCHEMA if varying else ANALYTICAL_OBSERVATION_SCHEMA
        )
        self.observation_fields = (
            SPA_OBSERVATION_FIELDS if varying else OBSERVATION_FIELDS
        )
        self.racing_plan = racing_plan
        if racing_plan is not None:
            from formularl.spa_controller import SpaPlanLimits
            from formularl.spa_track import SpaTrack

            if not isinstance(self.track, SpaTrack):
                raise ValueError("Plan-conditioned observations require Spa geometry.")
            context = racing_plan.metadata["context"]
            racing_plan.check_context(
                self.track,
                self.parameters,
                self.road,
                SpaPlanLimits(**context["expert_limits"]),
                context["speed_ceiling_mps"],
            )
            self.observation_schema = SPA_PLAN_OBSERVATION_SCHEMA
            self.observation_fields = SPA_PLAN_OBSERVATION_FIELDS
        self.model = BicycleModel(self.parameters, getattr(track, "kerb_grip", 1.0))
        self.action_space = spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
        # Exact encoding bounds for trigonometric and actuator features. Other
        # features retain valid out-of-envelope values in terminal observations.
        low = np.full(
            len(self.observation_fields), -np.finfo(np.float32).max, dtype=np.float32
        )
        high = -low
        low[[3, 5, 6, 15]] = [-1, -1, -1, 0]
        high[[3, 5, 6, 15]] = 1
        self.observation_space = spaces.Box(low, high, dtype=np.float32)
        self._active = False

    def _section_length(self, distance: float | None) -> float | None:
        if distance is None:
            return None
        distance = float(distance)
        if not 0 < distance < self.track.length_m:
            raise ValueError("A section must be positive and shorter than one lap.")
        return distance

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
            "start_station_m",
            "section_length_m",
            "randomize_station",
        }
        if unknown:
            raise ValueError(f"Unknown reset options: {sorted(unknown)}")
        if options.get("randomize_station", False) and "start_station_m" in options:
            raise ValueError("Choose a fixed or a randomized reset station.")
        requested_station = float(options.get("start_station_m", self.start_station_m))
        if options.get("randomize_station", False):
            requested_station = float(self.np_random.uniform(0, self.track.length_m))
        frame = self.track.frame(requested_station)
        midpoint = 0.0
        if not frame.right_limit_m < midpoint < frame.left_limit_m:
            midpoint = (frame.left_limit_m + frame.right_limit_m) / 2
        radius = min(
            0.75,
            (midpoint - frame.right_limit_m) / 2,
            (frame.left_limit_m - midpoint) / 2,
        )
        if options.get("randomize", False):
            lateral = midpoint + float(self.np_random.uniform(-radius, radius))
            heading = float(self.np_random.uniform(-0.03, 0.03))
            speed = float(self.np_random.uniform(13.5, 16.5))
        else:
            lateral, heading, speed = midpoint, 0.0, 15.0
        lateral = float(options.get("lateral_offset_m", lateral))
        heading = float(options.get("heading_error_rad", heading))
        speed = float(options.get("speed_mps", speed))
        if (
            not all(map(isfinite, (lateral, heading, speed)))
            or not frame.right_limit_m < lateral < frame.left_limit_m
            or speed < MIN_DYNAMIC_SPEED_MPS
        ):
            raise ValueError(
                "A spawn must be finite, inside the track and within the driving speed domain."
            )
        section = self._section_length(
            options.get("section_length_m", self.section_length_m)
        )
        x, y = frame.offset_xy(lateral)
        position = TrackPosition(
            frame, frame.station_m, lateral, atan2(sin(heading), cos(heading))
        )
        surface = self._surface_for(position)
        self._state = VehicleState(x, y, frame.heading_rad + heading, speed)
        self._position = position
        self._section_episode = section is not None
        self._episode_distance_m = self.track.length_m if section is None else section
        self._start_station_m = frame.station_m
        self._surface = surface
        self._stage_pose = None
        self._stage_projection = None
        self._stage_surface = None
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
        surface = self._surface_track
        preview = ()
        if surface is not None:
            station = position.frame.station_m
            preview = (
                *(
                    k / 0.02
                    for k in surface.lookahead_curvatures(
                        station, SPA_CURVATURE_LOOKAHEAD_M
                    )
                ),
                *(
                    value / scale
                    for row in surface.surface_preview(station, SPA_SURFACE_LOOKAHEAD_M)
                    for value, scale in zip(row, SPA_PREVIEW_SCALES, strict=True)
                ),
            )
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
                self._progress_m / self._episode_distance_m,
                (self.time_limit_s - self._elapsed_s) / self.time_limit_s,
                *preview,
                *self._plan_observation(),
            ),
            dtype=np.float32,
        )
        if not np.isfinite(observation).all():
            raise RuntimeError("The driving state produced a nonfinite observation.")
        return observation

    def _plan_observation(self) -> tuple[float, ...]:
        plan = self.racing_plan
        if plan is None:
            return ()
        state, position = self._state, self._position
        frame = position.frame
        station = frame.station_m
        offset, heading = plan.course(station)
        heading_error = state.heading_rad - heading
        assert self._surface is not None
        vx, vy, _ = surface_motion(state, self._surface.height_derivatives).velocity_xyz
        tangential_speed = cos(heading) * vx + sin(heading) * vy
        stations = (station + np.array((0, *SPA_PLAN_LOOKAHEAD_M))) % plan.period
        curvature = np.interp(stations, plan.station, plan.curvature)
        speeds = np.sqrt(np.interp(stations, plan.station, plan.speed_squared))
        acceleration = plan.acceleration_at(station)
        fields = [
            offset / 6,
            (position.lateral_m - offset) * cos(heading - frame.heading_rad) / 6,
            sin(heading_error),
            cos(heading_error),
            curvature[0] / 0.02,
            speeds[0] / 80,
            (speeds[0] - tangential_speed) / 80,
            acceleration / 15,
            (frame.left_limit_m - offset) / 6,
            (offset - frame.right_limit_m) / 6,
        ]
        for s, k, speed in zip(stations[1:], curvature[1:], speeds[1:], strict=True):
            future_offset, future_heading = plan.course(s)
            future_frame = self.track.frame(s)
            delta = future_heading - heading
            fields.extend(
                (
                    (future_offset - offset) / 6,
                    sin(delta),
                    cos(delta),
                    k / 0.02,
                    speed / 80,
                    (future_frame.left_limit_m - future_offset) / 6,
                    (future_offset - future_frame.right_limit_m) / 6,
                )
            )
        return tuple(fields)

    def _info(self) -> dict[str, Any]:
        state, pos = self._state, self._position
        info = {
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
            "section_time_s": None,
            "start_station_m": self._start_station_m,
            "episode_distance_m": self._episode_distance_m,
            "observation_schema": self.observation_schema,
        }
        if self._surface is not None:
            info["surface"] = self._surface
        return info

    def _reward_components(
        self, progress: float, elapsed: float, failed: bool, completed: bool
    ) -> dict[str, float]:
        if self.reward_mode == "progress-v1":
            return {
                "progress": 0.1 * progress,
                "time": -0.5 * elapsed,
                "failure": -5.0 if failed else 0.0,
                "completion": 5.0 if completed else 0.0,
            }
        components = {
            "progress": progress,
            "time": -self.time_cost_m_per_s * elapsed,
            "failure": 0.0,
        }
        if failed:
            # Remove banked forward credit and pay the unused horizon cost.
            # The extra lap-length debit places failure below any valid timeout.
            components["failure"] = -(
                self._episode_distance_m
                + self.failure_penalty_m
                + max(0.0, self._progress_m)
                + self.time_cost_m_per_s * (self.time_limit_s - self._elapsed_s)
            )
        return components

    def _project(self, state: VehicleState, previous: VehicleState) -> Projection:
        displacement = hypot(state.x_m - previous.x_m, state.y_m - previous.y_m)
        max_offset = abs(self._position.lateral_m) + displacement
        curvature = self.track.max_curvature_inv_m
        metric = self.track.min_station_metric * (1 - curvature * max_offset)
        travel_bound = displacement / metric + 1e-5 if metric > 0 else float("inf")
        if travel_bound >= self.track.length_m / 4 or travel_bound * curvature >= 0.5:
            return Projection(None, "travel_bound_exceeded")
        return self.track.project(
            *state[:3],
            previous_station_m=self._position.unwrapped_station_m,
            max_station_change_m=travel_bound,
        )

    def _surface_for(self, position: TrackPosition) -> RoadSurface | None:
        if self._surface_track is None:
            return None
        return self._surface_track.surface(position.frame.station_m, position.lateral_m)

    def _road_at(self, state: VehicleState) -> tuple[float, ...] | None:
        pose = state[:3]
        if pose == self._state[:3]:
            return None if self._surface is None else self._road_under(self._surface)
        if pose != self._stage_pose:
            self._stage_pose = pose
            self._stage_projection = self._project(state, self._state)
            position = self._stage_projection.position
            self._stage_surface = (
                None if position is None else self._surface_for(position)
            )
        return (
            None
            if self._stage_surface is None
            else self._road_under(self._stage_surface)
        )

    def _road_under(self, surface: RoadSurface) -> tuple[float, ...]:
        """Local height derivatives, followed by any kerb under the wheels."""
        kerb_at = getattr(self._surface_track, "kerb_at", None)
        if kerb_at is None:
            return surface.height_derivatives
        return surface.height_derivatives + kerb_at(surface.frame, surface.lateral_m)

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        if not self._active:
            raise gym.error.ResetNeeded("Reset before stepping a new driving episode.")
        control = self.control_for(action)
        if (
            getattr(self.track, "drs_zones", ())
            and control.brake == 0
            and self.track.in_drs_zone(self._position.frame.station_m)
        ):
            control = replace(control, drs_open=True)
        road = self.road
        if getattr(self.track, "grip_patches", ()):
            # Like the wing, the road under the car is constant over one decision.
            share = float(self.track.grip_at(self._position.frame.station_m))
            road = replace(road, grip=road.grip * share)
        # A partial integration that raises cannot be resumed as a valid transition.
        self._active = False
        start_time, start_progress = self._elapsed_s, self._progress_m
        outcome, projection_status, physics_status = None, "ok", "ok"
        step_count = attempts = 0
        finish_time = None
        force: ForceDiagnostics | None = None
        max_front = max_rear = max_pitch_error = 0.0
        min_front = min_rear = None
        min_clearance = min(
            self._position.left_clearance_m, self._position.right_clearance_m
        )
        for _ in range(self._substeps):
            prev_state = self._state
            previous_time = self._elapsed_s
            remaining = self.time_limit_s - previous_time
            dt = min(self.physics_dt_s, remaining)
            self._stage_pose = None
            if self._surface_track is None:
                result = self.model.step(
                    prev_state, control, road, dt=dt, diagnostics=True
                )
            else:
                result = self.model.step(
                    prev_state,
                    control,
                    road,
                    dt=dt,
                    diagnostics=True,
                    surface_at=self._road_at,
                )
            attempts += 1
            physics_status = result.status
            force = result.diagnostics
            if physics_status == "surface_query_failed":
                projection_status = (
                    "surface_query_failed"
                    if self._stage_projection is None
                    else self._stage_projection.status
                )
                outcome = "invalid_geometry"
                break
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

            cached = (
                self._stage_pose == self._state[:3]
                and self._stage_projection is not None
            )
            projected = (
                self._stage_projection
                if cached
                else self._project(self._state, prev_state)
            )
            projection_status = projected.status
            position = projected.position
            if position is None:
                outcome = "invalid_geometry"
                break
            self._position = position
            self._surface = (
                self._stage_surface if cached else self._surface_for(position)
            )
            min_clearance = min(
                min_clearance, position.left_clearance_m, position.right_clearance_m
            )
            if not position.on_track:
                outcome = "off_track"
                break
            progress = position.unwrapped_station_m - self._start_station_m
            if progress <= -self._episode_distance_m:
                outcome = "wrong_way"
                break
            if progress >= self._episode_distance_m:
                fraction = (self._episode_distance_m - self._progress_m) / (
                    progress - self._progress_m
                )
                finish_time = previous_time + fraction * result.elapsed_s
                self._progress_m = self._episode_distance_m
                outcome = (
                    "section_complete" if self._section_episode else "lap_complete"
                )
                break
            self._progress_m = progress
            if self._elapsed_s >= self.time_limit_s:
                outcome = "time_limit"
                break

        terminated = outcome is not None and outcome != "time_limit"
        truncated = outcome == "time_limit"
        elapsed = self._elapsed_s - start_time
        components = self._reward_components(
            self._progress_m - start_progress,
            elapsed,
            terminated and finish_time is None,
            finish_time is not None,
        )
        info = self._info()
        info.update(
            outcome=outcome,
            projection_status=projection_status,
            projection_valid=outcome not in {"invalid_geometry", "physics_domain"},
            lap_count=int(outcome == "lap_complete"),
            lap_time_s=finish_time if outcome == "lap_complete" else None,
            section_time_s=finish_time if outcome == "section_complete" else None,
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
            min_boundary_clearance_m=min_clearance,
            max_pitch_residual_n=max_pitch_error,
        )
        if self._surface_track is not None:
            info["force_diagnostics"] = force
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
