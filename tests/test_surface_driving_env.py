from dataclasses import dataclass, replace
from math import pi

import numpy as np
import pytest

from formularl.analytical_track import AnalyticalTrack
from formularl.driving_env import FormulaDrivingEnv
from formularl.track_controller import TrackController


@dataclass(frozen=True)
class PlanePoint:
    position: tuple[float, float, float]
    height_derivatives = (0.05, -0.02, 0.0, 0.0, 0.0)


class BankedCircle(AnalyticalTrack):
    def frame(self, station_m):
        return replace(
            super().frame(station_m),
            half_width_m=4.5,
            left_offset_m=3.0,
            right_offset_m=-6.0,
        )

    def surface(self, station_m, lateral_m=0.0):
        x, y = self.frame(station_m).offset_xy(lateral_m)
        return PlanePoint((x, y, 0.05 * x - 0.02 * y))

    def surface_preview(self, station_m, distances_m):
        preview = []
        for offset in distances_m:
            frame = self.frame(station_m + offset)
            tx, ty = frame.tangent_x, frame.tangent_y
            preview.append((0.05 * tx - 0.02 * ty, 0, -0.05 * ty - 0.02 * tx, 3, -6))
        return tuple(preview)


def test_varying_schema_seeded_start_and_asymmetric_track_limits():
    env = FormulaDrivingEnv(BankedCircle.circle())
    assert env.observation_schema == "spa-v1"
    assert env.observation_space.shape == (38,)
    options = {"randomize_station": True, "randomize": True}
    first, a = env.reset(seed=18, options=options)
    second, b = env.reset(seed=18, options=options)
    np.testing.assert_array_equal(first, second)
    assert a == b
    assert 0 < b["start_station_m"] < env.track.length_m
    assert env.observation_space.contains(first)
    assert first[19] == 0
    assert first[21] == 0.5
    assert first[22] == -1
    assert b["left_clearance_m"] + b["right_clearance_m"] == 9

    with pytest.raises(ValueError, match="inside the track"):
        env.reset(options={"lateral_offset_m": 3.01})
    env.reset(options={"lateral_offset_m": 2.98, "heading_error_rad": 0.3})
    observation, _, terminated, truncated, info = env.step(
        np.zeros(2, dtype=np.float32)
    )
    assert terminated and not truncated
    assert info["outcome"] == "off_track"
    assert info["min_boundary_clearance_m"] < 0
    assert info["progress_m"] == 0
    assert env.observation_space.contains(observation)


def test_surface_stage_projection_near_seam_and_signed_progress():
    track = BankedCircle.circle()
    env = FormulaDrivingEnv(track, physics_dt_s=0.005)
    env.reset(
        options={"start_station_m": track.length_m - 0.20, "section_length_m": 0.3}
    )
    _, _, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
    assert terminated and not truncated
    assert info["outcome"] == "section_complete"
    assert 0 < info["station_m"] < 0.2
    assert info["physics_substeps"] == 5
    assert info["section_time_s"] < info["elapsed_s"]
    assert info["progress_m"] == 0.3
    assert info["lap_count"] == 0 and info["lap_time_s"] is None
    assert info["force_diagnostics"].front.normal_load_n > 0
    assert info["surface"].position[:2] == pytest.approx(info["state"][:2], abs=1e-8)

    env.reset(options={"start_station_m": 0.1, "heading_error_rad": pi})
    _, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
    assert not terminated and not truncated
    assert info["unwrapped_station_m"] < 0 < info["station_m"]
    assert reward < info["progress_m"] < 0


def test_arbitrary_start_completes_one_lap_of_varying_surface():
    track = BankedCircle.circle()
    env = FormulaDrivingEnv(track, start_station_m=125.0, time_limit_s=30.0)
    controller = TrackController(track, env.parameters, env.road)
    _, info = env.reset()
    while True:
        _, _, terminated, truncated, info = env.step(controller.action(info))
        if terminated or truncated:
            break
    assert info["outcome"] == "lap_complete"
    assert info["lap_count"] == 1
    assert info["progress_m"] == track.length_m
    assert info["station_m"] == pytest.approx(125.0, abs=0.3)
    assert info["unwrapped_station_m"] == pytest.approx(track.length_m + 125, abs=0.3)


def test_spa_plan_observation_from_pre_action_archives():
    import csv
    from itertools import pairwise
    from math import atan2, cos, sin

    from formularl.analytical_track import TrackPosition
    from formularl.spa_controller import SpaController, load_expert_settings
    from formularl.training_config import ROOT, load_config, make_driving_env
    from formularl.vehicle_dynamics import VehicleState, surface_motion

    archive = ROOT / "outputs/training/experiments/m10b-braking"
    plan_path = archive / "profile/unpaced/plan.npz"
    paths = (
        archive / "screen/seed_914140016.csv",
        archive / "development/seed_2103.csv",
    )
    if not all(path.is_file() for path in (plan_path, *paths)):
        pytest.skip("Milestone 10B braking archive is unavailable")
    config = load_config(ROOT / "configs/training/spa_milestone7_ppo_progress.toml")

    for path, horizon, distance in zip(paths, (60, 300), (850, None), strict=True):
        legacy_config = replace(config, time_limit_s=horizon)
        plan_config = replace(legacy_config, spa_plan_path=str(plan_path))
        with (
            make_driving_env(legacy_config, evaluation=True) as legacy,
            make_driving_env(plan_config, evaluation=True) as env,
            path.open(newline="") as stream,
        ):
            plan = env.racing_plan
            assert plan.metadata["plan_sha256"] == (
                "2709cfb811c5c2190f2b929c152be6421abbcb7c09df6ad687f4d6fca17319fc"
            )
            assert env.observation_schema == "spa-plan-v1"
            assert env.observation_space.shape == (97,)
            assert legacy.observation_space.shape == (38,)
            assert env.action_space == legacy.action_space
            pairs = pairwise(csv.DictReader(stream))
            if distance:
                selected, following = next(
                    (pre, post)
                    for pre, post in pairs
                    if float(pre["station_m"]) > float(post["station_m"])
                )
            else:
                selected, following = next(
                    (pre, post)
                    for pre, post in pairs
                    if 2140 < float(pre["station_m"]) < 2200
                    and float(pre["brake"]) <= 0.03 < float(post["brake"])
                )

            row = {
                key: float(value)
                for key, value in selected.items()
                if key
                in (
                    "station_m",
                    "unwrapped_station_m",
                    "lateral_m",
                    "heading_error_rad",
                    "elapsed_s",
                    "progress_m",
                    "x_m",
                    "y_m",
                    "heading_rad",
                    "speed_mps",
                    "lateral_speed_mps",
                    "yaw_rate_rad_s",
                    "steering_rad",
                    "target_line_offset_m",
                    "line_tracking_error_m",
                    "line_heading_error_rad",
                    "target_line_speed_mps",
                )
            }
            s = row["station_m"]
            state = VehicleState(
                *(
                    row[key]
                    for key in (
                        "x_m",
                        "y_m",
                        "heading_rad",
                        "speed_mps",
                        "lateral_speed_mps",
                        "yaw_rate_rad_s",
                        "steering_rad",
                    )
                )
            )
            for instance in (legacy, env):
                instance.reset()
                instance._state = state
                instance._position = TrackPosition(
                    instance.track.frame(s),
                    row["unwrapped_station_m"],
                    row["lateral_m"],
                    row["heading_error_rad"],
                )
                instance._surface = instance._surface_for(instance._position)
                instance._elapsed_s = row["elapsed_s"]
                instance._progress_m = row["progress_m"]
                instance._episode_distance_m = distance or env.track.length_m

            teacher = SpaController(
                env.track,
                env.parameters,
                env.road,
                **load_expert_settings(plan_path.with_name("expert-settings.json")),
                racing_plan=plan,
                traction_reserve=True,
            )
            np.testing.assert_array_equal(
                teacher.action(env._info()),
                np.array(
                    [following["steering_action"], following["longitudinal_action"]],
                    dtype=np.float32,
                ),
            )
            observation = env._observation()
            assert env.observation_space.contains(observation)
            np.testing.assert_array_equal(observation[:38], legacy._observation())
            expected_fields = (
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
            assert env.observation_fields[38:48] == expected_fields
            offset = row["target_line_offset_m"]
            target = row["target_line_speed_mps"]
            frame = env.track.frame(s)
            angle = row["line_heading_error_rad"]
            heading = state.heading_rad - angle
            vx, vy, _ = surface_motion(
                state, env._surface.height_derivatives
            ).velocity_xyz
            edge = np.searchsorted(plan.station, s, side="right") - 1
            with np.load(plan_path, allow_pickle=False) as artifact:
                acceleration = artifact["segment_acceleration_mps2"][edge]
            np.testing.assert_allclose(
                observation[38:48],
                (
                    offset / 6,
                    row["line_tracking_error_m"] / 6,
                    sin(angle),
                    cos(angle),
                    np.interp(s, plan.station, plan.curvature) / 0.02,
                    target / 80,
                    (target - vx * cos(heading) - vy * sin(heading)) / 80,
                    acceleration / 15,
                    (frame.left_limit_m - offset) / 6,
                    (offset - frame.right_limit_m) / 6,
                ),
                atol=1e-7,
            )
            if distance is None:
                assert acceleration < -2
            for index, lookahead in enumerate((15, 35, 70, 120, 180, 260, 360)):
                station = s + lookahead
                if distance:
                    assert station > plan.period
                    station -= plan.period
                future_offset, future_heading = plan.course(station)
                future_frame = env.track.frame(station)
                delta = atan2(
                    sin(future_heading - heading), cos(future_heading - heading)
                )
                start = 48 + 7 * index
                assert env.observation_fields[start : start + 7] == tuple(
                    f"{field}_{lookahead}m"
                    for field in (
                        "plan_offset_delta",
                        "plan_heading_delta_sin",
                        "plan_heading_delta_cos",
                        "plan_curvature",
                        "plan_target_speed",
                        "plan_left_clearance",
                        "plan_right_clearance",
                    )
                )
                np.testing.assert_allclose(
                    observation[start : start + 7],
                    (
                        (future_offset - offset) / 6,
                        sin(delta),
                        cos(delta),
                        np.interp(station, plan.station, plan.curvature) / 0.02,
                        plan.target_speed(station) / 80,
                        (future_frame.left_limit_m - future_offset) / 6,
                        (future_offset - future_frame.right_limit_m) / 6,
                    ),
                    atol=1e-7,
                )
