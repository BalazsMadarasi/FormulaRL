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
