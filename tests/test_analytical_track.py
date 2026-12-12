from math import cos, pi, sin

import numpy as np
import pytest

from formularl.analytical_track import AnalyticalTrack


def test_circle_position_boundaries_and_projection():
    track = AnalyticalTrack.circle(radius_m=40, width_m=12)
    frame = track.frame(20 * pi)
    assert (frame.x_m, frame.y_m) == pytest.approx((40, 40))
    assert frame.heading_rad == pytest.approx(pi / 2)
    assert frame.curvature_inv_m == pytest.approx(1 / 40)
    assert frame.surface_normal == (0, 0, 1)
    assert frame.left_boundary_xy == pytest.approx((34, 40))
    assert frame.right_boundary_xy == pytest.approx((46, 40))

    point = track.project(33, 40, pi).position
    assert point is not None
    assert point.frame.station_m == pytest.approx(20 * pi)
    assert point.lateral_m == pytest.approx(7)
    assert point.heading_error_rad == pytest.approx(pi / 2)
    assert point.left_clearance_m == pytest.approx(-1)
    assert point.right_clearance_m == pytest.approx(13)
    assert not point.on_track
    assert track.project(0, 40, 0).status == "ambiguous_projection"


def test_representative_track_is_metric_and_smooth_at_every_join():
    track = AnalyticalTrack.circuit()
    assert track.length_m == pytest.approx(2 * (270 + 48 + pi * 135 / 2))
    epsilon = 1e-4
    for s in np.r_[0, np.cumsum([piece[0] for piece in track.pieces])]:
        a, b = track.frame(s - epsilon), track.frame(s + epsilon)
        dx, dy = (b.x_m - a.x_m) / (2 * epsilon), (b.y_m - a.y_m) / (2 * epsilon)
        frame = track.frame(s)
        assert (dx, dy) == pytest.approx((frame.tangent_x, frame.tangent_y), abs=1e-7)
        assert abs(b.curvature_inv_m - a.curvature_inv_m) < 2e-7
        assert track.lookahead_curvatures(s, (0.0,))[0] == frame.curvature_inv_m
    for s in np.arange(0, track.length_m, 19.0):
        frame = track.frame(s)
        for offset in (-5.9, 5.9):
            result = track.project(*frame.offset_xy(offset), frame.heading_rad)
            assert result.position is not None
            assert result.position.frame.station_m == pytest.approx(s, abs=1e-7)
            assert result.position.lateral_m == pytest.approx(offset, abs=1e-7)


def test_seam_progress_is_signed_and_distant_projection_is_rejected():
    track = AnalyticalTrack.circuit()
    previous = -1.0
    increments = []
    for s in (0.5, 1.5, 0.5, -1.0):
        frame = track.frame(s)
        result = track.project(
            *frame.offset_xy(0.7),
            frame.heading_rad + pi,
            previous_station_m=previous,
            max_station_change_m=2,
        )
        assert result.position is not None
        actual = result.position.unwrapped_station_m
        assert (
            cos(result.position.heading_error_rad),
            sin(result.position.heading_error_rad),
        ) == pytest.approx((-1, 0))
        assert actual == pytest.approx(s, abs=1e-7)
        increments.append(actual - previous)
        previous = actual
    assert increments == pytest.approx([1.5, 1, -1, -1.5])
    assert sum(increments) == pytest.approx(0, abs=1e-8)
    distant = track.frame(100)
    assert not track.project(
        distant.x_m, distant.y_m, 0, previous_station_m=previous, max_station_change_m=2
    ).valid
