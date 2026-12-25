import json
from types import SimpleNamespace

import numpy as np
import pytest

from formularl.spa_track import DEFAULT_SPA_GEOMETRY, SpaTrack
from scripts.export_viewer import (
    GEOMETRY,
    SPA_GEOMETRY_SHA256,
    measured_columns,
    replay_asset,
    stations_for_road,
)

EDGES = GEOMETRY.with_name("spa_v2.npz")


@pytest.mark.parametrize("station,accepted", [(6922.4, True), (0.0, False)])
def test_replays_start_at_the_finish_line(tmp_path, station, accepted):
    replay = tmp_path / "lap.csv"
    replay.write_text(f"elapsed_s,station_m,x_m,y_m,z_m\n0,{station},1,2,3\n")
    output = tmp_path / "out"
    output.mkdir()
    track = SimpleNamespace(geometry_sha256=SPA_GEOMETRY_SHA256[1])
    if accepted:
        replay_asset(replay, output, track)
        assert (output / "replay.csv").read_text() == replay.read_text()
    else:
        with pytest.raises(ValueError, match="finish line"):
            replay_asset(replay, output, track)


def test_wing_follows_the_zones_of_the_plan_that_was_driven(tmp_path):
    replay = tmp_path / "lap.csv"
    # Closed before the zone, open, braking, open again, then past its end.
    replay.write_text(
        "elapsed_s,station_m,x_m,y_m,z_m,brake\n"
        "0,90,0,0,0,\n1,105,0,0,0,0\n2,110,0,0,0,0\n"
        "3,120,0,0,0,0.4\n4,130,0,0,0,0\n5,140,0,0,0,0\n"
    )
    context = {"drs_zones_m": [[100, 125]]}
    (tmp_path / "plan.manifest.json").write_text(json.dumps({"context": context}))
    provenance = {"racing_plan": str(tmp_path / "plan.npz")}
    (tmp_path / "evaluation.json").write_text(json.dumps({"provenance": provenance}))
    output = tmp_path / "out"
    output.mkdir()
    track = SpaTrack.__new__(SpaTrack)
    track.geometry_sha256, track.length_m = "test", 1000.0
    replay_asset(replay, output, track, start_m=90)
    lines = (output / "replay.csv").read_text().splitlines()
    assert [line.rsplit(",", 1)[1] for line in lines] == ["drs", *"001010"]


@pytest.mark.skipif(
    not (DEFAULT_SPA_GEOMETRY.is_file() and GEOMETRY.is_file() and EDGES.is_file()),
    reason="requires the generated Spa geometries",
)
def test_measured_edges_keep_the_viewer_rows_in_place():
    rows, points = [], []
    for path in (DEFAULT_SPA_GEOMETRY, EDGES, GEOMETRY):
        track = SpaTrack.load(path)
        assert track.geometry_sha256 in SPA_GEOMETRY_SHA256
        rows.append(stations_for_road(path, track))
        points.append(np.array([track.surface(s).position for s in rows[-1]]))
    moved = np.linalg.norm(points[1] - points[0], axis=1)
    changed = (rows[0] > 4300) & (rows[0] < 5420)
    assert moved[~changed].max() < 0.01
    assert 1 < moved[changed].max() < 2.5
    # The complete edges move the path sideways, and rows must not slip along it.
    heading = np.gradient(points[0][:, :2], axis=0)
    heading /= np.linalg.norm(heading, axis=1)[:, None]
    slip = np.sum((points[2] - points[0])[:, :2] * heading, axis=1)
    assert np.abs(slip).max() < 0.5


def test_gap_to_the_measured_lap_counts_from_the_first_row(monkeypatch):
    grid = np.arange(0, 1000.0, 5.0)
    monkeypatch.setattr(
        "scripts.compare_telemetry.measured_median",
        lambda *_: (grid, {"speed": np.full(len(grid), 50.0)}, [], []),
    )
    track = SimpleNamespace(
        reference_length_m=1000.0, reference_station=lambda s: s % 1000.0
    )
    # At 40 m/s across the seam the car loses 5 ms on every metre.
    rows = [
        {"station_m": str((900 + 40 * t) % 1000), "elapsed_s": str(t)}
        for t in range(10)
    ]
    columns = measured_columns(rows, track, None)
    np.testing.assert_allclose(columns["measured_speed_mps"], 50)
    np.testing.assert_allclose(columns["measured_delta_s"], 0.2 * np.arange(10))
