import json
from types import SimpleNamespace

import pytest

from formularl.spa_track import SpaTrack
from scripts.export_spa_viewer import KERB_GEOMETRY_SHA256, replay_asset


@pytest.mark.parametrize("station,accepted", [(6922.4, True), (0.0, False)])
def test_replays_start_at_the_finish_line(tmp_path, station, accepted):
    replay = tmp_path / "lap.csv"
    replay.write_text(f"elapsed_s,station_m,x_m,y_m,z_m\n0,{station},1,2,3\n")
    output = tmp_path / "out"
    output.mkdir()
    track = SimpleNamespace(geometry_sha256=KERB_GEOMETRY_SHA256)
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
    replay_asset(replay, output, track)
    lines = (output / "replay.csv").read_text().splitlines()
    assert [line.rsplit(",", 1)[1] for line in lines] == ["drs", *"001010"]
