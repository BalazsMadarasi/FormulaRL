from types import SimpleNamespace

import pytest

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
