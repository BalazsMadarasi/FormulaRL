import numpy as np
import pytest


def test_tile_scan_distinguishes_xyz_collisions_from_repeat_observations(tmp_path):
    laspy = pytest.importorskip("laspy")
    pytest.importorskip("lazrs")
    pyproj = pytest.importorskip("pyproj")

    from formularl.spa_lidar import scan_tile, sha256_file

    header = laspy.LasHeader(point_format=1, version="1.2")
    header.add_crs(pyproj.CRS.from_epsg(3812))
    header.global_encoding.gps_time_type = laspy.header.GpsTimeType.STANDARD
    points = laspy.LasData(header)
    points.x = np.array([763010.0, 763010.0, 763010.0, 763011.0, 763150.0])
    points.y = np.array([625510.0, 625510.0, 625510.0, 625511.0, 625650.0])
    points.z = np.array([400.0, 400.0, 400.0, 399.0, 401.0])
    points.classification = np.array([2, 2, 2, 10, 4], dtype=np.uint8)
    points.gps_time = np.array(
        [330089962.0, 330089962.0, 330089963.0, 330089962.1, 330089966.0]
    )
    points.point_source_id = np.array(
        [30140, 30140, 40140, 30140, 30140], dtype=np.uint16
    )
    points.return_number = np.ones(5, dtype=np.uint8)
    points.number_of_returns = np.ones(5, dtype=np.uint8)
    source = tmp_path / "source.laz"
    points.write(source)

    corridor = tmp_path / "corridor.npz"
    report, grid = scan_tile(
        source, np.array([763000, 625500]), np.array([[763010.0, 625510.0]]), corridor
    )
    assert report["header_bounds_match"]
    assert report["header_return_number_histogram"] == {1: 5}
    assert report["class_histogram"] == {2: 3, 4: 1, 10: 1}
    assert report["extra_coincident_quantized_xyz_count"] == 2
    assert report["coincident_corridor_firing_xyz_count"] == 1
    assert report["corridor_points"] == 4
    assert report["corridor_sha256"] == sha256_file(corridor)
    assert grid[:, 2, 2].tolist() == [4, 3, 2]
    with np.load(corridor, allow_pickle=False) as data:
        assert data["withheld"].dtype == bool
        assert data["gps_time"].tolist() == points.gps_time[:4].tolist()
        assert data["classification"].tolist() == [2, 2, 2, 10]
