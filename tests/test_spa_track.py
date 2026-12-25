"""Periodic Spa track numerics on independently specified fixtures."""

import json
from math import hypot, pi, tan

import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from formularl.spa_controller import SpaController, SpaPlanLimits
from formularl.spa_racing_line import (
    Footprint,
    StationGrid,
    has_crossing,
    periodic_basis,
    seam_report,
)
from formularl.spa_speed_profile import cyclic_speed_squared
from formularl.spa_track import DEFAULT_SPA_GEOMETRY, SpaTrack
from formularl.training_config import TrainingConfig, make_driving_env
from formularl.vehicle_forces import RoadPlane, VehicleParameters
from scripts.build_provisional_track import build as build_provisional


def _fixture(*, crossing=False):
    length = 50 * 2 * pi
    reference_length = length + 1.0
    station = np.linspace(0, length, 301)
    angle = station / 50
    if crossing:
        x, y = 30 * np.sin(angle), 30 * np.sin(2 * angle)
    else:
        x, y = 50 * np.cos(angle), 50 * np.sin(angle)
    positions = np.c_[x, y, 4 * np.sin(angle)]
    profiles = np.c_[
        5.5 + np.cos(angle), -4 + 0.3 * np.sin(angle), 0.08 * np.cos(angle)
    ]
    positions[-1], profiles[-1] = positions[0], profiles[0]
    return SpaTrack(
        {
            "xyz_coefficients": np.pad(
                CubicSpline(station, positions, bc_type="periodic").c.transpose(
                    1, 2, 0
                ),
                ((0, 0), (0, 0), (2, 0)),
            ),
            "profile_coefficients": (
                CubicSpline(station, profiles, bc_type="periodic").c.transpose(1, 2, 0)
            ),
            "reference_station_m": np.linspace(0, reference_length, len(station)),
            "evidence_reference_station_m": np.array([0.0]),
            "evidence_codes": np.array([[1, 0, 1]], dtype=np.uint8),
        },
        {
            "geometry_sha256": "analytic fixture",
            "simulation_horizontal_length_m": length,
            "reference_3d_length_m": reference_length,
            "max_projection_curvature_inv_m": 0.1 if crossing else 0.021,
            "min_centerline_station_metric": 0.5,
        },
        historical_bank=True,
    )


def test_spa_controller_pace_limits_change_periodic_plan():
    track = _fixture()
    parameters, road = VehicleParameters(), RoadPlane()
    baseline = SpaController(track, parameters, road)
    pace = SpaController(
        track,
        parameters,
        road,
        speed_ceiling_mps=70,
        limits=SpaPlanLimits(7.5, 10.0, 15.0, 0.75),
    )
    assert pace.target_speed(0) > baseline.target_speed(0)
    assert pace.target_speed(0) == pace.target_speed(track.length_m)
    assert pace.target_speeds_mps[-1] == pace.target_speeds_mps[0]
    assert max(pace.target_speeds_mps) <= pace.speed_ceiling_mps
    with pytest.raises(ValueError, match="positive"):
        SpaPlanLimits(braking_mps2=0)
    with pytest.raises(ValueError, match="capacity fraction"):
        SpaPlanLimits(tyre_capacity_fraction=1.1)


def test_racing_line_basis_lift_and_seam():
    track = _fixture()
    period = track.length_m
    coefficients = np.array([0.0, 0.6, -0.5, 0.9, 0.4, -0.2])
    station = np.array([3.0, 87.0, period - 0.1])
    ds = 1e-3
    basis, _ = periodic_basis(station, period, len(coefficients))
    np.testing.assert_allclose(basis[0].sum(axis=1), 1)
    grid = StationGrid(track, 4, len(coefficients), Footprint(), stations=station)
    line = grid.line(coefficients)
    nearby = [
        StationGrid(
            track, 4, len(coefficients), Footprint(), stations=station + shift
        ).line(coefficients)
        for shift in (-ds, ds)
    ]
    difference = (nearby[1].position - nearby[0].position) / (2 * ds)
    np.testing.assert_allclose(
        difference, line.metric[:, None] * line.tangent, atol=1e-7
    )
    seam_grid = StationGrid(
        track,
        4,
        len(coefficients),
        Footprint(),
        stations=period + ds * np.array([-2, -1, 1, 2]),
    )
    assert seam_report(seam_grid.line(coefficients))["seam_continuous"]
    assert has_crossing(np.array([[0, 0], [1, 1], [1, 0], [0, 1]]))
    assert not has_crossing(np.array([[0, 0], [1, 0], [1, 1], [0, 1]]))


def test_racing_speed_envelope_propagates_through_seam():
    caps = np.array([100.0, 400.0, 400.0, 400.0])
    speeds = np.linspace(10, 20, 11)
    distance = np.full(4, 10.0)
    accel = np.full((len(speeds), 4), 2.0)
    brake = np.full_like(accel, 3.0)
    squared, sweeps = cyclic_speed_squared(caps, accel, brake, speeds, distance)
    assert squared.tolist() == [100.0, 140.0, 180.0, 160.0]
    assert sweeps >= 2


def test_speed_local_pass_approaches_terminal_without_using_low_speed_limits():
    caps = np.array([900.0, 1600.0, 1600.0, 1600.0])
    speeds = np.array([10.0, 20.0, 30.0, 40.0])
    distance = np.array([50.0, 100.0, 100.0, 100.0])
    acceleration = np.broadcast_to(np.array([1.0, 6.0, 6.0, 0.0])[:, None], (4, 4))
    braking = np.full((4, 4), 9.0)
    squared, _ = cyclic_speed_squared(
        caps, acceleration, braking, speeds, distance, local=True
    )
    assert squared[1] == pytest.approx((900 * 700 + 600 * 1600) / 1300, abs=0.01)
    assert np.all(np.diff(squared) > 0)
    assert squared[-1] < 1600


def test_surface_derivatives_and_seam():
    track = _fixture()
    s, l = 22.56, 1.8
    surface = track.surface(s, l)
    tx, ty, tz = surface.longitudinal
    assert surface.on_corridor
    assert np.dot(surface.longitudinal, surface.normal) == pytest.approx(0, abs=1e-14)
    assert np.dot(surface.lateral, surface.normal) == pytest.approx(0, abs=1e-14)
    assert np.linalg.norm(surface.normal) == pytest.approx(1)
    assert tan(surface.grade_rad) == pytest.approx(tz / hypot(tx, ty))
    gx, gy, hxx, hxy, hyy = surface.height_derivatives

    def graph(dx, dy):
        x, y, _ = surface.position
        p = track.project(
            x + dx, y + dy, 0, previous_station_m=s, max_station_change_m=1
        ).position
        return track.surface(p.frame.station_m, p.lateral_m)

    eps = 1e-3
    for (dx, dy), expected_g, hess in zip(
        ((eps, 0), (0, eps)), (gx, gy), ((hxx, hxy), (hxy, hyy)), strict=True
    ):
        ahead, behind = graph(dx, dy), graph(-dx, -dy)
        assert (ahead.position[2] - behind.position[2]) / (2 * eps) == pytest.approx(
            expected_g, abs=2e-8
        )
        assert (
            (np.array(ahead.height_derivatives[:2]) - behind.height_derivatives[:2])
            / (2 * eps)
        ) == pytest.approx(hess, abs=2e-8)

    preview = track.surface_preview(s, (0.0,))[0]
    centre = track.surface(s)
    assert preview[:3] == pytest.approx(
        (
            tan(centre.grade_rad),
            centre.normal_curvature(centre.frame.tangent_x, centre.frame.tangent_y),
            centre.crossfall_slope,
        )
    )
    for lateral in (0, 2):
        before, after = track.surface(-1e-7, lateral), track.surface(1e-7, lateral)
        assert before.position == pytest.approx(after.position, abs=3e-7)
        assert before.normal == pytest.approx(after.normal, abs=1e-7)


def test_projection_signed_seam_boundaries_and_branches():
    track = _fixture()
    frame = track.frame(-0.2)
    xy = frame.offset_xy(5.75)
    p = track.project(
        *xy, frame.heading_rad, previous_station_m=0.1, max_station_change_m=0.5
    )
    assert p.position.unwrapped_station_m == pytest.approx(-0.2, abs=1e-8)
    assert p.position.lateral_m == pytest.approx(5.75, abs=1e-8)
    assert p.position.left_clearance_m == pytest.approx(frame.left_limit_m - 5.75)
    assert p.position.right_clearance_m == pytest.approx(5.75 - frame.right_limit_m)
    assert p.position.right_clearance_m > p.position.left_clearance_m
    assert not track.surface(p.position.frame.station_m, 7).on_corridor
    assert track.simulation_station(track.reference_station(-0.2)) == pytest.approx(
        track.length_m - 0.2
    )
    impossible = track.project(
        *xy, frame.heading_rad, previous_station_m=4, max_station_change_m=0.1
    )
    assert not impossible.valid

    crossing = _fixture(crossing=True)
    assert crossing.project(0, 0, 0).status == "ambiguous_projection"
    for s in (0.0, crossing.length_m / 2):
        local = crossing.project(
            0, 0, 0, previous_station_m=s + 0.1, max_station_change_m=0.4
        )
        assert local.position.unwrapped_station_m == pytest.approx(s, abs=1e-8)


@pytest.mark.skipif(
    not DEFAULT_SPA_GEOMETRY.is_file(), reason="requires the generated Spa geometry"
)
def test_generated_spa_provenance_and_conflict():
    track = SpaTrack.load()
    manifest = track.manifest
    s = track.simulation_station(5000)
    evidence = track.evidence(s)
    assert evidence.boundary_conflict and evidence.boundary_source == "paint"
    assert evidence.historical_bank_source == "zero_assumption"
    assert track.frame(s).left_limit_m > 1.8
    assert 6940 < track.length_m < 6960
    assert manifest["query_accuracy"]["projection_station_error_m_max"] < 5e-6


def test_kerbs_widen_only_the_side_that_has_one():
    track = _fixture()
    track.kerbs = [
        {"side": "left", "start_m": 50.0, "stop_m": 80.0, "width_m": 1.0},
        {"side": "right", "start_m": 70.0, "stop_m": 90.0, "width_m": 0.4},
    ]
    at = track.simulation_station
    assert track.kerb_widths(at(60.0)) == (0.0, 1.0)
    assert track.kerb_widths(at(75.0)) == (0.4, 1.0)
    assert track.kerb_widths(at(95.0)) == (0.0, 0.0)
    kerbs = Footprint(kerb_use_m=0.6)
    # The planner may pass the line by its allowance, and never by more than the
    # kerb is wide after allowing for the error of the photograph.
    assert kerbs.margins(track, at(60.0)) == (0.5, -0.6)
    assert kerbs.margins(track, at(75.0)) == pytest.approx((-0.2, -0.6))
    assert kerbs.margins(track, at(95.0)) == (0.5, 0.5)
    assert Footprint().margins(track, at(60.0)) == (0.5, 0.5)
    with pytest.raises(ValueError, match="kerb"):
        Footprint(kerb_use_m=1.0)
    # Edges that were not read from paint keep their larger margin.
    track._evidence_codes = np.array([[2, 0, 1]], dtype=np.uint8)
    assert kerbs.margins(track, at(60.0)) == (1.0, 1.0)


def test_provisional_track_recovers_a_path_from_sparse_laps(tmp_path):
    rng = np.random.default_rng(4)
    laps = []
    for _ in range(8):
        angle = np.sort(rng.uniform(0, 2 * pi, 200))
        clean = np.c_[300 * np.cos(angle), 180 * np.sin(angle), 5 * np.sin(angle)]
        laps.append(clean + rng.normal(0, 0.05, clean.shape))
    output = tmp_path / "ellipse.npz"
    build_provisional(laps, 6.0, output, "synthetic")
    track = SpaTrack.load(output)
    points = np.array(
        [track.surface(s).position for s in np.linspace(0, track.length_m, 300)]
    )
    assert np.abs(np.hypot(points[:, 0] / 300, points[:, 1] / 180) - 1).max() < 2e-3
    np.testing.assert_allclose(points[:, 2], points[:, 1] / 36, atol=0.15)
    # The edges are assumptions, and planning keeps its largest margin from them.
    assert Footprint().margins(track, 10.0) == (1.5, 1.5)
    with pytest.raises(FileExistsError):
        build_provisional(laps, 6.0, output, "synthetic")
    # The zones of Spa must not open the wing on a track file without its own.
    config = TrainingConfig(circuit="spa", drs=True, spa_geometry_path=str(output))
    assert make_driving_env(config).track.drs_zones == ()
    manifest = output.with_suffix(".manifest.json")
    content = json.loads(manifest.read_text(encoding="utf-8"))
    del content["drs_zones_m"]
    manifest.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ValueError, match="DRS zones"):
        make_driving_env(config)


def test_published_road_and_open_wing_place_edges_and_zones(tmp_path):
    rng = np.random.default_rng(5)
    laps, wings = [], []
    for _ in range(8):
        angle = np.sort(rng.uniform(0, 2 * pi, 300))
        # An egg, so that only one placement of the published road fits.
        radius = 250 + 60 * np.cos(angle) + 25 * np.sin(2 * angle)
        laps.append(np.c_[radius * np.cos(angle), radius * np.sin(angle), 0 * angle])
        wings.append(((angle > 1) & (angle < 2)).astype(float))
    angle = np.linspace(0, 2 * pi, 400, endpoint=False)
    radius = 250 + 60 * np.cos(angle) + 25 * np.sin(2 * angle)
    centre = np.c_[radius * np.cos(angle), radius * np.sin(angle)]
    centre += rng.normal(0, 0.1, centre.shape)  # kinks between its points
    turn = np.array([[np.cos(0.7), np.sin(0.7)], [-np.sin(0.7), np.cos(0.7)]])
    table = np.c_[centre @ turn + (900, -400), np.full(400, 5.0), np.full(400, 7.0)]
    edges, output = tmp_path / "edges.csv", tmp_path / "egg.npz"
    np.savetxt(edges, table, delimiter=",")
    build_provisional(laps, 6.0, output, "synthetic", edges=edges, wings=wings)
    track = SpaTrack.load(output)
    frames = [track.frame(s) for s in np.linspace(0, track.length_m, 200)]
    # Columns three and four of the published table are right and left widths.
    # The smooth reference may leave the centreline, but the edges must not move.
    dense = np.linspace(0, 2 * pi, 20000)
    radius = 250 + 60 * np.cos(dense) + 25 * np.sin(2 * dense)
    middle = np.c_[radius * np.cos(dense), radius * np.sin(dense)]
    for name, width in (("left_limit_m", 7.0), ("right_limit_m", 5.0)):
        edge = [
            track.surface(f.station_m, getattr(f, name)).position[:2] for f in frames
        ]
        away = [np.linalg.norm(middle - point, axis=1).min() for point in edge]
        np.testing.assert_allclose(away, width, atol=0.25)
    assert max(abs(f.curvature_inv_m) for f in frames) < 0.02
    ((start, stop),) = track.manifest["drs_zones_m"]
    ends = [track.surface(s).position[:2] for s in (start, stop)]
    assert [np.arctan2(y, x) for x, y in ends] == pytest.approx([1, 2], abs=0.05)


def test_elevation_raster_gives_height_and_crossfall(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    pyproj = pytest.importorskip("pyproj")
    angle = np.linspace(0, 2 * pi, 800, endpoint=False)
    radius = 150 + 35 * np.cos(angle) + 15 * np.sin(2 * angle)
    centre = np.c_[radius * np.cos(angle), radius * np.sin(angle)]
    # The map holds the same circuit, turned and moved.
    turn = np.array([[np.cos(1.1), np.sin(1.1)], [-np.sin(1.1), np.cos(1.1)]])
    placed = centre @ turn + (467500, 241900)
    to_degrees = pyproj.Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)
    lon, lat = to_degrees.transform(*np.vstack((placed, placed[:1])).T)
    way = [{"lon": a, "lat": b} for a, b in zip(lon, lat)]
    osm = tmp_path / "osm.json"
    raceway = {"highway": "raceway"}
    karts = [{"lon": p["lon"] + 0.002, "lat": p["lat"]} for p in way]
    ways = [
        {"geometry": way, "tags": raceway},
        {"geometry": karts, "tags": {**raceway, "sport": "karting"}},
    ]
    osm.write_text(json.dumps({"elements": ways}))
    # One metre cells on a 2% hillside, 3% lower towards the inside of the lap.
    x, y = np.meshgrid(np.arange(467250.5, 467750), np.arange(242149.5, 241650, -1))
    cells = np.c_[x.ravel(), y.ravel()]
    nearest = cKDTree(placed).query(cells)[1]
    inward = np.roll(placed, -1, 0) - np.roll(placed, 1, 0)
    inward = inward[:, ::-1] * [-1, 1] / np.linalg.norm(inward, axis=1)[:, None]
    lateral = np.sum((cells - placed[nearest]) * inward[nearest], axis=1)
    height = 0.02 * (placed[nearest, 0] - 467500) - 0.03 * lateral
    raster = tmp_path / "height.tif"
    with rasterio.open(
        raster,
        "w",
        driver="GTiff",
        width=x.shape[1],
        height=x.shape[0],
        count=1,
        dtype="float32",
        crs="EPSG:27700",
        transform=rasterio.transform.from_origin(467250, 242150, 1, 1),
    ) as file:
        file.write(height.reshape(x.shape).astype("float32"), 1)
    output, edges = tmp_path / "hill.npz", tmp_path / "edges.csv"
    np.savetxt(edges, np.c_[centre, np.full((800, 2), 6.0)], delimiter=",")
    build_provisional(None, 6.0, output, "x", edges=edges, dtm=[raster], osm=osm)
    track = SpaTrack.load(output)
    surfaces = [track.surface(s) for s in np.linspace(0, track.length_m, 100)]
    bank = [surface.crossfall_slope for surface in surfaces]
    np.testing.assert_allclose(bank, -0.03, atol=0.006)
    across = np.array([s.position[:2] for s in surfaces]) @ turn[:, 0]
    z = np.array([s.position[2] for s in surfaces])
    np.testing.assert_allclose(z - z.mean(), 0.02 * (across - across.mean()), atol=0.15)
