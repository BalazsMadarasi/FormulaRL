import numpy as np
import pytest

from formularl.geospatial_registration import (
    HorizontalTransform,
    fit_control_points,
    fit_route,
    reproject_xy,
)
from formularl.spa_surface import fit_surface_plane, periodic_secant_grade


def test_weighted_reflected_control_fit_keeps_independent_scale_and_axes() -> None:
    source = np.array([[0, 0], [1, 0], [0, 2], [4, 3], [2, -3]], dtype=float)
    expected = HorizontalTransform(np.pi / 6, (763000, 627000), 1.03, True)
    target = expected.apply(source)
    target[3] += [20, 35]
    fit = fit_control_points(
        source[:4],
        target[:4],
        sigma_m=[1, 1, 1, 1e6],
        similarity=True,
        reflected=True,
    )
    np.testing.assert_allclose(fit.matrix, expected.matrix, atol=1e-8, rtol=0)
    np.testing.assert_allclose(fit.apply(source[4]), target[4], atol=1e-8, rtol=0)
    np.testing.assert_allclose(fit.inverse(target[4]), source[4], atol=1e-8, rtol=0)
    rigid = fit_control_points(source[:3], target[:3], reflected=True)
    assert rigid.scale == 1
    assert np.linalg.det(rigid.matrix) == pytest.approx(-1)


def test_collinear_controls_cannot_discriminate_coordinate_handedness() -> None:
    points = [[0, 0], [1, 1], [3, 3]]
    with pytest.raises(ValueError, match="span two dimensions"):
        fit_control_points(points, points)


def test_route_fit_withholds_a_spatial_block_and_matches_cyclic_segments() -> None:
    angle = np.linspace(0, 2 * np.pi, 151, endpoint=False)
    radius = 70 + 15 * np.cos(3 * angle) + 10 * np.sin(angle)
    points = np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
    expected = HorizontalTransform(0.37, (763000, 627000), 1.002)
    route = np.roll(expected.apply(points), 38, axis=0)
    use = (angle < 2) | (angle > 3)
    fit = fit_route(
        points, route, fit_mask=use, similarity=True, search_half_window_m=30
    )
    assert fit.converged
    assert not fit.near_search_limit.any()
    assert fit.distance_m[~use].max() < 1e-4
    assert fit.transform.scale == pytest.approx(expected.scale, abs=1e-6)
    np.testing.assert_allclose(fit.transform.matrix, expected.matrix, atol=1e-6)


def test_lambert_projection_uses_longitude_then_latitude() -> None:
    pytest.importorskip("pyproj")
    lon_lat = [[5.9651626, 50.4440643]]
    projected = reproject_xy(lon_lat, "EPSG:4326", "EPSG:3812")
    assert 763000 < projected[0, 0] < 764000
    assert 626000 < projected[0, 1] < 628000
    np.testing.assert_allclose(
        reproject_xy(projected, "EPSG:3812", "EPSG:4326"), lon_lat, atol=1e-8, rtol=0
    )


def test_surface_plane_recovers_independent_signed_slopes() -> None:
    along, left = np.meshgrid(np.arange(-4.75, 5, 0.5), np.arange(-3.75, 4, 0.5))
    elevation = 412.3 + 0.07 * along - 0.032 * left
    points = np.column_stack((along.ravel(), left.ravel(), elevation.ravel()))
    fit = fit_surface_plane(points)
    assert fit is not None
    assert (fit.elevation_m, fit.grade, fit.crossfall) == pytest.approx(
        (412.3, 0.07, -0.032)
    )
    assert fit.crossfall_block_se < 1e-12
    assert fit_surface_plane(points[np.abs(points[:, 1]) < 0.8]) is None


def test_native_raster_interpolation_across_an_aligned_tile_seam(tmp_path) -> None:
    rasterio = pytest.importorskip("rasterio")
    pytest.importorskip("pyproj")
    from formularl.spa_surface import native_elevation_points
    from scripts.compare_spa_elevation import sample_grids

    tiles = []
    for west in (0, 4):
        tile = tmp_path / f"dtm_{west}.tif"
        affine = rasterio.transform.from_origin(west, 4, 1, 1)
        east = west + np.arange(4) + 0.5
        north = np.arange(3.5, 0, -1)
        plane = 50 + 0.1 * east[None, :] - 0.2 * north[:, None]
        with rasterio.open(
            tile,
            "w",
            driver="GTiff",
            width=4,
            height=4,
            count=1,
            dtype="float64",
            crs="EPSG:3812",
            transform=affine,
            nodata=-9999,
        ) as source:
            source.write(plane, 1)
        tiles.append(tile)
    query = np.array([[3.95, 2.25], [0.1, 2.25]])
    result = sample_grids(tiles, query)
    assert result[0] == pytest.approx(50 + 0.1 * 3.95 - 0.2 * 2.25)
    assert np.isnan(result[1])
    pixels = native_elevation_points(tiles, (2.1, 0.1, 5.3, 2.9))
    np.testing.assert_allclose(
        pixels[:, 2], 50 + 0.1 * pixels[:, 0] - 0.2 * pixels[:, 1]
    )


def test_periodic_secant_requires_contiguous_support() -> None:
    grade = periodic_secant_grade(
        [0, 1, 2, 1, 0, -1], [1, 1, 1, 1, 1, 2], [1, 1, 0, 1, 1, 1], 1
    )
    assert grade[0] == pytest.approx(200 / 3)
    assert np.isnan(grade[2])
    assert np.isnan(grade[1])
