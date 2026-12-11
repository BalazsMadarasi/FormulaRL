import json

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.interpolate import CubicHermiteSpline, PPoly

from formularl.reference_path import ReferencePath
from formularl.spline import periodic_spline


def tilted_circle() -> tuple[PPoly, float]:
    radius = 30.0
    period = 2 * np.pi * radius
    angle = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    xyz = radius * np.column_stack(
        (np.cos(angle), 0.8 * np.sin(angle), 0.6 * np.sin(angle))
    )
    return periodic_spline(angle * radius, xyz, period), period


def test_reference_path_round_trip_and_arc_inverse(tmp_path) -> None:
    curve, circle_length = tilted_circle()
    path = ReferencePath.from_curve(curve, {"training_drivers": ["A", "B"]})
    assert path.length_m == pytest.approx(circle_length, abs=1e-5)
    assert path.arc.differences[-1] <= 1e-6
    output = tmp_path / "reference.json"
    path.save(output)
    recovered = ReferencePath.load(output)
    assert recovered.metadata == {"training_drivers": ["A", "B"]}
    recovered.save(tmp_path / "second.json")
    assert output.read_bytes() == (tmp_path / "second.json").read_bytes()

    query = np.array(
        [[0, path.length_m], [0.7, path.length_m + 0.7], [-0.7, path.length_m - 0.7]]
    )
    table = recovered.evaluate(query)
    np.testing.assert_array_equal(table["reference_q_m"][0], [0, 0])
    for key, values in table.items():
        np.testing.assert_allclose(values, path.evaluate(query)[key])
        np.testing.assert_allclose(values[:, 0], values[:, 1], atol=1e-8)
    q = float(recovered.evaluate(17.65)["reference_q_m"])
    spans = curve.x[(curve.x > 0) & (curve.x < q)]
    actual_distance, _ = quad(lambda t: np.linalg.norm(curve(t, 1)), 0, q, points=spans)
    assert actual_distance == pytest.approx(17.65, abs=1e-8)

    sampled = path.sample(observation_q_m=[0.0, circle_length / 2])
    assert sampled["arc_3d_m"][0] == 0
    assert sampled["arc_3d_m"][-1] < path.length_m
    np.testing.assert_allclose(
        np.diff(sampled["arc_3d_m"]), path.length_m / round(path.length_m)
    )
    np.testing.assert_allclose(
        sampled["observation_bracket_reference_m"], circle_length / 2
    )
    assert sampled["nearest_observation_reference_m"][0] == 0
    np.testing.assert_allclose(
        sum(sampled[f"unit_tangent_{axis}"] ** 2 for axis in "xyz"), 1.0
    )
    assert sampled["geometry_valid"].all()


def test_reference_path_rejects_bad_seam_and_tampered_payload(tmp_path) -> None:
    curve, _ = tilted_circle()
    coefficients = curve.c.copy()
    coefficients[0, -1, 0] += 1e-3
    with pytest.raises(ValueError, match="C2"):
        ReferencePath.from_curve(PPoly(coefficients, curve.x))
    path = ReferencePath.from_curve(curve)
    output = tmp_path / "reference.json"
    path.save(output)
    record = json.loads(output.read_bytes())
    record["payload"]["coefficients"][3][0][0] = 123.0
    output.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        ReferencePath.load(output)
    with pytest.raises(ValueError, match="finite"):
        path.evaluate([0, np.inf])


def test_reference_path_accepts_roundoff_from_uneven_interpolation_knots() -> None:
    period = 2 * np.pi
    rng = np.random.default_rng(35873)
    for interior in rng.uniform(0.03, period - 0.03, (40, 19)):
        q = np.r_[0, np.sort(interior)]
        xyz = np.column_stack((np.cos(q), np.sin(q), 0.3 * np.sin(3 * q)))
        path = ReferencePath.from_curve(periodic_spline(q, xyz, period))
        np.testing.assert_allclose(path.curve(q), xyz, atol=1e-12)


def test_reference_path_rejects_small_second_derivative_jump() -> None:
    curve, _ = tilted_circle()
    extra_slope = np.zeros_like(curve.x)
    extra_slope[1] = 1e-9
    bump = CubicHermiteSpline(curve.x, np.zeros_like(curve.x), extra_slope)
    coefficients = curve.c.copy()
    coefficients[:, :, 0] += bump.c
    with pytest.raises(ValueError, match="C2"):
        ReferencePath.from_curve(PPoly(coefficients, curve.x))
