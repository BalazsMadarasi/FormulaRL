import numpy as np
import pandas as pd
import pytest

from formularl.geometry import arc_lengths
from formularl.reconstruction_validation import (
    evaluate_curve,
    fit_baseline,
    geometry_diagnostics,
    prepare_evaluation,
    prepare_training,
    residual_summary,
)


def native_circle(driver, height):
    angle = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    xyz = np.column_stack(
        (100 * np.cos(angle), 100 * np.sin(angle), np.full(len(angle), height))
    )
    arc = arc_lengths(xyz)
    return pd.DataFrame(
        {
            "split": "reconstruction",
            "driver": driver,
            "lap_number": 1,
            "sample_index": np.arange(len(angle)),
            "x_m": xyz[:, 0],
            "y_m": xyz[:, 1],
            "z_m": xyz[:, 2],
            "arc_horizontal_m": arc.cumulative_horizontal,
            "arc_3d_m": arc.cumulative_3d,
        }
    )


def test_frozen_curve_scores_omitted_driver_separately():
    frames = {d: native_circle(d, z) for d, z in (("VER", 7), ("LEC", 2), ("HAM", 3))}
    training = prepare_training({d: frames[d] for d in ("HAM", "LEC")})
    assert training.reference_driver == "LEC"
    assert set(training.observations["driver"]) == {"LEC", "HAM"}
    assert training.weights.per_driver.sum() == pytest.approx(1)
    assert "known_anomaly" not in training.regions
    native, _ = fit_baseline(training)
    evaluation = prepare_evaluation(training, {"VER": frames["VER"]})
    scores = residual_summary(evaluate_curve(native, evaluation, training.regions))
    assert scores["projected"] == 48
    assert scores["ambiguous"] == scores["projection_failures"] == 0
    assert scores["horizontal_m_max"] < 1e-8
    assert scores["signed_vertical_m_bias"] == pytest.approx(5)
    assert scores["spatial_m_rmse"] == pytest.approx(5)
    assert np.all(native(native.x)[:, 2] == 2)


def test_detailed_geometry_recovers_circle_and_periodic_seam():
    training = prepare_training({"VER": native_circle("VER", 10)})
    curve, _ = fit_baseline(training)
    diagnostics = geometry_diagnostics(curve, training, detailed=True)
    assert diagnostics["length_m"] == pytest.approx(200 * np.pi, abs=1e-3)
    assert diagnostics["horizontal_curvature_inv_m_abs_max"] == pytest.approx(
        0.01, abs=2e-5
    )
    assert diagnostics["vertical_curvature_inv_m_abs_max"] == 0
    assert diagnostics["seam_derivative_2_error"] < 1e-10
    assert diagnostics["sampled_xy_chord_crossings"] == 0
