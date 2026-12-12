"""Check force projection on two supported, source-epoch Spa LiDAR planes."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from formularl.reference_path import ReferencePath
from formularl.spa_lidar_surface import HistoricalCrossSections
from formularl.vehicle_dynamics import (
    BicycleModel,
    Control,
    RoadPlane,
    VehicleParameters,
    VehicleState,
)
from formularl.vehicle_forces import STANDARD_GRAVITY_M_S2

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "outputs/reconstruction/final/reference_path.json"
GEOMETRY = ROOT / "outputs/independent/spa/lidar/surface/geometry.csv"
OUTPUT = ROOT / "outputs/vehicle_dynamics/historical_spa.json"
FORCE_TOLERANCE_N = 1e-8


def check_section(
    sections: HistoricalCrossSections, target_m: float, model: BicycleModel
) -> dict:
    i = int(np.argmin(abs(sections.arc_m - target_m)))
    station, lateral = float(sections.arc_m[i]), float(sections.fit_offset_m[i])
    sample = sections.query(station, lateral)
    if (
        sample.status != "historical_local_surface"
        or sample.normal_enu is None
        or not sample.point_epochs
        or sample.valid_for_july_2024
    ):
        raise ValueError(f"Expected supported historical geometry at {station} m.")
    between = sections.query(station + 0.1, lateral)
    outside = sections.query(station, float(sections.support_m[i, 1]) + 0.1)
    if (
        between.status != "station_between_exported_sections"
        or outside.status != "outside_measured_lateral_support"
    ):
        raise ValueError("Historical fixture support checks failed.")

    normal = np.array(sample.normal_enu)
    heading = np.r_[sections.forward[i], 0.0]
    horizontal_left = np.array([-heading[1], heading[0], 0.0])
    # Intersect the horizontal heading plane with the measured tangent plane.
    forward = heading.copy()
    forward[2] = -(heading @ normal) / normal[2]
    forward /= np.linalg.norm(forward)
    left = np.cross(normal, forward)
    grade = np.arctan2(forward[2], np.linalg.norm(forward[:2]))
    bank = np.arctan2(-(normal @ horizontal_left), left @ horizontal_left)
    road = RoadPlane(grade_rad=float(grade), bank_rad=float(bank), air_density_kg_m3=0)
    state = VehicleState(u_mps=40.0)
    derivative, d = model.evaluate(state, Control(), road)

    weight = model.parameters.mass_kg * STANDARD_GRAVITY_M_S2
    expected = weight * np.array([-forward[2], -left[2], normal[2]])
    actual = np.array([d.gravity_x_n, d.gravity_y_n, d.normal_gravity_n])
    force_error = np.max(abs(actual - expected))
    support_error = abs(d.front.normal_load_n + d.rear.normal_load_n - expected[2])
    if (
        d.status != "ok"
        or abs(d.tyre_body_fy_n) > FORCE_TOLERANCE_N
        or max(force_error, support_error) > FORCE_TOLERANCE_N
    ):
        raise ValueError("Historical ENU force projection check failed.")
    return {
        "arc_3d_m": station,
        "lateral_m": lateral,
        "elevation_m": sample.elevation_m,
        "normal_enu": sample.normal_enu,
        "grade_rad": road.grade_rad,
        "bank_rad": road.bank_rad,
        "point_epochs": sample.point_epochs,
        "registration_sensitive_at_fit_origin": sample.registration_sensitive_at_fit_origin,
        "valid_for_july_2024": sample.valid_for_july_2024,
        "geometry_status": sample.status,
        "rejected_between_station_status": between.status,
        "rejected_outside_lateral_status": outside.status,
        "gravity_body_x_y_inward_n": actual.tolist(),
        "axle_loads_n": [d.front.normal_load_n, d.rear.normal_load_n],
        "tyre_lateral_n": d.tyre_body_fy_n,
        "lateral_acceleration_mps2": derivative.v_mps,
        "max_projection_error_n": float(force_error),
        "normal_support_error_n": float(support_error),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--geometry", type=Path, default=GEOMETRY)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    reference = ReferencePath.load(args.reference)
    sections = HistoricalCrossSections.load(args.geometry, reference.length_m)
    parameters = VehicleParameters(rolling_resistance_coefficient=0)
    model = BicycleModel(parameters)
    report = {
        "usage": "instantaneous historical local force check",
        "reference_length_m": reference.length_m,
        "reference_sha256": sha256(args.reference.read_bytes()).hexdigest(),
        "geometry_sha256": sha256(args.geometry.read_bytes()).hexdigest(),
        "force_tolerance_n": FORCE_TOLERANCE_N,
        "sections": [
            check_section(sections, target, model) for target in (1031, 4984.82)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
