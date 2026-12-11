"""Intersect reference normals with independently identified boundary sections."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from formularl.geometry import FloatArray

Side = Literal["left", "right"]


@dataclass(frozen=True)
class BoundarySection:
    """One contiguous boundary fragment and its applicable reference-arc interval."""

    feature_id: str
    side: Side
    start_arc_m: float
    end_arc_m: float
    xy_m: FloatArray


@dataclass(frozen=True)
class BoundaryHit:
    status: str
    offset_m: float = np.nan
    point_xy_m: tuple[float, float] | None = None
    feature_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class CrossSection:
    left: BoundaryHit
    right: BoundaryHit
    width_m: float
    status: str


def _intersect_side(
    sections: Sequence[BoundarySection],
    origin: FloatArray,
    tangent: FloatArray,
    max_offset_m: float,
    min_tangent_alignment: float,
    tolerance_m: float,
) -> BoundaryHit:
    if not sections:
        return BoundaryHit("unsupported")
    normal = np.array([-tangent[1], tangent[0]])
    crossings: list[tuple[float, str]] = []
    ill_conditioned = set()
    for section in sections:
        relative = section.xy_m - origin
        along = relative @ tangent
        lateral = relative @ normal
        change_along = np.diff(along)
        chord = np.linalg.norm(np.diff(section.xy_m, axis=0), axis=1)
        possible = (np.minimum(along[:-1], along[1:]) <= tolerance_m) & (
            np.maximum(along[:-1], along[1:]) >= -tolerance_m
        )
        # A fragment running along the section normal can make location
        # or uniqueness of the crossing unstable under a small perturbation.
        unstable = possible & (np.abs(change_along) < min_tangent_alignment * chord)
        parallel = unstable & (np.abs(change_along) <= tolerance_m)
        overlapping = (
            parallel
            & (np.minimum(lateral[:-1], lateral[1:]) <= max_offset_m)
            & (np.maximum(lateral[:-1], lateral[1:]) >= -max_offset_m)
        )
        if overlapping.any():
            ill_conditioned.add(section.feature_id)
        solve = possible & (np.abs(change_along) > tolerance_m)
        starts = np.flatnonzero(solve)
        fraction = np.clip(-along[starts] / change_along[starts], 0, 1)
        offsets = lateral[starts] + fraction * (lateral[starts + 1] - lateral[starts])
        for segment, offset in zip(starts, offsets, strict=True):
            if abs(offset) <= max_offset_m:
                if unstable[segment]:
                    ill_conditioned.add(section.feature_id)
                else:
                    crossings.append((float(offset), section.feature_id))
    feature_ids = tuple(sorted(ill_conditioned | {feature for _, feature in crossings}))
    if ill_conditioned:
        return BoundaryHit("ill_conditioned", feature_ids=feature_ids)
    if not crossings:
        return BoundaryHit("no_intersection")
    offsets = np.array([offset for offset, _ in crossings])
    if np.ptp(offsets) > tolerance_m:
        return BoundaryHit("multiple_intersections", feature_ids=feature_ids)
    offset = float(offsets.mean())
    east, north = origin + offset * normal
    return BoundaryHit("measured", offset, (float(east), float(north)), feature_ids)


def evaluate_cross_sections(
    reference_xy: ArrayLike,
    reference_tangent_xy: ArrayLike,
    reference_arc_m: ArrayLike,
    sections: Sequence[BoundarySection],
    *,
    period_m: float,
    max_offset_m: float,
    min_tangent_alignment: float = 0.1,
    tolerance_m: float = 1e-6,
) -> list[CrossSection]:
    """Evaluate signed left/right offsets in a metric easting/northing frame.

    A left offset is positive along the 90° counterclockwise rotation of
    the direction of travel. Annotated arc coverage limits each search to
    its intended stretch of track, including sections that cross the seam.
    A valid intersection is kept even when the reference is outside both
    edges. Distinct crossings are ambiguous, including at a branching edge.
    """
    xy = np.asarray(reference_xy, dtype=float)
    tangent = np.asarray(reference_tangent_xy, dtype=float)
    arc = np.asarray(reference_arc_m, dtype=float)
    if (
        arc.ndim != 1
        or xy.shape != (len(arc), 2)
        or tangent.shape != xy.shape
        or not np.isfinite(arc).all()
    ):
        raise ValueError(
            "Expected aligned reference samples, tangents and arc lengths."
        )
    if not (
        np.isfinite([period_m, max_offset_m, min_tangent_alignment, tolerance_m]).all()
        and period_m > 0
        and max_offset_m > 0
        and 0 < min_tangent_alignment <= 1
        and 0 < tolerance_m < max_offset_m
    ):
        raise ValueError("Invalid period, section extent or intersection tolerance.")
    by_side: dict[Side, list[BoundarySection]] = {"left": [], "right": []}
    for section in sections:
        vertices = np.asarray(section.xy_m, dtype=float)
        if (
            section.side not in by_side
            or not section.feature_id
            or not 0 <= section.start_arc_m < period_m
            or not 0 <= section.end_arc_m <= period_m
            or section.start_arc_m == section.end_arc_m
            or vertices.ndim != 2
            or vertices.shape[1] != 2
            or len(vertices) < 2
            or not np.isfinite(vertices).all()
            or np.any(np.linalg.norm(np.diff(vertices, axis=0), axis=1) <= tolerance_m)
        ):
            raise ValueError(f"Invalid boundary fragment {section.feature_id!r}.")
        by_side[section.side].append(
            BoundarySection(
                section.feature_id,
                section.side,
                section.start_arc_m,
                section.end_arc_m,
                vertices,
            )
        )

    def covers(section: BoundarySection, distance: float) -> bool:
        start, end = section.start_arc_m, section.end_arc_m
        if start < end:
            return start <= distance <= end or (end == period_m and distance == 0)
        return distance >= start or distance <= end

    results = []
    for origin, direction, distance in zip(xy, tangent, arc % period_m, strict=True):
        norm = np.linalg.norm(direction)
        if not (np.isfinite(origin).all() and np.isfinite(norm) and norm > 0):
            hit = BoundaryHit("invalid_reference")
            results.append(CrossSection(hit, hit, np.nan, "invalid_reference"))
            continue
        left, right = (
            _intersect_side(
                [section for section in by_side[side] if covers(section, distance)],
                origin,
                direction / norm,
                max_offset_m,
                min_tangent_alignment,
                tolerance_m,
            )
            for side in ("left", "right")
        )
        width = left.offset_m - right.offset_m
        if not np.isfinite(width):
            status = "incomplete"
        elif width <= tolerance_m:
            width, status = np.nan, "invalid_order"
        elif right.offset_m > tolerance_m or left.offset_m < -tolerance_m:
            status = "reference_outside"
        else:
            status = "reference_inside"
        results.append(CrossSection(left, right, width, status))
    return results
