import numpy as np
import pytest

from formularl.boundary_geometry import BoundarySection, evaluate_cross_sections


def test_boundary_offsets_keep_track_sides_when_reference_is_outside() -> None:
    sections = [
        BoundarySection("paint-L", "left", 0, 20, np.array([[0, 6], [10, 6]])),
        BoundarySection("paint-R", "right", 0, 20, np.array([[0, 2], [10, 2]])),
    ]
    inside, outside = evaluate_cross_sections(
        [[4, 3], [7, 0]],
        [[2, 0], [1, 0]],
        [4, 7],
        sections,
        period_m=100,
        max_offset_m=10,
    )
    assert inside.status == "reference_inside"
    assert inside.left.offset_m == pytest.approx(3)
    assert inside.right.offset_m == pytest.approx(-1)
    assert outside.status == "reference_outside"
    assert outside.left.point_xy_m == pytest.approx((7, 6))
    assert outside.right.offset_m == pytest.approx(2)
    assert outside.width_m == pytest.approx(4)


def test_boundary_coverage_filters_branches_but_preserves_ambiguity() -> None:
    first = BoundarySection(
        "paint-seam", "left", 85, 15, np.array([[0, 5], [5, 5], [10, 5]])
    )
    branch = BoundarySection("pit", "left", 35, 44, np.array([[0, 9], [10, 9]]))
    extra = BoundarySection("paint-extra", "left", 85, 98, np.array([[0, 4], [10, 4]]))
    out = evaluate_cross_sections(
        [[5, 0]] * 3,
        [[1, 0]] * 3,
        [0, 27, 95],
        [first, branch, extra],
        period_m=100,
        max_offset_m=10,
    )
    assert out[0].left.offset_m == pytest.approx(5)
    assert out[0].right.status == "unsupported"
    assert out[1].left.status == "unsupported"
    assert out[2].left.status == "multiple_intersections"
    assert out[2].left.feature_ids == ("paint-extra", "paint-seam")


def test_boundary_detects_invalid_order_and_normal_aligned_edges() -> None:
    left = BoundarySection("swapped-left", "left", 0, 17, np.array([[0, -3], [5, -3]]))
    right = BoundarySection("swapped-right", "right", 0, 17, np.array([[0, 7], [5, 7]]))
    normal = BoundarySection(
        "cross-line", "right", 18, 30, np.array([[2, -8], [2, -4]])
    )
    wrong, unstable = evaluate_cross_sections(
        [[2, 0], [2, 0]],
        [[1, 0], [1, 0]],
        [5, 24],
        [left, right, normal],
        period_m=100,
        max_offset_m=10,
    )
    assert wrong.status == "invalid_order"
    assert np.isnan(wrong.width_m)
    assert unstable.right.status == "ill_conditioned"
