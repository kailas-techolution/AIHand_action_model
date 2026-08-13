"""Geometry is shared by perception, motion and rendering, so it is tested directly."""

from __future__ import annotations

import numpy as np

from cognitive_action_model.core.geometry import (
    bbox_iou, bezier, describe_mask, extreme_point, largest_component, mask_bbox,
    mask_iou, path_span, snap_to_region,
)


def test_describe_mask_reports_centroid_area_and_anchors(square_mask):
    described = describe_mask(mask_bbox(square_mask), square_mask)
    assert described["has_mask"] is True
    assert described["area_px"] == 100 * 200
    assert described["centroid"] == [199.5, 99.5]
    anchors = described["anchors"]
    assert anchors["left_edge"][0] == 100
    assert anchors["right_edge"][0] == 299
    assert anchors["top_edge"][1] == 50
    assert len(described["polygon"]) >= 4


def test_describe_mask_falls_back_to_the_box_without_a_mask():
    described = describe_mask((0, 0, 10, 20), None)
    assert described["has_mask"] is False
    assert described["centroid"] == [5.0, 10.0]


def test_iou_agrees_between_masks_and_boxes():
    a = np.zeros((10, 10), bool); a[0:5, 0:10] = True
    b = np.zeros((10, 10), bool); b[0:5, 0:10] = True
    assert mask_iou(a, b) == 1.0
    assert bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert bbox_iou((0, 0, 1, 1), (5, 5, 6, 6)) == 0.0


def test_snap_pulls_a_point_onto_the_region(square_mask, make_detection):
    detection = make_detection(square_mask)
    snapped = snap_to_region(detection, (400, 300))
    assert 100 <= snapped[0] <= 299 and 50 <= snapped[1] <= 149


def test_extreme_point_picks_the_far_and_near_ends(square_mask, make_detection):
    detection = make_detection(square_mask)
    reference = (600, 400)
    far = extreme_point(detection, reference, farthest=True)
    near = extreme_point(detection, reference, farthest=False)
    assert np.linalg.norm(far - np.array(reference)) > np.linalg.norm(near - np.array(reference))


def test_path_span_measures_the_widest_separation():
    assert path_span([[0, 0], [3, 4], [1, 1]]) == 5.0
    assert path_span([[1, 1]]) == 0.0


def test_largest_component_drops_a_detached_sliver():
    mask = np.zeros((60, 60), bool)
    mask[5:45, 5:45] = True      # the body
    mask[55:58, 55:58] = True    # a speck that must not survive
    kept = largest_component(mask)
    assert kept[10, 10]
    assert not kept[56, 56]


def test_bezier_keeps_its_endpoints():
    points = bezier(np.array([0.0, 0.0]), np.array([5.0, 10.0]), np.array([10.0, 0.0]), 9)
    assert len(points) == 9
    assert np.allclose(points[0], [0, 0]) and np.allclose(points[-1], [10, 0])
