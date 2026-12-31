from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'web'))
import depth_candidates
from depth_candidates import find_depth_candidates, floor_object_points, floor_observed_at


def test_new_detection_rejects_floor_noise_with_tall_outliers_and_cropped_edges(monkeypatch):
    heights = np.zeros((100, 100), dtype=np.float32)
    heights[65:73, 30:44] = .020
    heights[65:67, 30:44] = .070
    heights[35:47, 50:64] = .060
    heights[95:100, 68:84] = .060
    monkeypatch.setattr(depth_candidates, 'floor_heights', lambda *_: heights)
    intrinsics = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]])
    base_from_camera = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    depth = np.full_like(heights, 1.6)

    candidates = find_depth_candidates(depth, intrinsics, base_from_camera)

    assert [c['box'] for c in candidates] == [[50, 35, 14, 12]]
    rechecked = find_depth_candidates(depth, intrinsics, base_from_camera, recheck_target=((1.6, .4), .18))
    assert [68, 95, 16, 5] in [c['box'] for c in rechecked]


def test_new_detection_uses_the_range_that_remains_searchable_after_turning(monkeypatch):
    depth = np.full((100, 120), 2.67, dtype=np.float32)
    heights = np.zeros_like(depth)
    heights[30:42, 48:56] = .08
    heights[55:67, 73:81] = .31
    monkeypatch.setattr(depth_candidates, 'floor_heights', lambda *_: heights)
    intrinsics = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]])
    pose = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])

    assert [candidate['box'] for candidate in find_depth_candidates(depth, intrinsics, pose)] == [[48, 30, 8, 12]]


def test_floor_confirmation_requires_returns_around_the_expected_position():
    rows = np.arange(1, 121, dtype=np.float32)[:, None]
    depth = np.repeat(200 / rows, 140, axis=1)
    intrinsics = np.array([[200, 0, 70], [0, 200, -1], [0, 0, 1]])
    pose = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, -1, 0, 1], [0, 0, 0, 1]])
    assert floor_observed_at(depth, intrinsics, pose, (2.4, 0.))
    depth[75:94, 60:82] = 0
    assert not floor_observed_at(depth, intrinsics, pose, (2.4, 0.))


def test_depth_size_recheck_trims_sparse_edges_only_near_existing_target():
    can = np.column_stack((np.linspace(1.95, 2.15, 500), np.full(500, .17), np.full(500, .08)))
    points = np.vstack((can, [[1.75, .17, .08], [2.19, .17, .08]]))
    assert floor_object_points(points, None) is None
    assert floor_object_points(points, ((1.4, .17), .18)) is None

    inliers = floor_object_points(points, ((2.05, .17), .18))
    assert len(inliers) > 450
    np.testing.assert_allclose(np.median(inliers[:, :2], axis=0), [2.05, .17], atol=.01)


def test_depth_size_recheck_rejects_wide_object_and_long_connected_tail():
    wide = np.column_stack((np.linspace(1.82, 2.28, 500), np.full(500, .17), np.full(500, .08)))
    target = ((2.05, .17), .18)
    assert floor_object_points(wide, target) is None
    can = np.column_stack((np.linspace(1.95, 2.15, 500), np.full(500, .17), np.full(500, .08)))
    assert floor_object_points(np.vstack((can, [[1.60, .17, .08]])), target) is None
