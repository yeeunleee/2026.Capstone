"""Estimate floor-object boxes in color-aligned depth for the operator preview."""
import cv2
import numpy as np

MAX_RING_HOLES = 0.25
MIN_NEW_CANDIDATE_MEDIAN_HEIGHT_M = .035
MAX_FLOOR_OBJECT_SPAN_M = .40
MAX_RECHECK_RAW_SPAN_M = .50
MAX_FLOOR_SEARCH_M = 2.70
# [2026-12-09 불꽃-2] 높이 기반 거르기 (사용자: "depth에 높이 기반으로 걸러내는거부터 넣자").
# 이전 파일: robot_stack/backups/depth-height-filter-20261209/orig/depth_candidates.py
# The 0.35 m cap below cuts big objects (umbrella, chair, bin) at that height, so their lower part looked like a small
# floor object. Offline on the 56 recorded stops (12/8-12/9): those 4 false stops had their lowest 10% of points at
# 18-30 cm and touched >=0.35 m points (1 px); every other stop had <=5 cm and was >=40 px away from such points.
TALL_OBJECT_M = .35              # points at/above this height belong to something big
TALL_CONTACT_PX = 3              # a new candidate within this many pixels of tall points is part of that big object
MAX_NEW_CANDIDATE_BASE_M = .12   # 10th-percentile height of a new candidate; a floor object rests on the floor
# [2026-12-09 불꽃-2] 구조물 발자국 거르기 (사용자: "한 50cm 보다 위에 무언가 있으면 그거 지면 투영해서 벽이라고 보자.
# 벽도 그럼 선이 아니라 그냥 픽셀 집합이 될듯?"). 이전 파일: robot_stack/backups/structure-footprint-20261209/orig/
# Every point 0.5-1.8 m above the floor is dropped onto a 2 cm floor grid (walls, bins, umbrellas, people, cabinets;
# the ceiling stays out under 1.8 m). The dark tile at the bottom of the corridor walls returns little depth, so the
# wall and a speck on that tile were not connected in pixels; in metres they are within a few cm. Offline over 317
# candidates in the 55 recorded stops: 23 dropped (wall-bottom tile, umbrella handles, clear umbrella, next to a
# person), all <= 8.4 cm from the footprint; the real objects stayed >= 58 cm away. New candidates only.
STRUCTURE_LOW_M, STRUCTURE_HIGH_M = .50, 1.80
STRUCTURE_CELL_M = .02
STRUCTURE_MIN_POINTS = 2         # points per cell, against single noisy pixels
STRUCTURE_NEAR_M = .10           # a new candidate this close to the footprint is part of that structure
STRUCTURE_X_M, STRUCTURE_Y_M = (0., 5.), (-3., 3.)


class CandidateList(list):
    """[2026-12-09 불꽃-2] The usual candidate list, plus the structure pixels and rejected boxes for the preview."""
    structure_mask = None
    structure_rejected = ()


def in_floor_search_area(x, y):
    return (x >= 0.35) & (x <= MAX_FLOOR_SEARCH_M) & (np.abs(y) <= 0.9)


def floor_heights(x, y, z, visible):
    # Fit only near the navigation base's ground height, so a wall, basket or
    # wide object cannot become the reference floor. Sample for a bounded fit.
    near_floor = visible & (np.abs(z) < 0.12)
    samples = np.s_[::4, ::4]
    selected = near_floor[samples]
    if np.count_nonzero(selected) < 160:
        return None
    sx, sy, sz = (part[samples][selected] for part in (x, y, z))
    bins = np.linspace(-0.12, 0.12, 25)
    counts, _ = np.histogram(sz, bins=bins)
    center = bins[np.argmax(np.convolve(counts, [1, 1, 1], mode='same'))] + 0.005
    inliers = np.abs(sz - center) < 0.035
    if np.count_nonzero(inliers) < 120 or min(np.ptp(sx[inliers]), np.ptp(sy[inliers])) < 0.3:
        return None
    design = np.column_stack((sx[inliers], sy[inliers], np.ones(np.count_nonzero(inliers))))
    a, b, c = np.linalg.lstsq(design, sz[inliers], rcond=None)[0]
    if np.hypot(a, b) > 0.12 or abs(c) > 0.15:
        return None
    return z - (a * x + b * y + c)


def floor_object_points(points, recheck_target):
    span = np.ptp(points[:, :2], axis=0).max()
    if span <= MAX_FLOOR_OBJECT_SPAN_M:
        return points
    if recheck_target is None or span > MAX_RECHECK_RAW_SPAN_M:
        return None
    expected_xy, radius = recheck_target
    if np.linalg.norm(np.median(points[:, :2], axis=0) - expected_xy) > radius:
        return None
    # A few joined depth returns can inflate the span of the confirmed object.
    lo, hi = np.quantile(points[:, :2], [.025, .975], axis=0)
    if (hi - lo).max() > MAX_FLOOR_OBJECT_SPAN_M:
        return None
    inliers = points[((points[:, :2] >= lo) & (points[:, :2] <= hi)).all(axis=1)]
    return inliers if len(inliers) >= 12 else None


def project_depth(depth, intrinsics, base_from_camera):
    height, width = depth.shape
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    if fx <= 0 or fy <= 0 or not np.all(np.isfinite(intrinsics)):
        raise ValueError('Invalid depth intrinsics')
    u = (np.arange(width, dtype=np.float32) - intrinsics[0, 2]) / fx
    v = (np.arange(height, dtype=np.float32) - intrinsics[1, 2]) / fy
    transform = np.asarray(base_from_camera, dtype=np.float32)
    return [depth * (a * u[None, :] + b * v[:, None] + c) + t for a, b, c, t in transform[:3]]


def floor_observed_at(depth, intrinsics, base_from_camera, expected_xy):
    x, y, z = project_depth(depth, intrinsics, base_from_camera)
    valid = depth > 0
    heights = floor_heights(x, y, z, valid & in_floor_search_area(x, y))
    if heights is None:
        return False
    dx, dy = x - expected_xy[0], y - expected_xy[1]
    near = valid & (np.abs(dx) <= .10) & (np.abs(dy) <= .10)
    local = heights[near]
    floor = np.abs(local) <= .025
    if len(local) < 24 or np.mean(floor) < .95 or np.count_nonzero(local > .035) >= 5:
        return False
    # Floor returns on both sides of each axis rule out one visible edge of an occluded patch.
    quadrant = 2 * (dx[near] >= 0) + (dy[near] >= 0)
    return bool(np.all(np.bincount(quadrant[floor], minlength=4) >= 3))


def find_depth_candidates(depth, intrinsics, base_from_camera, *, recheck_target=None, keep_components=False):
    """Return RGB-pixel boxes and unrounded base-frame centers, or None without a usable floor."""
    depth = np.asarray(depth, dtype=np.float32)
    height, width = depth.shape
    x, y, z = project_depth(depth, intrinsics, base_from_camera)
    visible = (depth > 0) & in_floor_search_area(x, y)
    heights = floor_heights(x, y, z, visible)
    if heights is None:
        return None

    # Stereo noise grows with range. Keep the near-field minimum low enough
    # for small objects, while suppressing far-away floor speckle.
    above = visible & (heights > np.maximum(0.018, 0.006 * depth**2)) & (heights < 0.35)
    # [2026-12-09 불꽃-2] pixels next to tall points (part of a big object), for new candidates only.
    tall = (depth > 0) & (heights >= TALL_OBJECT_M) & (x >= .2) & (x <= MAX_FLOOR_SEARCH_M + .5) & (np.abs(y) <= 1.2)
    size = 2 * TALL_CONTACT_PX + 1
    near_tall = cv2.dilate(tall.astype(np.uint8), np.ones((size, size), np.uint8)).astype(bool)
    # [2026-12-09 불꽃-2] floor footprint of everything 0.5-1.8 m high, and metres from it per grid cell
    (sx0, sx1), (sy0, sy1) = STRUCTURE_X_M, STRUCTURE_Y_M
    structure = ((depth > 0) & (heights >= STRUCTURE_LOW_M) & (heights <= STRUCTURE_HIGH_M)
                 & (x >= sx0) & (x < sx1) & (y >= sy0) & (y < sy1))
    grid_shape = (int(round((sx1 - sx0) / STRUCTURE_CELL_M)), int(round((sy1 - sy0) / STRUCTURE_CELL_M)))
    cell = lambda px, py: (np.clip(((px - sx0) / STRUCTURE_CELL_M).astype(int), 0, grid_shape[0] - 1),
                           np.clip(((py - sy0) / STRUCTURE_CELL_M).astype(int), 0, grid_shape[1] - 1))
    counts = np.zeros(grid_shape, np.int32)
    np.add.at(counts, cell(x[structure], y[structure]), 1)
    structure_dist = cv2.distanceTransform((counts < STRUCTURE_MIN_POINTS).astype(np.uint8), cv2.DIST_L2, 5) * STRUCTURE_CELL_M
    rejected = []
    closed = cv2.morphologyEx(above.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, components, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    candidates = []
    component_points = {}
    min_points = 10 if recheck_target is None else 12
    for label, (u0, v0, w, h, area) in enumerate(stats[1:], 1):
        if area < 14 or min(w, h) < 2:
            continue
        if recheck_target is None and (u0 == 0 or v0 == 0 or u0 + w == width or v0 + h == height):
            continue
        roi = np.s_[v0:v0 + h, u0:u0 + w]
        pixels = (components[roi] == label) & above[roi]
        if np.count_nonzero(pixels) < min_points:
            continue
        # Floor artifacts can include a few tall pixels. Require most of a new candidate to rise above the floor.
        if recheck_target is None and np.median(heights[roi][pixels]) < MIN_NEW_CANDIDATE_MEDIAN_HEIGHT_M:
            continue
        # [2026-12-09 불꽃-2] A new candidate touching tall points, or floating above the floor, is not a small floor object.
        independently_on_floor = True
        if recheck_target is None or keep_components:
            independently_on_floor = (not np.any(near_tall[roi][pixels])
                                      and np.quantile(heights[roi][pixels], .1) <= MAX_NEW_CANDIDATE_BASE_M)
        if recheck_target is None and not independently_on_floor:
            continue
        raw_points = np.column_stack([axis[roi][pixels] for axis in (x, y, z)])
        # [2026-12-09 불꽃-2] a new candidate at the foot of a wall/bin/umbrella is part of it
        near_structure = False
        if recheck_target is None or keep_components:
            near_structure = structure_dist[cell(raw_points[:, 0], raw_points[:, 1])].min() <= STRUCTURE_NEAR_M
        if recheck_target is None and near_structure:
            rejected.append([int(u0), int(v0), int(w), int(h)])
            continue
        points = floor_object_points(raw_points, recheck_target)
        if points is None:
            continue
        # Stereo speckle on bare floor sits at the edge of depth holes; real
        # objects are surrounded by valid floor depth (12/7 incidents: real
        # <=20%, false 31-58% invalid in a 6px ring around the box).
        ring = np.zeros((height, width), bool)
        ring[max(0, v0 - 6):v0 + h + 6, max(0, u0 - 6):u0 + w + 6] = True
        ring[roi] = False
        if np.mean(depth[ring] <= 0) > MAX_RING_HOLES:
            continue
        center = np.median(points, axis=0).tolist()
        distance = np.hypot(center[0], center[1])
        if recheck_target is None and distance > MAX_FLOOR_SEARCH_M:
            continue
        candidate = dict(box=[int(u0), int(v0), int(w), int(h)], center_base_m=center,
                         distance_m=round(float(distance), 2))
        if len(points) < len(raw_points):
            candidate['trimmed_edges'] = True
        elif keep_components and independently_on_floor and not near_structure:
            component_points[tuple(candidate['box'])] = points
        candidates.append(candidate)
    # [2026-12-09 불꽃-2] was: return sorted(...)[:16] as a plain list; same rows, plus preview extras
    result = CandidateList(sorted(candidates, key=lambda row: row['distance_m'])[:16])
    result.structure_mask, result.structure_rejected = structure, rejected
    result.component_points = component_points
    return result
