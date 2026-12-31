"""Class-agnostic object proposals from native depth, without user coordinates."""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .frames import DepthFrame


class ObjectDetectionError(ValueError):
    """Keep measured selection diagnostics even when no object is found."""

    def __init__(self, message: str, diagnostics: dict):
        super().__init__(message)
        self.diagnostics = diagnostics


def support_planes(points: np.ndarray, *, support_z=None) -> list[dict]:
    """Fit up to three broad, near-horizontal support planes in base space."""
    if support_z is not None:
        if not np.isfinite(support_z):
            raise ValueError('Support height must be finite')
        return [dict(normal=[0., 0., 1.], offset=-float(support_z),
                     xy_min=[-1., -1.], xy_max=[1., 1.], source='explicit')]
    rng = np.random.default_rng(0)
    sample = points[rng.choice(len(points), min(len(points), 6000), replace=False)].astype(float)
    planes = []
    for _ in range(3):
        if len(sample) < 200:
            break
        best = None
        best_count = 0
        for _ in range(256):
            a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
            normal = np.cross(b-a, c-a)
            length = np.linalg.norm(normal)
            if length < 1e-8:
                continue
            normal /= length
            if abs(normal[2]) < .99:
                continue
            if normal[2] < 0:
                normal = -normal
            offset = -float(normal @ a)
            inside = np.abs(sample @ normal+offset) < .008
            count = int(inside.sum())
            if count <= max(best_count, 100):
                continue
            # A small object top must not become the estimated work surface.
            span = np.ptp(sample[inside, :2], axis=0)
            if np.min(span) < .10 or np.prod(span) < .02:
                continue
            covered = np.unique(np.floor(sample[inside, :2]/.01).astype(np.int32), axis=0)
            if len(covered) < 150:
                continue
            best, best_count = inside, count
        if best is None:
            break
        surface = sample[best]
        center = np.mean(surface, axis=0)
        _, vectors = np.linalg.eigh((surface-center).T @ (surface-center))
        normal = vectors[:, 0]
        if normal[2] < 0:
            normal = -normal
        if normal[2] < .99:
            break
        offset = -float(normal @ center)
        planes.append(dict(normal=normal.tolist(), offset=offset,
                           xy_min=surface[:, :2].min(0).tolist(), xy_max=surface[:, :2].max(0).tolist(),
                           source='depth_plane_fit', inliers=best_count))
        sample = sample[np.abs(sample @ normal+offset) > .012]
    if not planes:
        raise ValueError('No broad support plane found in depth; show the work surface and objects in the camera')
    return planes


def detect_objects(frame: DepthFrame, *, excluded=None, support_z=None,
                   max_width_m=.08, max_objects=10) -> tuple[list[dict], list[dict]]:
    """Separate objects above observed supports, ordered by base distance.

    Plane removal, robot masking, metric connectivity and size filters generate
    proposals. GraspGenX and cuRobo still decide grasp and path feasibility.
    This does not infer a semantic class or complete unseen geometry.
    """
    if frame.meta['world_frame'] not in ('base_link', 'base_link_inspection', 'synthetic_base'):
        raise ValueError('Automatic object selection requires a robot-base frame')
    if not np.isfinite(max_width_m) or max_width_m <= 0:
        raise ValueError('Object width limit must be positive')
    valid = None
    if excluded is not None:
        if excluded.shape != frame.depth_m.shape or excluded.dtype != bool:
            raise ValueError('Robot mask must match native depth')
        valid = ~excluded
    points, uv = frame.points(valid)
    diagnostics = dict(
        missing_depth_pixels=int(np.count_nonzero(frame.depth_m == 0)),
        valid_depth_pixels=int(np.count_nonzero((frame.depth_m >= .15) & (frame.depth_m <= 1.5))),
        robot_excluded_pixels=int(excluded.sum()) if excluded is not None else 0,
        unmasked_depth_pixels=len(points), min_object_pixels=100,
        min_height_m=.012, max_height_m=.25)
    radial = np.linalg.norm(points[:, :2], axis=1)
    workspace = ((radial >= .08) & (radial <= .85) &
                 (points[:, 2] >= -.4) & (points[:, 2] <= .8))
    points, uv = points[workspace], uv[workspace]
    diagnostics['workspace_pixels'] = len(points)
    if len(points) < 200:
        raise ObjectDetectionError('Too few valid depth points in the robot workspace', diagnostics)
    try:
        planes = support_planes(points, support_z=support_z)
    except ValueError as exc:
        raise ObjectDetectionError(str(exc), diagnostics) from exc
    diagnostics['support_planes'] = planes
    above = np.zeros(len(points), bool)
    on_plane = np.zeros(len(points), bool)
    for plane in planes:
        distance = points @ np.asarray(plane['normal'])+plane['offset']
        inside = ((points[:, :2] >= np.asarray(plane['xy_min'])-.03) &
                  (points[:, :2] <= np.asarray(plane['xy_max'])+.03)).all(1)
        above |= inside & (distance > .012) & (distance <= .25)
        on_plane |= np.abs(distance) < .012
    points, uv = points[above & ~on_plane], uv[above & ~on_plane]
    diagnostics.update(points_above_support=int(above.sum()), points_on_support=int(on_plane.sum()),
                       candidate_pixels=len(points))
    if len(points) < 100:
        raise ObjectDetectionError(
            f'No object points above the observed work surface: {len(points)} usable points '
            '(need at least 100, 12-250 mm above support). '
            'Check RGB and native depth for missing target depth; '
            'reframe the camera or object so the target body has valid depth.', diagnostics)
    # Voxel connectivity bounds work on dense 640x480 observations. Recover
    # full-resolution masks only after grouping; pixels are never RGB pixels.
    cells, inverse = np.unique(np.floor(points/.004).astype(np.int32), axis=0, return_inverse=True)
    pairs = cKDTree(cells*.004).query_pairs(.012, output_type='ndarray')
    graph = coo_matrix((np.ones(len(pairs), bool), (pairs[:, 0], pairs[:, 1])), shape=(len(cells), len(cells)))
    _, labels = connected_components(graph, directed=False)
    pixel_labels = labels[inverse]
    objects = []
    for label, count in zip(*np.unique(pixel_labels, return_counts=True)):
        if count < 100:
            continue
        group = pixel_labels == label
        cloud, pixels = points[group], uv[group]
        lo, hi = np.quantile(cloud, [.02, .98], axis=0)
        extent = hi-lo
        xy_cov = np.cov(cloud[:, :2], rowvar=False)
        _, axes = np.linalg.eigh(xy_cov)
        oriented = cloud[:, :2] @ axes
        widths = np.diff(np.quantile(oriented, [.02, .98], axis=0), axis=0)[0]
        if (np.min(widths) < .008 or np.min(widths) > max_width_m or
                np.max(widths) > .35 or extent[2] > .25):
            continue
        center = np.mean(cloud, axis=0)
        mask = np.zeros(frame.depth_m.shape, bool)
        mask[pixels[:, 1], pixels[:, 0]] = True
        box = [*pixels.min(0).tolist(), *(pixels.max(0)+1).tolist()]
        seed = pixels[np.argmin(np.linalg.norm(cloud-center, axis=1))].tolist()
        objects.append(dict(points=cloud, mask=mask, box=box, seed=seed,
                            centroid_m=center.tolist(), extent_m=extent.tolist(),
                            observed_width_m=float(np.min(widths)), pixels=int(count),
                            distance_m=float(np.linalg.norm(center))))
    objects.sort(key=lambda item: (item['distance_m'], -item['pixels'], item['box']))
    if not objects:
        raise ObjectDetectionError(
            'No grasp-sized object component found in the observed robot workspace', diagnostics)
    return objects[:max_objects], planes
