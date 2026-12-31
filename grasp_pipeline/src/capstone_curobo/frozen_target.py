"""A reviewed SAM3 target bound to one immutable RGB-D capture; no hardware."""
import hashlib
import json
from pathlib import Path
import numpy as np


class ReviewedTargetChanged(ValueError):
    """The classified surface cannot be identified in the current capture."""


def _reviewed_sources(scene_path, scene):
    paths = [Path(scene_path).resolve(), Path(scene['objects_file']).resolve(), Path(scene['frame']).resolve()]
    with np.load(scene['frame'], allow_pickle=False) as data:
        source = json.loads(str(data['meta'])).get('source_file')
    if source and Path(source).is_file():
        paths.append(Path(source).resolve())
    return paths


def bind_reviewed_target(scene_path, scene_index, target_id, category):
    """Freeze semantic identity together with the original lookahead scene."""
    side = {'trash': 'left', 'lost_property': 'right'}.get(category)
    if side is None or type(scene_index) is not int or type(target_id) is not int:
        raise ValueError('Only identified trash/lost_property targets may be planned')
    path = Path(scene_path).resolve()
    scene = json.loads(path.read_text())
    records = [obj for obj in scene['objects'] if obj['scene_index'] == scene_index]
    if len(records) != 1:
        raise ValueError('Classified target is not unique in the saved scene')
    paths = _reviewed_sources(path, scene)
    return dict(target_id=target_id, category=category, drop_bin=side,
                scene=str(path), scene_index=scene_index,
                points_sha256=records[0]['cloud_report']['points_sha256'],
                sources={str(p): snapshot_digest(p) for p in paths})


def validate_reviewed_target(binding, *, drop_bin=None, candidate=None):
    if not isinstance(binding, dict) or type(binding.get('target_id')) is not int or type(binding.get('scene_index')) is not int:
        raise ValueError('Missing reviewed target identity')
    side = {'trash': 'left', 'lost_property': 'right'}.get(binding.get('category'))
    if side is None or binding.get('drop_bin') != side or (drop_bin is not None and drop_bin != side):
        raise ValueError('Reviewed target classification and basket side differ')
    scene_path = Path(binding['scene']).resolve()
    scene = json.loads(scene_path.read_text())
    paths = _reviewed_sources(scene_path, scene)
    if binding.get('sources') != {str(p): snapshot_digest(p) for p in paths}:
        raise ValueError('Classified source scene, masks or point clouds changed')
    records = [obj for obj in scene['objects'] if obj['scene_index'] == binding['scene_index']]
    if len(records) != 1 or records[0]['cloud_report']['points_sha256'] != binding.get('points_sha256'):
        raise ValueError('Reviewed target point cloud identity differs')
    if candidate is not None and (candidate.get('target_binding') != binding
            or Path(candidate.get('scene', '')).resolve() != scene_path
            or candidate.get('scene_index') != binding['scene_index']):
        raise ValueError('Lookahead belongs to a different classified target or basket')
    return binding


def resolve_reviewed_target(binding, frame, *, drop_bin=None, allow_partial=False):
    from .lookahead import PREPARED_TARGET_COVERAGE, verify_target
    from .object_cloud import observed_object_cloud
    validate_reviewed_target(binding, drop_bin=drop_bin)
    try:
        # A partial match can retain the category when replanning from the fresh surface.
        # Cached trajectories still require the full prepared-target check.
        original, mask, check = verify_target(binding['scene'], binding['scene_index'], frame,
                                             required_coverage=.60 if allow_partial else PREPARED_TARGET_COVERAGE)
        cloud = observed_object_cloud(frame, mask)
    except ValueError as exc:
        raise ReviewedTargetChanged(str(exc)) from exc
    raw, uv = frame.points(mask)
    center = cloud.points.mean(0)
    obj = dict(original, mask=mask, points=cloud.points, object_cloud=cloud,
               box=[*uv.min(0).tolist(), *(uv.max(0)+1).tolist()],
               seed=uv[np.argmin(np.linalg.norm(raw-center, axis=1))].tolist(),
               centroid_m=center.tolist(), reviewed_target=binding)
    return obj, check


def snapshot_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_target(path, frame, excluded=None):
    from .segmentation import RgbDepthProjection
    from .object_cloud import observed_object_cloud
    with np.load(path, allow_pickle=False) as data:
        rgb_mask = data['rgb_mask'].copy()
        expected = str(data['snapshot_sha256'])
    source = frame.meta.get('source_file')
    if not source or snapshot_digest(source) != expected:
        raise ValueError('Reviewed target belongs to a different RGB-D snapshot')
    projection = RgbDepthProjection(frame)
    if rgb_mask.dtype != bool or rgb_mask.shape != projection.rgb.shape[:2] or not rgb_mask.any():
        raise ValueError('Reviewed target requires a nonempty original-size RGB boolean mask')
    filtered, fixed = projection.exclusion.filter_masks(rgb_mask[None])
    if fixed['rejected'][0]:
        raise ValueError('Reviewed target overlaps the fixed robot exclusion')
    rgb_mask = filtered[0]
    mask = projection.depth_mask(rgb_mask)
    if excluded is not None:
        mask &= ~excluded
    cloud = observed_object_cloud(frame, mask, rgb_mask=rgb_mask, projection=projection)
    raw, uv = frame.points(mask)
    center = cloud.points.mean(0)
    return dict(points=cloud.points, mask=mask, object_cloud=cloud,
                box=[*uv.min(0).tolist(), *(uv.max(0) + 1).tolist()],
                seed=uv[np.argmin(np.linalg.norm(raw - center, axis=1))].tolist(),
                centroid_m=center.tolist(), segmentation='reviewed_sam3', snapshot_sha256=expected)
