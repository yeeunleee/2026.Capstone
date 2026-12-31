"""One depth-derived object cloud shared by grasp generation and collision checks."""
from dataclasses import dataclass
import hashlib

import cv2
import numpy as np

from .frames import DepthFrame


METHOD = 'masked_depth_erode5_clean_voxel2.5mm_v1'
MIN_DEPTH_POINTS = 80
MAX_POINTS = 4096
VOXEL_M = .0025


def points_sha256(points):
    return hashlib.sha256(np.ascontiguousarray(points, dtype='<f4').tobytes()).hexdigest()


@dataclass
class ObjectCloud:
    points: np.ndarray
    mask: np.ndarray
    report: dict


def observed_object_cloud(frame: DepthFrame, mask, *, rgb_mask=None, projection=None, seed=0):
    """Erode the segmentation, reject depth outliers, then thin in camera coordinates."""
    frame.validate()
    mask = np.asarray(mask)
    if mask.dtype != bool or mask.shape != frame.depth_m.shape:
        raise ValueError('Object cloud requires a native-depth boolean mask')
    from .rgb_exclusion import RgbExclusion
    if projection is None and RgbExclusion.applies_to(frame.meta.get('camera_serial')):
        from .segmentation import RgbDepthProjection
        projection = RgbDepthProjection(frame)
    fixed_depth = getattr(projection, 'excluded_depth', None)
    if fixed_depth is not None:
        mask = mask & ~fixed_depth
    kernel = np.ones((5, 5), np.uint8)
    if rgb_mask is not None:
        from .segmentation import RgbDepthProjection
        projection = projection if projection is not None else RgbDepthProjection(frame)
        rgb_mask = np.asarray(rgb_mask)
        if rgb_mask.dtype != bool or rgb_mask.shape != projection.rgb.shape[:2]:
            raise ValueError('Object RGB mask must match the captured RGB image')
        eroded = cv2.erode(rgb_mask.astype(np.uint8), kernel).astype(bool)
        selected = mask & projection.depth_mask(eroded)
        erosion_frame = 'rgb'
    else:
        selected = cv2.erode(mask.astype(np.uint8), kernel).astype(bool)
        erosion_frame = 'native_depth'
    valid = selected & (frame.depth_m > 0) & (frame.depth_m <= 4.)
    values = frame.depth_m[valid]
    reference = float(np.percentile(values, 20)) if len(values) >= 20 else None
    if reference is not None:
        valid &= (frame.depth_m >= reference-.10) & (frame.depth_m <= reference+.25)
    v, u = np.nonzero(valid)
    if len(v) < MIN_DEPTH_POINTS:
        raise ValueError(f'Object has {len(v)} valid depth points after mask/depth cleanup; at least 80 required')
    z = frame.depth_m[v, u]
    k = frame.intrinsics
    camera = np.column_stack(((u-k[0, 2])*z/k[0, 0], (v-k[1, 2])*z/k[1, 1], z))
    _, keep = np.unique(np.floor(camera/VOXEL_M).astype(np.int64), axis=0, return_index=True)
    camera = camera[keep]
    if len(camera) > MAX_POINTS:
        camera = camera[np.random.default_rng(seed).choice(len(camera), MAX_POINTS, replace=False)]
    if len(camera) < 4:
        raise ValueError('Object has fewer than four distinct 3D samples after voxel thinning')
    transform = frame.T_world_depth
    points = (camera @ transform[:3, :3].T+transform[:3, 3]).astype(np.float32)
    report = dict(method=METHOD, tsdf_used=False, erosion_kernel_px=5, erosion_frame=erosion_frame,
        depth_reference_percentile=20, reference_depth_m=reference, depth_far_m=4.,
        depth_front_m=.10, depth_behind_m=.25, voxel_m=VOXEL_M, max_points=MAX_POINTS,
        selected_pixels=int(mask.sum()), cleaned_depth_points=len(v), points=len(points),
        world_frame=frame.meta['world_frame'], thinning_frame='depth_optical',
        points_sha256=points_sha256(points))
    return ObjectCloud(points, valid, report)
