"""Calibrated RGB segmentation and metric exclusions in native-depth space."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .frames import DepthFrame, rigid_transform
from .rgb_exclusion import RgbExclusion


class RgbDepthProjection:
    def __init__(self, frame: DepthFrame):
        source = Path(frame.meta.get('source_file', ''))
        if not source.is_file():
            raise ValueError('SAM3 선택에는 촬영된 RGB 원본이 필요합니다.')
        with np.load(source, allow_pickle=False) as data:
            self.rgb = data['rgb'].copy()
            meta = json.loads(str(data['meta']))
        if self.rgb.ndim != 3 or self.rgb.shape[2] != 3 or self.rgb.dtype != np.uint8:
            raise ValueError('RGB must be an HxWx3 uint8 image')
        self.exclusion = RgbExclusion.for_camera(self.rgb.shape[:2],
            frame.meta.get('camera_serial', meta.get('camera_serial')))
        intr = meta['color_intrinsics']
        if any(abs(c) > 1e-12 for c in intr.get('coeffs', [])):
            raise ValueError('SAM3 RGB-depth projection requires rectified color intrinsics')
        points, uv = frame.points()
        local = (points-frame.T_world_depth[:3, 3]) @ frame.T_world_depth[:3, :3]
        transform = rigid_transform(meta['T_color_depth'])
        color = local @ transform[:3, :3].T + transform[:3, 3]
        valid = color[:, 2] > 0
        color, uv = color[valid], uv[valid]
        x = np.rint(intr['fx']*color[:, 0]/color[:, 2]+intr['ppx']).astype(int)
        y = np.rint(intr['fy']*color[:, 1]/color[:, 2]+intr['ppy']).astype(int)
        h, w = self.rgb.shape[:2]
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        self.depth_uv = uv[valid]
        self.rgb_uv = np.column_stack((x[valid], y[valid]))
        z = color[valid, 2]
        front = np.full(h*w, np.inf)
        pixel = self.rgb_uv[:, 1]*w+self.rgb_uv[:, 0]
        np.minimum.at(front, pixel, z)
        # Retain samples on the nearest surface, not a farther object that
        # happens to project into the same RGB pixel.
        self.visible = z <= front[pixel]+.005
        self.depth_shape = frame.depth_m.shape
        self.excluded_depth = np.zeros(self.depth_shape, bool)
        blocked = self.exclusion.mask[self.rgb_uv[:, 1], self.rgb_uv[:, 0]]
        blocked_uv = self.depth_uv[blocked]
        self.excluded_depth[blocked_uv[:, 1], blocked_uv[:, 0]] = True

    def depth_mask(self, rgb_mask: np.ndarray) -> np.ndarray:
        mask = np.asarray(rgb_mask)
        if mask.dtype != bool or mask.shape != self.rgb.shape[:2]:
            raise ValueError('SAM3 mask must match the original RGB image')
        keep = (self.visible & mask[self.rgb_uv[:, 1], self.rgb_uv[:, 0]]
                & ~self.exclusion.mask[self.rgb_uv[:, 1], self.rgb_uv[:, 0]])
        uv = self.depth_uv[keep]
        result = np.zeros(self.depth_shape, bool)
        result[uv[:, 1], uv[:, 0]] = True
        return result

    def color_pixel(self, x: int, y: int) -> tuple[int, int]:
        match = np.flatnonzero((self.depth_uv[:, 0] == x) & (self.depth_uv[:, 1] == y) & self.visible)
        if not len(match):
            raise ValueError('이 깊이 픽셀에 대응하는 RGB 관측이 없습니다. RGB에서 선택하세요.')
        return tuple(map(int, self.rgb_uv[match[0]]))


def target_exclusion_mask(frame: DepthFrame, target_mask: np.ndarray,
                          radius_m: float = .015, *, target_points=None) -> tuple[np.ndarray, dict]:
    """Exclude observed points within a metric radius of the selected target."""
    target_mask = np.asarray(target_mask)
    if (target_mask.dtype != bool or target_mask.shape != frame.depth_m.shape
            or not np.isfinite(radius_m) or radius_m < 0):
        raise ValueError('A native-depth target mask and nonnegative metric radius are required')
    target = frame.points(target_mask)[0] if target_points is None else np.asarray(target_points)
    if target.ndim != 2 or target.shape[1] != 3 or not np.isfinite(target).all():
        raise ValueError('Target points must be finite world-frame XYZ samples')
    if not len(target):
        raise ValueError('Selected target has no valid depth for planning-map exclusion')
    points, uv = frame.points()
    distance, _ = cKDTree(target).query(points, k=1)
    removed = distance <= radius_m+1e-8
    result = target_mask.copy()
    pixels = uv[removed]
    result[pixels[:, 1], pixels[:, 0]] = True
    return result, dict(radius_m=radius_m, distance_frame=frame.meta['world_frame'],
                        method='nearest observed target point in metric 3D',
                        target_source='native_depth_mask' if target_points is None else 'shared_object_cloud',
                        target_pixels=int(target_mask.sum()), target_points=len(target),
                        excluded_observed_points=int(removed.sum()),
                        surrounding_pixels=int((result & ~target_mask).sum()))
