"""Metric pinhole depth frames. Pixel selections are in native depth pixels."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree


def rigid_transform(value: np.ndarray) -> np.ndarray:
    t = np.asarray(value, dtype=np.float32)
    if t.shape != (4, 4) or not np.isfinite(t).all():
        raise ValueError("Expected a finite 4x4 transform")
    if not np.allclose(t[3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("Invalid homogeneous transform")
    if not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-4):
        raise ValueError("Transform rotation must be orthonormal and right handed")
    return t


@dataclass
class DepthFrame:
    depth_m: np.ndarray
    intrinsics: np.ndarray
    T_world_depth: np.ndarray
    meta: dict

    def validate(self) -> DepthFrame:
        self.depth_m = np.asarray(self.depth_m, dtype=np.float32)
        self.intrinsics = np.asarray(self.intrinsics, dtype=np.float32)
        self.T_world_depth = rigid_transform(self.T_world_depth)
        if self.depth_m.ndim != 2 or not np.isfinite(self.depth_m).all() or np.any(self.depth_m < 0):
            raise ValueError("Depth must be finite nonnegative HxW metres; zero means invalid")
        if self.intrinsics.shape != (3, 3) or not np.isfinite(self.intrinsics).all():
            raise ValueError("Expected finite 3x3 pinhole intrinsics")
        if min(self.intrinsics[0, 0], self.intrinsics[1, 1]) <= 0 or not np.allclose(self.intrinsics[2], [0, 0, 1]):
            raise ValueError("Invalid pinhole intrinsics")
        if abs(self.intrinsics[0, 1]) > 1e-8 or abs(self.intrinsics[1, 0]) > 1e-8:
            raise ValueError('Skewed depth intrinsics require rectification')
        if not self.meta.get("world_frame"):
            raise ValueError("world_frame must be explicit")
        return self

    def points(self, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return world-frame points and corresponding (u,v) depth pixels."""
        self.validate()
        valid = (self.depth_m >= .15) & (self.depth_m <= 1.5)
        if mask is not None:
            if mask.shape != valid.shape or mask.dtype != bool:
                raise ValueError("Mask must be bool and match native depth image")
            valid &= mask
        v, u = np.nonzero(valid)
        z = self.depth_m[v, u]
        k = self.intrinsics
        xyz = np.column_stack(((u-k[0, 2])*z/k[0, 0], (v-k[1, 2])*z/k[1, 1], z))
        t = self.T_world_depth
        return (xyz @ t[:3, :3].T + t[:3, 3]).astype(np.float32), np.column_stack((u, v))

    def save(self, path: str | Path) -> None:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, depth_m=self.depth_m, intrinsics=self.intrinsics,
                            T_world_depth=self.T_world_depth, meta=json.dumps(self.meta, allow_nan=False))

    @classmethod
    def load(cls, path: str | Path) -> DepthFrame:
        with np.load(path, allow_pickle=False) as data:
            frame = cls(data['depth_m'], data['intrinsics'], data['T_world_depth'], json.loads(str(data['meta'])))
        return frame.validate()


def import_snapshot(path: str | Path, T_world_color: np.ndarray | None = None,
                    *, world_frame: str = "color_optical") -> DepthFrame:
    """Convert rgbd_capture records; never pair RGB pixels with native depth."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data['meta']))
        intr = meta['depth_intrinsics']
        if any(abs(c) > 1e-8 for c in intr.get('coeffs', [])):
            raise ValueError("Nonzero depth distortion requires rectification before Mapper integration")
        scale = float(meta['depth_scale_m'])
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid depth scale")
        depth = data['depth_raw'].astype(np.float32) * scale
    k = np.array([[intr['fx'], 0, intr['ppx']], [0, intr['fy'], intr['ppy']], [0, 0, 1]], np.float32)
    if T_world_color is None:
        if world_frame != 'color_optical':
            raise ValueError("A world transform is required outside camera coordinates")
        T_world_color = np.eye(4)
    t = rigid_transform(T_world_color) @ rigid_transform(meta['T_color_depth'])
    meta = dict(meta, world_frame=world_frame, source_file=str(Path(path).resolve()),
                replay=True, calibration_verified=False)
    return DepthFrame(depth, k, t, meta).validate()


def select_object(frame: DepthFrame, box: tuple[int, int, int, int],
                  seed: tuple[int, int] | None = None, radius_m: float = .012,
                  support_z: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """3D connected component inside a depth ROI, optionally above a known plane."""
    h, w = frame.depth_m.shape
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("ROI must lie within the native depth image")
    if not np.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("Cluster radius must be positive")
    roi = np.zeros((h, w), bool)
    roi[y0:y1, x0:x1] = True
    points, uv = frame.points(roi)
    if support_z is not None:
        if not np.isfinite(support_z) or frame.meta['world_frame'] not in ('base_link', 'base_link_inspection', 'synthetic_base'):
            raise ValueError('Support z must be finite and expressed in the robot base frame')
        keep = points[:, 2] > support_z + .008
        points, uv = points[keep], uv[keep]
    if len(points) < 100:
        raise ValueError("Selected region has fewer than 100 valid object points")
    seed = seed or ((x0+x1)//2, (y0+y1)//2)
    if not (x0 <= seed[0] < x1 and y0 <= seed[1] < y1):
        raise ValueError("Seed pixel must be inside ROI")
    initial = int(np.argmin(np.linalg.norm(uv - seed, axis=1)))
    if np.linalg.norm(uv[initial] - seed) > 5:
        raise ValueError("No valid depth near the selected seed pixel")
    tree = cKDTree(points)
    seen = np.zeros(len(points), bool)
    seen[initial] = True
    todo = [initial]
    while todo:
        neighbours = tree.query_ball_point(points[todo], radius_m)
        nxt = np.unique(np.concatenate(neighbours)).astype(int)
        todo = nxt[~seen[nxt]].tolist()
        seen[todo] = True
    points, uv = points[seen], uv[seen]
    if len(points) < 100:
        raise ValueError("Object component has fewer than 100 valid points")
    mask = np.zeros((h, w), bool)
    mask[uv[:, 1], uv[:, 0]] = True
    return points, mask


def synthetic_frame() -> DepthFrame:
    """Pinhole observation of a raised rectangular object on a plane, no hardware."""
    depth = np.full((120, 160), .60, np.float32)
    depth[45:75, 68:92] = .54
    k = np.array([[180, 0, 80], [0, 180, 60], [0, 0, 1]], np.float32)
    t = np.diag([1., -1., -1., 1.]).astype(np.float32)
    t[:3, 3] = [.4, 0, .6]
    return DepthFrame(depth, k, t, {"world_frame": "synthetic_base", "synthetic": True, "replay": True}).validate()


def synthetic_views() -> list[DepthFrame]:
    """Pinhole ray/box observations of a 45x40x120 mm block on z=-0.05.

    Multiple views exercise actual TSDF fusion; depth is camera-z, not range.
    """
    k = np.array([[180., 0, 80], [0, 180., 60], [0, 0, 1]], np.float32)
    v, u = np.indices((120, 160))
    rays = np.stack(((u-80)/180., (v-60)/180., np.ones_like(u)), axis=-1)
    support_z = -.05  # Robot base stands 5 cm above this synthetic tabletop.
    low, high = np.array([.3775, -.02, support_z]), np.array([.4225, .02, support_z+.12])
    frames = []
    for index, origin in enumerate(([.4, 0, .6], [.4, -.4, .4], [.4, .4, .4], [.75, 0, .4], [.05, 0, .4])):
        origin = np.asarray(origin, float)
        forward = np.array([.4, 0, support_z+.06])-origin
        forward /= np.linalg.norm(forward)
        up = np.array([0., 1., 0.]) if index == 0 else np.array([0., 0., 1.])
        right = np.cross(forward, up); right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        t = np.eye(4); t[:3, :3] = np.column_stack((right, down, forward)); t[:3, 3] = origin
        directions = rays @ t[:3, :3].T
        with np.errstate(divide='ignore', invalid='ignore'):
            a, b = (low-origin)/directions, (high-origin)/directions
            near = np.minimum(a, b).max(2)
            far = np.maximum(a, b).min(2)
            box = np.where((far >= near) & (near > 0), near, np.inf)
            plane = np.where(directions[:, :, 2] < 0, (support_z-origin[2])/directions[:, :, 2], np.inf)
        depth = np.minimum(box, plane)
        depth[~np.isfinite(depth) | (depth < .15) | (depth > 1.5)] = 0.
        frames.append(DepthFrame(depth, k.copy(), t, {'world_frame': 'synthetic_base',
            'synthetic': True, 'replay': True, 'view_index': index, 'support_z_m': support_z}).validate())
    return frames


def fused_object_component(surface, selected_points, support_z, radius_m=.015):
    """Extend a selected visible object to its fused 3D surface above a plane."""
    surface = np.asarray(surface, dtype=np.float32).reshape(-1, 3)
    selected_points = np.asarray(selected_points, dtype=np.float32).reshape(-1, 3)
    if not np.isfinite(surface).all() or not len(selected_points) or not np.isfinite(support_z):
        raise ValueError('Finite fused surface, selection and support height required')
    points = surface[surface[:, 2] > support_z+.008]
    if len(points) < 100:
        raise ValueError('Fewer than 100 fused points above the support plane')
    tree = cKDTree(points)
    distances, seeds = tree.query(selected_points)
    todo = np.unique(seeds[distances < radius_m]).tolist()
    if not todo:
        raise ValueError('Selected depth does not match the fused surface')
    seen = np.zeros(len(points), bool); seen[todo] = True
    while todo:
        ids = np.unique(np.concatenate(tree.query_ball_point(points[todo], radius_m))).astype(int)
        todo = ids[~seen[ids]].tolist(); seen[todo] = True
    if seen.sum() < 100:
        raise ValueError('Selected fused object is too small')
    return points[seen]


def robot_mask(frame: DepthFrame, spheres: np.ndarray, margin_m=.005) -> np.ndarray:
    """Mask only observed native-depth pixels inside posed robot collision spheres."""
    spheres = np.asarray(spheres, dtype=np.float32).reshape(-1, 4)
    if not np.isfinite(spheres).all() or margin_m < 0:
        raise ValueError('Invalid robot sphere geometry')
    points, uv = frame.points()
    result = np.zeros(frame.depth_m.shape, bool)
    if len(points):
        tree = cKDTree(points)
        for x, y, z, radius in spheres:
            if radius <= 0:
                continue
            ids = tree.query_ball_point([x, y, z], radius+margin_m)
            selected = uv[ids]
            result[selected[:, 1], selected[:, 0]] = True
    return result


def surface_in_mask(surface_world: np.ndarray, frame: DepthFrame, mask: np.ndarray,
                    tolerance_m=.015) -> np.ndarray:
    """Extract fused surface samples visible in this selected object mask."""
    if mask.shape != frame.depth_m.shape or mask.dtype != bool:
        raise ValueError('Native-depth bool mask required')
    points = np.asarray(surface_world, np.float32).reshape(-1, 3)
    t = frame.T_world_depth
    local = (points-t[:3, 3]) @ t[:3, :3]
    visible = np.isfinite(local).all(1) & (local[:, 2] > 0)
    points, local = points[visible], local[visible]
    k = frame.intrinsics
    u = np.rint(local[:, 0]/local[:, 2]*k[0, 0]+k[0, 2]).astype(int)
    v = np.rint(local[:, 1]/local[:, 2]*k[1, 1]+k[1, 2]).astype(int)
    h, w = mask.shape
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    points, local, u, v = points[inside], local[inside], u[inside], v[inside]
    keep = mask[v, u] & (np.abs(local[:, 2]-frame.depth_m[v, u]) <= tolerance_m)
    return points[keep]


def cluster_objects(frame: DepthFrame, support_z: float, radius_m=.012, min_points=100):
    """Class-agnostic connected components above an explicitly supplied support plane."""
    if not np.isfinite(support_z) or radius_m <= 0 or min_points < 1:
        raise ValueError('Invalid cluster parameters')
    if frame.meta['world_frame'] not in ('base_link', 'base_link_inspection', 'synthetic_base'):
        raise ValueError('Support z requires a robot-base coordinate frame')
    points, uv = frame.points()
    keep = points[:, 2] > support_z+.008
    points, uv = points[keep], uv[keep]
    tree = cKDTree(points)
    remaining = np.ones(len(points), bool)
    results = []
    while remaining.any():
        seed = int(np.flatnonzero(remaining)[0])
        remaining[seed] = False
        group, todo = [seed], [seed]
        while todo:
            neighbours = tree.query_ball_point(points[todo], radius_m)
            ids = np.unique(np.concatenate(neighbours)).astype(int)
            todo = ids[remaining[ids]].tolist()
            remaining[todo] = False
            group.extend(todo)
        if len(group) >= min_points:
            mask = np.zeros(frame.depth_m.shape, bool)
            pixels = uv[group]
            mask[pixels[:, 1], pixels[:, 0]] = True
            results.append((points[group], mask))
    return sorted(results, key=lambda item: tuple(np.mean(item[0], axis=0)))
