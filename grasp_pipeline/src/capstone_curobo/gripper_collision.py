"""Open-gripper point-cloud checks in the robot base frame."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation

from .frames import rigid_transform
from .physical import model_context
from .review_geometry import ReviewGeometry
from .object_cloud import points_sha256


POLICY = 'open_mesh_shared_depth_trajectory_v2'
GRIPPER_LINKS = ('gripper_base', 'gripper_link1', 'gripper_link2')
SCENE_MARGIN_M = .005
TARGET_EXCLUSION_M = .015
TARGET_PENETRATION_M = .002
TRANSIT_MARGIN_M = .02
TRANSIT_SAMPLES = 20


def transformed_points(points, pose):
    return points @ pose[:3, :3].T+pose[:3, 3]


def nearest_clearance(tree, points):
    if tree is None or not len(points):
        return None
    return float(tree.query(points, k=1)[0].min())


def penetrates_target(points, equations, depth=TARGET_PENETRATION_M):
    """A surface sample must lie more than depth inside every hull plane."""
    return bool(np.any(np.all(points @ equations[:, :3].T+equations[:, 3] < -depth, axis=1)))


def observed_obstacles(frame, target):
    scene, uv = frame.points()
    scene = scene[(uv[:, 0] % 2 == 0) & (uv[:, 1] % 2 == 0)]
    if len(scene):
        _, keep = np.unique(np.floor(scene/.004).astype(np.int64), axis=0, return_index=True)
        scene = scene[keep]
        scene = scene[cKDTree(target).query(scene, k=1)[0] > TARGET_EXCLUSION_M]
    return scene


class GripperCollisionChecker:
    def __init__(self, config, frame, target_points, transform, *, surface_count=2000):
        import trimesh
        self.geometry = ReviewGeometry(Path(config))
        self.context = model_context(Path(config))
        if self.context is None:
            raise ValueError('Gripper mesh checks require a physical robot model')
        self.model_sha256 = self.context['config_sha256']
        self.transform = rigid_transform(transform).astype(float)
        frames = self.geometry.transforms(np.zeros(6))
        meshes = []
        for name in GRIPPER_LINKS:
            link = self.geometry.root.find(f"link[@name='{name}']")
            if link is None:
                raise ValueError(f'Missing gripper CAD link: {name}')
            parts = link.findall('collision')
            if not parts:
                raise ValueError(f'Missing gripper collision mesh: {name}')
            for part in parts:
                mesh_record = part.find('geometry/mesh')
                if mesh_record is None:
                    raise ValueError(f'Gripper CAD must be a mesh: {name}')
                path = Path(mesh_record.get('filename'))
                if not path.is_absolute():
                    path = self.geometry.urdf.parent/path
                mesh = trimesh.load(path, force='mesh')
                mesh.apply_scale(np.fromstring(mesh_record.get('scale', '1 1 1'), sep=' '))
                origin = np.eye(4)
                item = part.find('origin')
                if item is not None:
                    origin[:3, 3] = np.fromstring(item.get('xyz', '0 0 0'), sep=' ')
                    origin[:3, :3] = Rotation.from_euler('xyz', np.fromstring(item.get('rpy', '0 0 0'), sep=' ')).as_matrix()
                mesh.apply_transform(self.transform @ np.linalg.inv(frames[self.geometry.tool]) @ frames[name] @ origin)
                meshes.append(mesh)
        mesh = trimesh.util.concatenate(meshes)
        self.surface, _ = trimesh.sample.sample_surface(mesh, surface_count, seed=0)
        self.surface = np.asarray(self.surface, dtype=float)
        self.few = self.surface[::3]
        target = np.asarray(target_points, dtype=np.float32)
        if target.ndim != 2 or target.shape[1] != 3 or len(target) < 4 or not np.isfinite(target).all():
            raise ValueError('Gripper checks require the shared finite XYZ object cloud')
        try:
            self.target_hull = ConvexHull(target).equations
        except QhullError as exc:
            raise ValueError('Selected target depth cannot form a 3D hull') from exc
        scene = observed_obstacles(frame, target)
        local = scene[np.linalg.norm(scene-target.mean(0), axis=1) < .30]
        self.scene_tree = cKDTree(local) if len(local) else None
        self.transit_tree = cKDTree(scene) if len(scene) else None
        self.scene_points = scene
        self.target_points = target

    def record(self):
        return dict(policy=POLICY, ok=True, reasons=[], model_sha256=self.model_sha256,
                    aperture_m=self.context['aperture_m'], surface_samples=len(self.surface),
                    scene_margin_m=SCENE_MARGIN_M, target_exclusion_m=TARGET_EXCLUSION_M,
                    target_penetration_m=TARGET_PENETRATION_M,
                    target_points=len(self.target_points), target_points_sha256=points_sha256(self.target_points),
                    scope='actual_planned_trajectory', fixed_offset_checks=False,
                    transit_margin_m=TRANSIT_MARGIN_M,
                    closing_sweep_checked=False, non_gripper_curobo_checks_preserved=True)

    def check_pose(self, pose):
        pose = rigid_transform(pose).astype(float)
        result = self.record()
        clearance = nearest_clearance(self.scene_tree, transformed_points(self.surface, pose))
        result['grasp_clearance_m'] = clearance
        if clearance is not None and clearance <= SCENE_MARGIN_M:
            result['reasons'].append('scene: open gripper is within 5 mm of an observed obstacle')
        if penetrates_target(transformed_points(self.few, pose), self.target_hull):
            result['reasons'].append('target: open gripper penetrates the observed target hull by more than 2 mm')
        result['ok'] = not result['reasons']
        return result

    def check_poses(self, poses):
        """[2026-12-08 speed change] Same result as [self.check_pose(p) for p in poses], faster.

        Backup of the original file: robot_stack/backups/grasp-speed-20261208/orig/gripper_collision.py
        - The per-pose transforms and the target-hull test are computed exactly as in check_pose.
        - The only change: the per-pose KD-tree queries become ONE query over all poses' gripper surface
          points, split across CPU cores (workers=-1). Per-point nearest distances do not depend on batching
          or threading, so every clearance, reason and ok flag is identical to check_pose.
        - record() does not depend on the pose (it hashes the same target points on every call), so it is
          built once and deep-copied instead of being recomputed for every pose.
        """
        import copy
        poses = [rigid_transform(pose).astype(float) for pose in poses]
        if not poses:
            return []
        base = self.record()
        if self.scene_tree is not None:
            surfaces = np.concatenate([transformed_points(self.surface, pose) for pose in poses])
            distances = self.scene_tree.query(surfaces, k=1, workers=-1)[0].reshape(len(poses), len(self.surface))
            clearances = [float(row.min()) for row in distances]
        else:
            clearances = [None]*len(poses)
        results = []
        for pose, clearance in zip(poses, clearances):
            result = copy.deepcopy(base)
            result['grasp_clearance_m'] = clearance
            if clearance is not None and clearance <= SCENE_MARGIN_M:
                result['reasons'].append('scene: open gripper is within 5 mm of an observed obstacle')
            if penetrates_target(transformed_points(self.few, pose), self.target_hull):
                result['reasons'].append('target: open gripper penetrates the observed target hull by more than 2 mm')
            result['ok'] = not result['reasons']
            results.append(result)
        return results

    def check_plan(self, plan):
        result = self.record()
        if plan.get('model_sha256') != self.model_sha256:
            raise ValueError('Gripper check and trajectory use different physical models')
        phases = plan.get('phases', {})
        if 'approach' not in phases or any(name not in ('approach', 'grasp', 'lift') for name in phases):
            raise ValueError('Gripper check requires named approach/grasp/lift trajectories')
        stop = plan.get('planned_stop_after', list(phases)[-1])
        expected = ['approach', 'grasp', 'lift'][:['approach', 'grasp', 'lift'].index(stop)+1]
        if list(phases) != expected:
            raise ValueError('Gripper check phases differ from the requested motion')
        result['checked_phases'] = {}
        tool_to_grasp = np.linalg.inv(self.transform)
        for name, phase in phases.items():
            q = np.asarray(phase.get('position', []), dtype=float)
            names = phase.get('joint_names')
            if q.ndim != 2 or q.shape[1] != 6 or len(q) < 2 or not np.isfinite(q).all():
                raise ValueError(f'Gripper check requires a valid {name} trajectory')
            # Transit follows the reference's 20 samples. The grasp phase uses
            # every planned sample, including its actual final FK pose.
            indices = np.linspace(0, len(q)-1, TRANSIT_SAMPLES+1)[1:] if name == 'approach' else np.arange(len(q))
            margin = TRANSIT_MARGIN_M if name == 'approach' else SCENE_MARGIN_M
            tree = self.transit_tree if name == 'approach' else self.scene_tree
            clearances, penetration_samples = [], []
            for index in indices:
                lo, hi = int(np.floor(index)), int(np.ceil(index))
                joints = q[lo]+(index-lo)*(q[hi]-q[lo])
                frames = self.geometry.transforms(joints, names)
                gripper = frames[self.geometry.tool] @ tool_to_grasp
                surface = self.surface if name == 'grasp' and index == len(q)-1 else self.few
                points = transformed_points(surface, gripper)
                clearances.append(nearest_clearance(tree, points))
                if penetrates_target(transformed_points(self.few, gripper), self.target_hull):
                    penetration_samples.append(float(index))
            checked = dict(samples=len(clearances), margin_m=margin, clearances_m=clearances,
                           target_penetration_samples=penetration_samples)
            result['checked_phases'][name] = checked
            if any(gap is not None and gap <= margin for gap in clearances):
                result['reasons'].append(f'{name}: open gripper is within {margin*1000:g} mm of an observed obstacle on the planned trajectory')
            if penetration_samples:
                result['reasons'].append(f'{name}: open gripper penetrates the shared target hull by more than 2 mm on the planned trajectory')
        result['ok'] = not result['reasons']
        return result
