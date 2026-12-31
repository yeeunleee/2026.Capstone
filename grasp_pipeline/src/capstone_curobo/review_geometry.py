"""CPU geometry inspection for saved runs, independent of CUDA and hardware."""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml


class ReviewGeometry:
    def __init__(self, model_path: Path):
        self.path = Path(model_path)
        self.kin = yaml.safe_load(self.path.read_text())['robot_cfg']['kinematics']
        self.urdf = Path(self.kin['urdf_path'])
        self.root = ET.parse(self.urdf).getroot()
        self.joints = list(self.root.findall('joint'))
        self.joint_names = list(self.kin['cspace']['joint_names'])
        self.tool = self.kin['tool_frames'][0]
        lookup = {joint.get('name'): joint for joint in self.joints}
        self.limits = np.array([[float(lookup[name].find('limit').get(key))
                                for key in ('lower', 'upper')] for name in self.joint_names])

    def transforms(self, q, joint_names=None) -> dict[str, np.ndarray]:
        q = np.asarray(q, dtype=float)
        names = self.joint_names if joint_names is None else list(joint_names)
        if q.shape != (len(names),) or not np.isfinite(q).all():
            raise ValueError('Review FK requires finite named joint angles')
        values = dict(zip(names, q))
        values.update(self.kin.get('lock_joints') or {})
        frames = {self.kin['base_link']: np.eye(4)}
        pending = [joint for joint in self.joints
                   if joint.find('child').get('link') != self.kin['base_link']]
        while pending:
            progressed = False
            for joint in pending[:]:
                parent, child = joint.find('parent').get('link'), joint.find('child').get('link')
                if parent not in frames:
                    continue
                transform = np.eye(4)
                origin = joint.find('origin')
                if origin is not None:
                    transform[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                    transform[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
                motion = np.eye(4)
                kind = joint.get('type')
                if kind != 'fixed':
                    axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                    axis /= np.linalg.norm(axis)
                    value = values[joint.get('name')]
                    if kind in ('revolute', 'continuous'):
                        motion[:3, :3] = Rotation.from_rotvec(axis*value).as_matrix()
                    elif kind == 'prismatic':
                        motion[:3, 3] = axis*value
                    else:
                        raise ValueError(f'Unsupported joint type {kind}')
                frames[child] = frames[parent] @ transform @ motion
                pending.remove(joint)
                progressed = True
            if not progressed:
                raise ValueError('Unresolved review kinematic tree')
        return frames

    def spheres(self, frames) -> tuple[np.ndarray, np.ndarray, list[str]]:
        positions, radii, links = [], [], []
        buffer = float(self.kin.get('collision_sphere_buffer') or 0.)
        for link in self.kin['collision_link_names']:
            entries = self.kin['collision_spheres'].get(link, [])
            if not entries or link not in frames:
                continue
            values = np.array([entry['center']+[entry['radius']] for entry in entries])
            positions.extend(values[:, :3] @ frames[link][:3, :3].T + frames[link][:3, 3])
            radii.extend(values[:, 3]+buffer)
            links.extend([link]*len(values))
        return np.asarray(positions), np.asarray(radii), links

    def inspect(self, q, *, joint_names=None, floor_z=None) -> dict:
        """Report sphere geometry; solver feasibility remains authoritative."""
        frames = self.transforms(q, joint_names)
        centers, radii, links = self.spheres(frames)
        labels = np.asarray(links)
        ignore = self.kin.get('self_collision_ignore') or {}
        buffers = self.kin.get('self_collision_buffer') or {}
        pairs = []
        ordered_links = list(dict.fromkeys(links))
        for i, a in enumerate(ordered_links):
            ia = np.flatnonzero(labels == a)
            for b in ordered_links[i+1:]:
                if b in ignore.get(a, []) or a in ignore.get(b, []):
                    continue
                ib = np.flatnonzero(labels == b)
                gaps = (np.linalg.norm(centers[ia, None]-centers[None, ib], axis=-1)
                        - radii[ia, None] - radii[None, ib]
                        - float(buffers.get(a, 0.)) - float(buffers.get(b, 0.)))
                row, col = np.unravel_index(np.argmin(gaps), gaps.shape)
                gap = float(gaps[row, col])
                pairs.append(dict(a=a, b=b, gap_m=gap, sphere_indices=[int(ia[row]), int(ib[col])]))
        pairs.sort(key=lambda pair: pair['gap_m'])
        floor = []
        if floor_z is not None:
            gaps = centers[:, 2]-radii-float(floor_z)
            for i in np.argsort(gaps)[:8]:
                if gaps[i] < 0:
                    floor.append(dict(link=links[i], gap_m=float(gaps[i]), sphere_index=int(i)))
        by_name = dict(zip(joint_names or self.joint_names, q))
        ordered_q = np.array([by_name[name] for name in self.joint_names])
        margin = np.minimum(ordered_q-self.limits[:, 0], self.limits[:, 1]-ordered_q)
        return dict(frames=frames, centers=centers, radii=radii, links=links,
                    nearest_pairs=pairs[:8], floor_violations=floor,
                    joint_margin_rad=margin, q_rad=ordered_q)


def gripper_segments(pose: np.ndarray) -> np.ndarray:
    """Schematic GraspGenX hand; calibrated target TCP is drawn separately."""
    segments = np.array([
        [[-.035, 0., .075], [-.035, 0., .13]],
        [[.035, 0., .075], [.035, 0., .13]],
        [[-.035, 0., .075], [.035, 0., .075]],
        [[0., 0., .075], [0., 0., 0.]],
        [[0., 0., -.08], [0., 0., 0.]],
    ])
    return segments @ pose[:3, :3].T + pose[:3, 3]
