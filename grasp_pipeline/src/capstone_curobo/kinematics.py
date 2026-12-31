"""Named PiPER URDF forward kinematics, independent of devices and CUDA."""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


class UrdfPiperModel:
    """base_link -> link6 FK; limits may be shifted to model-angle space."""

    def __init__(self, path: Path, *, base_link='base_link', effector_link='link6'):
        root = ET.parse(path).getroot()
        by_child = {joint.find('child').get('link'): joint for joint in root.findall('joint')}
        chain = []
        current = effector_link
        while current != base_link:
            if current not in by_child or len(chain) > len(by_child):
                raise ValueError(f'No URDF chain from {base_link} to {effector_link}')
            joint = by_child[current]
            chain.append(joint)
            current = joint.find('parent').get('link')
        self.chain = list(reversed(chain))
        self.joint_names = [f'joint{i}' for i in range(1, 7)]
        moving = {joint.get('name'): joint for joint in self.chain if joint.get('type') != 'fixed'}
        if set(moving) != set(self.joint_names):
            raise ValueError('PiPER flange chain must contain exactly joint1..joint6')
        self.limits = np.array([[float(moving[name].find('limit').get(key))
                                for key in ('lower', 'upper')] for name in self.joint_names])

    def validate_q(self, q) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        if (q.shape != (6,) or not np.isfinite(q).all()
                or np.any(q < self.limits[:, 0]-1e-7) or np.any(q > self.limits[:, 1]+1e-7)):
            raise ValueError('Joint vector violates PiPER URDF model limits')
        return q

    def fk(self, q) -> np.ndarray:
        values = dict(zip(self.joint_names, self.validate_q(q)))
        transform = np.eye(4)
        for joint in self.chain:
            origin = joint.find('origin')
            local = np.eye(4)
            if origin is not None:
                local[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                local[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
            if joint.get('type') != 'fixed':
                if joint.get('type') not in ('revolute', 'continuous'):
                    raise ValueError('PiPER arm FK supports revolute joints')
                axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                axis /= np.linalg.norm(axis)
                motion = np.eye(4)
                motion[:3, :3] = Rotation.from_rotvec(axis*values[joint.get('name')]).as_matrix()
                local = local @ motion
            transform = transform @ local
        return transform
