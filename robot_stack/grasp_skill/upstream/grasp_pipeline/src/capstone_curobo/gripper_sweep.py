"""Conservative CAD finger sweep against observed points, robot spheres and floor.

This checks the measured scene only; it does not certify occluded space as free.
No devices are opened here. Target contact must be supplied separately from
obstacles; a target is never removed using the size of the swept volume.
"""
from pathlib import Path
import itertools
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


FINGERS = ('gripper_link1', 'gripper_link2')


def link_transforms(urdf, q, aperture):
    q = np.asarray(q, float)
    if q.shape != (6,) or not np.isfinite(q).all() or not 0 <= aperture <= .08:
        raise ValueError('Invalid joints or gripper aperture')
    robot = ET.parse(urdf).getroot()
    transforms = {'base_link': np.eye(4)}
    pending = [j for j in robot.findall('joint') if j.find('child').get('link') != 'base_link']
    while pending:
        progress = False
        for j in pending[:]:
            parent = j.find('parent').get('link')
            if parent not in transforms:
                continue
            name = j.get('name'); origin = j.find('origin')
            t = np.eye(4)
            if origin is not None:
                t[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
                t[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
            if name in ('gripper_joint1', 'gripper_joint2'):
                t[1, 3] = (-1 if name.endswith('1') else 1)*aperture/2
            if j.get('type') in ('revolute', 'continuous'):
                if name not in [f'joint{i}' for i in range(1, 7)]:
                    raise ValueError('Unexpected actuated joint '+name)
                axis = np.fromstring(j.find('axis').get('xyz'), sep=' ')
                r = np.eye(4); r[:3, :3] = Rotation.from_rotvec(axis*q[int(name[-1])-1]).as_matrix()
                t = t @ r
            elif j.get('type') != 'fixed':
                raise ValueError('Expected a six-joint arm with fixed-aperture URDF')
            transforms[j.find('child').get('link')] = transforms[parent] @ t
            pending.remove(j); progress = True
        if not progress:
            raise ValueError('URDF is not connected to base_link')
    return transforms


def sphere_box_clearance(centers, radii, low, high):
    centers = np.asarray(centers, float).reshape(-1, 3)
    outside = np.maximum(np.maximum(low-centers, centers-high), 0.)
    return np.linalg.norm(outside, axis=1)-np.asarray(radii)


def check_sweep(config, q, start_width, end_width, obstacles, *, floor_z,
                margin_m=.01):
    import trimesh
    import yaml
    config = Path(config)
    kin = yaml.safe_load(config.read_text())['robot_cfg']['kinematics']
    urdf = Path(kin['urdf_path']); robot = ET.parse(urdf).getroot()
    start = link_transforms(urdf, q, start_width)
    end = link_transforms(urdf, q, end_width)
    flange = start['flange_link']; inv = np.linalg.inv(flange)
    obstacles = np.asarray(obstacles, float).reshape(-1, 3)
    if not np.isfinite(obstacles).all() or not 0 <= margin_m <= .03:
        raise ValueError('Invalid obstacle points or margin')
    points = obstacles @ inv[:3, :3].T + inv[:3, 3]
    reports = []; reasons = []
    for name in FINGERS:
        vertices = []
        for part in robot.find(f"link[@name='{name}']").findall('collision'):
            mesh = part.find('geometry/mesh')
            if mesh is None:
                raise ValueError('Finger collision must be a mesh')
            v = trimesh.load(mesh.get('filename'), force='mesh').vertices.copy()
            v *= np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
            origin = part.find('origin')
            if origin is not None:
                r = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
                v = v @ r.T + np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
            for state in (start, end):
                t = inv @ state[name]
                vertices.append(v @ t[:3, :3].T + t[:3, 3])
        v = np.vstack(vertices); low, high = v.min(0), v.max(0)
        distance = sphere_box_clearance(points, np.zeros(len(points)), low, high)
        count = int(np.count_nonzero(distance <= margin_m))
        corners = np.asarray(list(itertools.product(*zip(low, high))))
        min_z = float((corners @ flange[:3, :3].T + flange[:3, 3])[:, 2].min())
        contacts = {}
        # The fingers slide in the gripper housing and meet each other at zero.
        # Camera, mount and all non-wrist arm links remain checked.
        for link, spheres in kin['collision_spheres'].items():
            if link in (*FINGERS, 'gripper_base', 'gripper_link', 'flange_link', 'link6'):
                continue
            if not spheres:
                continue
            t = inv @ start[link]
            c = np.array([s['center'] for s in spheres]) @ t[:3, :3].T + t[:3, 3]
            r = np.array([s['radius'] for s in spheres])
            clearance = float(sphere_box_clearance(c, r, low, high).min())
            if clearance <= .002:
                contacts[link] = clearance
        if count:
            reasons.append(f'{name}: {count} observed obstacle points near sweep')
        if min_z-floor_z <= margin_m:
            reasons.append(f'{name}: floor clearance too small')
        if contacts:
            reasons.append(f'{name}: potential self collision {contacts}')
        reports.append(dict(link=name, bounds_in_flange_m=[low.tolist(), high.tolist()],
            obstacle_points=count, minimum_observed_clearance_m=float(distance.min()) if len(distance) else None,
            floor_clearance_m=min_z-floor_z, self_collisions=contacts))
    return dict(ok=not reasons, reasons=reasons, method='continuous conservative CAD finger bounding-box sweep',
        start_width_m=start_width, end_width_m=end_width, margin_m=margin_m,
        observed_points=len(points), fingers=reports, unobserved_space_certified=False)
