"""Continuous CAD finger hull sweep against points, robot spheres and floor.

This checks the measured scene only; it does not certify occluded space as free.
No devices are opened here. Target contact must be supplied separately from
obstacles; a target is never removed using the size of the swept volume.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from .frames import DepthFrame


FINGERS = ('gripper_link1', 'gripper_link2')


def filter_transient_target_noise(points, target, frame, history, planes):
    """Identify at most three isolated, target-adjacent, temporally absent points.

    Missing depth is not evidence of free space. Earlier frames must observe
    a surface behind each probe, while the robot and selected target stay still.
    """
    keep = np.ones(len(points), bool)
    report = dict(ignored_points=0, max_ignored_points=3, usable_history_frames=0,
                  ignored_xyz_m=[], method='isolated target-adjacent temporal free-space evidence')
    usable = []
    now = frame.meta.get('host_monotonic_s')
    q = np.asarray(frame.meta.get('q_capture', []), float)
    serial = frame.meta.get('camera_serial')
    if (now is None or not np.isfinite(now) or q.shape != (6,) or not np.isfinite(q).all() or not serial or
            frame.meta.get('robot_stationary') is not True or not planes):
        report['note'] = 'No stationary history or observed support-plane evidence; no points ignored'
        return keep, report
    sample = target[::max(1, len(target)//150)]
    seen = set()
    for old in history:
        stamp = old.meta.get('host_monotonic_s')
        oq = np.asarray(old.meta.get('q_capture', []), float)
        if (stamp is None or stamp in seen or not .001 < now-stamp <= 3.
                or old.meta.get('camera_serial') != serial
                or old.meta.get('robot_stationary') is not True
                or old.meta.get('world_frame') != frame.meta['world_frame']
                or oq.shape != (6,) or not np.isfinite(oq).all()
                or np.max(np.abs(oq-q)) > .003):
            continue
        cloud, _ = old.points()
        if not len(cloud) or np.mean(cKDTree(cloud).query(sample)[0] <= .005) < .8:
            continue
        seen.add(stamp)
        usable.append(old)
    report['usable_history_frames'] = len(usable)
    if len(usable) < 2:
        report['note'] = 'Need two earlier consistent frames; no points ignored'
        return keep, report
    near = cKDTree(target).query(points)[0] <= .015
    above_support = np.zeros(len(points), bool)
    for plane in planes:
        normal = np.asarray(plane['normal'], float)
        height = points @ normal+float(plane['offset'])
        above_support |= (height > .02) & (height <= .25)
    candidates = np.flatnonzero(near & above_support)
    tree = cKDTree(np.vstack((points, target)))
    ignored = []
    for i in candidates:
        if len(tree.query_ball_point(points[i], .005)) != 1:
            continue
        absent = 0
        for old in usable:
            xyz = (points[i]-old.T_world_depth[:3, 3]) @ old.T_world_depth[:3, :3]
            if xyz[2] <= 0:
                continue
            k = old.intrinsics
            u = int(np.rint(xyz[0]/xyz[2]*k[0, 0]+k[0, 2]))
            v = int(np.rint(xyz[1]/xyz[2]*k[1, 1]+k[1, 2]))
            h, w = old.depth_m.shape
            if not (1 <= u < w-1 and 1 <= v < h-1):
                continue
            patch = old.depth_m[v-1:v+2, u-1:u+2]
            valid = patch[(patch >= .15) & (patch <= 1.5)]
            if (len(valid) >= 5 and patch[1, 1] > xyz[2]+.015
                    and np.all(valid > xyz[2]+.015)):
                absent += 1
        if absent >= 2:
            ignored.append(int(i))
    if len(ignored) <= 3:
        keep[ignored] = False
        report.update(ignored_points=len(ignored), ignored_xyz_m=points[ignored].tolist())
    else:
        report['note'] = 'More than three candidate points; no points ignored'
    return keep, report


def check_plan_closing_sweep(config, plan, frame, target_mask, *, noise_tolerant=False,
                             support_planes=()):
    """Check the executor's full closing command at the reached grasp pose.

    Contact is allowed only for the independently selected native-depth mask.
    All other observed points remain obstacles, including points in the same
    image bounding box. Missing inputs keep previews available but block closing.
    """
    report = dict(ok=False, reasons=[], target_contact_source='selected native-depth mask',
                  unobserved_space_certified=False)
    try:
        frame.validate()
        target_mask = np.asarray(target_mask)
        if target_mask.dtype != bool or target_mask.shape != frame.depth_m.shape:
            raise ValueError('Closing sweep requires a native-depth bool target mask')
        if frame.meta['world_frame'] not in ('base_link', 'base_link_inspection', 'synthetic_base'):
            raise ValueError('Closing sweep requires a robot-base observation')
        target, _ = frame.points(target_mask)
        if len(target) < 100:
            raise ValueError('Closing sweep requires at least 100 observed target points')
        context = plan.get('physical_model') or {}
        if context.get('aperture_m') is None or context.get('floor_z_m') is None:
            raise ValueError('Closing sweep requires physical aperture and floor height')
        aperture, floor_z = float(context['aperture_m']), float(context['floor_z_m'])
        if not np.isfinite(aperture) or not 0 < aperture <= .08 or not np.isfinite(floor_z):
            raise ValueError('Invalid physical aperture or floor height for closing sweep')
        phase = plan.get('phases', {}).get('grasp', {})
        names = [f'joint{i}' for i in range(1, 7)]
        q = np.asarray(phase.get('position', []), dtype=float)
        if (phase.get('joint_names') != names or q.ndim != 2 or q.shape[1] != 6
                or len(q) < 2 or not np.isfinite(q).all()):
            raise ValueError('Closing sweep requires a finite named grasp trajectory')
        # No bounding-box or swept-volume exclusion, and no extra robot mask:
        # retain every non-target observation in addition to model self checks.
        obstacles, _ = frame.points(~target_mask)
        if not len(obstacles):
            raise ValueError('Closing sweep has no observed non-target scene points')
        report.update(q_grasp_rad=q[-1].tolist(), joint_names=names,
                      model_sha256=plan.get('model_sha256'),
                      target_pixels=int(target_mask.sum()), target_observed_points=len(target))
        if noise_tolerant:
            history = []
            for path in frame.meta.get('closing_history_files', []):
                try:
                    history.append(DepthFrame.load(path))
                except (OSError, ValueError):
                    pass
            keep, noise = filter_transient_target_noise(obstacles, target, frame, history, support_planes)
            strict = check_sweep(config, q[-1], aperture, 0., obstacles, floor_z=floor_z)
            protected = np.abs(obstacles[:, 2]-floor_z) <= .012
            for plane in support_planes:
                height = obstacles @ np.asarray(plane['normal'])+float(plane['offset'])
                protected |= np.abs(height) <= .012
            margins = np.where(protected, .01, .005)
            result = check_sweep(config, q[-1], aperture, 0., obstacles[keep], floor_z=floor_z,
                                 margin_m=.005, floor_margin_m=.01, obstacle_margins_m=margins[keep])
            report.update(policy='noise-tolerant', strict_result=strict, noise_filter=noise)
            report['protected_support_points'] = int(protected.sum())
        else:
            result = check_sweep(config, q[-1], aperture, 0., obstacles, floor_z=floor_z)
            report['policy'] = 'strict'
        report.update(result)
    except (ValueError, OSError, ImportError) as exc:
        report.update(ok=False, reasons=[f'Closing sweep check unavailable: {exc}'])
    return report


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


def sphere_hull_clearance(centers, radii, hull):
    """Signed clearance to a closed convex hull, without an optional R-tree."""
    import trimesh
    centers = np.asarray(centers, float).reshape(-1, 3)
    distance = np.empty(len(centers))
    normals = hull.face_normals
    offsets = np.einsum('ij,ij->i', normals, hull.triangles_center)
    for index in range(0, len(centers), 128):
        points = centers[index:index+128]
        _, unsigned, _ = trimesh.proximity.closest_point_naive(hull, points)
        inside = np.max(points @ normals.T-offsets, axis=1) <= 1e-10
        distance[index:index+len(points)] = np.where(inside, -unsigned, unsigned)
    return distance-np.asarray(radii)


def check_sweep(config, q, start_width, end_width, obstacles, *, floor_z,
                margin_m=.01, floor_margin_m=None, obstacle_margins_m=None):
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
    floor_margin_m = margin_m if floor_margin_m is None else floor_margin_m
    if not np.isfinite(floor_z) or not 0 <= floor_margin_m <= .03:
        raise ValueError('Invalid floor height or margin')
    margins = (np.full(len(obstacles), margin_m) if obstacle_margins_m is None
               else np.asarray(obstacle_margins_m, float))
    if margins.shape != (len(obstacles),) or not np.isfinite(margins).all() or np.any((margins < 0) | (margins > .03)):
        raise ValueError('Invalid per-point obstacle margins')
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
        # The fingers translate without rotating during closing. The convex
        # hull of both endpoint CAD meshes contains the entire continuous sweep,
        # including every intermediate aperture. AABB corners need not belong
        # to that sweep and must not determine collision or floor clearance.
        hull = trimesh.convex.convex_hull(v)
        distance = sphere_box_clearance(points, np.zeros(len(points)), low, high)
        near = distance <= margins
        distance[near] = sphere_hull_clearance(points[near], np.zeros(int(near.sum())), hull)
        count = int(np.count_nonzero(distance <= margins))
        min_z = float((v @ flange[:3, :3].T + flange[:3, 3])[:, 2].min())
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
            possible = sphere_box_clearance(c, r, low, high) <= .002
            if possible.any():
                clearance = float(sphere_hull_clearance(c[possible], r[possible], hull).min())
                if clearance <= .002:
                    contacts[link] = clearance
        if count:
            reasons.append(f'{name}: {count} observed obstacle points near sweep')
        if min_z-floor_z <= floor_margin_m:
            reasons.append(f'{name}: floor clearance too small')
        if contacts:
            reasons.append(f'{name}: potential self collision {contacts}')
        reports.append(dict(link=name, bounds_in_flange_m=[low.tolist(), high.tolist()],
            sweep_hull_vertices_in_flange_m=hull.vertices.tolist(), sweep_hull_faces=hull.faces.tolist(),
            obstacle_points=count, minimum_observed_clearance_lower_bound_m=float(distance.min()) if len(distance) else None,
            floor_clearance_m=min_z-floor_z, self_collisions=contacts))
    return dict(ok=not reasons, reasons=reasons, method='continuous conservative CAD finger convex-hull sweep',
        start_width_m=start_width, end_width_m=end_width, margin_m=margin_m, floor_margin_m=floor_margin_m,
        observed_points=len(points), fingers=reports, unobserved_space_certified=False)
