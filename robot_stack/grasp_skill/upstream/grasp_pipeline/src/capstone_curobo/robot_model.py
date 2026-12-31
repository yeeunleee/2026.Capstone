"""Prepare an offline PiPER CAD model; physical calibration is a separate gate."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def prepare_piper(source: Path, out: Path, *, aperture: float = .07) -> Path:
    """Flatten the supplied static xacro and resolve meshes, without ROS or devices."""
    out.mkdir(parents=True, exist_ok=True)
    arm = source/'piper'/'urdf'/'piper_description.urdf'
    gripper = source/'piper'/'urdf'/'piper_with_gripper_description.xacro'
    root = ET.parse(arm).getroot()
    for child in ET.parse(gripper).getroot():
        if child.tag.startswith('{'):
            if child.tag.endswith('include'):
                continue
            raise ValueError(f'Unexpected xacro expression: {child.tag}')
        root.append(copy.deepcopy(child))
    # This offline model uses a fixed open gripper. Resolve the original mimic
    # values into URDF transforms before cuRobo loads the six arm joints.
    if not 0 < aperture <= .08:
        raise ValueError('PiPER aperture must be in (0, 0.08] m')
    from scipy.spatial.transform import Rotation
    import numpy as np
    for joint in root.findall('joint'):
        values = {'gripper': aperture, 'gripper_joint1': aperture/2, 'gripper_joint2': -aperture/2}
        if joint.get('name') not in values:
            continue
        origin = joint.find('origin')
        rotation = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
        xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
        axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
        xyz += rotation @ axis * values[joint.get('name')]
        origin.set('xyz', ' '.join(f'{v:.12g}' for v in xyz))
        joint.set('type', 'fixed')
        for tag in ('axis', 'limit', 'mimic'):
            for element in joint.findall(tag):
                joint.remove(element)
    prefix = 'package://agx_arm_description/agx_arm_urdf/'
    # The existing asset bundle contains collision STL files, not DAE visuals.
    # Render the same collision geometry when the optional visual file is absent.
    for link in root.findall('link'):
        collision = link.find('collision')
        for visual in list(link.findall('visual')):
            mesh = visual.find('geometry/mesh')
            if mesh is not None:
                uri = mesh.get('filename', '')
                if uri.startswith(prefix) and not (source/uri[len(prefix):]).is_file():
                    if collision is None:
                        raise ValueError(f'Missing visual and collision geometry for {link.get("name")}')
                    replacement = copy.deepcopy(collision)
                    replacement.tag = 'visual'
                    link.remove(visual)
                    link.append(replacement)
    for mesh in root.iter('mesh'):
        name = mesh.get('filename', '')
        if not name.startswith(prefix):
            raise ValueError(f'Unexpected mesh URI {name}')
        target = (source/name[len(prefix):]).resolve()
        if not target.is_file():
            raise FileNotFoundError(target)
        mesh.set('filename', str(target))
    path = out/'piper_nominal.urdf'
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding='utf-8', xml_declaration=True)
    metadata = {'urdf_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'source': str(source.resolve()), 'nominal_aperture_m': aperture,
                'tool_frame': 'gripper_base', 'camera_geometry_included': False,
                'physical_geometry_verified': False, 'dynamics_verified': False,
                'execution_authorized': False,
                'reason': 'CAD-only preview; camera mount, TCP and GraspGenX gripper alignment require measurement'}
    (out/'model_status.json').write_text(json.dumps(metadata, indent=2))
    return path


def build_piper(source: Path, out: Path, reuse_spheres: Path | None = None) -> Path:
    import yaml
    from curobo.robot_builder import RobotBuilder
    urdf = prepare_piper(source, out)
    path = out/'piper_nominal.yml'
    if reuse_spheres:
        data = yaml.safe_load(reuse_spheres.read_text())
        data = data.get('robot_cfg', data)
        if not data['kinematics'].get('collision_spheres'):
            raise ValueError('No fitted spheres in the supplied model')
        if Path(data['kinematics']['asset_root_path']).resolve() != source.resolve():
            raise ValueError('Sphere reuse requires the same source CAD asset directory')
    else:
        builder = RobotBuilder(str(urdf.resolve()), str(source.resolve()), tool_frames=['gripper_base'])
        builder.fit_collision_spheres(compute_metrics=True)
        # build() excludes only neighbours; compute_collision_matrix() also
        # ignores pairs colliding at the default pose, even without pruning.
        builder.save(builder.build(), str(path.resolve()), include_cspace=False)
        data = yaml.safe_load(path.read_text())
    kin = data['kinematics']
    kin['base_link'] = 'base_link'
    kin['urdf_path'] = str(urdf.resolve())
    kin['lock_joints'] = None
    kin['grasp_contact_link_names'] = ['gripper_link1', 'gripper_link2']
    kin['self_collision_ignore'] = structural_collision_ignores(urdf)
    # These two arm pairs are also excluded by AgileX's SRDF. Keep every
    # other non-neighbour pair checked; do not import broad gripper exclusions.
    reference = Path(__file__).resolve().parents[2]/'models/reference/piper_description.srdf'
    raw = reference.read_bytes()
    if hashlib.sha256(raw).hexdigest() != '03fd9c9fac3adcba2229df6617974f682bd9fde114f0c3eeeda92fa6afa65cb2':
        raise ValueError('Manufacturer collision reference checksum mismatch')
    official = {(x.get('link1'), x.get('link2')): x.get('reason')
                for x in ET.fromstring(raw).findall('disable_collisions')}
    for a, b in (('base_link', 'link2'), ('link3', 'link5')):
        if official.get((a, b)) != 'Never':
            raise ValueError('Expected manufacturer arm-pair exclusion is missing')
        for first, second in ((a, b), (b, a)):
            if second not in kin['self_collision_ignore'][first]:
                kin['self_collision_ignore'][first].append(second)
    coverage = cover_cad_triangles(urdf, kin['collision_spheres'])
    (out/'sphere_coverage.json').write_text(json.dumps(coverage, indent=2))
    kin['cspace'] = {'joint_names': [f'joint{i}' for i in range(1, 7)],
        'default_joint_position': [0., 1.2, -1.2, 0., .6, 0.],
        'cspace_distance_weight': [1.]*6, 'null_space_weight': [1.]*6,
        'max_acceleration': 1.0, 'max_jerk': 10.0, 'velocity_scale': .1}
    data['load_dynamics'] = False
    path.write_text(yaml.safe_dump({'robot_cfg': data}, sort_keys=False))
    status_path = out/'model_status.json'
    status = json.loads(status_path.read_text())
    status.update(config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  nominal_cad_surface_covered=True, collision_spheres=sum(len(s) for s in kin['collision_spheres'].values()),
                  gripper_model='fixed open at 70 mm; no gripper actuation modeled',
                  manufacturer_arm_exclusions=[['base_link', 'link2'], ['link3', 'link5']],
                  manufacturer_reference_commit='ac41fcbcdda598f01b51cf6175ed9a24d0dacadc')
    status_path.write_text(json.dumps(status, indent=2))
    return path


def cover_cad_triangles(urdf: Path, spheres: dict) -> dict:
    """Enclose every CAD surface triangle in at least one convex sphere.

    Corrects undercoverage of fitted spheres, including thin flange meshes.
    This verifies the nominal CAD surface, not physical dimensions or payloads.
    """
    import numpy as np
    import trimesh
    from scipy.spatial.transform import Rotation
    report = {}
    for link in ET.parse(urdf).getroot().findall('link'):
        name = link.get('name')
        collision = link.find('collision')
        if collision is None:
            continue
        mesh = trimesh.load(collision.find('geometry/mesh').get('filename'), force='mesh')
        origin = collision.find('origin')
        transform = np.eye(4)
        if origin is not None:
            transform[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
            transform[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
        mesh.apply_transform(transform)
        values = np.asarray([s['center']+[s['radius']] for s in spheres[name]], dtype=float)
        if np.min(mesh.extents) < .012:
            center = mesh.bounds.mean(0)
            values = np.array([[*center, np.linalg.norm(mesh.vertices-center, axis=1).max()+.0005]])
        # Bound protrusion of seeds. Long source triangles are subdivided so a
        # small uncovered patch does not inflate a sphere across an entire link.
        values[:, 3] = np.minimum(values[:, 3], max(float(mesh.extents.min())*.55, .006))
        vertices, faces = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=.008, max_iter=14)
        triangles = vertices[faces]
        missing = []
        for start in range(0, len(triangles), 4096):
            chunk = triangles[start:start+4096]
            distances = np.linalg.norm(chunk[:, :, None, :]-values[None, None, :, :3], axis=-1).max(1)
            missing.append(chunk[np.all(distances > values[None, :, 3], axis=1)])
        missing = np.concatenate(missing)
        supplement_count = 0
        if len(missing):
            cells, groups = np.unique(np.floor(missing.mean(1)/.015).astype(int), axis=0, return_inverse=True)
            centers = (cells+.5)*.015
            radii = np.zeros(len(cells))
            np.maximum.at(radii, groups, np.linalg.norm(missing-centers[groups, None, :], axis=-1).max(1)+.0005)
            supplement_count = len(cells)
            values = np.vstack((values, np.column_stack((centers, radii))))
        uncovered = 0
        for start in range(0, len(triangles), 4096):
            distances = np.linalg.norm(triangles[start:start+4096, :, None, :]-values[None, None, :, :3], axis=-1).max(1)
            uncovered += int(np.all(distances > values[None, :, 3]+1e-8, axis=1).sum())
        if uncovered:
            raise ValueError(f'{name}: {uncovered} CAD triangles remain uncovered')
        spheres[name] = [{'center': row[:3].tolist(), 'radius': float(row[3])} for row in values]
        report[name] = {'triangles': len(triangles), 'spheres': len(values),
                        'uncovered_surface_triangles': uncovered,
                        'supplemental_spheres': supplement_count}
    return report


def structural_collision_ignores(urdf: Path) -> dict:
    """Ignore rigidly joined parts and the two assemblies sharing one joint.

    No pose-based or statistical exclusions: unrelated links remain checked.
    """
    root = ET.parse(urdf).getroot()
    links = [link.get('name') for link in root.findall('link')]
    groups = {name: name for name in links}
    joints = [(j.find('parent').get('link'), j.find('child').get('link'), j.get('type'))
              for j in root.findall('joint')]
    for parent, child, kind in joints:
        if kind == 'fixed':
            old, new = groups[child], groups[parent]
            groups = {name: new if group == old else group for name, group in groups.items()}
    neighbours = {frozenset((groups[a], groups[b])) for a, b, _ in joints}
    return {a: [b for b in links if a != b and
                (groups[a] == groups[b] or frozenset((groups[a], groups[b])) in neighbours)]
            for a in links}


class RobotGeometry:
    """Reusable GPU FK for native-depth robot removal and offline review."""
    def __init__(self, robot_config: str):
        from curobo.kinematics import Kinematics, KinematicsCfg
        self.model = Kinematics(KinematicsCfg.from_robot_yaml_file(robot_config))

    def state(self, q, joint_names):
        import numpy as np
        import torch
        from curobo.types import JointState
        q = np.asarray(q, dtype=np.float32)
        if q.shape != (len(joint_names),) or not np.isfinite(q).all():
            raise ValueError('A finite named joint state is required')
        state = JointState.from_position(torch.as_tensor(q, device='cuda').reshape(1, -1), joint_names=joint_names)
        return self.model.compute_kinematics(state.reorder(self.model.joint_names))

    def observation_mask(self, frame):
        from .frames import robot_mask
        if frame.meta['world_frame'] not in ('base_link', 'base_link_inspection', 'synthetic_base'):
            raise ValueError('Robot masking requires depth transformed into the robot base')
        q = frame.meta.get('q_capture')
        if q is None:
            raise ValueError('Robot masking requires joints recorded at capture time')
        state = self.state(q, [f'joint{i}' for i in range(1, 7)])
        spheres = state.robot_spheres.detach().cpu().numpy().reshape(-1, 4)
        return robot_mask(frame, spheres)
