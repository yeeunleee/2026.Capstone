"""Reproducible physical setup model; building it never opens hardware."""
from __future__ import annotations
import hashlib
import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from .frames import rigid_transform


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def joint_offsets(setup: dict) -> np.ndarray:
    """Encoder-to-model joint offsets (rad): q_model = q_encoder + offset."""
    values = np.asarray(setup.get('joint_offsets', {}).get('offsets_rad', [0.]*6), dtype=float)
    if values.shape != (6,) or not np.isfinite(values).all() or np.max(np.abs(values)) > .2:
        raise ValueError('joint_offsets.offsets_rad must be six finite values within 0.2 rad')
    return values


def encoder_limits(setup: dict) -> np.ndarray | None:
    record = setup.get('execution_joint_limits', {})
    if not record:
        return None
    bounds = np.asarray(record.get('encoder_limits_rad'), dtype=float)
    if (bounds.shape != (6, 2) or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] >= bounds[:, 1]) or np.any(np.abs(bounds) > 2*np.pi)):
        raise ValueError('execution_joint_limits requires six finite encoder bounds')
    return bounds


def build_physical(root: Path, *, setup_path: Path | None = None,
                   handeye_path: Path | None = None, out: Path | None = None) -> Path:
    import trimesh
    import yaml
    from .robot_model import prepare_piper, structural_collision_ignores, cover_cad_triangles
    from .calibration import load_handeye, check_handeye_offsets, flange_model
    root = root.resolve()
    setup_path = (setup_path or root/'calibration/physical_setup.json').resolve()
    setup = json.loads(setup_path.read_text())
    hardware = root/'assets/hardware/d435_mount'
    geometry = json.loads((hardware/'geometry.json').read_text())
    old = root.parent/'rgbd_capture'
    handeye_path = (handeye_path or old/'calibration/handeye.json').resolve()
    h = load_handeye(handeye_path)
    check_handeye_offsets(h, setup)
    if h.get('fk_backend') == 'urdf':
        flange_model(h, old/'models/piper_mdh.json')
    confirmation = setup.get('wrist_camera_geometry', {}).get(
        'handeye_mounting_confirmation', geometry['camera']['handeye_mounting_confirmation'])
    if not confirmation['same_mounting_as_calibration_confirmed'] or confirmation['handeye_sha256'] != digest(handeye_path):
        raise ValueError('Mounting confirmation does not match this hand-eye file')
    # Factory extrinsics from this same serial number. No camera is opened.
    snapshot = old/'runs/live-view-20261105-160219/native.npz'
    with np.load(snapshot, allow_pickle=False) as data:
        meta = json.loads(str(data['meta']))
    if meta['camera_serial'] != h['camera_serial']:
        raise ValueError('Camera factory extrinsics serial mismatch')
    # Collision geometry from the mechanical CAD registration (cad_handeye/):
    # mount bolted to the gripper housing, D435 on the 20 deg plate. This is
    # independent of hand-eye, which absorbed the joint-3 zero error.
    cad = hardware/'cad_handeye'
    frames = json.loads((cad/'T_link6_camera.json').read_text())['frames']
    T_flange_camlink = np.asarray(frames[0]['matrix'], dtype=float)   # flange_link == link6
    T_camlink_body = np.eye(4); T_camlink_body[:3, 3] = [-.00822, -.0175, 0.]
    T_flange_body = T_flange_camlink @ T_camlink_body
    T_flange_mount = np.eye(4)                                       # mesh already in link6
    body_mesh, mount_mesh = cad/'d435_body_box_m.stl', cad/'mount_in_link6_m.stl'
    out = (out or root/'models/physical').resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = old/'models/piper_visual'
    aperture = float(setup['gripper']['requested_max_opening_m'])
    urdf = prepare_piper(source, out, aperture=aperture)
    tree = ET.parse(urdf); robot = tree.getroot()
    kinematic_source = setup.get('arm_kinematics')
    if kinematic_source:
        source_urdf = (setup_path.parent/kinematic_source['urdf_path']).resolve()
        if digest(source_urdf) != kinematic_source['sha256']:
            raise ValueError('Arm kinematics source changed')
        official = ET.parse(source_urdf).getroot()
        # Retain existing local-link CAD meshes, gripper and wrist attachments.
        # Arm origin/axis/limits come verbatim from the pinned official OLD URDF.
        for name in [f'joint{i}' for i in range(1, 7)]:
            target = robot.find(f"joint[@name='{name}']")
            original = official.find(f"joint[@name='{name}']")
            if target is None or original is None:
                raise ValueError(f'Missing arm joint: {name}')
            for tag in ('parent', 'child'):
                if target.find(tag).attrib != original.find(tag).attrib:
                    raise ValueError(f'Incompatible link frames for {name}')
            for tag in ('origin', 'axis', 'limit'):
                element = target.find(tag)
                if element is not None:
                    target.remove(element)
                target.append(copy.deepcopy(original.find(tag)))
    def link(name, transform, mesh=None):
        item = ET.SubElement(robot, 'link', name=name)
        if mesh:
            for tag in ('visual', 'collision'):
                part = ET.SubElement(item, tag)
                ET.SubElement(ET.SubElement(part, 'geometry'), 'mesh', filename=str(mesh.resolve()))
        j = ET.SubElement(robot, 'joint', name=name+'_joint', type='fixed')
        ET.SubElement(j, 'parent', link='flange_link'); ET.SubElement(j, 'child', link=name)
        ET.SubElement(j, 'origin', xyz=' '.join(map(str, transform[:3, 3])),
                      rpy=' '.join(map(str, Rotation.from_matrix(transform[:3, :3]).as_euler('xyz'))))
    # Planning runs in model (true-angle) space; firmware limits apply to
    # encoder values, so model-space limits are encoder limits + offset.
    offsets = joint_offsets(setup)
    execution_limits = encoder_limits(setup)
    for joint in robot.findall('joint'):
        name = joint.get('name', '')
        limit = joint.find('limit')
        if limit is not None and name in [f'joint{i}' for i in range(1, 7)]:
            k = int(name[-1]) - 1
            lo, hi = float(limit.get('lower')), float(limit.get('upper'))
            if execution_limits is not None:
                lo, hi = max(lo, execution_limits[k, 0]), min(hi, execution_limits[k, 1])
                if lo >= hi:
                    raise ValueError(f'No shared planning/execution range for {name}')
            limit.set('lower', repr(lo + offsets[k]))
            limit.set('upper', repr(hi + offsets[k]))
    link('grasp_tcp', rigid_transform(setup['tcp']['T_flange_tcp']))
    link('d435_body', T_flange_body, body_mesh)
    link('d435_mount', T_flange_mount, mount_mesh)
    ET.indent(robot); tree.write(urdf, encoding='utf-8', xml_declaration=True)
    data = yaml.safe_load((root/'models/piper_nominal.yml').read_text())
    kin = data['robot_cfg']['kinematics']
    kin.update(urdf_path=str(urdf.resolve()), tool_frames=['grasp_tcp'])
    for name in ('d435_body', 'd435_mount'):
        mesh = trimesh.load(body_mesh if name == 'd435_body' else mount_mesh, force='mesh')
        kin['collision_spheres'][name] = [{'center': mesh.centroid.tolist(), 'radius': .006}]
        kin['collision_link_names'].append(name)
        kin['mesh_link_names'].append(name)
        kin['self_collision_buffer'][name] = 0.
    kin['self_collision_ignore'] = structural_collision_ignores(urdf)
    for a, b in (('base_link', 'link2'), ('link3', 'link5')):
        for first, second in ((a, b), (b, a)):
            if second not in kin['self_collision_ignore'][first]:
                kin['self_collision_ignore'][first].append(second)
    coverage = cover_cad_triangles(urdf, kin['collision_spheres'])
    # Additional margin for nominal camera/mount placement, not a claim
    # that calibration or loose cables are verified.
    for name in ('d435_body', 'd435_mount'):
        for sphere in kin['collision_spheres'][name]:
            sphere['radius'] += .003
    # Planner limits must leave cuRobo a feasible horizon (0.02/0.3/2 made
    # every plan fail). Execution speed is enforced afterwards by retime().
    kin['cspace']['velocity_scale'] = .2
    kin['cspace']['max_acceleration'] = 2.
    kin['cspace']['max_jerk'] = 50.
    config = out/'piper_physical.yml'
    config.write_text(yaml.safe_dump(data, sort_keys=False))
    # Preserve CAD fingertip alignment from the nominal descriptor, then
    # express the new 115 mm TCP. TCP is not the GraspGenX base or fingertip.
    T_graspbase_gripper = rigid_transform(json.loads((root/'models/graspbase_to_cad_preview.json').read_text()))
    T_gripper_flange = np.eye(4); T_gripper_flange[2, 3] = -.0045
    transform = T_graspbase_gripper @ T_gripper_flange @ rigid_transform(setup['tcp']['T_flange_tcp'])
    (out/'graspbase_to_tcp.json').write_text(json.dumps(transform.tolist(), indent=2)+'\n')
    setup['applied_to_motion_planner'] = True
    setup['planning_model'] = str(config.relative_to(root)) if config.is_relative_to(root) else str(config)
    setup['gripper']['collision_model_opening_m'] = aperture
    setup['gripper']['model_update_required'] = False
    setup['wrist_camera_geometry']['applied_to_motion_planner'] = True
    setup['wrist_camera_geometry']['placement_method'] = 'cad_handeye: mount bolted to gripper housing (CAD registration) + D435 box on 20 deg plate; not measured'
    setup_path.write_text(json.dumps(setup, indent=2)+'\n')
    gates = setup.get('execution_gates', {})
    report = dict(tool_frame='grasp_tcp', aperture_m=aperture,
        floor_z_m=setup['support']['plane_z_m'], T_flange_body=T_flange_body.tolist(),
        T_flange_mount=T_flange_mount.tolist(), camera_geometry_included=True,
        cable_geometry_included=gates.get('cable_geometry_included') is True,
        physical_geometry_verified=gates.get('physical_geometry_verified') is True,
        tcp_verified=setup['tcp']['independently_verified'] is True,
        support_verified=setup['support']['independently_verified'] is True,
        handeye_verified=handeye_accepted(setup, handeye_path), execution_authorized=False,
        handeye_independently_verified=h.get('verified') is True,
        handeye_acceptance=setup.get('handeye_acceptance', {}),
        grasp_alignment_verified=gates.get('grasp_alignment_verified') is True,
        grasp_generator_nominal_aperture_m=.07,
        joint_offsets_rad=offsets.tolist(),
        execution_joint_limits_rad=None if execution_limits is None else execution_limits.tolist(),
        reason='Collision geometry from mechanical CAD registration (cad_handeye); perception uses handeye.json with joint offsets',
        config_sha256=digest(config), urdf_sha256=digest(urdf), handeye_sha256=digest(handeye_path),
        T_graspbase_tool=transform.tolist(), sources={
            str(setup_path.resolve()): digest(setup_path), str(handeye_path.resolve()): digest(handeye_path),
            str(mount_mesh): digest(mount_mesh), str(body_mesh): digest(body_mesh),
            str(cad/'T_link6_camera.json'): digest(cad/'T_link6_camera.json'),
            str(snapshot.resolve()): digest(snapshot)})
    report['fk_backend'] = h.get('fk_backend', 'mdh')
    if kinematic_source:
        report['arm_kinematics'] = kinematic_source
        report['sources'][str(source_urdf)] = digest(source_urdf)
        report['planning_urdf_path'] = str(urdf.resolve())
    if report['fk_backend'] == 'urdf':
        for field in ('fk_urdf_path', 'fk_urdf_sha256', 'fk_base_link', 'fk_effector_link'):
            if field in h:
                report[field] = h[field]
        report['sources'][h['fk_urdf_path']] = digest(h['fk_urdf_path'])
    (out/'physical_model.json').write_text(json.dumps(report, indent=2)+'\n')
    status = json.loads((out/'model_status.json').read_text())
    status.update(report); (out/'model_status.json').write_text(json.dumps(status, indent=2)+'\n')
    (out/'sphere_coverage.json').write_text(json.dumps(coverage, indent=2)+'\n')
    return config


def handeye_accepted(setup: dict, handeye_path) -> bool:
    """True when handeye.json says verified, or the user accepted this exact file."""
    h = json.loads(Path(handeye_path).read_text())
    if h.get('verified') is True:
        return True
    acceptance = setup.get('handeye_acceptance', {})
    return acceptance.get('accepted') is True and acceptance.get('handeye_sha256') == digest(handeye_path)


def model_context(config: Path):
    """Bind physical settings to the exact URDF/config/assets used for planning."""
    import yaml
    path = config.parent/'physical_model.json'
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    kin = yaml.safe_load(config.read_text())['robot_cfg']['kinematics']
    if digest(config) != record['config_sha256'] or digest(kin['urdf_path']) != record['urdf_sha256']:
        raise ValueError('Physical model changed; rebuild it')
    for source, expected in record['sources'].items():
        if digest(source) != expected:
            raise ValueError(f'Physical input changed: {source}; rebuild model')
    return record
