"""One persisted model selection for grasping, parking and offline navigation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import os
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[2]


def active_profile(root=ROOT, name=None):
    root = Path(root)
    record = json.loads((root/'config/robot_profiles.json').read_text())
    name = name or record['active']
    profile = dict(record['profiles'][name], name=name)
    for key in ('robot', 'setup', 'handeye_file', 'mobile_config', 'park_robot', 'park_setup', 'navigation_robot'):
        profile[key] = (root/profile[key]).resolve()
    return profile


def execution_settings(root=ROOT):
    profile = active_profile(root)
    settings = {'robot_profile': profile['name']}
    if profile['fk_backend'] == 'urdf':
        source = (Path(root)/profile['fk_urdf']).resolve()
        if hashlib.sha256(source.read_bytes()).hexdigest() != profile['fk_urdf_sha256']:
            raise ValueError('Selected PiPER URDF changed')
        robot = ET.parse(source).getroot()
        settings.update(kinematic_urdf_sha256=profile['fk_urdf_sha256'], model_limits_rad=[
            [float(robot.find(f"joint[@name='joint{i}']/limit").get(k)) for k in ('lower', 'upper')]
            for i in range(1, 7)])
    return settings


def select_profile(name, root=ROOT):
    """Switch only defaults and the browser scene. Never touches robot hardware."""
    root = Path(root)
    profile = active_profile(root, name)
    for key in ('robot', 'setup', 'handeye_file', 'mobile_config', 'park_robot', 'park_setup', 'navigation_robot'):
        if not profile[key].is_file():
            raise ValueError(f'Missing profile asset: {profile[key]}')
    from .physical import model_context
    context = model_context(profile['robot'])
    if context is None:
        raise ValueError('Profile requires a hash-bound physical model')
    # Keep the assembled scene's measured basket/base placement and mesh buffers.
    # Only arm kinematics and optical calibration depend on this selection.
    scene_path = root.parent/'robot_stack/arm_default/assembly/scene.json'
    scene = json.loads(scene_path.read_text())
    if name == 'mdh':
        baseline = root/'config/assembly_scene_mdh.json'
        scene = json.loads(baseline.read_text())
    else:
        import yaml
        from .calibration import load_handeye
        kin = yaml.safe_load(profile['robot'].read_text())['robot_cfg']['kinematics']
        urdf = Path(kin['urdf_path'])
        joints = {j.get('name'): j for j in ET.parse(urdf).getroot().findall('joint')}
        def nums(element, key, default):
            return list(map(float, (element.get(key, default) if element is not None else default).split()))
        for entry in scene['joints']:
            joint = joints.get(entry['name'])
            if joint is None:
                continue
            entry.update(type=joint.get('type'), parent=joint.find('parent').get('link'),
                         child=joint.find('child').get('link'),
                         xyz=nums(joint.find('origin'), 'xyz', '0 0 0'),
                         rpy=nums(joint.find('origin'), 'rpy', '0 0 0'),
                         axis=nums(joint.find('axis'), 'xyz', '0 0 1'))
        h = load_handeye(profile['handeye_file'])
        setup = json.loads(profile['setup'].read_text())
        scene.update(T_flange_color_optical=h['T_E_C'], joint_offsets_rad=setup['joint_offsets']['offsets_rad'],
                     handeye_verified=h.get('verified', False), handeye_accepted=context['handeye_verified'],
                     robot_profile=name, fk_backend='urdf', joint_offsets_note='Official old URDF; zero additional offsets',
                     handeye_source=str(profile['handeye_file']))
        sources = scene['source_files']
        # Remove superseded robot/calibration inputs; retain mesh and placement inputs.
        for key in list(sources):
            if key.endswith(('.urdf', '.yml')) or '/calibration/' in key:
                del sources[key]
        for p in (urdf, profile['robot'], profile['setup'], profile['handeye_file'], Path(context['fk_urdf_path'])):
            sources[str(p.relative_to(root.parent))] = dict(
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(), mtime_ns=p.stat().st_mtime_ns)
    scene_path.write_text(json.dumps(scene, ensure_ascii=False, allow_nan=False)+'\n')
    collision_path = scene_path.with_name('collision-model.json')
    if name == 'mdh':
        collision = json.loads((root/'config/assembly_collision_mdh.json').read_text())
    else:
        collision = json.loads(collision_path.read_text())
        spheres = {link: kin['collision_spheres'][link] for link in kin['collision_link_names']
                   if link not in collision['environment_excluded_links']}
        collision.update(spheres=spheres, joint_offsets_rad=scene['joint_offsets_rad'],
                         robot_profile=name)
        collision['source_hashes'] = {str(profile['robot']): hashlib.sha256(profile['robot'].read_bytes()).hexdigest(),
                                    str(urdf): hashlib.sha256(urdf.read_bytes()).hexdigest(),
                                    str(scene_path): hashlib.sha256(scene_path.read_bytes()).hexdigest()}
    collision_path.write_text(json.dumps(collision, ensure_ascii=False, allow_nan=False)+'\n')
    record_path = root/'config/robot_profiles.json'
    record = json.loads(record_path.read_text())
    record['active'] = name
    temp = record_path.with_suffix('.tmp')
    temp.write_text(json.dumps(record, indent=2)+'\n')
    os.replace(temp, record_path)
    return {key: str(value) if isinstance(value, Path) else value for key, value in profile.items()}
