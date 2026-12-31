"""Conservative offline scene clearance gate. Never authorizes hardware execution.

Uses the displayed placement as an UNVERIFIED hypothesis, not a measurement.
Explicit user exclusions apply only to this environment clearance gate.
"""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
MARGINS = {'basket': .01, 'scout': .03, 'ground': .05}
ENVIRONMENT_EXCLUDED_LINKS = ('base_link', 'link1')


def obstacle_margin(name):
    if name.startswith('basket_'):
        return MARGINS['basket']
    if name == 'scout_cad_envelope':
        return MARGINS['scout']
    if name == 'ground':
        return MARGINS['ground']
    raise ValueError('Unknown obstacle margin: '+name)


def inflated_dims(box):
    return (np.asarray(box['dims']) + 2*box['margin_m']).tolist()


def box_clearance(points, radii, center, dims):
    delta = np.abs(points - center) - np.asarray(dims)/2
    signed = np.linalg.norm(np.maximum(delta, 0), axis=1) + np.minimum(np.max(delta, axis=1), 0)
    return signed-radii


class ClearanceGate:
    def __init__(self, model, root=ROOT):
        root = Path(root)
        scene_path = root/'assembly/scene.json'
        scout_path = root/'assembly/scout-mini/scout-model.json'
        s = json.loads(scene_path.read_text()); scout = json.loads(scout_path.read_text())
        self.source_hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (scene_path, scout_path)}
        self.root = root
        kin = yaml.safe_load(Path(model).read_text())['robot_cfg']['kinematics']
        self.kin = kin
        self.environment_collision_links = [name for name in kin['collision_link_names']
                                            if name not in ENVIRONMENT_EXCLUDED_LINKS]
        self.joints = list(ET.parse(kin['urdf_path']).getroot().findall('joint'))
        self.spheres = kin['collision_spheres']
        self.boxes = []
        base = np.asarray(s['display_mount_adjustment']['translation_m'], dtype=float)
        lift = s['display_basket_support']['lift_m']
        t = s['display_basket_support']['floor_thickness_m']
        d = s['basket']['derived_m']
        xi, yi = d['basket_inner_x_bounds'], d['basket_inner_y_bounds']
        xo, yo = d['basket_outer_x_bounds'], d['basket_outer_y_bounds']
        h = s['basket']['raw_cm']['boundary_height']/100
        def add(name, lo, hi):
            lo, hi = np.asarray(lo), np.asarray(hi)
            if not np.isfinite([lo, hi]).all() or np.any(hi <= lo):
                raise ValueError('Invalid collision geometry: '+name)
            self.boxes.append({'name': name, 'center': ((lo+hi)/2-base).tolist(), 'dims': (hi-lo).tolist(), 'margin_m': obstacle_margin(name)})
        add('basket_floor', [xo[0],yo[0],lift-t], [xo[1],yo[1],lift])
        add('basket_front', [xi[1],yo[0],lift], [xo[1],yo[1],lift+h])
        add('basket_back', [xo[0],yo[0],lift], [xi[0],yo[1],lift+h])
        add('basket_left', [xi[0],yi[1],lift], [xi[1],yo[1],lift+h])
        add('basket_right', [xi[0],yo[0],lift], [xi[1],yi[0],lift+h])
        bounds = np.asarray(scout['bounds_m']); body = np.asarray(scout['body_bounds_m'])
        place = scout['placement']
        offset = np.array([place['front_bumper_x_in_piper_frame_m']-body[1,0],
                           place['lateral_offset_m'], place['floor_z_in_piper_frame_m']-bounds[0,2]])
        # Full CAD envelope: conservative, including empty spaces between wheels/rails.
        add('scout_cad_envelope', bounds[0]+offset, bounds[1]+offset)
        ground = place['floor_z_in_piper_frame_m']
        add('ground', [-2,-2,ground-2], [2,2,ground])

    def transforms(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError('Clearance requires six finite model-space joints')
        values = dict(zip([f'joint{i}' for i in range(1,7)], q))
        values.update(self.kin.get('lock_joints') or {})
        frames = {self.kin['base_link']: np.eye(4)}
        # Work in arm base coordinates; ignore the URDF's world-to-base anchor.
        pending = [j for j in self.joints if j.find('child').get('link') != self.kin['base_link']]
        while pending:
            progressed = False
            for j in pending[:]:
                parent, child = j.find('parent').get('link'), j.find('child').get('link')
                if parent not in frames:
                    continue
                o = j.find('origin'); tf = np.eye(4)
                if o is not None:
                    tf[:3,3] = np.fromstring(o.get('xyz','0 0 0'), sep=' ')
                    tf[:3,:3] = Rotation.from_euler('xyz', np.fromstring(o.get('rpy','0 0 0'), sep=' ')).as_matrix()
                typ = j.get('type'); motion = np.eye(4)
                if typ != 'fixed':
                    if j.get('name') not in values:
                        raise ValueError('Unknown moving joint: '+j.get('name'))
                    a = j.find('axis'); axis = np.fromstring(a.get('xyz') if a is not None else '1 0 0', sep=' ')
                    axis /= np.linalg.norm(axis); v = float(values[j.get('name')])
                    if typ in ('revolute','continuous'):
                        motion[:3,:3] = Rotation.from_rotvec(axis*v).as_matrix()
                    elif typ == 'prismatic':
                        motion[:3,3] = axis*v
                    else:
                        raise ValueError('Unsupported joint type: '+typ)
                frames[child] = frames[parent]@tf@motion
                pending.remove(j); progressed = True
            if not progressed:
                raise ValueError('Unresolved robot kinematic tree')
        return frames

    def assess(self, q):
        frames = self.transforms(q); violations=[]; minimum=float('inf')
        for link in self.environment_collision_links:
            spheres = self.spheres[link]
            points = np.asarray([x['center'] for x in spheres]); radii=np.asarray([x['radius'] for x in spheres])
            tf=frames[link]; points=points@tf[:3,:3].T+tf[:3,3]
            for box in self.boxes:
                distance=float(np.min(box_clearance(points,radii,box['center'],box['dims'])))
                minimum=min(minimum,distance)
                if distance < box['margin_m']:
                    violations.append({'link':link,'obstacle':box['name'],'clearance_m':distance,'required_clearance_m':box['margin_m']})
        violations.sort(key=lambda x:x['clearance_m'])
        return {'required_clearance_by_category_m':dict(MARGINS),'minimum_clearance_m':minimum,
                'passed':not violations,'violations':violations,
                'contact_exclusions':list(ENVIRONMENT_EXCLUDED_LINKS),
                'exclusion_scope':'User-requested environment gate only; self-collision model unchanged',
                'geometry_verified':False,'execution_authorized':False,
                'source_hashes':self.source_hashes,
                'scope':'CAD collision spheres vs basket, conservative Scout envelope and ground; sampled offline gate'}

    def require(self, q, label):
        result=self.assess(q)
        if not result['passed']:
            v=result['violations'][0]
            raise ValueError(f"Clearance blocked ({label}, required {v['required_clearance_m']*100:g} cm): {v['link']} / {v['obstacle']} = {v['clearance_m']*100:.2f} cm. Mount contacts and unverified placement need review; no execution.")
        return result

    def require_path(self, positions):
        q=np.asarray(positions,dtype=float)
        for i,p in enumerate(q):
            self.require(p,f'path sample {i}')
        # This is deliberately NOT a continuous/hardware safety certificate.
        for relative,digest in self.source_hashes.items():
            if hashlib.sha256((self.root/relative).read_bytes()).hexdigest()!=digest:
                raise ValueError('Assembly changed during planning; recalculate')
        return {'required_clearance_by_category_m':dict(MARGINS),'checked_samples':len(q),
                'contact_exclusions':list(ENVIRONMENT_EXCLUDED_LINKS),
                'continuous_collision_certified':False,'geometry_verified':False,
                'execution_authorized':False,'source_hashes':self.source_hashes}
