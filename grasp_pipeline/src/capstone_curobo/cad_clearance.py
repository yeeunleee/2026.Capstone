"""Conservative CAD separation proofs and gripper geometry for PiPER motion checks."""
from __future__ import annotations

import itertools
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


ROUNDING_MARGIN_M = 2e-6
GRIPPER_APERTURE_TOLERANCE_M = .002
# Previously approved for the installed PiPER tray and folded-arm geometry.
PARK_PAIR_EXCLUSIONS = frozenset({('link2', 'basket_back'), ('link1', 'link5')})


def checked_collision_columns(keys, exclusions):
    return [index for index, (_, first, second, _) in enumerate(keys)
            if (first, second) not in exclusions and (second, first) not in exclusions]


def configure_gripper_geometry(gate, aperture_m):
    """Use encoder opening and cover the executor's allowed width variation."""
    if type(aperture_m) not in (int, float) or not np.isfinite(aperture_m) or not 0 <= aperture_m <= .08:
        raise ValueError('Gripper opening is outside the CAD model range')
    for joint in gate.joints:
        name = joint.get('name')
        if name in ('gripper_joint1', 'gripper_joint2'):
            sign = -1 if name.endswith('1') else 1
            origin = joint.find('origin')
            xyz = np.fromstring(origin.get('xyz'), sep=' ')
            xyz[1] = sign * aperture_m / 2
            origin.set('xyz', ' '.join(map(str, xyz)))
    for link in ('gripper_link1', 'gripper_link2'):
        for sphere in gate.spheres[link]:
            sphere['radius'] += GRIPPER_APERTURE_TOLERANCE_M / 2


def collision_mesh_paths(urdf):
    urdf = Path(urdf)
    root = ET.parse(urdf).getroot()
    return {(urdf.parent / mesh.get('filename')).resolve()
            for mesh in root.findall('./link/collision/geometry/mesh')}



def separation_lower_bound(first, second, required, *, iterations=128):
    """Find a separating projection that bounds CAD distance from below.

    Support points approach the closest convex-combination difference. Only a
    certified projection bound can accept clearance: incomplete convergence
    retains the original rejection instead of accepting uncertain geometry.
    """
    first, second = np.asarray(first, float), np.asarray(second, float)
    if (first.ndim != 2 or second.ndim != 2 or first.shape[1:] != (3,) or second.shape[1:] != (3,)
            or not len(first) or not len(second) or not np.isfinite(first).all()
            or not np.isfinite(second).all() or not np.isfinite(required) or required < 0):
        raise ValueError('CAD separation requires finite vertices and clearance')
    point = first.mean(0)-second.mean(0)
    best = 0.
    for _ in range(iterations):
        upper = float(np.linalg.norm(point))
        if upper <= required+ROUNDING_MARGIN_M:
            break
        normal = point/upper
        a, b = first @ normal, second @ normal
        support = first[int(np.argmin(a))]-second[int(np.argmax(b))]
        best = max(best, float(support @ normal)-ROUNDING_MARGIN_M)
        if best >= required:
            break
        delta = support-point
        squared = float(delta @ delta)
        if squared < 1e-20:
            break
        step = float(np.clip(-float(point @ delta)/squared, 0., 1.))
        if step < 1e-14:
            break
        point += step*delta
    return best


class CadClearanceRefiner:
    """Refine a flagged pair only when CAD proves the same margin is met."""

    def __init__(self, kin):
        self.kin = kin
        self.urdf = Path(kin['urdf_path'])
        self.links = {link.get('name'): link for link in ET.parse(self.urdf).getroot().findall('link')}
        self.vertices = {}
        self.checked_pairs = 0
        self.proven_clear_pairs = 0

    def local_vertices(self, name):
        if name in self.vertices:
            return self.vertices[name]
        link = self.links.get(name)
        if link is None:
            return None
        parts = []
        for collision in link.findall('collision'):
            geometry = collision.find('geometry')
            if geometry is None:
                return None
            mesh, box = geometry.find('mesh'), geometry.find('box')
            if mesh is not None:
                import trimesh
                from scipy.spatial import ConvexHull, QhullError
                path = Path(mesh.get('filename'))
                if not path.is_absolute():
                    path = self.urdf.parent/path
                vertices = np.asarray(trimesh.load(path, force='mesh').vertices, float)
                vertices = vertices*np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
                vertices = np.unique(vertices, axis=0)
                try:
                    vertices = vertices[ConvexHull(vertices).vertices]
                except QhullError:
                    pass  # Original vertices still give valid support projections.
            elif box is not None:
                half = np.fromstring(box.get('size'), sep=' ')/2
                vertices = np.asarray(list(itertools.product((-1., 1.), repeat=3)))*half
            else:
                return None  # Unsupported geometry retains the sphere rejection.
            origin = collision.find('origin')
            if origin is not None:
                from scipy.spatial.transform import Rotation
                rotation = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
                vertices = vertices @ rotation.T+np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
            parts.append(vertices)
        if not parts:
            return None
        result = np.vstack(parts)
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite CAD vertices for '+name)
        self.vertices[name] = result
        return result

    def padding(self, name):
        # Preserve the physical model's camera/mount and finger inflation.
        extra = .003 if name in ('d435_body', 'd435_mount') else 0.
        if name in ('gripper_link1', 'gripper_link2'):
            extra += .001
        return extra

    def refine(self, gaps, keys, frames, boxes, to_tray, required):
        if frames is None:
            return
        transformed = {}
        box_vertices = {}
        buffers = self.kin.get('self_collision_buffer', {})

        def world(name, row):
            key = (name, int(row))
            if key not in transformed:
                vertices = self.local_vertices(name)
                if vertices is None or name not in frames:
                    return None
                t = frames[name][row]
                transformed[key] = vertices @ t[:3, :3].T+t[:3, 3]
            return transformed[key]

        for row, column in np.argwhere(gaps < required):
            kind, name, other, _ = keys[column]
            first = world(name, row)
            if first is None:
                continue
            margin = self.padding(name)
            if kind == 'self':
                second = world(other, row)
                if second is None:
                    continue
                margin += self.padding(other)+float(buffers.get(name, 0.))+float(buffers.get(other, 0.))
            else:
                box = boxes[other]
                if other not in box_vertices:
                    half = np.asarray(box['dims'])/2
                    box_vertices[other] = (np.asarray(list(itertools.product((-1., 1.), repeat=3)))*half
                                           +np.asarray(box['center']))
                second = box_vertices[other]
                if other.startswith('basket_'):
                    first = first @ to_tray
                margin += float(box['margin_m'])
            self.checked_pairs += 1
            bound = separation_lower_bound(first, second, required+margin)-margin
            if bound >= required:
                gaps[row, column] = max(gaps[row, column], bound)
                self.proven_clear_pairs += 1
