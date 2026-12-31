"""Pinned MDH/URDF hand-eye transforms with explicit joint-zero offsets."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from .frames import import_snapshot, rigid_transform


def load_handeye(path: Path) -> dict:
    """Read legacy T_E_C or the supplied URDF T_link6_cam schema."""
    path = Path(path)
    h = json.loads(path.read_text())
    if 'T_link6_cam' in h:
        if 'T_E_C' in h and not np.array_equal(h['T_E_C'], h['T_link6_cam']):
            raise ValueError('T_E_C and T_link6_cam disagree')
        if h.get('camera_serial', h['camera']['serial']) != h['camera']['serial']:
            raise ValueError('Hand-eye camera serial fields disagree')
        h.update(T_E_C=h['T_link6_cam'], camera_serial=h['camera']['serial'], fk_backend='urdf')
        h.setdefault('camera_frame', 'color_optical')
        h.setdefault('effector_frame', 'link6')
        h.setdefault('units', 'm_rad')
        if h['effector_frame'] != 'link6':
            raise ValueError('T_link6_cam requires the link6 effector frame')
        urdf = Path(h['fk_urdf_path'])
        h['fk_urdf_path'] = str((path.parent/urdf).resolve() if not urdf.is_absolute() else urdf.resolve())
    return h


def check_handeye_offsets(handeye: dict, setup: dict) -> None:
    """Never use a fitted URDF transform with different joint-zero offsets."""
    if 'urdf_joint_offset_deg' in handeye:
        from .physical import joint_offsets
        values = np.asarray(handeye['urdf_joint_offset_deg'], dtype=float)
        if (values.shape != (6,) or not np.isfinite(values).all()
                or not np.allclose(np.deg2rad(values), joint_offsets(setup), atol=1e-10)):
            raise ValueError('Hand-eye urdf_joint_offset_deg differs from the selected physical setup')


def flange_model(record: dict, legacy_path: Path):
    """Construct the exact pinned flange FK used when fitting this hand-eye."""
    if record.get('fk_backend', 'mdh') == 'urdf':
        from .kinematics import UrdfPiperModel
        path = Path(record['fk_urdf_path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != record['fk_urdf_sha256']:
            raise ValueError('Hand-eye FK URDF changed; use the calibrated URDF')
        return UrdfPiperModel(path, base_link=record.get('fk_base_link', 'base_link'),
                              effector_link=record.get('fk_effector_link', 'link6'))
    if record.get('fk_backend', 'mdh') != 'mdh':
        raise ValueError('Unknown hand-eye FK backend')
    source = legacy_path.parent.parent/'src'
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from capstone_grasp.geometry import PiperModel
    return PiperModel(legacy_path)


def import_in_base(snapshot: Path, handeye: Path, model_path: Path, setup: dict | None = None):
    with np.load(snapshot, allow_pickle=False) as data:
        meta = json.loads(str(data['meta']))
    h = load_handeye(handeye)
    fk_path = Path(h['fk_urdf_path']) if h.get('fk_backend') == 'urdf' else model_path
    digest = hashlib.sha256(fk_path.read_bytes()).hexdigest()
    expected = h.get('fk_urdf_sha256') if h.get('fk_backend') == 'urdf' else h.get('model_sha256')
    if expected != digest or h.get('camera_serial') != meta.get('camera_serial'):
        raise ValueError('Hand-eye robot model or camera serial mismatch')
    if h.get('camera_frame') != 'color_optical' or h.get('units') != 'm_rad':
        raise ValueError('Hand-eye must map metric color optical frame into the flange frame')
    if h.get('synthetic', False) and not meta.get('synthetic', False):
        raise ValueError('Synthetic calibration cannot transform real observations')
    from .physical import joint_offsets
    check_handeye_offsets(h, setup or {})
    offsets = joint_offsets(setup or {})
    model = flange_model(h, model_path)
    q_encoder = model.validate_q(meta.get('q_capture'))
    # FK in model space: shift the encoder limits with the offsets.
    model.limits = model.limits + offsets[:, None]
    q = q_encoder + offsets
    t = model.fk(q) @ rigid_transform(h['T_E_C'])
    from .physical import handeye_accepted
    verified = handeye_accepted(setup or {}, handeye)
    frame = import_snapshot(snapshot, t, world_frame='base_link' if verified else 'base_link_inspection')
    # Downstream (mask, planning, execution) uses model-space joints.
    frame.meta.update(q_capture=q.tolist(), q_capture_encoder=q_encoder.tolist(),
                      joint_offsets_rad=offsets.tolist())
    frame.meta.update(calibration_verified=verified, handeye_sha256=hashlib.sha256(handeye.read_bytes()).hexdigest(),
                      model_sha256=digest, tcp_verified=False,
                      fk_backend=h.get('fk_backend', 'mdh'), fk_model_path=str(fk_path.resolve()),
                      T_base_color_optical=t.tolist(),
                      handeye_independently_verified=h.get('verified') is True,
                      handeye_acceptance=(setup or {}).get('handeye_acceptance', {}))
    return frame


def execution_readiness(root: Path) -> dict:
    """Report missing physical inputs; observation never authorizes motion."""
    from .profiles import active_profile
    physical = active_profile(root)['robot'] if (root/'config/robot_profiles.json').is_file() else root/'models/physical/piper_physical.yml'
    if physical.is_file():
        from .physical import model_context
        try:
            context = model_context(physical)
            fields = ('handeye_verified', 'tcp_verified', 'support_verified',
                      'physical_geometry_verified', 'grasp_alignment_verified', 'cable_geometry_included')
            reasons = [field+'=false' for field in fields if context.get(field) is not True]
        except (ValueError, OSError) as exc:
            reasons = [str(exc)]
        reasons.append('Per-plan freshness, start pose and firmware limits must pass before motion')
        return {'ready': False, 'execution_adapter_implemented': True,
                'physical_model': str(physical), 'reasons': reasons}
    old = root.parent/'rgbd_capture'
    reasons = []
    for name in ('handeye', 'tcp'):
        path = old/'calibration'/f'{name}.json'
        if not path.is_file():
            reasons.append(f'{name}: calibration file missing')
        else:
            data = json.loads(path.read_text())
            if data.get('verified') is not True:
                reasons.append(f'{name}: measured transform is not independently verified')
    status = root/'models'/'model_status.json'
    if not status.is_file():
        reasons.append('PiPER collision model has not been generated')
    else:
        model = json.loads(status.read_text())
        for field in ('physical_geometry_verified', 'dynamics_verified', 'camera_geometry_included'):
            if model.get(field) is not True:
                reasons.append(f'model: {field}=false')
    reasons.append('Timed PiPER controller is not yet qualified on hardware')
    return {'ready': False, 'reasons': reasons}
