"""Use existing hand-eye for inspection without upgrading its validation status."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from .frames import import_snapshot, rigid_transform


def import_in_base(snapshot: Path, handeye: Path, model_path: Path, setup: dict | None = None):
    with np.load(snapshot, allow_pickle=False) as data:
        meta = json.loads(str(data['meta']))
    h = json.loads(handeye.read_text())
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if h.get('model_sha256') != digest or h.get('camera_serial') != meta.get('camera_serial'):
        raise ValueError('Hand-eye robot model or camera serial mismatch')
    if h.get('camera_frame') != 'color_optical' or h.get('units') != 'm_rad':
        raise ValueError('Hand-eye must map metric color optical frame into the flange frame')
    if h.get('synthetic', False) and not meta.get('synthetic', False):
        raise ValueError('Synthetic calibration cannot transform real observations')
    source = model_path.parent.parent/'src'
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from capstone_grasp.geometry import PiperModel
    from .physical import joint_offsets
    offsets = joint_offsets(setup or {})
    model = PiperModel(model_path)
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
                      handeye_independently_verified=h.get('verified') is True,
                      handeye_acceptance=(setup or {}).get('handeye_acceptance', {}))
    return frame


def execution_readiness(root: Path) -> dict:
    """Report missing physical inputs; observation never authorizes motion."""
    physical = root/'models/physical/piper_physical.yml'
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
