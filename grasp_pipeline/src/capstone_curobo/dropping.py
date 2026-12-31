"""Read-only drop-target preparation; no CAN or GPU imports."""
import json
from pathlib import Path
import numpy as np


JOINTS = [f'joint{i}' for i in range(1, 7)]


def validate_drop_request(side, stop_after, finger_gap_mm=None):
    if side not in ('left', 'right'):
        raise ValueError('drop-bin must be left or right')
    if stop_after != 'grasp' or finger_gap_mm is not None:
        raise ValueError('--drop-bin requires --stop-after grasp and working gripper feedback')


def validate_drop_target(target):
    if not isinstance(target, dict) or target.get('version') != 1:
        raise ValueError('Invalid drop target snapshot')
    side, record = target.get('side'), target.get('pose')
    if (side not in ('left', 'right') or not isinstance(record, dict)
            or record.get('version') != 1 or record.get('kind') != 'drop_pose'
            or record.get('side') != side or record.get('joint_space') != 'encoder'
            or record.get('joint_names') != JOINTS
            or not isinstance(record.get('arm'), dict)
            or not isinstance(record['arm'].get('adapter_serial'), str)
            or not record['arm']['adapter_serial']
            or not isinstance(target.get('pose_file'), str) or not target['pose_file']):
        raise ValueError('Invalid saved drop pose or basket side')
    q = record.get('joints_rad')
    if (not isinstance(q, list) or len(q) != 6
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in q)
            or not np.isfinite(q).all()):
        raise ValueError('Drop pose requires six finite encoder joint angles')
    return target


def read_drop_target(path):
    return validate_drop_target(json.loads(Path(path).read_text()))


def prepare_drop_target(root, side, context, config, *, pose_file=None):
    file = (Path(pose_file) if pose_file is not None else
            Path(root).parent/'piper_realsense/config'/f'drop_{side}.json').resolve()
    if not file.is_file():
        raise ValueError(f'No saved {side} drop pose at {file}; run piper-arm save-drop {side} first')
    target = validate_drop_target(dict(version=1, side=side, pose_file=str(file),
                                       pose=json.loads(file.read_text())))
    if target['pose']['arm']['adapter_serial'] != config.get('piper', {}).get('adapter_serial'):
        raise ValueError('Drop pose and pick device profile use different CAN adapters')
    bounds = context.get('execution_joint_limits_rad')
    if bounds is not None:
        bounds = np.asarray(bounds, dtype=float)
        q = np.asarray(target['pose']['joints_rad'])
        if (bounds.shape != (6, 2) or not np.isfinite(bounds).all()
                or np.any(bounds[:, 0] >= bounds[:, 1])
                or np.any(q < bounds[:, 0]-1e-8) or np.any(q > bounds[:, 1]+1e-8)):
            raise ValueError('Drop pose is outside the current execution joint limits')
    return target
