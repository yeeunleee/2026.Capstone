"""Pin the taught parking/observation pose without accessing hardware."""
import json
from pathlib import Path

import numpy as np


def validate_park_target(record):
    if (not isinstance(record, dict) or record.get('version') != 1
            or not isinstance(record.get('arm'), dict)
            or not isinstance(record['arm'].get('adapter_serial'), str)
            or not record['arm']['adapter_serial']):
        raise ValueError('Invalid saved park pose/controller identity')
    q, yaw = record.get('joints_rad'), record.get('tray_yaw_deg')
    if (not isinstance(q, list) or len(q) != 6
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in q)
            or not np.isfinite(q).all()):
        raise ValueError('Park pose requires six finite encoder joint angles')
    if (isinstance(yaw, bool) or not isinstance(yaw, (int, float))
            or not np.isfinite(yaw) or not -180 <= yaw <= 180):
        raise ValueError('Saved park pose requires measured tray_yaw_deg within [-180, 180]')
    return record


def read_park_target(path):
    return validate_park_target(json.loads(Path(path).read_text()))


def prepare_park_target(root, config, context, *, pose_file=None):
    file = Path(pose_file) if pose_file is not None else Path(root).parent/'piper_realsense/config/park_pose.json'
    if not file.is_file():
        raise ValueError(f'No saved park pose at {file}; save a parking/observation pose first')
    record = read_park_target(file)
    if record['arm']['adapter_serial'] != config.get('piper', {}).get('adapter_serial'):
        raise ValueError('Park pose and pick device profile use different CAN adapters')
    bounds = context.get('execution_joint_limits_rad')
    if bounds is not None:
        limits, q = np.asarray(bounds, float), np.asarray(record['joints_rad'])
        if (limits.shape != (6, 2) or not np.isfinite(limits).all()
                or np.any(limits[:, 0] >= limits[:, 1])
                or np.any(q < limits[:, 0]) or np.any(q > limits[:, 1])):
            raise ValueError('Saved park pose is outside the current execution joint limits')
    return record
