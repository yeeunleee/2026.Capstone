"""Offline return-to-default planning using the grasp team's cuRobo model.

No ROS publishers, CAN sockets, SDK session, enable or motor commands exist here.
All input joint angles are encoder angles. cuRobo receives encoder + offset.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'vendor'))
import capstone_curobo
# Keep the frozen navigation planner; share only the new profile helpers.
_shared = str(ROOT.parents[1] / 'grasp_pipeline/src/capstone_curobo')
if _shared not in capstone_curobo.__path__:
    capstone_curobo.__path__.append(_shared)
from capstone_curobo.profiles import active_profile
from capstone_curobo.physical import model_context
from capstone_curobo.planning import (
    MotionPlanner, check_start_margin, retime, trajectory_record, urdf_joint_limits,
)

NAMES = [f'joint{i}' for i in range(1, 7)]
MODEL = active_profile()['navigation_robot']
MAX_SPEED = .01
MAX_ACCELERATION = .01
MAX_JERK = .05
from clearance import ClearanceGate, inflated_dims
BLOCKERS = [
    'Offline input: no current arm/base feedback or stationary confirmation.',
    'Basket/Scout clearance uses unverified display placement; mount contact exclusions need review.',
    'Current surrounding obstacles and held object are not observed.',
    'Gripper collision model is fixed at 80 mm; actual gripper state is unknown.',
    'No hardware transport is installed in this entry point.',
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def six(values, label):
    array = np.asarray(values, dtype=float)
    if array.shape != (6,) or not np.isfinite(array).all():
        raise ValueError(f'{label}: expected exactly six finite numbers')
    return array


def read_json(path):
    return json.loads(Path(path).read_text())


def configuration():
    lock = read_json(ROOT / 'sources.lock.json')
    for relative, expected in lock['bundle_sha256'].items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT) or sha256(path) != expected:
            raise ValueError(f'Copied source/model changed: {relative}')
    context = model_context(MODEL)
    if context is None:
        raise ValueError('Physical model context is required')
    offsets = six(context['joint_offsets_rad'], 'joint offsets')
    if np.max(np.abs(offsets)) > .2:
        raise ValueError('Joint offsets exceed the upstream 0.2 rad bound')
    reference = read_json(ROOT / 'config/default_pose.json')
    if reference['model_sha256'] != sha256(ROOT / 'config/capture_model.urdf'):
        raise ValueError('Saved encoder pose does not match its capture model')
    goal_encoder = np.radians(six(reference['joints_deg'], 'default joints_deg'))
    limits = urdf_joint_limits(str(MODEL), NAMES)
    check_start_margin(goal_encoder + offsets, limits)
    return reference, context, offsets, goal_encoder, limits


def input_start(path):
    value = read_json(path)
    if value.get('joint_names') != NAMES or value.get('joint_space') != 'encoder':
        raise ValueError('Start must declare joint1..joint6 and joint_space=encoder')
    if value.get('stationary') is not True:
        raise ValueError('This planner assumes a stationary start')
    if value.get('synthetic') not in (True, False):
        raise ValueError('Start must explicitly declare synthetic true/false')
    if not isinstance(value.get('synthetic'), bool):
        raise ValueError('synthetic must be boolean')
    return np.radians(six(value['joints_deg'], 'start joints_deg')), value


def validate_trajectory(record, start, goal, limits):
    if record.get('joint_names') != NAMES:
        raise ValueError('Unexpected trajectory joint order')
    q = np.asarray(record['position'], dtype=float)
    dt = float(record['dt_s'])
    if q.ndim != 2 or q.shape[1] != 6 or not 2 <= len(q) <= 100000:
        raise ValueError('Invalid trajectory shape')
    if not np.isfinite(q).all() or not np.isfinite(dt) or dt <= 0:
        raise ValueError('Invalid trajectory values/timestep')
    times = np.asarray(record['time_s'], dtype=float)
    if times.shape != (len(q),) or not np.isfinite(times).all() or not np.allclose(times, np.arange(len(q))*dt, atol=1e-6):
        raise ValueError('Invalid trajectory timestamps')
    if np.any(q < limits[:, 0]-1e-6) or np.any(q > limits[:, 1]+1e-6):
        raise ValueError('Trajectory exceeds model joint limits')
    if np.max(np.abs(q[0]-start)) > .003 or np.max(np.abs(q[-1]-goal)) > .003:
        raise ValueError('Trajectory does not reach the requested joint configuration')
    if np.max(np.abs(np.diff(q, axis=0))) > .02:
        raise ValueError('Trajectory samples exceed upstream 0.02 rad spacing')
    peak = float(np.max(np.abs(np.diff(q, axis=0)/dt)))
    if peak > MAX_SPEED + 1e-6:
        raise ValueError('Trajectory exceeds 0.01 rad/s')
    for field in ('velocity', 'acceleration', 'jerk'):
        if field in record:
            value = np.asarray(record[field], dtype=float)
            if value.shape != q.shape or not np.isfinite(value).all():
                raise ValueError(f'Invalid trajectory {field}')
    return peak


class DefaultPlanner(MotionPlanner):
    def plan_default(self, start_model, goal_model):
        import torch
        from curobo.types import JointState
        backend = self.backend
        def state(q):
            return JointState.from_position(
                torch.tensor(q, dtype=torch.float32, device='cuda').reshape(1, 6),
                joint_names=NAMES).reorder(backend.joint_names)
        result = backend.plan_cspace(state(goal_model), state(start_model), max_attempts=5)
        if result is None or result.success is None or not bool(result.success.all()):
            raise ValueError(f'cuRobo rejected return-to-default: {getattr(result, "status", None)}')
        trajectory = result.get_interpolated_plan().reorder(NAMES)
        return trajectory_record(trajectory)


def scene_objects(path):
    if path is None:
        return [], None
    from curobo.scene import Cuboid
    value = read_json(path)
    if value.get('frame') != 'base_link':
        raise ValueError('Scene must use the arm base_link frame')
    objects = []
    names = set()
    for item in value['cuboids']:
        dims = np.asarray(item['dims'], dtype=float)
        pose = np.asarray(item['pose'], dtype=float)
        name = item['name']
        if not isinstance(name, str) or not name or name in names or name == 'physical_floor':
            raise ValueError('Cuboid names must be unique and cannot replace physical_floor')
        names.add(name)
        if dims.shape != (3,) or not np.isfinite(dims).all() or np.any(dims <= 0):
            raise ValueError('Cuboid dimensions must be positive metres')
        if pose.shape != (7,) or not np.isfinite(pose).all() or not np.isclose(np.linalg.norm(pose[3:]), 1, atol=1e-4):
            raise ValueError('Cuboid pose must be xyz + unit wxyz quaternion')
        objects.append(Cuboid(name=name, dims=dims.tolist(), pose=pose.tolist()))
    if len(objects) > 15:
        raise ValueError('At most 15 scene cuboids plus the floor are supported')
    return objects, {'path': str(Path(path).resolve()), 'sha256': sha256(path), 'content': value}


def make_plan(start_encoder, input_metadata, *, scene=None, planner_factory=DefaultPlanner,
              goal_encoder=None, max_velocity=MAX_SPEED):
    reference, context, offsets, saved_goal, limits = configuration()
    if not np.isfinite(max_velocity) or not .001 <= max_velocity <= MAX_SPEED:
        raise ValueError('Planning speed must be between 0.001 and 0.01 rad/s')
    if goal_encoder is None:
        goal_encoder = saved_goal
    else:
        goal_encoder = six(goal_encoder, 'configured goal encoder')
        reference = {**reference, 'joints_deg': np.degrees(goal_encoder).tolist(),
                     'source': 'navigation web/CLI configuration; not a measured pose',
                     'capture_saved_at': reference.get('saved_at'), 'saved_at': None}
    start = six(start_encoder, 'start encoder') + offsets
    goal = goal_encoder + offsets
    check_start_margin(start, limits)
    check_start_margin(goal, limits)
    gate = ClearanceGate(MODEL)
    gate.require(start, 'start')
    gate.require(goal, 'goal')
    cuboids, scene_record = scene_objects(scene)
    from curobo.scene import Cuboid
    # Inflated per obstacle: basket 1 cm, Scout 3 cm, ground 5 cm per face; conservative at corners. Additional user scene
    # remains handled by upstream cuRobo; the mandatory assembly cannot be removed.
    for box in gate.boxes:
        cuboids.append(Cuboid(name='navigation_'+box['name'],
            dims=inflated_dims(box),
            pose=[*box['center'], 1., 0., 0., 0.]))
    if len(cuboids) > 15:
        raise ValueError('Combined scene exceeds 15 cuboids plus upstream floor')
    planner = planner_factory(str(MODEL), cuboids=cuboids)
    try:
        phase = planner.plan_default(start, goal)
    finally:
        planner.close()
    # Reuse the grasp team's retiming. Also bound reported derivative velocity.
    scale = retime({'return_default': phase}, max_velocity=max_velocity)
    if 'velocity' in phase:
        peak = float(np.max(np.abs(np.asarray(phase['velocity']))))
        if peak > max_velocity:
            factor = peak / max_velocity
            phase['dt_s'] *= factor
            phase['time_s'] = (np.arange(len(phase['position']))*phase['dt_s']).tolist()
            for field, power in (('velocity', 1), ('acceleration', 2), ('jerk', 3)):
                if field in phase:
                    phase[field] = (np.asarray(phase[field])/factor**power).tolist()
            scale *= factor
    # Bound both sampled and reported acceleration/jerk by time stretching.
    q = np.asarray(phase['position']); dt = phase['dt_s']; extra = 1.
    for field, order, cap in (('velocity', 1, max_velocity),
                              ('acceleration', 2, MAX_ACCELERATION),
                              ('jerk', 3, MAX_JERK)):
        derivative = np.diff(q, n=order, axis=0)/dt**order
        peak_derivative = float(np.max(np.abs(derivative))) if derivative.size else 0.
        if field in phase:
            peak_derivative = max(peak_derivative, float(np.max(np.abs(phase[field]))))
        extra = max(extra, (peak_derivative/cap)**(1/order))
    phase['dt_s'] *= extra
    phase['time_s'] = (np.arange(len(q))*phase['dt_s']).tolist()
    for field, order in (('velocity',1),('acceleration',2),('jerk',3)):
        if field in phase:
            phase[field] = (np.asarray(phase[field])/extra**order).tolist()
    scale *= extra
    peak = validate_trajectory(phase, start, goal, limits)
    if peak > max_velocity+1e-6:
        raise ValueError('Requested speed exceeded')
    clearance_report = gate.require_path(phase['position'])
    encoder = np.asarray(phase['position']) - offsets
    return {
        'schema': 'navigation.return_default.v1', 'backend': 'curoboV2-Fast.plan_cspace',
        'preview_only': True, 'execution_authorized': False, 'motion_commands_sent': False,
        'hardware_connected': False, 'goal': reference, 'input': input_metadata,
        'joint_offsets_rad': offsets.tolist(), 'model_sha256': context['config_sha256'],
        'physical_model': context, 'scene': scene_record,
        'assembly_clearance': clearance_report,
        'max_acceleration_rad_s2': MAX_ACCELERATION, 'max_jerk_rad_s3': MAX_JERK,
        'collision_scope': 'Copied arm/gripper/camera + upstream floor + supplied cuboids + basket 1 cm / Scout 3 cm / ground 5 cm inflated obstacles; independent sampled clearance gate',
        'execution_blockers': list(BLOCKERS),
        'phases': {'return_default': phase}, 'time_scale': scale,
        'duration_s': phase['time_s'][-1], 'peak_sample_speed_rad_s': peak,
        'requested_max_velocity_rad_s': max_velocity,
        'goal_error_deg': np.degrees(encoder[-1]-goal_encoder).tolist(),
        'encoder_trajectory': {'joint_names': NAMES, 'position_rad': encoder.tolist(), 'time_s': phase['time_s']},
    }


def save_new(path, value):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT.parent.resolve()):
        raise ValueError('Outputs must remain inside navigation')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    subs.add_parser('status', help='Validate copied model and show default; no GPU/hardware')
    plan = subs.add_parser('plan', help='Compute a joint-space return path; never sends it')
    start = plan.add_mutually_exclusive_group(required=True)
    start.add_argument('--start', type=Path, help='Explicit encoder joint JSON')
    start.add_argument('--demo', action='store_true', help='Synthetic start: saved default + 5 degrees on J1')
    plan.add_argument('--scene', type=Path, help='Optional base_link cuboids JSON')
    plan.add_argument('--out', type=Path)
    plan.add_argument('--settings', type=Path, help='Optional configured goal_encoder_deg and max_velocity_rad_s')
    args = parser.parse_args()
    try:
        reference, context, offsets, goal, _ = configuration()
        if args.command == 'status':
            print(json.dumps({'default_encoder_deg': reference['joints_deg'],
                              'default_model_rad': (goal+offsets).tolist(),
                              'joint_offsets_rad': offsets.tolist(), 'bundle_valid': True,
                              'execution_authorized': False, 'execution_blockers': BLOCKERS}, indent=2))
            return
        if args.demo:
            q = goal.copy(); q[0] += np.radians(5)
            metadata = {'synthetic': True, 'stationary': True, 'joint_space': 'encoder',
                        'joint_names': NAMES, 'joints_deg': np.degrees(q).tolist(),
                        'source': 'Offline test fixture, not measured robot state'}
        else:
            q, metadata = input_start(args.start)
        output = args.out or ROOT / 'runs' / f'default-{time.time_ns()}.json'
        if output.exists() or not output.resolve().is_relative_to(ROOT.parent.resolve()):
            raise ValueError('Output must be a new file inside navigation')
        settings = read_json(args.settings) if args.settings else {}
        target = np.radians(six(settings['goal_encoder_deg'], 'configured goal')) if 'goal_encoder_deg' in settings else None
        report = make_plan(q, metadata, scene=args.scene, goal_encoder=target,
                           max_velocity=float(settings.get('max_velocity_rad_s', MAX_SPEED)))
        save_new(output, report)
        print(json.dumps({'plan': str(output.resolve()), 'duration_s': report['duration_s'],
                          'goal_error_deg': report['goal_error_deg'],
                          'execution_authorized': False, 'motion_commands_sent': False}, indent=2))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f'ERROR: {exc}\n')


if __name__ == '__main__':
    main()
