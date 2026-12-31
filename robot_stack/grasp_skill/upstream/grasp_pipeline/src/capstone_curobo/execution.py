"""Explicit PiPER execution adapter. Validation alone never opens CAN.

First hardware integration uses dense stop-and-settle joint commands. cuRobo
timestamps are minimum intervals, not a claim of firmware timing accuracy.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from .physical import digest, model_context

JOINTS = [f'joint{i}' for i in range(1, 7)]
PHASES = ['approach', 'grasp', 'lift']
# navigation: readiness reasons an operator may explicitly override (unverified calibration / unchecked
# collision sweeps). Observation age, stationary capture and joint-offset agreement are never overridable.
OVERRIDABLE = ('handeye_verified', 'tcp_verified', 'support_verified', 'physical_geometry_verified',
               'grasp_alignment_verified', 'cable_geometry_included', 'requires a real calibrated base-frame observation',
               'observation calibration does not match', 'gripper closing sweep', 'held-object lift collision')


def blocking_reasons(reasons, override=False):
    """navigation: reasons that still block motion when the operator chose to override checks."""
    return [r for r in reasons if not (override and r.startswith(OVERRIDABLE))]


def validate_plan(plan, context, *, stop_after='approach'):
    if context is None or plan.get('model_sha256') != context['config_sha256']:
        raise ValueError('Plan must use the current physical model')
    if plan.get('physical_model') != context:
        raise ValueError('Plan physical setup is stale or missing')
    result = []
    previous = None
    for name in PHASES[:PHASES.index(stop_after)+1]:
        phase = plan['phases'][name]
        if phase['joint_names'] != JOINTS:
            raise ValueError('Execution requires joint1..joint6 in order')
        q = np.asarray(phase['position'], dtype=float)
        dt = float(phase['dt_s'])
        if q.ndim != 2 or q.shape[1] != 6 or len(q) < 2 or not np.isfinite(q).all() or not np.isfinite(dt) or dt <= 0:
            raise ValueError('Invalid trajectory samples/timing')
        bounds = context.get('execution_joint_limits_rad')
        if bounds is not None:
            bounds = np.asarray(bounds, dtype=float)
            offsets = np.asarray(context.get('joint_offsets_rad', [0.]*6), dtype=float)
            if (bounds.shape != (6, 2) or offsets.shape != (6,)
                    or not np.isfinite(bounds).all() or not np.isfinite(offsets).all()
                    or np.any(bounds[:, 0] >= bounds[:, 1])):
                raise ValueError('Invalid recorded execution joint limits')
            encoder = q-offsets
            if np.any(encoder < bounds[:, 0]-1e-8) or np.any(encoder > bounds[:, 1]+1e-8):
                raise ValueError('Trajectory exceeds recorded execution joint limits')
        if not np.allclose(phase['time_s'], np.arange(len(q))*dt, atol=1e-6):
            raise ValueError('Nonuniform trajectory timing')
        if np.max(np.abs(np.diff(q, axis=0))) > .02:
            raise ValueError('Joint samples exceed 0.02 rad; replan densely')
        if np.max(np.abs(np.diff(q, axis=0)/dt)) > .12:
            raise ValueError('First-test velocity exceeds 0.12 rad/s')
        if previous is not None and np.max(np.abs(q[0]-previous)) > .003:
            raise ValueError('Trajectory phase discontinuity')
        previous = q[-1]
        result.append((name, q, dt))
    return result


DEFAULT_MAX_AGE_S = 30.


def check_without_gripper(stop_after, finger_gap_mm, aperture_m):
    """Approach-only motion while the gripper does not respond.

    The collision model assumes fingers open to aperture_m. Fingers that are
    measured no wider than that (+2 mm) are covered by the model.
    """
    if stop_after != 'approach':
        raise ValueError('Without the gripper only --stop-after approach is allowed')
    if finger_gap_mm is None or not 0 <= float(finger_gap_mm) <= aperture_m*1000+2:
        raise ValueError(f'Measured finger gap must be 0..{aperture_m*1000+2:.0f} mm '
                         f'(collision model assumes {aperture_m*1000:.0f} mm open)')


def readiness(plan, context, stop_after, *, now=None, max_age=DEFAULT_MAX_AGE_S):
    now = time.monotonic() if now is None else now
    reasons = []
    for field in ('handeye_verified', 'tcp_verified', 'support_verified',
                  'physical_geometry_verified', 'grasp_alignment_verified', 'cable_geometry_included'):
        if context.get(field) is not True:
            reasons.append(field+' is not verified')
    observation = plan.get('observation', {})
    if observation.get('synthetic') is not False or observation.get('world_frame') != 'base_link':
        reasons.append('requires a real calibrated base-frame observation')
    if observation.get('calibration_verified') is not True or observation.get('handeye_sha256') != context['handeye_sha256']:
        reasons.append('observation calibration does not match physical model')
    age = now-float(observation.get('host_monotonic_s', -1e20))
    if not 0 < max_age <= 3600:
        reasons.append('max_age must be within (0, 3600] seconds')
    elif not 0 <= age <= max_age:
        reasons.append(f'observation is {age:.0f} s old; limit is {max_age:.0f} s (--max-age)')
    if not np.allclose(observation.get('joint_offsets_rad', [0.]*6), context.get('joint_offsets_rad', [0.]*6), atol=1e-9):
        reasons.append('observation joint offsets differ from physical model')
    if observation.get('robot_stationary') is not True:
        reasons.append('capture-time stationary feedback missing')
    # Open-gripper paths do not establish a collision-free closing sweep or
    # carried-object path. Do not silently execute those unplanned motions.
    if stop_after in ('grasp', 'lift') and plan.get('closing_sweep_collision_checked') is not True:
        reasons.append('gripper closing sweep has not been collision checked')
    if stop_after == 'lift' and plan.get('held_object_collision_checked') is not True:
        reasons.append('held-object lift collision has not been checked')
    return reasons


class PiperExecutor:
    def __init__(self, session, *, clock=time.monotonic, sleep=time.sleep):
        self.session, self.clock, self.sleep = session, clock, sleep
        self.armed = False
        self.events = []

    def hold(self):
        p = self.session.pose()
        self.session.command(p.joints, p.gripper_m, 1., move_gripper=False)

    def settle(self, target, *, timeout=5., interval=.02, tight=.003, loose=.01, still_s=.3):
        """Wait until the arm reaches target.

        Reached = within `tight` for 60 ms, or stopped (moved < 0.5 mrad) for
        `still_s` within `loose`. Low-speed joints can stop short of a tiny
        step (static friction); targets are absolute, so this does not add up.
        """
        start = self.clock(); stable = None; history = []
        while self.clock()-start < timeout:
            p = self.session.pose(require_enabled=True)
            joints = np.asarray(p.joints, dtype=float)
            error = np.max(np.abs(joints-target))
            if error > .04:
                raise ValueError('Joint following error exceeds 0.04 rad')
            now = self.clock()
            if error < tight:
                stable = now if stable is None else stable
                if now-stable >= .06 and now-start >= interval:
                    return p
            else:
                stable = None
            history.append((now, joints))
            while history and now-history[0][0] > still_s:
                history.pop(0)
            if (error < loose and now-start >= still_s and len(history) > 1
                    and np.max(np.ptp([h[1] for h in history], axis=0)) < .0005):
                return p
            self.sleep(.02)
        raise TimeoutError(f'Joint command did not settle (error {error:.4f} rad)')

    def grip(self, width):
        p = self.session.pose(require_enabled=True)
        self.session.command(p.joints, width, 1., move_gripper=True)
        history = []
        deadline = self.clock()+4
        while self.clock() < deadline:
            p = self.session.pose(require_enabled=True)
            history.append(p.gripper_m)
            if len(history) >= 15 and np.ptp(history[-15:]) < .0005:
                return p.gripper_m
            self.sleep(.03)
        raise TimeoutError('Gripper did not settle')

    def run(self, plan, context, phases, *, max_age=DEFAULT_MAX_AGE_S, finger_gap_mm=None, override=False):
        """finger_gap_mm set = approach-only run without gripper feedback."""
        without_gripper = finger_gap_mm is not None
        s = self.session
        try:
            if without_gripper:
                check_without_gripper(phases[-1][0], finger_gap_mm, context['aperture_m'])
            elif getattr(s, 'gripper_required', True) is not True:
                raise ValueError('Grasp execution needs the gripper; set gripper_required=true in mobile.toml '
                                 '(or approach only: --without-gripper GAP_MM)')
            # Plans are in model space; the arm reports/accepts encoder values.
            off = np.asarray(context.get('joint_offsets_rad', [0.]*6), dtype=float)
            p = s.preflight()
            q0 = phases[0][1][0]
            if np.max(np.abs(np.asarray(p.joints)+off-q0)) > .003:
                raise ValueError('Current joints differ from planned start')
            captured = np.asarray(plan['observation'].get('q_capture'), dtype=float)
            if captured.shape != (6,) or not np.isfinite(captured).all() or np.max(np.abs(captured-q0)) > .003:
                raise ValueError('Plan start differs from capture-time joints')
            aperture = context['aperture_m']
            # Avoid an unplanned gripper opening at an arbitrary arm pose.
            # navigation: the attached gripper's stored stroke is 70 mm, so compare with the capture-time
            # opening (at least 50 mm) instead of requiring exactly the 80 mm collision-model opening.
            opened = plan['observation'].get('gripper_m_capture')
            reference = aperture if opened is None else float(opened)
            if not without_gripper and (abs(p.gripper_m-reference) > .002 or reference < .05):
                raise ValueError('Open the gripper (>= 50 mm) before capture and keep it unchanged until execution')
            for _, samples, dt in phases:
                for q in samples:
                    s.validate_pose((q-off).tolist(), aperture)
                velocity = np.max(np.abs(np.diff(samples, axis=0)/dt), axis=0)
                for i, limits in enumerate(s.limit_records):
                    if velocity[i] > limits['max_velocity_rad_s']:
                        raise ValueError('Trajectory exceeds firmware velocity limit')
                if len(samples) > 2:
                    acceleration = np.max(np.abs(np.diff(samples, n=2, axis=0)/dt**2), axis=0)
                    if any(acceleration[i] > limits['max_acceleration_rad_s2'] for i, limits in enumerate(s.limit_records)):
                        raise ValueError('Trajectory exceeds firmware acceleration limit')
            # FK check against the same pinned flange model used by hand-eye.
            from capstone_grasp.geometry import PiperModel, pose, pose_error
            old = Path(__file__).resolve().parents[3]/'rgbd_capture'
            model = PiperModel(old/'models/piper_mdh.json')
            sdk = s.driver.fk(list(p.joints))
            position, angle = pose_error(model.fk(p.joints), pose(sdk[:3], sdk[3:]))
            if position > .002 or angle > .02:
                raise ValueError('SDK and calibrated model FK disagree')
            reasons = blocking_reasons(readiness(plan, context, phases[-1][0], now=self.clock(), max_age=max_age), override)
            if reasons:
                raise ValueError('; '.join(reasons))
            s.driver.set_speed_percent(5)
            s.driver.set_motion_mode(s.driver.OPTIONS.MOTION_MODE.J)
            self.armed = True
            s.command(p.joints, p.gripper_m, 1., move_gripper=True)
            started = self.clock(); s.driver.enable()
            while True:
                if self.clock()-started > 3:
                    raise TimeoutError('Enable feedback timeout')
                try:
                    p = s.pose(enabled_after=started)
                    if all(p.enabled) and (p.gripper_enabled or without_gripper):
                        break
                except RuntimeError as exc:
                    if 'Waiting for fresh post-enable' not in str(exc):
                        raise
                self.sleep(.05)
            for name, samples, dt in phases:
                self.events.append({'phase': name, 'samples': len(samples)})
                for q in samples[1:]:
                    p = s.pose(require_enabled=True)
                    if np.max(np.abs(np.asarray(p.joints)+off-q)) > .025:
                        raise ValueError('Robot left the planned path')
                    s.command((q-off).tolist(), p.gripper_m, 1., move_gripper=False)
                    self.settle(q-off, interval=dt)
                if name == 'grasp':
                    gap = self.grip(0.)
                    if not .002 < gap < aperture-.002:
                        raise ValueError('No object detected by gripper gap')
                    self.events.append({'measured_grip_gap_m': gap})
            self.hold()
            return {'status': 'completed', 'events': self.events,
                    'timing_mode': 'dense stop-and-settle; not real-time trajectory tracking'}
        finally:
            if self.armed:
                try:
                    self.hold()
                except Exception as exc:
                    self.events.append({'hold_failed': str(exc)})
                    print('Hold unavailable: '+str(exc), file=sys.stderr)


def dispatch(root, plan_path, robot, *, move=False, stop_after='approach', out=None, max_age=DEFAULT_MAX_AGE_S,
             finger_gap_mm=None, mobile_config=None, override=False):
    plan = json.loads(plan_path.read_text())
    context = model_context(robot)
    phases = validate_plan(plan, context, stop_after=stop_after)
    reasons = readiness(plan, context, stop_after, max_age=max_age)
    if finger_gap_mm is not None:
        try:
            check_without_gripper(stop_after, finger_gap_mm, context['aperture_m'])
        except ValueError as exc:
            reasons.append(str(exc))
    report = {'motion_commands_sent': False, 'stop_after': stop_after, 'max_age_s': max_age,
              'without_gripper_finger_gap_mm': finger_gap_mm,
              'samples': sum(len(q) for _, q, _ in phases), 'ready': not reasons, 'reasons': reasons}
    blocking = blocking_reasons(reasons, override)  # navigation
    report.update(override_requested=override, overridden_reasons=[r for r in reasons if r not in blocking],
                  ready_with_override=not blocking)
    if not move:
        return report
    if blocking:
        raise ValueError('; '.join(blocking))
    if out is None:
        out = root/'runs'/f'execution-{time.time_ns()}.json'
    if out.exists():
        raise ValueError('Execution log already exists')
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(str(p/'src') for p in
        (root, root.parent/'rgbd_capture', root.parent/'piper_realsense'))
    env['PYTHONPATH'] += os.pathsep+str(root.parent/'piper_realsense/vendor/pyAgxArm')
    command = [str(root/'.venv/bin/python'), '-m', 'capstone_curobo.execution',
               str(plan_path.resolve()), str(robot.resolve()), stop_after, str(out.resolve()), str(max_age)]
    if finger_gap_mm is not None:
        command += ['--without-gripper', str(float(finger_gap_mm))]
    if mobile_config is not None:
        command += ['--mobile-config', str(Path(mobile_config).resolve())]
    if override:
        command.append('--override-checks')  # navigation
    # Ctrl-C reaches both processes. The parent must not kill the worker
    # (subprocess.run kills after 0.25 s); the worker holds the current pose.
    process = subprocess.Popen(command, env=env)
    try:
        code = process.wait()
    except KeyboardInterrupt:
        print('Stop requested: worker is holding the current pose...', file=sys.stderr)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
        raise
    if code != 0:
        raise subprocess.CalledProcessError(code, command)
    return json.loads(out.read_text())


def worker_main():
    parser = argparse.ArgumentParser()
    parser.add_argument('plan', type=Path); parser.add_argument('robot', type=Path)
    parser.add_argument('stop_after', choices=PHASES); parser.add_argument('out', type=Path)
    parser.add_argument('max_age', type=float, nargs='?', default=DEFAULT_MAX_AGE_S)
    parser.add_argument('--without-gripper', type=float, dest='finger_gap_mm')
    parser.add_argument('--mobile-config', type=Path)
    parser.add_argument('--override-checks', action='store_true', dest='override')  # navigation
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text()); context = model_context(args.robot)
    phases = validate_plan(plan, context, stop_after=args.stop_after)
    reasons = blocking_reasons(readiness(plan, context, args.stop_after, max_age=args.max_age), args.override)
    if reasons:
        raise ValueError('; '.join(reasons))
    from capstone_mobile.config import load_config
    from capstone_mobile.canbus import adapter_lock, find_adapter, require_link
    from capstone_mobile.piper import PiperSession
    root = Path(__file__).resolve().parents[3]
    cfg = load_config(args.mobile_config or root/'piper_realsense/config/mobile.toml')
    executor = None
    report = {'status': 'failed', 'motion_commands_sent': False}
    try:
        with ExitStack() as stack:
            serial = cfg['piper']['adapter_serial']
            stack.enter_context(adapter_lock(serial))
            interface = find_adapter(serial); require_link(interface, cfg['piper']['bitrate'])
            session = PiperSession(interface, cfg)
            stack.callback(session.disconnect); session.connect()
            executor = PiperExecutor(session)
            report.update(executor.run(plan, context, phases, max_age=args.max_age, finger_gap_mm=args.finger_gap_mm,
                                       override=args.override), override_checks=args.override)
    except BaseException as exc:
        report['error'] = str(exc)
        raise
    finally:
        if executor:
            report.update(motion_commands_sent=executor.armed, events=executor.events)
        args.out.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    worker_main()
