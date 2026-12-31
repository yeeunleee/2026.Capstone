"""Explicit PiPER execution adapter. Validation alone never opens CAN.

Joint targets follow the planned timeline with feedback checks. Each original
waypoint is retained; only phase endpoints use a stop-and-settle check.
"""
from __future__ import annotations
import argparse
import copy
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from .physical import digest, model_context
from .motion_settings import load_motion_settings
from .firmware_timing import retime_to_firmware, check_firmware_timing
from .stationary import stationary_failure
from .dropping import read_drop_target, validate_drop_target, validate_drop_request
from .returning import read_park_target, validate_park_target

JOINTS = [f'joint{i}' for i in range(1, 7)]
PHASES = ['approach', 'grasp', 'lift']


def validate_plan(plan, context, *, stop_after='approach'):
    settings = load_motion_settings()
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
        if np.max(np.abs(np.diff(q, axis=0)/dt)) > settings.max_velocity_rad_s+1e-6:
            raise ValueError(f'Trajectory exceeds configured velocity limit {settings.max_velocity_rad_s:g} rad/s')
        if dt < .005:
            raise ValueError('Trajectory samples exceed the 200 Hz command bandwidth')
        if previous is not None and np.max(np.abs(q[0]-previous)) > .003:
            raise ValueError('Trajectory phase discontinuity')
        previous = q[-1]
        result.append((name, q, dt))
    if plan.get('observation', {}).get('firmware_limits') is not None:
        check_firmware_timing({name: plan['phases'][name] for name, _, _ in result},
                              plan['observation']['firmware_limits'])
    return result


DEFAULT_MAX_AGE_S = 30.
GRIPPER_OPENING_TOLERANCE_M = .020
# [2026-12-09 sort speed] Drop/return move multiplier (1 = previous 20% / 0.24 rad/s; 2 = 40% / 0.48 rad/s).
DROP_RETURN_SPEEDUP = 2.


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
    stationary_reason = stationary_failure(observation)
    if stationary_reason:
        reasons.append(stationary_reason)
    # New plans explicitly use the operator-selected open-mesh policy. Old
    # plans retain their original closing-sweep contract.
    policy = plan.get('gripper_collision_policy')
    if policy is not None:
        from .gripper_collision import POLICY
        checked = plan.get('gripper_collision_check') or {}
        if policy != POLICY or checked.get('policy') != POLICY:
            reasons.append('unknown gripper collision policy')
        elif (plan.get('gripper_collision_checked') is not True or checked.get('ok') is not True
                or checked.get('model_sha256') != context['config_sha256']):
            reasons.append('gripper collision check failed: '+'; '.join(checked.get('reasons') or ['missing or stale open-mesh check']))
        cloud = plan.get('object_cloud')
        if cloud and checked.get('target_points_sha256') != cloud.get('points_sha256'):
            reasons.append('gripper collision target differs from the grasp-generation object cloud')
    elif stop_after in ('grasp', 'lift') and plan.get('closing_sweep_collision_checked') is not True:
        closing = plan.get('closing_sweep') or {}
        details = closing.get('reasons', [])
        if details:
            reasons.append('gripper closing sweep check failed: '+'; '.join(details))
        else:
            reasons.append('gripper closing sweep has not been collision checked')
    if stop_after == 'lift' and plan.get('held_object_collision_checked') is not True:
        reasons.append('held-object lift collision has not been checked')
    return reasons


class PiperExecutor:
    def __init__(self, session, *, clock=time.monotonic, sleep=time.sleep):
        self.session, self.clock, self.sleep = session, clock, sleep
        self.armed = False
        self.events = []
        self.settings = load_motion_settings()
        self.firmware_timing = None
        self.effective_plan = None

    def hold(self):
        p = self.session.pose()
        self.session.command(p.joints, p.gripper_m, 1., move_gripper=False)

    def settle(self, target, *, timeout=5., interval=.02, tight=.075, loose=.075, still_s=.3):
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
            if error > .075:
                raise ValueError('Joint following error exceeds 0.075 rad')
            now = self.clock()
            if error <= tight:
                stable = now if stable is None else stable
                if now-stable >= .06 and now-start >= interval:
                    return p
            else:
                stable = None
            history.append((now, joints))
            while history and now-history[0][0] > still_s:
                history.pop(0)
            if (error <= loose and now-start >= still_s and len(history) > 1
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

    def stream_phase(self, name, samples, dt, offsets):
        """Interpolate between saved samples while retaining every original waypoint."""
        samples = np.asarray(samples, dtype=float)
        offsets = np.asarray(offsets, dtype=float)
        if (samples.ndim != 2 or samples.shape[1] != 6 or len(samples) < 2 or not np.isfinite(samples).all()
                or not np.isfinite(dt) or dt < .005 or offsets.shape != (6,) or not np.isfinite(offsets).all()):
            raise ValueError('Invalid streaming trajectory')
        subdivisions = max(1, int(np.ceil(dt*self.settings.command_rate_hz)))
        interval = dt/subdivisions
        started = self.clock()
        last_sent = started
        last_command_encoder = None
        event = dict(phase=name, samples=len(samples), planned_s=(len(samples)-1)*dt,
                     commands_sent=0, command_interval_s=interval, max_following_error_rad=0., max_schedule_lag_s=0.)
        self.events.append(event)
        try:
            for step in range(1, (len(samples)-1)*subdivisions+1):
                # A delayed wake-up must not cause a burst of overdue targets.
                # Keep every waypoint and stretch the schedule by the jitter.
                deadline = max(started+step*interval, last_sent+interval)
                remaining = deadline-self.clock()
                if remaining > 0:
                    self.sleep(remaining)
                lag = max(0., self.clock()-deadline)
                event['max_schedule_lag_s'] = max(event['max_schedule_lag_s'], lag)
                if lag > self.settings.max_schedule_lag_s:
                    raise TimeoutError('Trajectory command deadline missed; holding current pose')
                index, part = divmod(step, subdivisions)
                target = samples[index].copy()
                if part:
                    target += (part/subdivisions)*(samples[index+1]-samples[index])
                pose = self.session.pose(require_enabled=True)
                measured_encoder = np.asarray(pose.joints, dtype=float)
                target_encoder = target-offsets
                signed_error = measured_encoder-target_encoder
                error = float(np.max(np.abs(signed_error)))
                event['max_following_error_rad'] = max(event['max_following_error_rad'], error)
                if error > .075:
                    joint = int(np.argmax(np.abs(signed_error)))
                    event['tracking_failure'] = dict(
                        comparison='measured encoder vs next trajectory target',
                        joint=JOINTS[joint], limit_rad=.075, error_rad=error,
                        signed_error_rad=signed_error.tolist(),
                        measured_encoder_rad=measured_encoder.tolist(),
                        target_encoder_rad=target_encoder.tolist(),
                        last_command_encoder_rad=(None if last_command_encoder is None
                                                  else last_command_encoder.tolist()),
                        trajectory_sample_index=index, trajectory_substep=part,
                        elapsed_s=self.clock()-started)
                    raise ValueError('Robot left the planned path (stream following error exceeds 0.075 rad; '
                                     f'phase={name}, joint={JOINTS[joint]}, error={error:.6f} rad)')
                sent_at = self.clock()
                self.session.command(target_encoder.tolist(), pose.gripper_m, 1., move_gripper=False)
                last_command_encoder = target_encoder.copy()
                event['commands_sent'] += 1
                last_sent = sent_at
                completed_lag = max(0., self.clock()-deadline)
                event['max_schedule_lag_s'] = max(event['max_schedule_lag_s'], completed_lag)
                if completed_lag > self.settings.max_schedule_lag_s:
                    raise TimeoutError('Trajectory command deadline missed; holding current pose')
            # Confirm arrival once, before the next phase or gripper closing.
            self.settle(samples[-1]-offsets)
        finally:
            event['elapsed_s'] = self.clock()-started

    def run(self, plan, context, phases, *, max_age=DEFAULT_MAX_AGE_S, finger_gap_mm=None,
            drop_target=None, park_target=None):
        """finger_gap_mm set = approach-only run without gripper feedback."""
        without_gripper = finger_gap_mm is not None
        s = self.session
        try:
            if park_target is not None:
                validate_park_target(park_target)
                if drop_target is None:
                    raise ValueError('Return to park requires a completed pick-and-drop request')
            if drop_target is not None:
                validate_drop_target(drop_target)
                validate_drop_request(drop_target['side'], phases[-1][0], finger_gap_mm)
            if without_gripper:
                check_without_gripper(phases[-1][0], finger_gap_mm, context['aperture_m'])
            elif getattr(s, 'gripper_required', True) is not True:
                raise ValueError('Grasp execution needs the gripper; set gripper_required=true in mobile.toml '
                                 '(or approach only: --without-gripper GAP_MM)')
            # Plans are in model space; the arm reports/accepts encoder values.
            off = np.asarray(context.get('joint_offsets_rad', [0.]*6), dtype=float)
            p = s.preflight()
            if drop_target is not None:
                from capstone_mobile.arm_cli import arm_identity
                if drop_target['pose']['arm'] != arm_identity(s):
                    raise ValueError('Drop pose belongs to a different controller or firmware; save a new pose')
                s.validate_pose(drop_target['pose']['joints_rad'], .08)
            if park_target is not None:
                from capstone_mobile.arm_cli import arm_identity
                if park_target['arm'] != arm_identity(s):
                    raise ValueError('Park pose belongs to a different controller or firmware; save a new pose')
                s.validate_pose(park_target['joints_rad'], .08)
            q0 = phases[0][1][0]
            if np.max(np.abs(np.asarray(p.joints)+off-q0)) > .075:
                raise ValueError('Current joints differ from planned start')
            captured = np.asarray(plan['observation'].get('q_capture'), dtype=float)
            if captured.shape != (6,) or not np.isfinite(captured).all() or np.max(np.abs(captured-q0)) > .075:
                raise ValueError('Plan start differs from capture-time joints')
            aperture = context['aperture_m']
            # Avoid an unplanned gripper opening at an arbitrary arm pose.
            if not without_gripper and abs(p.gripper_m-aperture) > GRIPPER_OPENING_TOLERANCE_M+1e-9:
                raise ValueError(f'Current gripper opening is {p.gripper_m*1000:.2f} mm; '
                                 f'plan requires {aperture*1000:.2f} +/- '
                                 f'{GRIPPER_OPENING_TOLERANCE_M*1000:.2f} mm. '
                                 'Run piper-arm park --move before capture/planning')
            # Fit to this connection's measured limits as well: captures may
            # predate a controller setting change, or have no stored readback.
            adjusted = copy.deepcopy(plan)
            selected = {name: adjusted['phases'][name] for name, _, _ in phases}
            self.firmware_timing = retime_to_firmware(selected, s.limit_records,
                                                     self.settings.max_velocity_rad_s)
            adjusted['firmware_timing'] = self.firmware_timing
            for name, timing in self.firmware_timing['phases'].items():
                if name in adjusted.get('phase_time_scales', {}):
                    adjusted['phase_time_scales'][name] *= timing['time_scale']
                if name in adjusted.get('phase_speedup', {}):
                    adjusted['phase_speedup'][name] /= timing['time_scale']
            self.effective_plan = adjusted
            phases = validate_plan(adjusted, context, stop_after=phases[-1][0])
            plan = adjusted
            for phase_name, samples, dt in phases:
                for q in samples:
                    s.validate_pose((q-off).tolist(), aperture)
                velocity = np.max(np.abs(np.diff(samples, axis=0)/dt), axis=0)
                for i, limits in enumerate(s.limit_records):
                    if velocity[i] > limits['max_velocity_rad_s']:
                        raise ValueError(f"Trajectory exceeds firmware velocity limit: {phase_name} {JOINTS[i]} "
                                         f"{velocity[i]:.6f} > {limits['max_velocity_rad_s']:.6f} rad/s")
                if len(samples) > 2:
                    acceleration = np.max(np.abs(np.diff(samples, n=2, axis=0)/dt**2), axis=0)
                    for i, limits in enumerate(s.limit_records):
                        if acceleration[i] > limits['max_acceleration_rad_s2']:
                            raise ValueError(f"Trajectory exceeds firmware acceleration limit: {phase_name} {JOINTS[i]} "
                                             f"{acceleration[i]:.6f} > {limits['max_acceleration_rad_s2']:.6f} rad/s^2")
            # FK check against the same pinned flange model used by hand-eye.
            from capstone_grasp.geometry import PiperModel, pose, pose_error
            old = Path(__file__).resolve().parents[3]/'rgbd_capture'
            if context.get('fk_backend') == 'urdf':
                from .calibration import flange_model
                model = flange_model(context, old/'models/piper_mdh.json')
                model.limits = model.limits + off[:, None]
                fk_joints = np.asarray(p.joints)+off
                if context.get('arm_kinematics'):
                    # The SDK's convenience FK is fixed to modern MDH; joint
                    # commands do not use it. Check the selected official chain
                    # against the actual planning URDF with a separate parser.
                    selected = getattr(s, 'config', {}).get('piper', {}).get('kinematic_urdf_sha256')
                    if selected != context['fk_urdf_sha256']:
                        raise ValueError('Execution session and planned URDF profile disagree')
                    from .review_geometry import ReviewGeometry
                    planning_config = Path(context['planning_urdf_path']).with_name('piper_physical.yml')
                    if digest(planning_config) != context['config_sha256']:
                        raise ValueError('Execution planning model changed')
                    reference = ReviewGeometry(planning_config).transforms(fk_joints)['flange_link']
                else:
                    sdk = s.driver.fk(list(p.joints))
                    reference = pose(sdk[:3], sdk[3:])
            else:
                model = PiperModel(old/'models/piper_mdh.json')
                fk_joints = p.joints
                sdk = s.driver.fk(list(p.joints))
                reference = pose(sdk[:3], sdk[3:])
            position, angle = pose_error(model.fk(fk_joints), reference)
            if position > .002 or angle > .02:
                raise ValueError('Execution reference and calibrated model FK disagree')
            reasons = readiness(plan, context, phases[-1][0], now=self.clock(), max_age=max_age)
            if reasons:
                raise ValueError('; '.join(reasons))
            if plan.get('motion_settings') is not None and plan['motion_settings'] != self.settings.record():
                raise ValueError('Motion settings changed since planning; generate a new plan')
            s.driver.set_speed_percent(self.settings.controller_speed_percent)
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
                self.stream_phase(name, samples, dt, off)
                if name == 'grasp':
                    gap = self.grip(0.)
                    if not gap < aperture-.002:
                        raise ValueError('No object detected by gripper gap')
                    self.events.append({'measured_grip_gap_m': gap})
            drop_result = None
            if drop_target is not None:
                # Reverse the already validated grasp segment while holding the
                # object. Encoder offsets and the phase timing remain identical.
                _, grasp_samples, grasp_dt = phases[-1]
                self.stream_phase('retreat', grasp_samples[::-1].copy(), grasp_dt, off)
                from capstone_mobile.arm_cli import drop
                event = dict(phase='drop', side=drop_target['side'], status='running')
                self.events.append(event)
                started = self.clock()
                try:
                    # [2026-12-09 sort speed] speedup=DROP_RETURN_SPEEDUP (was 1): drop ran at 20% / 0.24 rad/s
                    # while the approach already runs at 40%. Backup: robot_stack/backups/sort-speed-20261209/orig/
                    drop_result = drop(s, Path(drop_target['pose_file']), drop_target['side'], move=True,
                                       speed_scale=self.settings.speed_scale, pose_record=drop_target['pose'],
                                       speedup=DROP_RETURN_SPEEDUP)
                    drop_result['retreat_applied'] = True
                    event.update(status='completed', target_reached=drop_result['target_reached'],
                                 gripper_opened=drop_result['gripper_opened'])
                except BaseException as exc:
                    event.update(status='failed', error=f'{type(exc).__name__}: {exc}')
                    raise
                finally:
                    event['elapsed_s'] = self.clock()-started
            park_result = None
            if park_target is not None:
                if (not drop_result or drop_result.get('status') != 'completed'
                        or drop_result.get('target_reached') is not True
                        or drop_result.get('gripper_opened') is not True):
                    raise ValueError('Return to park requires confirmed basket arrival and gripper opening')
                from capstone_mobile.arm_cli import park
                event = dict(phase='return', status='running')
                self.events.append(event)
                started = self.clock()
                try:
                    park_result = park(s, Path('pinned-park-pose.json'), move=True,
                        speed_scale=self.settings.speed_scale, pose_record=park_target, stabilize_start=True,
                        speedup=DROP_RETURN_SPEEDUP)   # [2026-12-09 sort speed] was speedup 1
                    if park_result.get('target_reached') is not True or park_result.get('gripper_opened') is not True:
                        raise ValueError('Park return did not confirm arrival and gripper opening')
                    event.update(status='completed', target_reached=True, gripper_opened=True)
                    event['start_checks'] = park_result.get('start_checks', [])
                except BaseException as exc:
                    event.update(status='failed', error=f'{type(exc).__name__}: {exc}')
                    if hasattr(exc, 'park_start_checks'):
                        event['start_checks'] = exc.park_start_checks
                    raise
                finally:
                    event['elapsed_s'] = self.clock()-started
            self.hold()
            result = {'status': 'completed', 'events': self.events,
                      'timing_mode': 'monotonic timed joint stream; settle at phase endpoints',
                      'motion_settings': self.settings.record(), 'firmware_timing': self.firmware_timing}
            if drop_result is not None:
                result.update(drop_bin=drop_target['side'], drop=drop_result)
            if park_result is not None:
                result['return'] = park_result
            return result
        finally:
            if self.armed:
                try:
                    self.hold()
                except Exception as exc:
                    self.events.append({'hold_failed': str(exc)})
                    print('Hold unavailable: '+str(exc), file=sys.stderr)


def dispatch(root, plan_path, robot, *, move=False, stop_after='approach', out=None, max_age=DEFAULT_MAX_AGE_S,
             finger_gap_mm=None, mobile_config=None, drop_target=None, park_target=None):
    plan = json.loads(plan_path.read_text())
    context = model_context(robot)
    phases = validate_plan(plan, context, stop_after=stop_after)
    reasons = readiness(plan, context, stop_after, max_age=max_age)
    target = None
    if drop_target is not None:
        target = read_drop_target(drop_target)
        validate_drop_request(target['side'], stop_after, finger_gap_mm)
    park_record = None
    if park_target is not None:
        park_record = read_park_target(park_target)
        if target is None:
            raise ValueError('Return to park requires --drop-bin')
    if finger_gap_mm is not None:
        try:
            check_without_gripper(stop_after, finger_gap_mm, context['aperture_m'])
        except ValueError as exc:
            reasons.append(str(exc))
    report = {'motion_commands_sent': False, 'stop_after': stop_after, 'max_age_s': max_age,
              'without_gripper_finger_gap_mm': finger_gap_mm,
              'samples': sum(len(q) for _, q, _ in phases), 'ready': not reasons, 'reasons': reasons}
    if target is not None:
        report['drop'] = dict(side=target['side'], target_file=str(Path(drop_target).resolve()),
                              goal_deg=np.degrees(target['pose']['joints_rad']).tolist(),
                              post_grasp_phases=['retreat', 'drop'], held_object_collision_checked=False)
    if park_record is not None:
        report['return'] = dict(target_file=str(Path(park_target).resolve()),
                                goal_deg=np.degrees(park_record['joints_rad']).tolist(),
                                collision_check='existing park CAD check at execution')
    if not move:
        return report
    if reasons:
        raise ValueError('; '.join(reasons))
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
    if drop_target is not None:
        command += ['--drop-target', str(Path(drop_target).resolve())]
    if park_target is not None:
        command += ['--park-target', str(Path(park_target).resolve())]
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
    parser.add_argument('--drop-target', type=Path)
    parser.add_argument('--park-target', type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text()); context = model_context(args.robot)
    phases = validate_plan(plan, context, stop_after=args.stop_after)
    reasons = readiness(plan, context, args.stop_after, max_age=args.max_age)
    if reasons:
        raise ValueError('; '.join(reasons))
    target = read_drop_target(args.drop_target) if args.drop_target is not None else None
    if target is not None:
        validate_drop_request(target['side'], args.stop_after, args.finger_gap_mm)
    park_target = read_park_target(args.park_target) if args.park_target is not None else None
    if park_target is not None and target is None:
        raise ValueError('Return to park requires a drop target')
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
            report['firmware_limits'] = session.limit_records
            if session.limit_readback_retries:
                report['firmware_limit_retries'] = session.limit_readback_retries
            executor = PiperExecutor(session)
            report.update(executor.run(plan, context, phases, max_age=args.max_age,
                                       finger_gap_mm=args.finger_gap_mm, drop_target=target,
                                       park_target=park_target))
    except BaseException as exc:
        report['error'] = str(exc)
        raise
    finally:
        if executor:
            report.update(motion_commands_sent=executor.armed, events=executor.events,
                          firmware_timing=executor.firmware_timing)
            if executor.effective_plan is not None:
                from .diagnostics import atomic_json
                executed_plan = args.out.with_name(args.out.stem+'-plan.json')
                atomic_json(executed_plan, executor.effective_plan)
                report['execution_plan'] = str(executed_plan)
        args.out.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    worker_main()
