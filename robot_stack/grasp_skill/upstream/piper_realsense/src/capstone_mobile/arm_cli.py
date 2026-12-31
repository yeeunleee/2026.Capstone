"""Operator commands for PiPER posture and joint torque."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .canbus import HardwareError, adapter_lock, find_adapter, require_link
from .config import load_config, project_root
from .piper import DRIVER_IDS, GRIPPER_ID, JOINT_IDS, LEADER_IDS, MOTOR_ENABLED, STATUS_ID, PiperSession
from .teleop import JogController


PARK_MARGIN = math.radians(3)
PATH_STEP_RAD = .006  # sum of absolute joint differences
START_TOLERANCE = .002
SETTLE_TOLERANCE = .003
TRACKING_LIMIT = .018
REST_J2_MAX = math.radians(6)
REST_J3_LOWER_MARGIN = math.radians(3)
START_LIMIT_MARGIN = math.radians(3)
ENTRY_INSET = math.radians(1)


def joint_report(session):
    frames = session.monitor.fresh_frames((*JOINT_IDS, *DRIVER_IDS, STATUS_ID), session.max_age)
    joints = session.monitor.joint_angles(frames)
    try:
        session.validate_metadata()
        limit_error = None
    except HardwareError as exc:
        limit_error = str(exc)
    limits = session.limits if limit_error is None else [(None, None)] * 6
    rows = []
    for i, (q, (lo, hi), key) in enumerate(zip(joints, limits, DRIVER_IDS, strict=True), 1):
        status = frames[key][1][5]
        margin = None if lo is None else min(q-lo, hi-q)
        rows.append(dict(joint=i, angle_deg=round(math.degrees(q), 3),
                         limits_deg=None if lo is None else [math.degrees(lo), math.degrees(hi)],
                         signed_margin_deg=None if margin is None else round(math.degrees(margin), 3),
                         within_limits=None if margin is None else margin >= 0,
                         torque_enabled=bool(status & MOTOR_ENABLED), driver_flags=f'0x{status:02X}'))
    return dict(arm_status=frames[STATUS_ID][1].hex(), interface=session.interface,
                firmware=session.firmware, limit_error=limit_error, joints=rows)


def stable_pose(session, *, enabled=False, target=None, grip=None, timeout=3., dwell=.2,
                observe_only=False, entry_start=None):
    deadline = session.clock()+timeout
    reference = stable_since = None
    while session.clock() < deadline:
        pose = session.observe_pose() if observe_only else session.pose(require_enabled=enabled)
        if enabled and not all(pose.enabled):
            raise HardwareError('An arm joint lost torque enable')
        frames = session.monitor.fresh_frames(JOINT_IDS, session.max_age)
        observed_at = min(frames[key][0] for key in JOINT_IDS)
        if grip is not None and abs(pose.gripper_m-grip) > .002:
            raise HardwareError('Gripper opening changed during park')
        if entry_start is not None:
            check_entry_tracking(pose.joints, entry_start, target)
        elif target is not None and max(abs(a-b) for a, b in zip(pose.joints, target)) > TRACKING_LIMIT:
            raise HardwareError('Joint following error exceeded the limit; park stopped')
        near = target is None or max(abs(a-b) for a, b in zip(pose.joints, target)) <= SETTLE_TOLERANCE
        if not near:
            reference = stable_since = None
        elif reference is None or max(abs(a-b) for a, b in zip(pose.joints, reference)) > .001:
            reference, stable_since = pose.joints, observed_at
        elif observed_at-stable_since >= dwell:
            if entry_start is not None:
                try:
                    session.validate_pose(pose.joints, pose.gripper_m)
                except HardwareError:
                    session.sleep(.02)
                    continue
            return pose
        session.sleep(.02)
    raise HardwareError('Joint feedback did not settle in time')


def hold(session, config):
    session.validate_metadata()
    pose = stable_pose(session)
    if all(pose.enabled):
        session.command(pose.joints, pose.gripper_m, 1., move_gripper=False)
        target = pose.joints
    else:
        if any(pose.enabled):
            raise HardwareError('Only some joints are enabled; support the arm and release before rearming')
        controller = JogController(session, config, arm_only=True, clock=session.clock, sleep=session.sleep)
        controller.arm(reference_joints=pose.joints)
        target, _ = controller.target
    return stable_pose(session, enabled=True, target=target)


def release(session):
    # Stop/disable must remain available when joint angles or gripper feedback
    # fail the motion preflight. Success still requires post-command CAN feedback.
    session.check_communication()
    frames = session.monitor.fresh_frames(DRIVER_IDS, session.max_age)
    if any(key in frames and session.clock()-frames[key][0] <= session.max_age for key in LEADER_IDS):
        raise HardwareError('External arm control detected; stop it before releasing torque')
    for joint in range(1, 7):
        session.driver.disable(joint)
    session.gripper.disable_gripper()
    started = session.clock()
    while session.clock()-started < 2.:
        try:
            frames = session.monitor.fresh_frames((*DRIVER_IDS, GRIPPER_ID), session.max_age, after=started)
        except HardwareError:
            session.sleep(.04)
            continue
        arm_disabled = all(not (frames[key][1][5] & MOTOR_ENABLED) for key in DRIVER_IDS)
        gripper_disabled = not (frames[GRIPPER_ID][1][6] & MOTOR_ENABLED)
        if arm_disabled and gripper_disabled:
            return
        session.sleep(.04)
    raise HardwareError('Torque release unconfirmed for arm or gripper; keep the arm supported')


def arm_identity(session):
    firmware = session.firmware or {}
    return dict(adapter_serial=session.config['piper']['adapter_serial'],
                **{key: firmware.get(key) for key in
                   ('hardware_version', 'software_version', 'production_date', 'node_number')})


def write_pose(path, record, *, replace):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(record, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.close()
            if replace:
                temporary.replace(path)
            else:
                os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def check_park_goal(session, joints, grip):
    session.validate_pose(joints, grip)
    for i, (value, (lo, hi)) in enumerate(zip(joints, session.limits, strict=True), 1):
        if min(value-lo, hi-value) < PARK_MARGIN:
            raise HardwareError(f'J{i} requires at least 3 degrees from either limit at the park pose')


def check_path(samples, grip, tray_yaw_deg, *, recover_rest=False):
    workspace = project_root().parent
    python = workspace/'grasp_pipeline/.venv/bin/python'
    if not python.is_file():
        raise HardwareError('Parking collision check requires the workspace grasp_pipeline environment')
    checker = Path(__file__).with_name('park_collision.py')
    proc = subprocess.run([str(python), str(checker), str(workspace)], text=True, capture_output=True,
                          input=json.dumps({'samples': samples, 'aperture_m': grip,
                                            'tray_yaw_deg': tray_yaw_deg,
                                            'recover_rest': recover_rest}), timeout=45)
    if proc.returncode:
        detail = proc.stderr.strip().splitlines()
        raise HardwareError(detail[-1] if detail else 'Parking collision check failed')
    return json.loads(proc.stdout)


def save_park(session, file, *, replace=False, tray_yaw_deg=None):
    if file.exists() and not replace:
        raise HardwareError(f'{file} already exists; use save-park --replace to update it')
    session.validate_metadata()
    arm = arm_identity(session)
    if tray_yaw_deg is None and replace and file.is_file():
        try:
            previous = json.loads(file.read_text())
        except json.JSONDecodeError:
            previous = None
        if isinstance(previous, dict) and previous.get('version') == 1 and previous.get('arm') == arm:
            tray_yaw_deg = previous.get('tray_yaw_deg')
    pose = stable_pose(session)
    check_park_goal(session, pose.joints, pose.gripper_m)
    clearance = check_path([pose.joints], pose.gripper_m, tray_yaw_deg)
    measured = stable_pose(session)
    if (max(abs(a-b) for a, b in zip(measured.joints, pose.joints)) > START_TOLERANCE
            or abs(measured.gripper_m-pose.gripper_m) > .002):
        raise HardwareError('Arm or gripper moved during pose capture; save again')
    record = dict(version=1, arm=arm, joints_rad=pose.joints,
                  saved_at=datetime.now(timezone.utc).isoformat(), clearance=clearance,
                  tray_yaw_deg=tray_yaw_deg)
    write_pose(file, record, replace=replace)
    return record


def joint_segment(start, goal):
    delta = [b-a for a, b in zip(start, goal, strict=True)]
    count = max(1, math.ceil(sum(map(abs, delta))/PATH_STEP_RAD))
    return [tuple(a+d*i/count for a, d in zip(start, delta)) for i in range(count)] + [tuple(goal)]


def park_path(session, start, goal, yaw):
    q = start.joints
    lo, hi = session.limits[2]
    rest = (not any(start.enabled) and 0 <= q[1] <= REST_J2_MAX and q[2] >= hi-REST_J3_LOWER_MARGIN
            and abs(hi) < 1e-8)
    check_park_goal(session, goal, start.gripper_m)
    entry = list(q)
    outside = []
    for index, (value, (lower, upper)) in enumerate(zip(q, session.limits, strict=True)):
        if not math.isfinite(value):
            session.validate_pose(q, start.gripper_m)
        if lower <= value <= upper:
            continue
        excess = max(lower-value, value-upper)
        existing_j3_recovery = index == 2 and rest and value > upper
        if any(start.enabled) or (excess > START_LIMIT_MARGIN and not existing_j3_recovery):
            session.validate_pose(q, start.gripper_m)
        # Only the observed torque-off start may exceed a limit. Command a
        # target far enough inside it that normal settling cannot leave the
        # feedback just outside zero for the entire startup wait.
        inward = min(ENTRY_INSET, (upper-lower)/2)
        entry[index] = lower+inward if value < lower else upper-inward
        outside.append(index)
    session.validate_pose(entry, start.gripper_m)
    candidates = [tuple(entry)]
    rest = rest or bool(outside)
    if 2 in outside:
        # Retain collision-checked shoulder-lift alternatives for a folded arm.
        for lift_deg in (0., 1.5, 3.):
            lifted = entry.copy()
            lifted[1] += min(math.radians(lift_deg), max(0., goal[1]-entry[1]))
            session.validate_pose(lifted, start.gripper_m)
            target = tuple(lifted)
            if target not in candidates:
                candidates.append(target)

    errors = []
    for entry in candidates:
        path = joint_segment(entry, goal)
        for target in path:
            session.validate_pose(target, start.gripper_m)
        prefix = [] if entry == q else joint_segment(q, entry)[:-1]
        try:
            clearance = check_path(prefix+path, start.gripper_m, yaw, recover_rest=rest)
        except HardwareError as exc:
            errors.append(str(exc))
            continue
        return path, clearance
    raise HardwareError('No checked route from the current pose. '+errors[-1])


def check_entry_tracking(measured, start, target):
    # Enable feedback and joint response arrive independently. Each joint may
    # progress between its measured start and the valid entry target without
    # sharing one interpolation fraction with every other joint. Use the same
    # bounded following tolerance as normal motion, rather than settle precision.
    errors = [max(min(a,b)-q, q-max(a,b), 0.)
              for q, a, b in zip(measured, start, target, strict=True)]
    if not all(math.isfinite(q) for q in measured) or max(errors) > TRACKING_LIMIT:
        raise HardwareError('Arm left the startup tracking bounds')


def enable_for_park(session, start, entry):
    session.command(entry, start.gripper_m, 1., move_gripper=False)
    started = session.clock()
    for joint in range(1, 7):
        session.driver.enable(joint)
    while session.clock()-started < 3.:
        try:
            observed = session.observe_pose(enabled_after=started)
        except HardwareError as exc:
            if 'Waiting for fresh post-enable' not in str(exc):
                raise
        else:
            check_entry_tracking(observed.joints, start.joints, entry)
            if all(observed.enabled):
                return stable_pose(session, enabled=True, target=entry, grip=start.gripper_m,
                                   observe_only=True, entry_start=start.joints)
        session.sleep(.02)
    raise HardwareError('Torque enable could not be confirmed for all six joints')


def park(session, file, *, move):
    record = json.loads(file.read_text())
    if record.get('version') != 1 or record.get('arm') != arm_identity(session):
        raise HardwareError('Park pose belongs to a different controller or firmware; save a new pose')
    yaw = record.get('tray_yaw_deg')
    if move and yaw is None:
        raise HardwareError(f'{file}: tray yaw is unset; at the intended park pose, run '
                            'save-park --replace --tray-yaw-deg DEG before moving')
    goal = record['joints_rad']
    session.validate_metadata()
    start = stable_pose(session, observe_only=True)
    if any(start.enabled) and not all(start.enabled):
        raise HardwareError('Torque is enabled on only some joints; check the arm state')
    path, clearance = park_path(session, start, goal, yaw)
    result = dict(waypoints=len(path), goal_deg=list(map(math.degrees, goal)),
                  clearance=clearance, will_enable=not any(start.enabled),
                  first_command_deg=list(map(math.degrees, path[0])), motion_commands_sent=False)
    if not move:
        return result

    recent = stable_pose(session, observe_only=True, grip=start.gripper_m)
    startup = path[0] != start.joints or clearance.get('initial_violations_recovered')
    start_tolerance = math.radians(.03) if startup else START_TOLERANCE
    if recent.enabled != start.enabled or max(abs(a-b) for a, b in zip(recent.joints, start.joints)) > start_tolerance:
        raise HardwareError('Starting pose changed during the collision check; run park again')
    session.driver.set_speed_percent(5)
    velocity = min(.06, *(r['max_velocity_rad_s'] for r in session.limit_records))
    try:
        if not any(start.enabled):
            enable_for_park(session, start, path[0])
        previous = path[0]
        for q in path[1:]:
            pose = session.pose(require_enabled=True)
            if (abs(pose.gripper_m-start.gripper_m) > .002
                    or max(abs(a-b) for a, b in zip(pose.joints, previous)) > SETTLE_TOLERANCE):
                raise HardwareError('Arm or gripper drifted from its checked path')
            session.command(q, pose.gripper_m, 1., move_gripper=False)
            dwell = max(.04, max(abs(a-b) for a, b in zip(q, previous))/velocity)
            stable_pose(session, enabled=True, target=q, grip=start.gripper_m, dwell=dwell)
            previous = q
        final = stable_pose(session, enabled=True, target=goal, grip=start.gripper_m)
    except BaseException:
        try:
            current = session.pose(require_enabled=True)
            session.command(current.joints, current.gripper_m, 1., move_gripper=False)
        except Exception as exc:
            print(f'Position hold could not be confirmed: {exc}', file=sys.stderr)
        raise
    result.update(motion_commands_sent=True, reached_deg=list(map(math.degrees, final.joints)), torque_enabled=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description='PiPER joint torque and supervised parking')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--pose-file', type=Path, help='Park pose JSON path')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('status', help='Read joint angles, limits and torque state')
    sub.add_parser('hold', help='Enable and hold the current measured pose')
    sub.add_parser('release', help='Disable all six arm motors and the gripper; support the arm first')
    save = sub.add_parser('save-park', help='Check and save the current pose for parking')
    save.add_argument('--replace', action='store_true', help='Replace an existing saved pose')
    save.add_argument('--tray-yaw-deg', type=float,
                      help='Measured Scout forward yaw in PiPER base axes, required for motion')
    go = sub.add_parser('park', help='Check the route to the saved pose')
    go.add_argument('--move', action='store_true', help='Enable arm torque if needed and follow the checked route')
    args = parser.parse_args(argv)
    try:
        config_path = args.config or Path(os.environ.get('CAPSTONE_MOBILE_CONFIG') or
                                          project_root()/'config/mobile.toml')
        config = load_config(config_path)
        config['piper']['gripper_required'] = False
        config['teleop']['speed_percent'] = 5
        pose_file = args.pose_file or config_path.expanduser().resolve().with_name('park_pose.json')
        piper = config['piper']
        with adapter_lock(piper['adapter_serial']):
            iface = find_adapter(piper['adapter_serial'])
            require_link(iface, piper.get('bitrate', 1_000_000))
            session = PiperSession(iface, config)
            try:
                session.connect()
                if args.command == 'status':
                    result = joint_report(session)
                elif args.command == 'hold':
                    result = dict(torque_enabled=True, holding_deg=list(map(math.degrees, hold(session, config).joints)))
                elif args.command == 'release':
                    print('Releasing arm and gripper torque. Keep the arm supported.', file=sys.stderr, flush=True)
                    release(session)
                    result = dict(released_joints=[1, 2, 3, 4, 5, 6], torque_enabled=False,
                                  gripper_torque_enabled=False)
                elif args.command == 'save-park':
                    result = save_park(session, pose_file, replace=args.replace,
                                       tray_yaw_deg=args.tray_yaw_deg)
                    result['pose_file'] = str(pose_file)
                else:
                    if not pose_file.is_file():
                        raise HardwareError(f'No saved park pose at {pose_file}; run piper-arm save-park first')
                    result = park(session, pose_file, move=args.move)
            finally:
                session.disconnect()
    except KeyboardInterrupt:
        print('PiPER command interrupted.', file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f'PiPER command blocked: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
