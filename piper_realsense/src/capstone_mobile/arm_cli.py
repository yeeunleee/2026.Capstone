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
from .motion import resolve_speed_scale
from .piper import DRIVER_IDS, GRIPPER_ID, JOINT_IDS, LEADER_IDS, MOTOR_ENABLED, STATUS_ID, PiperSession
from .teleop import JogController


PARK_MARGIN = math.radians(3)
PATH_STEP_RAD = .006  # sum of absolute joint differences
START_TOLERANCE = .075
SETTLE_TOLERANCE = .075
TRACKING_LIMIT = .018
# Once arrival is confirmed, allow the existing tracking margin during release.
PARK_HOLD_TOLERANCE = TRACKING_LIMIT
REST_J2_MAX = math.radians(6)
REST_J3_LOWER_MARGIN = math.radians(3)
START_LIMIT_MARGIN = math.radians(3)
ENTRY_INSET = math.radians(1)
PARK_COMMAND_INTERVAL = .05
PARK_PROGRESS_STEP = .0005
PARK_PROGRESS_WAIT = 2.
PARK_GRIPPER_OPENING_M = .08
PARK_GRIPPER_TOLERANCE_M = .02
PARK_START_CHECK_ATTEMPTS = 3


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


def stable_pose(session, *, enabled=False, target=None, grip=None, timeout=10., dwell=.2,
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
        controller = JogController(session, config, arm_only=True, speed_scale=resolve_speed_scale(),
                                   clock=session.clock, sleep=session.sleep)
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


def save_drop(session, file, side, *, replace=False):
    """Record stationary encoder joints without commanding the arm or gripper."""
    if side not in ('left', 'right'):
        raise ValueError('Drop side must be left or right')
    if file.exists() and not replace:
        raise HardwareError(f'{file} already exists; use save-drop {side} --replace to update it')
    session.validate_metadata()
    pose = stable_pose(session)
    record = dict(version=1, kind='drop_pose', side=side, arm=arm_identity(session),
                  joint_space='encoder', joint_names=[f'joint{i}' for i in range(1, 7)],
                  joints_rad=pose.joints, saved_at=datetime.now(timezone.utc).isoformat())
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


def park_feedback(session, grip, *, entry_start=None, entry_target=None, check_gripper_width=True):
    """Read hardware state without treating command/feedback lag as a fault."""
    pose = session.observe_pose() if entry_start is not None else session.pose(require_enabled=True)
    if not all(pose.enabled):
        raise HardwareError('An arm joint lost torque enable')
    if check_gripper_width and abs(pose.gripper_m-grip) > .002:
        raise HardwareError('Gripper opening changed during park '
                            f'(start {grip*1000:.2f} mm, measured {pose.gripper_m*1000:.2f} mm; limit 2 mm)')
    if entry_start is not None:
        check_entry_tracking(pose.joints, entry_start, entry_target)
    return pose


def finish_park_target(session, target, grip, *, entry_start=None, check_gripper_width=True):
    """Keep commanding the final target while feedback makes progress.

    A stationary residual is reported to the caller, never treated as proof of
    arrival and never replaced by a hold-at-current-position command.
    """
    best = math.inf
    progressed_at = session.clock()
    arrived_at = None
    while True:
        pose = park_feedback(session, grip, entry_start=entry_start, entry_target=target,
                             check_gripper_width=check_gripper_width)
        now = session.clock()
        error = max(abs(a-b) for a, b in zip(pose.joints, target))
        if error <= SETTLE_TOLERANCE:
            arrived_at = now if arrived_at is None else arrived_at
            if now-arrived_at >= .2:
                return pose
        else:
            arrived_at = None
        if best-error >= PARK_PROGRESS_STEP:
            best, progressed_at = error, now
        if now-progressed_at >= PARK_PROGRESS_WAIT:
            return pose
        session.command(target, grip, 1., move_gripper=False)
        session.sleep(PARK_COMMAND_INTERVAL)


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
                # An in-range released start needs enable feedback, not a
                # stop-and-settle wait at the exact same measured position.
                if tuple(entry) == tuple(start.joints):
                    session.validate_pose(observed.joints, observed.gripper_m)
                    return observed
                pose = finish_park_target(session, entry, start.gripper_m, entry_start=start.joints)
                session.validate_pose(pose.joints, pose.gripper_m)
                return pose
        session.sleep(.02)
    raise HardwareError('Torque enable could not be confirmed for all six joints')


def open_park_gripper(session, goal):
    """Open at the reached park pose and confirm fresh, settled feedback."""
    session.validate_pose(goal, PARK_GRIPPER_OPENING_M)
    session.check_communication()
    # Arm CLI sessions keep gripper control off until this checked final pose.
    session.gripper.move_gripper_m(value=PARK_GRIPPER_OPENING_M, force=1.)
    deadline = session.clock()+4.
    reference = stable_since = None
    measured = None
    while session.clock() < deadline:
        pose = session.pose(require_enabled=True)
        errors = [abs(a-b) for a, b in zip(pose.joints, goal)]
        joint = max(range(len(errors)), key=errors.__getitem__)
        if errors[joint] > PARK_HOLD_TOLERANCE:
            raise HardwareError('Arm left the park pose while opening the gripper '
                                f'(J{joint+1} error {errors[joint]:.6f} rad; '
                                f'limit {PARK_HOLD_TOLERANCE:.6f} rad)')
        measured = pose.gripper_m
        if (pose.gripper_enabled and
                abs(measured-PARK_GRIPPER_OPENING_M) <= PARK_GRIPPER_TOLERANCE_M+1e-9):
            if reference is None or abs(measured-reference) > .0005:
                reference, stable_since = measured, session.clock()
            elif session.clock()-stable_since >= .2:
                return pose
        else:
            reference = stable_since = None
        session.sleep(.05)
    raise HardwareError(f'Park gripper did not reach 80 +/- 20 mm; measured {measured*1000:.2f} mm')


# [2026-12-09 sort speed] Optional multiplier for the pick-and-sort drop/return moves only.
# Default 1 keeps every other caller (piper-arm CLI, teleop, physical return) unchanged.
# Backup: robot_stack/backups/sort-speed-20261209/orig/arm_cli.py
MAX_SPEEDUP = 2.


def resolve_speedup(speedup):
    if isinstance(speedup, bool) or not isinstance(speedup, (int, float)) or not 1. <= speedup <= MAX_SPEEDUP:
        raise HardwareError(f'speedup must be within [1, {MAX_SPEEDUP:g}]')
    return float(speedup)


def controller_speed_percent(speed_scale, speedup=1.):
    # [2026-12-09 sort speed] was: max(1, round(5*speed_scale)); 40 is the pick-motion ceiling.
    return min(40, max(1, round(5*speed_scale*resolve_speedup(speedup))))


def joint_path_steps(session, path, speed_scale, speedup=1.):
    """Use the same timed targets for preview and execution."""
    speed_scale = resolve_speed_scale(speed_scale)
    # [2026-12-09 sort speed] speedup multiplies the streamed joint velocity (default 1 = unchanged).
    fast = speed_scale*resolve_speedup(speedup)
    velocity = min(.06*fast, *(r['max_velocity_rad_s'] for r in session.limit_records))
    return [(q, max(.04/fast, max(abs(a-b) for a, b in zip(q, p))/velocity))
            for p, q in zip(path, path[1:])]


def follow_joint_path(session, path, grip, *, speed_scale=1., check_gripper_width=True, speedup=1.):
    """Stream low-speed encoder targets, then confirm the final measured pose."""
    for q, dwell in joint_path_steps(session, path, speed_scale, speedup):
        pose = park_feedback(session, grip, check_gripper_width=check_gripper_width)
        session.command(q, pose.gripper_m, 1., move_gripper=False)
        until = session.clock()+dwell
        while session.clock() < until:
            park_feedback(session, grip, check_gripper_width=check_gripper_width)
            remaining = until-session.clock()
            if remaining > 0:
                session.sleep(min(PARK_COMMAND_INTERVAL, remaining))
    # Send the saved target explicitly even for a zero-length move.
    session.command(path[-1], grip, 1., move_gripper=False)
    return finish_park_target(session, path[-1], grip, check_gripper_width=check_gripper_width)


def drop(session, file, side, *, move=False, speed_scale=None, pose_record=None, speedup=1.):
    """Move directly to a taught drop pose; open only after measured arrival.

    This joint-space move has no automatic retreat or CAD/object-size checks.
    """
    speed_scale = resolve_speed_scale(speed_scale)
    # Combined pick-and-drop pins the record before grasping, so re-teaching a
    # pose during execution cannot change the destination of a held object.
    record = json.loads(file.read_text()) if pose_record is None else pose_record
    if (side not in ('left', 'right') or record.get('version') != 1
            or record.get('kind') != 'drop_pose' or record.get('side') != side
            or record.get('joint_space') != 'encoder'
            or record.get('joint_names') != [f'joint{i}' for i in range(1, 7)]):
        raise HardwareError(f'Invalid {side} drop pose; run save-drop {side} again')
    if record.get('arm') != arm_identity(session):
        raise HardwareError('Drop pose belongs to a different controller or firmware; save a new pose')
    session.validate_metadata()
    goal = record['joints_rad']
    session.validate_pose(goal, PARK_GRIPPER_OPENING_M)
    start = stable_pose(session)
    if any(start.enabled) and not all(start.enabled):
        raise HardwareError('Torque is enabled on only some joints; check the arm state')
    path = joint_segment(start.joints, goal)
    for q in path:
        session.validate_pose(q, start.gripper_m)
    duration = sum(dwell for _, dwell in joint_path_steps(session, path, speed_scale, speedup))
    controller_speed = controller_speed_percent(speed_scale, speedup)   # [2026-12-09 sort speed]
    result = dict(status='preview', side=side, pose_file=str(file),
                  start_deg=list(map(math.degrees, start.joints)), goal_deg=list(map(math.degrees, goal)),
                  waypoints=len(path), estimated_move_s=duration, speed_scale=speed_scale,
                  controller_speed_percent=controller_speed, speedup=resolve_speedup(speedup),
                  will_enable=not any(start.enabled), gripper_target_mm=PARK_GRIPPER_OPENING_M*1000,
                  collision_checked=False, retreat_applied=False, motion_commands_sent=False,
                  gripper_opened=False, gripper_start_mm=start.gripper_m*1000,
                  gripper_width_lock_checked=False)
    if not move:
        return result

    recent = session.pose()
    if (recent.enabled != start.enabled
            or max(abs(a-b) for a, b in zip(recent.joints, start.joints)) > START_TOLERANCE):
        raise HardwareError('Starting pose changed before drop; run drop again')
    opening_started = False
    try:
        session.driver.set_speed_percent(controller_speed)
        if not any(start.enabled):
            enable_for_park(session, start, path[0])
        # A closed gripper can keep squeezing/reseating a held object as the
        # wrist moves. Keep its existing command; do not require a fixed gap as
        # empty-gripper parking does. Feedback faults/torque checks still run.
        final = follow_joint_path(session, path, start.gripper_m, speed_scale=speed_scale,
                                  check_gripper_width=False, speedup=speedup)
        if max(abs(a-b) for a, b in zip(final.joints, goal)) > SETTLE_TOLERANCE:
            raise HardwareError('Drop target not reached; gripper was not opened')
        opening_started = True
        final = open_park_gripper(session, goal)
        # Allow the released object to fall before ending the command.
        session.sleep(.5)
        final = session.pose(require_enabled=True)
        errors = [abs(a-b) for a, b in zip(final.joints, goal)]
        joint = max(range(len(errors)), key=errors.__getitem__)
        if errors[joint] > PARK_HOLD_TOLERANCE:
            raise HardwareError('Arm left the drop pose after opening the gripper '
                                f'(J{joint+1} error {errors[joint]:.6f} rad; '
                                f'limit {PARK_HOLD_TOLERANCE:.6f} rad)')
        if (not final.gripper_enabled
                or abs(final.gripper_m-PARK_GRIPPER_OPENING_M) > PARK_GRIPPER_TOLERANCE_M+1e-9):
            raise HardwareError('Gripper opening was not maintained at the drop pose')
    except BaseException:
        try:
            current = session.pose(require_enabled=True)
            session.command(current.joints, current.gripper_m, 1., move_gripper=False)
            if opening_started:
                session.gripper.move_gripper_m(value=current.gripper_m, force=1.)
        except Exception as exc:
            print(f'Position hold could not be confirmed: {exc}', file=sys.stderr)
        raise
    result.update(status='completed', motion_commands_sent=True, target_reached=True,
                  reached_deg=list(map(math.degrees, final.joints)),
                  goal_error_deg=[math.degrees(a-b) for a, b in zip(final.joints, goal)],
                  torque_enabled=True, gripper_opened=True, gripper_opening_mm=final.gripper_m*1000)
    return result


def checked_park_start(session, goal, yaw, *, move, stabilize_start=False):
    """Discard a path whose measured start changed; only execute a fresh check.

    Automatic post-drop returns first wait for stationary, enabled feedback.
    They may rebuild the entire CAD check up to three times. Torque/gripper
    changes and collision failures are never retried as joint settling.
    """
    checks = []
    attempts = PARK_START_CHECK_ATTEMPTS if move and stabilize_start else 1

    def fail(message):
        error = HardwareError(message)
        error.park_start_checks = checks
        raise error

    for attempt in range(attempts):
        if move and stabilize_start:
            try:
                start = stable_pose(session, enabled=True)
            except HardwareError as exc:
                exc.park_start_checks = checks
                raise
        else:
            start = session.observe_pose()
        if any(start.enabled) and not all(start.enabled):
            fail('Torque is enabled on only some joints; check the arm state')
        started = session.clock()
        try:
            path, clearance = park_path(session, start, goal, yaw)
            check_park_goal(session, goal, PARK_GRIPPER_OPENING_M)
            opening_clearance = check_path([goal], PARK_GRIPPER_OPENING_M, yaw)
        except HardwareError as exc:
            exc.park_start_checks = checks
            raise
        if not move:
            return start, path, clearance, opening_clearance, checks
        recent = session.observe_pose()
        delta = [b-a for a, b in zip(start.joints, recent.joints, strict=True)]
        joint = max(range(6), key=lambda index: abs(delta[index]))
        tolerance = START_TOLERANCE
        checks.append(dict(attempt=attempt+1, start_rad=list(start.joints), recent_rad=list(recent.joints),
                           delta_rad=delta, max_delta_rad=abs(delta[joint]), joint=f'J{joint+1}',
                           tolerance_rad=tolerance, start_enabled=list(start.enabled),
                           recent_enabled=list(recent.enabled), start_gripper_m=start.gripper_m,
                           recent_gripper_m=recent.gripper_m, check_elapsed_s=session.clock()-started,
                           accepted=False))
        if abs(recent.gripper_m-start.gripper_m) > .002:
            fail('Gripper opening changed before park')
        if recent.enabled != start.enabled:
            fail('Torque state changed during the collision check; park stopped')
        if stabilize_start and session.gripper_required and not recent.gripper_enabled:
            fail('Gripper lost torque enable during the collision check; park stopped')
        if abs(delta[joint]) <= tolerance:
            checks[-1]['accepted'] = True
            return start, path, clearance, opening_clearance, checks
        if attempt+1 == attempts:
            fail('Starting pose changed during the collision check; '
                 f'J{joint+1} changed {abs(delta[joint]):.6f} rad (limit {tolerance:.6f} rad); '
                 f'{attempts} check(s); run park again')


def park(session, file, *, move, speed_scale=None, pose_record=None, stabilize_start=False, speedup=1.):
    speed_scale = resolve_speed_scale(speed_scale)
    record = json.loads(file.read_text()) if pose_record is None else pose_record
    if record.get('version') != 1 or record.get('arm') != arm_identity(session):
        raise HardwareError('Park pose belongs to a different controller or firmware; save a new pose')
    yaw = record.get('tray_yaw_deg')
    if move and yaw is None:
        raise HardwareError(f'{file}: tray yaw is unset; at the intended park pose, run '
                            'save-park --replace --tray-yaw-deg DEG before moving')
    goal = record['joints_rad']
    session.validate_metadata()
    start, path, clearance, opening_clearance, start_checks = checked_park_start(
        session, goal, yaw, move=move, stabilize_start=stabilize_start)
    result = dict(waypoints=len(path), goal_deg=list(map(math.degrees, goal)),
                  clearance=clearance, will_enable=not any(start.enabled),
                  gripper_target_mm=PARK_GRIPPER_OPENING_M*1000,
                  gripper_open_clearance=opening_clearance,
                  first_command_deg=list(map(math.degrees, path[0])), motion_commands_sent=False,
                  start_checks=start_checks)
    # [2026-12-09 sort speed] speedup (default 1) applies to the controller percent and streamed velocity.
    result.update(speed_scale=speed_scale, controller_speed_percent=controller_speed_percent(speed_scale, speedup),
                  speedup=resolve_speedup(speedup),
                  estimated_move_s=sum(dwell for _, dwell in joint_path_steps(session, path, speed_scale, speedup)))
    if not move:
        return result

    session.driver.set_speed_percent(result['controller_speed_percent'])
    opening_started = False
    try:
        if not any(start.enabled):
            enable_for_park(session, start, path[0])
        final = follow_joint_path(session, path, start.gripper_m, speed_scale=speed_scale, speedup=speedup)
        gripper_opened = max(abs(a-b) for a, b in zip(final.joints, goal)) <= SETTLE_TOLERANCE
        if gripper_opened:
            opening_started = True
            final = open_park_gripper(session, goal)
    except BaseException:
        try:
            current = session.pose(require_enabled=True)
            session.command(current.joints, current.gripper_m, 1., move_gripper=False)
            if opening_started:
                session.gripper.move_gripper_m(value=current.gripper_m, force=1.)
        except Exception as exc:
            print(f'Position hold could not be confirmed: {exc}', file=sys.stderr)
        raise
    error = [a-b for a, b in zip(final.joints, goal)]
    tolerance = PARK_HOLD_TOLERANCE if gripper_opened else SETTLE_TOLERANCE
    reached = max(map(abs, error)) <= tolerance
    result.update(motion_commands_sent=True, reached_deg=list(map(math.degrees, final.joints)), torque_enabled=True,
                  gripper_opened=gripper_opened, gripper_opening_mm=final.gripper_m*1000,
                  target_reached=reached, goal_error_deg=list(map(math.degrees, error)),
                  status='reached' if reached else 'target_commanded')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description='PiPER joint torque and supervised parking')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--pose-file', type=Path, help='Saved pose JSON path; default depends on the command')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('status', help='Read joint angles, limits and torque state')
    sub.add_parser('hold', help='Enable and hold the current measured pose')
    sub.add_parser('release', help='Disable all six arm motors and the gripper; support the arm first')
    save = sub.add_parser('save-park', help='Check and save the current pose for parking')
    save.add_argument('--replace', action='store_true', help='Replace an existing saved pose')
    save.add_argument('--tray-yaw-deg', type=float,
                      help='Measured Scout forward yaw in PiPER base axes, required for motion')
    drop_save = sub.add_parser('save-drop', help='Record the current basket drop pose without moving')
    drop_save.add_argument('side', choices=('left', 'right'), help='Basket side looking forward from the robot')
    drop_save.add_argument('--replace', action='store_true', help='Replace the saved pose for this side')
    drop_go = sub.add_parser('drop', help='Preview a direct move to a taught basket pose; no CAD collision check')
    drop_go.add_argument('side', choices=('left', 'right'), help='Basket side looking forward from the robot')
    drop_go.add_argument('--move', action='store_true', help='Move slowly, then open the gripper after arrival')
    drop_go.add_argument('--speed-scale', type=resolve_speed_scale,
                         help='Speed multiplier, 0.25..4; default: shared config/motion.toml value (2)')
    go = sub.add_parser('park', help='Check the route to the saved pose')
    go.add_argument('--move', action='store_true', help='Follow the checked route, then open the gripper to 80 mm')
    go.add_argument('--speed-scale', type=resolve_speed_scale,
                    help='Speed multiplier, 0.25..4; default: shared config/motion.toml value (2)')
    args = parser.parse_args(argv)
    try:
        config_path = args.config or Path(os.environ.get('CAPSTONE_MOBILE_CONFIG') or
                                          project_root()/'config/mobile.toml')
        config = load_config(config_path)
        config['piper']['gripper_required'] = False
        config['teleop']['speed_percent'] = 5
        pose_name = f'drop_{args.side}.json' if args.command in ('save-drop', 'drop') else 'park_pose.json'
        pose_file = args.pose_file or config_path.expanduser().resolve().with_name(pose_name)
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
                elif args.command == 'save-drop':
                    result = save_drop(session, pose_file, args.side, replace=args.replace)
                    result.update(pose_file=str(pose_file), motion_commands_sent=False,
                                  joints_deg=list(map(math.degrees, result['joints_rad'])))
                elif args.command == 'drop':
                    if not pose_file.is_file():
                        raise HardwareError(f'No saved {args.side} drop pose at {pose_file}; '
                                            f'run piper-arm save-drop {args.side} first')
                    result = drop(session, pose_file, args.side, move=args.move, speed_scale=args.speed_scale)
                else:
                    if not pose_file.is_file():
                        raise HardwareError(f'No saved park pose at {pose_file}; run piper-arm save-park first')
                    result = park(session, pose_file, move=args.move, speed_scale=args.speed_scale)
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
