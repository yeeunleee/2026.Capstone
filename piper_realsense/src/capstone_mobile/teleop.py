"""Finite, bounded terminal joint jog. Terminals do not expose key release."""
from __future__ import annotations

import argparse
import math
import os
import select
import signal
import sys
import termios
import time
import tty

from .canbus import HardwareError, adapter_lock, find_adapter, require_link
from .piper import PiperSession
from .motion import resolve_speed_scale


class JogController:
    def __init__(self, session: PiperSession, config: dict, *, arm_only=False, speed_scale=1., clock=time.monotonic,
                 sleep=time.sleep):
        self.session, self.clock, self.sleep = session, clock, sleep
        values = config.get('teleop', {})
        self.joint_step = math.radians(float(values.get('joint_step_deg', .5)))
        self.gripper_step = float(values.get('gripper_step_mm', 1)) / 1000
        self.speed = values.get('speed_percent', 10)
        self.force = float(values.get('gripper_force_n', 1))
        self.rate_hz = float(values.get('rate_hz', 20))
        jog_hz = float(values.get('max_jog_hz', 5))
        self.idle_s = float(values.get('idle_hold_s', .25))
        if (not all(math.isfinite(x) for x in (self.joint_step, self.gripper_step,
                 self.force, self.rate_hz, jog_hz, self.idle_s))
            or not 0 < self.joint_step <= math.radians(.5)
            or not 0 < self.gripper_step <= .001
            or not isinstance(self.speed, int) or isinstance(self.speed, bool) or not 1 <= self.speed <= 10
            or not 0 < self.force <= 1 or not 10 <= self.rate_hz <= 50
            or not 0 < jog_hz <= 5 or not .05 <= self.idle_s <= .25):
            raise HardwareError('Invalid jog settings: limits are 0.5deg, 1mm, 10% speed, 1N, 10..50Hz loop, <=5Hz jog, <=250ms idle')
        self.speed_scale = resolve_speed_scale(speed_scale)
        self.speed = min(30, max(1, round(self.speed*self.speed_scale)))
        self.jog_interval = 1 / min(self.rate_hz, jog_hz*self.speed_scale)
        self.gripper_jog_interval = 1 / jog_hz
        self.state = 'OBSERVE'
        self.joint = 0
        self.target = None
        self.last_activity = self.clock()
        self.last_jog = -math.inf
        self.holding = True
        self.last_error = ''
        self.ever_armed = False
        self.arm_only = arm_only

    def enable_motors(self) -> None:
        if self.arm_only:
            for joint in range(1, 7):
                self.session.driver.enable(joint)
        else:
            self.session.driver.enable()

    def fail(self, exc: BaseException) -> None:
        self.state, self.last_error = 'FAULT', str(exc)
        self.target = None

    def arm(self, *, reference_joints=None) -> None:
        # This is the only transition that can enable anything. No stored home,
        # startup target or previous controller target may be reused.
        pose = self.session.preflight()
        if reference_joints is not None and (any(pose.enabled) or
                max(abs(a-b) for a, b in zip(pose.joints, reference_joints, strict=True)) > .002):
            raise HardwareError('Arm state changed before torque enable; support the arm and retry')
        self.target = (pose.joints, pose.gripper_m)
        self.state, self.holding = 'ARMING', True
        self.ever_armed = True
        started = self.clock()
        self.session.driver.set_speed_percent(self.speed)
        self.session.command(*self.target, self.force, move_gripper=not self.arm_only)
        self.enable_motors()
        deadline = self.clock() + 3
        last_enable = self.clock()
        while self.clock() < deadline:
            self.session.check_communication()
            try:
                ready = self.session.pose(enabled_after=started)
                if all(ready.enabled) and (ready.gripper_enabled or not self.session.gripper_required):
                    self.state = 'ARMED'
                    self.last_activity = self.clock()
                    self.last_error = ''
                    return
            except HardwareError as exc:
                # A stale/missing old packet is expected briefly after enable;
                # an explicit device fault is not a reason to keep enabling.
                if 'Waiting for fresh post-enable' not in str(exc):
                    raise
            if self.clock() - last_enable >= .2:
                self.enable_motors()
                last_enable = self.clock()
            self.sleep(1 / self.rate_hz)
        raise HardwareError('Enable timeout: fresh enabled feedback from all joints and gripper was not received; torque may be partially enabled')

    def hold(self) -> None:
        if self.state != 'ARMED':
            return
        pose = self.session.pose(require_enabled=True)
        self.target = (pose.joints, pose.gripper_m)
        self.holding = True
        self.session.command(*self.target, self.force)

    def jog(self, key: str) -> None:
        interval = self.jog_interval if key in '+-' else self.gripper_jog_interval
        if key in '+-' and self.session.limit_records:
            interval = max(interval, self.joint_step/self.session.limit_records[self.joint]['max_velocity_rad_s'])
        if self.state != 'ARMED' or self.clock() - self.last_jog < interval:
            return
        pose = self.session.pose(require_enabled=True)
        joints, grip = list(pose.joints), pose.gripper_m
        if key in '+-':
            joints[self.joint] += self.joint_step * (1 if key == '+' else -1)
        elif key in 'oc':
            if not self.session.gripper_required:
                return  # Arm-only mode: gripper keys do nothing.
            grip += self.gripper_step * (1 if key == 'o' else -1)
        else:
            return
        # Reject at the limit; do not silently wrap or accumulate targets.
        self.session.validate_pose(joints, grip)
        self.target = (tuple(joints), grip)
        self.session.command(*self.target, self.force)
        self.last_activity = self.last_jog = self.clock()
        self.holding = False

    def keys(self, batch: str) -> bool:
        """Consume a drained input batch; at most one jog, stop/exit take priority."""
        if any(key in batch for key in ('q', '\x04', '\x03')):
            return False
        try:
            if ' ' in batch:
                self.hold()
                return True
            if 'e' in batch:
                if self.state != 'ARMED':
                    self.arm()
                return True
            if '\x1b' in batch:
                return True  # Ignore escape sequences, including arrow keys.
            for key in batch:
                if key in '123456':
                    self.joint = int(key) - 1
            movements = [key for key in batch if key in '+-oc']
            if movements:
                self.jog(movements[-1])
        except (HardwareError, ValueError, RuntimeError) as exc:
            self.fail(exc)
        return True

    def tick(self) -> None:
        if self.state != 'ARMED':
            return
        try:
            pose = self.session.pose(require_enabled=True)
            if not self.holding and self.clock() - self.last_activity >= self.idle_s:
                # Snapshot ONCE; following measured pose each iteration could
                # ratchet under gravity/noise instead of holding a fixed goal.
                self.target = (pose.joints, pose.gripper_m)
                self.holding = True
            self.session.command(*self.target, self.force)
        except (HardwareError, ValueError, RuntimeError) as exc:
            self.fail(exc)

    def close(self) -> None:
        try:
            if self.state in ('ARMING', 'ARMED') and self.target is not None:
                try:
                    # Do not disable torque on a mounted arm at exit.
                    pose = self.session.pose()
                    self.session.command(pose.joints, pose.gripper_m, self.force)
                except (HardwareError, ValueError, RuntimeError) as exc:
                    self.fail(exc)
        finally:
            self.session.disconnect()


HELP = '''Piper single-arm finite joint jog (Scout stationary)
e: ARM at measured pose   1..6: select joint   +/-: 0.5deg jog
o/c: 1mm gripper jog     Space: HOLD          q/Ctrl-C: hold and exit
Terminal auto-repeat can issue more finite steps; key release is not observable.
Idle >=250ms holds a fixed measured pose. On CAN loss software cannot guarantee stop.
Exit leaves existing torque enabled; support the arm before a separate torque release.
'''


def keyboard_main() -> int:
    parser = argparse.ArgumentParser(description='Leader-free Piper terminal joint jog; explicit e activation required')
    parser.add_argument('--config')
    parser.add_argument('--speed-scale', type=resolve_speed_scale,
                        help='Arm speed multiplier, 0.25..4; default: shared config/motion.toml value (2)')
    args = parser.parse_args()
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print('piper-keyboard requires an interactive TTY for input and output; no arm connection was opened.', file=sys.stderr)
        return 2
    controller = None
    old_settings = None
    previous_signals = {}
    try:
        from .config import load_config
        config = load_config(args.config)
        with adapter_lock(config['piper']['adapter_serial']):
            interface = find_adapter(config['piper']['adapter_serial'])
            require_link(interface, config['piper'].get('bitrate', 1_000_000))
            session = PiperSession(interface, config)
            controller = JogController(session, config, speed_scale=resolve_speed_scale(args.speed_scale))
            try:
                def interrupt(signum, frame):
                    raise KeyboardInterrupt
                for signum in (signal.SIGTERM, signal.SIGHUP):
                    previous_signals[signum] = signal.signal(signum, interrupt)
                session.connect()
                session.preflight()
                print(HELP, flush=True)
                print(f'Arm speed scale: {controller.speed_scale:g}; controller speed: {controller.speed}%', flush=True)
                if not session.gripper_required:
                    print('ARM-ONLY MODE (gripper_required=false): o/c disabled, gripper enable not required.', flush=True)
                fd = sys.stdin.fileno()
                old_settings = termios.tcgetattr(fd)
                tty.setcbreak(fd)
                termios.tcflush(fd, termios.TCIFLUSH)
                previous = None
                while True:
                    if select.select([fd], [], [], 1 / controller.rate_hz)[0]:
                        batch = os.read(fd, 4096)
                        if not batch or not controller.keys(batch.decode('ascii', errors='ignore')):
                            break
                        # Drop any remainder rather than queuing keyboard goals.
                        termios.tcflush(fd, termios.TCIFLUSH)
                    controller.tick()
                    display = (controller.state, controller.joint, controller.last_error)
                    if display != previous:
                        print(f'[{controller.state}] joint={controller.joint + 1} {controller.last_error}', flush=True)
                        previous = display
            finally:
                try:
                    controller.close()
                finally:
                    if old_settings is not None:
                        termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old_settings)
        return 1 if controller.state == 'FAULT' else 0
    except KeyboardInterrupt:
        return 0
    except (HardwareError, OSError, ValueError, RuntimeError) as exc:
        print(f'Piper blocked: {exc}', file=sys.stderr)
        return 1
    finally:
        for signum, handler in previous_signals.items():
            signal.signal(signum, handler)
        if controller is not None and controller.ever_armed:
            print('Connection closed. Torque was not disabled; support the arm before intentional torque release.', flush=True)


if __name__ == '__main__':
    raise SystemExit(keyboard_main())
