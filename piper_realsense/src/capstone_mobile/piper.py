"""Direct pyAgxArm access with independent per-frame freshness checks.

Connecting never enables motors, changes role, resets calibration, or moves the arm.
Diagnostic requests (firmware and limit reads) do transmit CAN query frames.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import re
import threading
import time
from typing import Callable

from .canbus import HardwareError, adapter_lock, find_adapter, require_link


STATUS_ID = 0x2A1
JOINT_IDS = (0x2A5, 0x2A6, 0x2A7)
GRIPPER_ID = 0x2A8
DRIVER_IDS = tuple(range(0x261, 0x267))
MOTOR_ENABLED = 0x40
REQUIRED_IDS = (STATUS_ID, *JOINT_IDS, GRIPPER_ID, *DRIVER_IDS)
LEADER_IDS = (0x155, 0x156, 0x157, 0x3A5, 0x3A6, 0x3A7)
SDK_LIMITS = tuple((math.radians(lo), math.radians(hi)) for lo, hi in
                   ((-150, 150), (0, 180), (-170, 0), (-100, 100), (-70, 70), (-120, 120)))
LIMIT_READ_ATTEMPTS = 3


def _checked_joint_bounds(record, expected):
    if 'error' in record:
        raise HardwareError(f'Joint limit readback incomplete: {record}')
    lo, hi, velocity, acceleration = (float(record[k]) for k in
        ('min_rad', 'max_rad', 'max_velocity_rad_s', 'max_acceleration_rad_s2'))
    if (not all(math.isfinite(v) for v in (lo, hi, velocity, acceleration))
            or not -2 * math.pi <= lo < hi <= 2 * math.pi
            or hi - lo < math.radians(1)
            or not 0 < velocity <= 2 * math.pi or not 0 < acceleration <= 20):
        raise HardwareError(f'Invalid/suspicious firmware joint limits: {record}')
    bound = (max(lo, expected[0]), min(hi, expected[1]))
    if bound[0] >= bound[1]:
        raise HardwareError(f'Firmware limits do not intersect SDK Piper limits: {record}')
    return bound


def firmware_version(info: dict | None) -> tuple[int, int, int] | None:
    text = (info or {}).get('software_version', '').strip('\x00 ')
    match = re.fullmatch(r'S-V(\d+)\.(\d+)-(\d+)', text)
    return tuple(map(int, match.groups())) if match else None


def firmware_tag(info: dict | None) -> str:
    version = firmware_version(info)
    if version and version[:2] == (1, 8):
        if version[2] >= 9:
            return 'v189'
        if version[2] == 8:
            return 'v188'
        if version[2] >= 3:
            return 'v183'
    return 'default'


def make_driver(interface: str, tag: str):
    from pyAgxArm import AgxArmFactory, ArmModel, create_agx_arm_config
    config = create_agx_arm_config(robot=ArmModel.PIPER, firmeware_version=tag,
        interface='socketcan', channel=interface, bitrate=1_000_000,
        enable_check_can=True, auto_connect=False, receive_own_messages=False,
        local_loopback=False, timeout=0.02)
    return AgxArmFactory.create_arm(config)


@dataclass(frozen=True)
class Pose:
    joints: tuple[float, ...]
    gripper_m: float
    enabled: tuple[bool, ...]
    gripper_enabled: bool
    ctrl_mode: int


class FrameMonitor:
    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self._frames: dict[int, tuple[float, bytes]] = {}
        self._lock = threading.Lock()
        self._firmware_deadline = 0.0
        self._firmware_buffer = bytearray()
        self._firmware_complete: bytes | None = None
        self._firmware_active = False
        self._firmware_error = ''
        self._limit_queries: dict[tuple[int, int], dict] = {}

    def begin_firmware_query(self, timeout: float = 1.25) -> None:
        """Bound a read-only query window; never start another CAN request here."""
        if not math.isfinite(timeout) or not 0 < timeout <= 2:
            raise ValueError('Firmware capture timeout must be in (0, 2] seconds')
        with self._lock:
            self._firmware_deadline = self.clock() + timeout
            self._firmware_buffer = bytearray()
            self._firmware_complete = None
            self._firmware_error = ''
            self._firmware_active = True

    def begin_limit_query(self, identifier: int, joint: int, timeout: float = .4) -> None:
        if identifier not in (0x473, 0x47C) or joint not in range(1, 7):
            raise ValueError('Unsupported limit query')
        if not math.isfinite(timeout) or not 0 < timeout <= 2:
            raise ValueError('Limit capture timeout must be in (0, 2] seconds')
        with self._lock:
            self._limit_queries[(identifier, joint)] = {
                'deadline': self.clock() + timeout, 'data': None}

    def limit_reply(self, identifier: int, joint: int) -> bytes | None:
        with self._lock:
            return self._limit_queries.get((identifier, joint), {}).get('data')

    def firmware_reply(self) -> dict | None:
        with self._lock:
            payload = self._firmware_complete
        if payload is None:
            return None
        offsets = {'hardware_version': (0, 8), 'motor_ratio_and_batch': (16, 18),
            'node_type': (32, 38), 'software_version': (60, 68),
            'production_date': (68, 74), 'node_number': (76, 78)}
        fields = {}
        try:
            for key, (start, end) in offsets.items():
                raw = payload[start:end]
                if any(byte != 0 and not 32 <= byte <= 126 for byte in raw):
                    raise ValueError(f'Non-ASCII firmware field {key}')
                fields[key] = raw.decode('ascii').strip('\x00 ')
            if not re.fullmatch(r'H-V\d+\.\d+-\d+', fields['hardware_version']):
                raise ValueError('Invalid firmware hardware header')
            if firmware_version(fields) is None:
                raise ValueError('Invalid firmware software version')
            if not re.fullmatch(r'[A-Z0-9_]+', fields['node_type']):
                raise ValueError('Invalid firmware node type')
        except (UnicodeError, ValueError) as exc:
            with self._lock:
                self._firmware_error = str(exc)
            return None
        return fields

    def firmware_diagnostics(self) -> dict:
        with self._lock:
            return {'captured_bytes': len(self._firmware_buffer),
                    'complete_88_bytes': self._firmware_complete is not None,
                    'error': self._firmware_error or None}

    def on_frame(self, message) -> None:
        if getattr(message, 'is_error_frame', False) or getattr(message, 'is_extended_id', False):
            return
        identifier = getattr(message, 'arbitration_id', None)
        data = bytes(getattr(message, 'data', b''))
        if isinstance(identifier, int) and len(data) == 8:
            with self._lock:
                now = self.clock()
                self._frames[identifier] = (now, data)
                if identifier == 0x4AF and self._firmware_active:
                    if now > self._firmware_deadline:
                        self._firmware_active = False
                        self._firmware_error = 'Firmware reply window expired'
                    elif data.startswith(b'H-V'):
                        # A fresh header is the only valid start/resync point.
                        self._firmware_buffer = bytearray(data)
                    elif self._firmware_buffer:
                        self._firmware_buffer.extend(data)
                    if len(self._firmware_buffer) == 88:
                        self._firmware_complete = bytes(self._firmware_buffer)
                        self._firmware_active = False
                if identifier in (0x473, 0x47C) and data[0] in range(1, 7):
                    query = self._limit_queries.get((identifier, data[0]))
                    if query and now <= query['deadline'] and query['data'] is None:
                        query['data'] = data

    def frames(self) -> dict[int, tuple[float, bytes]]:
        with self._lock:
            return dict(self._frames)

    def fresh_frames(self, identifiers, max_age: float, *, after: float | None = None):
        frames, now = self.frames(), self.clock()
        stale = [f'0x{key:03X}' for key in identifiers
                 if key not in frames or now - frames[key][0] > max_age
                 or (after is not None and frames[key][0] <= after)]
        if stale:
            raise HardwareError(f'Missing/stale feedback: {", ".join(stale)}')
        return frames

    @staticmethod
    def joint_angles(frames):
        return tuple(math.radians(int.from_bytes(frames[key][1][offset:offset+4], 'big', signed=True) * .001)
                     for key in JOINT_IDS for offset in (0, 4))

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()

    def diagnostics(self) -> dict:
        now = self.clock()
        return {f'0x{key:03X}': {'age_s': max(0, now - value[0]), 'data': value[1].hex()}
                for key, value in sorted(self.frames().items())}

    def pose(self, max_age: float, *, enabled_after: float | None = None) -> Pose:
        frames, now = self.fresh_frames(REQUIRED_IDS, max_age), self.clock()
        status = frames[STATUS_ID][1]
        if status[1] != 0 or int.from_bytes(status[6:8], 'big') != 0 or status[3] != 0:
            raise HardwareError(f'Arm fault/teaching active: status={status.hex()}')
        if status[0] not in (0, 1):
            raise HardwareError(f'Arm is not in standby/CAN control mode: {status[0]}')
        active_leader = [f'0x{key:03X}' for key in LEADER_IDS
                         if key in frames and now - frames[key][0] <= max_age]
        if active_leader:
            raise HardwareError(f'Leader/external control traffic detected: {active_leader}')
        enables = []
        for identifier in DRIVER_IDS:
            data = frames[identifier][1]
            if data[5] & 0xBF:
                raise HardwareError(f'Motor driver fault: 0x{identifier:03X}={data.hex()}')
            enables.append(bool(data[5] & MOTOR_ENABLED))
            if enabled_after is not None and frames[identifier][0] <= enabled_after:
                raise HardwareError('Waiting for fresh post-enable motor feedback')
        grip = frames[GRIPPER_ID][1]
        if grip[6] & 0x3F:
            raise HardwareError(f'Gripper fault: {grip.hex()}')
        if enabled_after is not None and frames[GRIPPER_ID][0] <= enabled_after:
            raise HardwareError('Waiting for fresh post-enable gripper feedback')
        width = int.from_bytes(grip[0:4], 'big', signed=True) * 1e-6
        return Pose(self.joint_angles(frames), width, tuple(enables), bool(grip[6] & 0x40), status[0])


class PiperSession:
    def __init__(self, interface: str, config: dict, *, driver_factory=make_driver,
                 clock: Callable[[], float] = time.monotonic, sleep=time.sleep):
        self.interface, self.config = interface, config
        self.clock, self.sleep, self.driver_factory = clock, sleep, driver_factory
        self.monitor = FrameMonitor(clock)
        self.driver = self.gripper = None
        self.firmware: dict | None = None
        self.firmware_source = 'unavailable'
        self.limit_records: list[dict] = []
        self.limit_readback_retries: list[dict] = []
        self.limits: tuple[tuple[float, float], ...] = ()
        self.max_age = float(config.get('piper', {}).get('freshness_s', .25))
        if not math.isfinite(self.max_age) or not .05 <= self.max_age <= .25:
            raise HardwareError('freshness_s must be between 0.05 and 0.25 seconds')
        if config.get('piper', {}).get('firmware_policy', 'require_v189') != 'require_v189':
            raise HardwareError('Only firmware_policy=require_v189 is supported by this setup')
        # Exact version strings the operator confirmed on this specific unit.
        allowed = config.get('piper', {}).get('allowed_firmware', [])
        if not isinstance(allowed, list) or not all(isinstance(v, str) and re.fullmatch(r'S-V\d+\.\d+-\d+', v) for v in allowed):
            raise HardwareError('allowed_firmware must be a list of exact versions such as "S-V1.8-2"')
        self.allowed_firmware = tuple(allowed)
        # false = arm-only operation while the gripper does not report enable.
        # Gripper fault bits are still checked; no gripper commands are sent.
        required = config.get('piper', {}).get('gripper_required', True)
        if not isinstance(required, bool):
            raise HardwareError('gripper_required must be true or false')
        self.gripper_required = required

    def _open(self, tag: str) -> None:
        self.monitor.clear()
        self.driver = self.driver_factory(self.interface, tag)
        self.gripper = self.driver.init_effector(self.driver.OPTIONS.EFFECTOR.AGX_GRIPPER)
        self.driver.get_context().register_parser_packet_fun(self.monitor.on_frame)
        self.driver.connect()

    def _read_joint_limits(self, joint, *, require_raw):
        self.monitor.begin_limit_query(0x473, joint)
        angle = self.driver.get_joint_angle_vel_limits(joint, timeout=.3, min_interval=0.0)
        self.monitor.begin_limit_query(0x47C, joint)
        accel = self.driver.get_joint_acc_limits(joint, timeout=.3, min_interval=0.0)
        raw_angle = self.monitor.limit_reply(0x473, joint)
        raw_accel = self.monitor.limit_reply(0x47C, joint)
        # The monitor callback can run just after the SDK getter returns.
        deadline = self.clock() + .03
        while require_raw and (raw_angle is None or raw_accel is None):
            remaining = deadline - self.clock()
            if remaining <= 0:
                break
            self.sleep(min(.005, remaining))
            raw_angle = self.monitor.limit_reply(0x473, joint)
            raw_accel = self.monitor.limit_reply(0x47C, joint)
        raw_frames = {'0x473': raw_angle.hex() if raw_angle is not None else None,
                      '0x47C': raw_accel.hex() if raw_accel is not None else None}

        raw_angles = None
        if raw_angle is not None:
            # The pinned codec uses 0.1 deg for position and 0.01 rad/s for speed.
            raw_angles = (
                math.radians(int.from_bytes(raw_angle[3:5], 'big', signed=True) * .1),
                math.radians(int.from_bytes(raw_angle[1:3], 'big', signed=True) * .1),
                int.from_bytes(raw_angle[5:7], 'big') * .01)
        raw_acceleration = int.from_bytes(raw_accel[1:3], 'big') * .01 if raw_accel is not None else None
        angles = ((angle.msg.min_angle_limit, angle.msg.max_angle_limit, angle.msg.max_joint_spd)
                  if angle is not None else raw_angles)
        acceleration = accel.msg.max_joint_acc if accel is not None else raw_acceleration
        if angles is None or acceleration is None:
            return {'joint': joint, 'error': 'missing limit readback'}, raw_frames
        if require_raw and (raw_angles is None or raw_acceleration is None):
            return {'joint': joint, 'error': 'retry has no matching raw limit response'}, raw_frames
        try:
            angles, acceleration = tuple(float(value) for value in angles), float(acceleration)
        except (TypeError, ValueError, OverflowError):
            return {'joint': joint, 'error': 'non-numeric firmware limit readback'}, raw_frames
        if ((raw_angles is not None and any(not math.isclose(sdk, raw, rel_tol=0., abs_tol=1e-7)
                                             for sdk, raw in zip(angles, raw_angles, strict=True)))
                or (raw_acceleration is not None
                    and not math.isclose(acceleration, raw_acceleration, rel_tol=0., abs_tol=1e-7))):
            return {'joint': joint, 'error': 'SDK and raw CAN limit responses disagree',
                    'angle_velocity_readback': repr(angles), 'acceleration_readback': repr(acceleration)}, raw_frames
        return {'joint': joint, 'min_rad': angles[0], 'max_rad': angles[1],
                'max_velocity_rad_s': angles[2], 'max_acceleration_rad_s2': acceleration,
                'angle_velocity_source': 'sdk' if angle is not None else 'raw_query_fallback',
                'acceleration_source': 'sdk' if accel is not None else 'raw_query_fallback'}, raw_frames

    def _verified_joint_limits(self, joint):
        failed_reads = []
        for attempt in range(1, LIMIT_READ_ATTEMPTS + 1):
            record, raw_frames = self._read_joint_limits(joint, require_raw=bool(failed_reads))
            try:
                _checked_joint_bounds(record, SDK_LIMITS[joint - 1])
            except HardwareError as exc:
                failed_reads.append({'attempt': attempt, 'reason': str(exc), 'raw_can': raw_frames})
            else:
                if failed_reads:
                    self.limit_readback_retries.append({'joint': joint, 'recovered': True,
                        'failed_reads': failed_reads, 'accepted_raw_can': raw_frames})
                return record
        self.limit_readback_retries.append({'joint': joint, 'recovered': False, 'failed_reads': failed_reads})
        return {'joint': joint, 'error': f'limit readback failed after {LIMIT_READ_ATTEMPTS} attempts',
                'last_read': failed_reads[-1]}

    def connect(self) -> None:
        try:
            self._open('default')
            self.monitor.begin_firmware_query()
            self.firmware = self.driver.get_firmware(timeout=1.0, min_interval=0.0)
            self.firmware_source = 'sdk' if self.firmware is not None else 'unavailable'
            if self.firmware is None:
                # pyAgxArm's getter clears even a complete firmware reply while
                # its receive-FPS estimate is zero (a quiet former leader).
                # The independent bounded collector saw the same query reply;
                # this fallback sends no additional request and changes no state.
                self.firmware = self.monitor.firmware_reply()
                if self.firmware is not None:
                    self.firmware_source = 'raw_query_fallback'
            tag = firmware_tag(self.firmware)
            if tag != 'default':
                self.driver.disconnect()
                self._open(tag)
            self.limit_records = []
            self.limit_readback_retries = []
            for joint in range(1, 7):
                self.limit_records.append(self._verified_joint_limits(joint))
            # The first fresh feedback can arrive while the metadata requests run.
            self.sleep(.1)
        except BaseException:
            self.disconnect()
            raise

    def disconnect(self) -> None:
        if self.driver is not None:
            self.driver.disconnect()
        self.driver = self.gripper = None

    def validate_metadata(self) -> None:
        version = firmware_version(self.firmware)
        text = (self.firmware or {}).get('software_version', '').strip('\x00 ')
        if text in self.allowed_firmware:
            pass  # Operator exception for this unit; other checks below still apply.
        elif not version or version[:2] != (1, 8) or version[2] < 9:
            raise HardwareError(f'This setup requires verified S-V1.8-9 or later 1.8 firmware; read {self.firmware}. No upgrade/reset was performed.')
        if len(self.limit_records) != 6:
            raise HardwareError('Incomplete joint limits')
        self.limits = tuple(_checked_joint_bounds(record, expected)
                            for expected, record in zip(SDK_LIMITS, self.limit_records, strict=True))
        model_bounds = self.config.get('piper', {}).get('model_limits_rad')
        if model_bounds is not None:
            if (len(model_bounds) != 6 or any(len(b) != 2 or not all(math.isfinite(x) for x in b)
                    or b[0] >= b[1] for b in model_bounds)):
                raise HardwareError('Invalid selected URDF joint limits')
            self.limits = tuple((max(a[0], b[0]), min(a[1], b[1]))
                                for a, b in zip(self.limits, model_bounds, strict=True))
            if any(lo >= hi for lo, hi in self.limits):
                raise HardwareError('Selected URDF and firmware joint limits do not intersect')

    def check_communication(self) -> None:
        if self.driver is None or self.driver.has_comm_error():
            raise HardwareError('CAN communication is unavailable or reported an error')

    def observe_pose(self, *, enabled_after: float | None = None) -> Pose:
        """Read fresh, fault-checked feedback, including angles outside command limits."""
        self.check_communication()
        return self.monitor.pose(self.max_age, enabled_after=enabled_after)

    def pose(self, *, enabled_after: float | None = None, require_enabled: bool = False) -> Pose:
        pose = self.observe_pose(enabled_after=enabled_after)
        self.validate_pose(pose.joints, pose.gripper_m)
        if require_enabled and (not all(pose.enabled) or (self.gripper_required and not pose.gripper_enabled)):
            raise HardwareError('A joint or the gripper lost torque enable')
        return pose

    def validate_pose(self, joints, grip: float) -> None:
        if len(joints) != 6 or len(self.limits) != 6:
            raise HardwareError('Six validated joint limits are required before motion')
        for index, (value, bounds) in enumerate(zip(joints, self.limits, strict=True), 1):
            if not math.isfinite(value) or not bounds[0] - 1e-8 <= value <= bounds[1] + 1e-8:
                raise HardwareError(f'Joint {index} is outside validated software limits')
        teleop = self.config.get('teleop', {})
        lo, hi = float(teleop.get('gripper_min_m', 0)), float(teleop.get('gripper_max_m', .08))
        if not 0 <= lo < hi <= .08 or not math.isfinite(grip) or not lo <= grip <= hi:
            raise HardwareError('Gripper width is outside configured 0..0.08 m limits')

    def preflight(self) -> Pose:
        self.validate_metadata()
        return self.pose()

    def command(self, joints, grip: float, force: float, *, move_gripper: bool = True) -> None:
        self.check_communication()
        self.validate_pose(joints, grip)
        self.driver.move_j(list(joints))
        self.check_communication()
        if move_gripper and self.gripper_required:
            self.gripper.move_gripper_m(value=grip, force=force)
            self.check_communication()

    def report(self) -> dict:
        report = {'interface': self.interface, 'firmware': self.firmware,
                  'firmware_source': self.firmware_source,
                  'firmware_query_capture': self.monitor.firmware_diagnostics(),
                  'limit_readback_retries': self.limit_readback_retries,
                  'limit_readbacks': self.limit_records, 'frames': self.monitor.diagnostics(),
                  'torque_commands_sent': False, 'motion_commands_sent': False}
        try:
            report['pose'] = asdict(self.preflight())
            report['effective_joint_limits_rad'] = self.limits
            report['ok'] = True
        except (HardwareError, ValueError, TypeError) as exc:
            report.update(ok=False, error=str(exc))
        return report


def doctor_main() -> int:
    parser = argparse.ArgumentParser(description='Piper firmware/limits/feedback diagnosis; never enables or moves motors')
    parser.add_argument('--config')
    args = parser.parse_args()
    try:
        from .config import load_config
        config = load_config(args.config)
        with adapter_lock(config['piper']['adapter_serial']):
            interface = find_adapter(config['piper']['adapter_serial'])
            require_link(interface, config['piper'].get('bitrate', 1_000_000))
            session = PiperSession(interface, config)
            try:
                session.connect()
                report = session.report()
            finally:
                session.disconnect()
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if report['ok'] else 1
    except (HardwareError, OSError, ValueError, RuntimeError) as exc:
        print(json.dumps({'ok': False, 'error': str(exc)}, indent=2))
        return 1


def follower_main() -> int:
    parser = argparse.ArgumentParser(description='Explicit one-time follower role provisioning; never enables torque or calibrates')
    parser.add_argument('--config')
    parser.add_argument('--apply', action='store_true', help='Actually send follower role configuration after firmware/limit checks')
    args = parser.parse_args()
    if not args.apply:
        parser.error('This changes arm configuration. Specify --apply for intentional follower provisioning.')
    try:
        from .config import load_config
        config = load_config(args.config)
        with adapter_lock(config['piper']['adapter_serial']):
            interface = find_adapter(config['piper']['adapter_serial'])
            require_link(interface, config['piper'].get('bitrate', 1_000_000))
            session = PiperSession(interface, config)
            try:
                session.connect()
                session.validate_metadata()
                frames = session.monitor.frames()
                if any(key in frames and frames[key][1][5] & 0x40 for key in DRIVER_IDS):
                    raise HardwareError('Support the arm and turn off joint torque before changing its role')
                if not all(key in frames and session.clock() - frames[key][0] <= session.max_age for key in DRIVER_IDS):
                    raise HardwareError('Cannot establish fresh disabled driver states; role change blocked')
                session.driver.set_follower_mode()
                session.monitor.clear()
                deadline = session.clock() + 3.0
                result = None
                while session.clock() < deadline:
                    session.sleep(.05)
                    try:
                        result = session.report()
                        if result['ok']:
                            break
                    except HardwareError:
                        continue
                if not result or not result['ok']:
                    raise HardwareError('Follower role was sent, but normal feedback was not verified. No motion was attempted; inspect before any further action.')
                result.update(role_configuration_sent=True)
            finally:
                session.disconnect()
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (HardwareError, OSError, ValueError, RuntimeError) as exc:
        print(json.dumps({'ok': False, 'error': str(exc)}, indent=2))
        return 1


if __name__ == '__main__':
    raise SystemExit(doctor_main())
