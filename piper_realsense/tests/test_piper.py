"""Hardware-free safety tests; no real SocketCAN or motors are opened."""
from __future__ import annotations

import contextlib
import io
import math
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from capstone_mobile.canbus import HardwareError, adapter_lock, find_adapter, require_link
from capstone_mobile.piper import DRIVER_IDS, GRIPPER_ID, JOINT_IDS, SDK_LIMITS, PiperSession, FrameMonitor, make_driver
from capstone_mobile.teleop import JogController, keyboard_main


CONFIG = {'piper': {'adapter_serial': 'test-piper-safety', 'freshness_s': .25}, 'teleop': {}}


def firmware_payload(software=b'S-V1.8-9'):
    payload = bytearray(88)
    for start, value in ((0, b'H-V1.2-1'), (16, b'10'), (32, b'ARM_MC'),
                         (60, software), (68, b'251031'), (76, b'15')):
        payload[start:start + len(value)] = value
    # The final firmware segment can contain binary data; ASCII validation must
    # cover the documented text fields, not mislabel this trailer as corruption.
    payload[80:82] = bytes.fromhex('9150')
    return bytes(payload)


def emit_firmware(monitor, payload):
    for offset in range(0, len(payload), 8):
        monitor.on_frame(NS(arbitration_id=0x4AF, data=payload[offset:offset + 8]))


class Clock:
    def __init__(self):
        self.now = 100.
        self.drivers = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        for driver in self.drivers:
            if driver.connected:
                driver.emit()


class Driver:
    OPTIONS = NS(EFFECTOR=NS(AGX_GRIPPER='agx_gripper'))

    def __init__(self, clock, calls):
        self.clock, self.calls = clock, calls
        self.callbacks = []
        self.connected = False
        self.enabled = False
        self.gripper_enabled = False
        self.emit_enable_packets = True
        self.grip = .03
        self.degrees = [10., 45., -45., 20., 10., 15.]
        self.clock.drivers.append(self)

    def init_effector(self, kind):
        return self

    def get_context(self):
        return self

    def register_parser_packet_fun(self, callback):
        self.callbacks.append(callback)

    def emit(self, skip=()):
        frames = {0x2A1: bytes(8), GRIPPER_ID: int(self.grip * 1e6).to_bytes(4, 'big', signed=True)
                  + bytes(2) + bytes([0x40 if self.gripper_enabled else 0, 0])}
        for index, key in enumerate(JOINT_IDS):
            frames[key] = b''.join(round(value * 1000).to_bytes(4, 'big', signed=True)
                for value in self.degrees[index * 2:index * 2 + 2])
        for key in DRIVER_IDS:
            frames[key] = bytes(5) + bytes([0x40 if self.enabled else 0]) + bytes(2)
        for key, data in frames.items():
            if key in skip or (key in DRIVER_IDS and not self.emit_enable_packets):
                continue
            for callback in self.callbacks:
                callback(NS(arbitration_id=key, data=data, is_error_frame=False))

    def connect(self):
        self.connected = True
        self.calls.append(('connect',))
        self.emit()

    def disconnect(self):
        self.connected = False
        self.calls.append(('disconnect',))

    def get_firmware(self, **kwargs):
        return {'software_version': 'S-V1.8-9'}

    def get_joint_angle_vel_limits(self, index, **kwargs):
        lo, hi = SDK_LIMITS[index - 1]
        return NS(msg=NS(min_angle_limit=lo, max_angle_limit=hi, max_joint_spd=1.5))

    def get_joint_acc_limits(self, index, **kwargs):
        return NS(msg=NS(max_joint_acc=5.))

    def has_comm_error(self):
        return False

    def set_speed_percent(self, speed):
        self.calls.append(('speed', speed))

    def move_j(self, joints):
        self.calls.append(('move', tuple(joints)))

    def move_gripper_m(self, *, value, force):
        self.calls.append(('gripper', value, force))
        self.gripper_enabled = True
        self.clock.sleep(.001)

    def enable(self):
        self.calls.append(('enable',))
        self.enabled = True
        self.clock.sleep(.001)
        return True  # Intentionally cached True even if no fresh driver feedback.


class PiperSafetyTests(unittest.TestCase):
    def setUp(self):
        self.clock, self.calls = Clock(), []
        self.session = PiperSession('not-a-real-can', CONFIG,
            driver_factory=lambda interface, tag: Driver(self.clock, self.calls),
            clock=self.clock, sleep=self.clock.sleep)
        self.session.connect()
        self.control = JogController(self.session, CONFIG, clock=self.clock, sleep=self.clock.sleep)

    def tearDown(self):
        self.session.disconnect()

    def arm(self):
        self.assertTrue(self.control.keys('e'))
        self.assertEqual(self.control.state, 'ARMED', self.control.last_error)

    def test_selected_old_urdf_limits_intersect_firmware_before_commands(self):
        from unittest.mock import patch
        bounds = [list(b) for b in SDK_LIMITS]
        bounds[0][1] = 2.168
        with patch.dict(self.session.config['piper'], model_limits_rad=bounds):
            self.session.validate_metadata()
            self.assertAlmostEqual(self.session.limits[0][1], 2.168)
            q = list(self.session.preflight().joints)
            q[0] = math.radians(130.)
            with self.assertRaises(HardwareError):
                self.session.command(q, .03, 1.)
        self.assertFalse(any(call[0] == 'move' for call in self.calls))

    def test_connect_diagnose_and_observe_never_enable_or_move(self):
        self.assertTrue(self.session.report()['ok'])
        self.control.keys('123456+-oc')
        self.control.tick()
        self.control.close()
        self.assertTrue(all(call[0] in ('connect', 'disconnect') for call in self.calls))

    def test_first_target_is_current_pose_and_precedes_enable(self):
        pose = self.session.preflight()
        self.arm()
        first = next(call for call in self.calls if call[0] == 'move')
        self.assertEqual(first[1], pose.joints)
        self.assertNotEqual(first[1], (0.,) * 6)
        self.assertLess(self.calls.index(first), self.calls.index(('enable',)))
        self.assertAlmostEqual(next(call for call in self.calls if call[0] == 'gripper')[1], pose.gripper_m)

    def test_missing_one_joint_pair_blocks_enable_despite_combined_cache(self):
        self.clock.now += .3
        self.session.driver.emit(skip=(0x2A6,))
        self.control.keys('e')
        self.assertEqual(self.control.state, 'FAULT')
        self.assertFalse(any(call[0] == 'enable' for call in self.calls))

    def test_cached_true_enable_is_not_accepted_without_fresh_feedback(self):
        self.session.driver.emit_enable_packets = False
        self.control.keys('e')
        self.assertEqual(self.control.state, 'FAULT')
        self.assertNotEqual(self.control.state, 'ARMED')

    def test_old_or_unknown_firmware_and_bad_limits_block_enable(self):
        for firmware in ('S-V1.8-2', 'S-V1.8-8', 'unknown'):
            self.session.firmware = {'software_version': firmware}
            self.control.keys('e')
            self.assertEqual(self.control.state, 'FAULT')
        self.session.firmware = {'software_version': 'S-V1.8-9'}
        self.session.limit_records[0]['max_rad'] = self.session.limit_records[0]['min_rad']
        self.control.keys('e')
        self.assertFalse(any(call[0] == 'enable' for call in self.calls))

    def test_allowed_firmware_exception_is_exact(self):
        self.session.allowed_firmware = ('S-V1.8-2',)
        for firmware in ('S-V1.8-3', 'S-V1.8-8', 'unknown'):
            self.session.firmware = {'software_version': firmware}
            with self.assertRaises(HardwareError):
                self.session.validate_metadata()
        self.session.firmware = {'software_version': 'S-V1.8-2'}
        self.session.validate_metadata()
        self.session.limit_records[0]['max_rad'] = self.session.limit_records[0]['min_rad']
        with self.assertRaises(HardwareError):
            self.session.validate_metadata()

    def test_allowed_firmware_config_is_validated(self):
        for bad in ('S-V1.8-2', ['1.8.2'], [3]):
            with self.assertRaises(HardwareError):
                PiperSession('not-a-real-can', {'piper': {'allowed_firmware': bad}})

    def test_arm_only_mode_enables_without_gripper_and_sends_no_gripper_commands(self):
        self.session.gripper_required = False
        self.session.driver.move_gripper_m = lambda **kw: self.calls.append(('gripper', kw['value'], kw['force']))
        self.arm()
        self.assertFalse(self.session.driver.gripper_enabled)
        self.control.keys('o')
        self.clock.sleep(.21)
        self.control.keys('c')
        self.clock.sleep(.21)
        self.control.keys('+')
        self.control.tick()
        self.assertFalse(any(call[0] == 'gripper' for call in self.calls))
        self.assertTrue(any(call[0] == 'move' for call in self.calls))

    def test_gripper_required_by_default_blocks_enable_without_gripper(self):
        self.session.driver.move_gripper_m = lambda **kw: self.calls.append(('gripper', kw['value'], kw['force']))
        self.control.keys('e')
        self.assertEqual(self.control.state, 'FAULT')

    def test_gripper_required_must_be_bool(self):
        with self.assertRaises(HardwareError):
            PiperSession('not-a-real-can', {'piper': {'gripper_required': 'no'}})

    def test_repeat_burst_cannot_accumulate_goals(self):
        self.arm()
        actual = self.session.pose().joints
        self.control.keys('+' * 1000)
        self.assertAlmostEqual(self.control.target[0][0], actual[0] + math.radians(.5))
        moves = len([call for call in self.calls if call[0] == 'move'])
        self.control.keys('+' * 1000)
        self.assertEqual(len([call for call in self.calls if call[0] == 'move']), moves)

    def test_keyboard_speed_scale_repeats_faster_with_same_joint_step(self):
        self.control = JogController(self.session, CONFIG, speed_scale=2., clock=self.clock, sleep=self.clock.sleep)
        self.arm()
        self.assertIn(('speed', 20), self.calls)
        actual = self.session.pose().joints
        self.control.keys('+')
        self.assertAlmostEqual(self.control.target[0][0], actual[0]+math.radians(.5))
        moves = len([c for c in self.calls if c[0] == 'move'])
        self.clock.sleep(.11)
        self.control.keys('+')
        self.assertEqual(len([c for c in self.calls if c[0] == 'move']), moves+1)
        self.control.keys('+'*1000)
        self.assertEqual(len([c for c in self.calls if c[0] == 'move']), moves+1)
        self.clock.sleep(.21)
        self.control.keys('+' * 1000)
        self.assertAlmostEqual(self.control.target[0][0], actual[0] + math.radians(.5))

    def test_idle_hold_snapshots_once(self):
        self.arm()
        self.control.keys('+')
        self.clock.sleep(.26)
        self.control.tick()
        target = self.control.target
        self.session.driver.degrees[0] += .1
        self.clock.sleep(.1)
        self.control.tick()
        self.assertEqual(self.control.target, target)

    def test_space_has_priority_over_movement_in_input_batch(self):
        self.arm()
        self.control.keys('++++ ++++')
        self.assertEqual(self.control.target[0], self.session.pose().joints)
        self.assertTrue(self.control.holding)

    def test_stale_fault_latches_until_explicit_rearm(self):
        self.arm()
        self.clock.now += .3
        self.control.tick()
        self.assertEqual(self.control.state, 'FAULT')
        self.clock.sleep(.01)
        moves = len(self.calls)
        self.control.keys('+oc')
        self.control.tick()
        self.assertEqual(len(self.calls), moves)
        self.arm()

    def test_limit_nan_and_gripper_range_fail_closed(self):
        self.session.validate_metadata()
        for joints, grip in [([math.nan] * 6, .03), ([99.] * 6, .03), ([0.] * 6, .09)]:
            with self.assertRaises(HardwareError):
                self.session.validate_pose(joints, grip)

    def test_failed_send_latches_fault_and_close_never_disables(self):
        self.arm()
        with patch.object(self.session.driver, 'move_j', side_effect=RuntimeError('send failed')):
            self.control.keys('+')
        self.assertEqual(self.control.state, 'FAULT')
        self.control.close()
        self.assertFalse(any(call[0] in ('disable', 'reset', 'set_follower_mode') for call in self.calls))

    def test_normal_exit_holds_actual_pose_and_leaves_torque(self):
        self.arm()
        self.control.keys('+')
        actual = self.session.pose()
        self.control.close()
        last = [call for call in self.calls if call[0] == 'move'][-1]
        self.assertEqual(last[1], actual.joints)
        self.assertTrue(all(driver.enabled for driver in self.clock.drivers if driver.calls and driver.gripper_enabled))
        self.assertFalse(any(call[0] == 'disable' for call in self.calls))

    def test_missing_or_fault_driver_packet_blocks_motion(self):
        self.arm()
        self.session.monitor.on_frame(NS(arbitration_id=0x263, data=bytes(5) + bytes([0x60]) + bytes(2)))
        self.control.keys('+')
        self.assertEqual(self.control.state, 'FAULT')


class CanAndCliTests(unittest.TestCase):
    def test_serial_discovery_does_not_use_can_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            usb = root / 'usb-adapter'
            usb.mkdir()
            (usb / 'serial').write_text('serial-identity')
            interface = root / 'net' / 'can99'
            interface.mkdir(parents=True)
            (interface / 'type').write_text('280')
            (interface / 'device').symlink_to(usb, target_is_directory=True)
            self.assertEqual(find_adapter('serial-identity', root / 'net'), 'can99')
            with self.assertRaises(HardwareError):
                find_adapter('missing-identity', root / 'net')

    def test_cooperating_process_lock_conflicts(self):
        with adapter_lock('unit-test-serial-12345'):
            with self.assertRaises(HardwareError):
                with adapter_lock('unit-test-serial-12345'):
                    self.fail('Must not acquire competing adapter lock')

    def test_queue_and_bus_off_checked_before_use(self):
        status = {'flags': ['UP'], 'txqlen': 10,
                  'linkinfo': {'info_data': {'bittiming': {'bitrate': 1_000_000}, 'state': 'ERROR-ACTIVE'}}}
        with patch('capstone_mobile.canbus.link_status', return_value=status):
            with self.assertRaises(HardwareError):
                require_link('fake')

    def test_non_tty_rejected_before_hardware_construction(self):
        with patch('sys.argv', ['piper-keyboard']), patch('sys.stdin.isatty', return_value=False), \
             patch('capstone_mobile.teleop.PiperSession') as factory, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(keyboard_main(), 2)
            factory.assert_not_called()


class ReadOnlyFallbackTests(unittest.TestCase):
    def test_exact_firmware_record_during_query_is_decoded(self):
        clock = Clock()
        monitor = FrameMonitor(clock)
        monitor.begin_firmware_query()
        emit_firmware(monitor, firmware_payload(b'S-V1.8-2'))
        record = monitor.firmware_reply()
        self.assertEqual(record['software_version'], 'S-V1.8-2')
        self.assertEqual(record['hardware_version'], 'H-V1.2-1')
        self.assertEqual(record['node_type'], 'ARM_MC')
        self.assertEqual(monitor.firmware_diagnostics()['captured_bytes'], 88)
        # Further frames cannot append to or corrupt a completed response.
        emit_firmware(monitor, bytes(88))
        self.assertEqual(monitor.firmware_reply(), record)
        self.assertEqual(monitor.firmware_diagnostics()['captured_bytes'], 88)

    def test_trailer_only_incomplete_and_expired_records_are_not_versions(self):
        clock = Clock()
        monitor = FrameMonitor(clock)
        emit_firmware(monitor, firmware_payload())
        self.assertIsNone(monitor.firmware_reply())  # no active query window
        monitor.begin_firmware_query()
        emit_firmware(monitor, bytes.fromhex('9150000000000000'))
        self.assertIsNone(monitor.firmware_reply())
        emit_firmware(monitor, firmware_payload()[:80])
        self.assertIsNone(monitor.firmware_reply())
        clock.now += 2
        emit_firmware(monitor, firmware_payload()[80:])
        self.assertIsNone(monitor.firmware_reply())

    def test_non_ascii_text_field_fails_even_with_88_bytes(self):
        monitor = FrameMonitor()
        monitor.begin_firmware_query()
        payload = bytearray(firmware_payload())
        payload[60] = 0xFF
        emit_firmware(monitor, payload)
        self.assertIsNone(monitor.firmware_reply())
        self.assertIn('Non-ASCII', monitor.firmware_diagnostics()['error'])

    def test_new_window_does_not_reuse_prior_firmware(self):
        monitor = FrameMonitor()
        monitor.begin_firmware_query()
        emit_firmware(monitor, firmware_payload())
        self.assertIsNotNone(monitor.firmware_reply())
        monitor.begin_firmware_query()
        self.assertIsNone(monitor.firmware_reply())
        self.assertEqual(monitor.firmware_diagnostics()['captured_bytes'], 0)

    def test_limit_fallback_requires_matching_joint_and_query_window(self):
        clock = Clock()
        monitor = FrameMonitor(clock)
        monitor.begin_limit_query(0x473, 2)
        wrong = bytes([1]) + bytes(7)
        monitor.on_frame(NS(arbitration_id=0x473, data=wrong))
        self.assertIsNone(monitor.limit_reply(0x473, 2))
        correct = bytes([2]) + bytes(7)
        monitor.on_frame(NS(arbitration_id=0x473, data=correct))
        self.assertEqual(monitor.limit_reply(0x473, 2), correct)
        monitor.begin_limit_query(0x473, 2)
        clock.now += 1
        monitor.on_frame(NS(arbitration_id=0x473, data=correct))
        self.assertIsNone(monitor.limit_reply(0x473, 2))

    def test_session_fallback_reads_queries_only_and_keeps_firmware_gate(self):
        clock, calls = Clock(), []
        class SilentGetterDriver(Driver):
            def receive(self, identifier, data):
                for callback in self.callbacks:
                    callback(NS(arbitration_id=identifier, data=data))
            def get_firmware(self, **kwargs):
                calls.append(('firmware_query',))
                payload = firmware_payload(b'S-V1.8-2')
                for offset in range(0, 88, 8):
                    self.receive(0x4AF, payload[offset:offset + 8])
                return None
            def get_joint_angle_vel_limits(self, index, **kwargs):
                calls.append(('angle_query', index))
                lo, hi = SDK_LIMITS[index - 1]
                self.receive(0x473, bytes([index]) + round(math.degrees(hi) * 10).to_bytes(2, 'big', signed=True)
                    + round(math.degrees(lo) * 10).to_bytes(2, 'big', signed=True)
                    + (300).to_bytes(2, 'big') + bytes(1))
                return None
            def get_joint_acc_limits(self, index, **kwargs):
                calls.append(('acceleration_query', index))
                self.receive(0x47C, bytes([index]) + (500).to_bytes(2, 'big') + bytes(5))
                return None
        session = PiperSession('not-a-real-can', CONFIG,
            driver_factory=lambda interface, tag: SilentGetterDriver(clock, calls), clock=clock, sleep=clock.sleep)
        try:
            session.connect()
            self.assertEqual(session.firmware['software_version'], 'S-V1.8-2')
            self.assertEqual(session.firmware_source, 'raw_query_fallback')
            self.assertEqual(len(session.limit_records), 6)
            self.assertTrue(all(record['angle_velocity_source'] == 'raw_query_fallback' for record in session.limit_records))
            self.assertTrue(all(record['acceleration_source'] == 'raw_query_fallback' for record in session.limit_records))
            self.assertTrue(all(record['max_velocity_rad_s'] == 3. for record in session.limit_records))
            self.assertTrue(all(record['max_acceleration_rad_s2'] == 5. for record in session.limit_records))
            self.assertFalse(session.report()['ok'])  # recovering metadata never bypasses firmware policy
            self.assertFalse(any(call[0] in ('enable', 'move', 'gripper') for call in calls))
        finally:
            session.disconnect()

    def test_bad_joint_readback_retries_only_that_joint_and_requires_a_fresh_can_frame(self):
        for scenario, recovered in (('corrupt', True), ('disagreement', True),
                                    ('persistent', False), ('unconfirmed', False)):
            with self.subTest(scenario=scenario):
                clock, calls = Clock(), []

                class JointReadbackDriver(Driver):
                    def receive(self, identifier, data):
                        for callback in self.callbacks:
                            callback(NS(arbitration_id=identifier, data=data))

                    def get_joint_angle_vel_limits(self, index, **kwargs):
                        calls.append(('angle_query', index))
                        attempt = calls.count(('angle_query', index))
                        lo, hi = SDK_LIMITS[index - 1]
                        corrupt = index == 1 and (attempt == 1 or scenario == 'persistent')
                        raw_lo, raw_hi = (-29696, -20) if corrupt else (
                            round(math.degrees(lo) * 10), round(math.degrees(hi) * 10))
                        speed = 96 if corrupt else 300
                        if index != 1 or attempt == 1 or scenario != 'unconfirmed':
                            self.receive(0x473, bytes([index]) + raw_hi.to_bytes(2, 'big', signed=True)
                                + raw_lo.to_bytes(2, 'big', signed=True) + speed.to_bytes(2, 'big') + bytes(1))
                        if corrupt and scenario == 'disagreement':
                            return NS(msg=NS(min_angle_limit=lo, max_angle_limit=hi, max_joint_spd=3.))
                        return NS(msg=NS(min_angle_limit=math.radians(raw_lo * .1),
                            max_angle_limit=math.radians(raw_hi * .1), max_joint_spd=speed * .01))

                    def get_joint_acc_limits(self, index, **kwargs):
                        calls.append(('acceleration_query', index))
                        self.receive(0x47C, bytes([index]) + (500).to_bytes(2, 'big') + bytes(5))
                        return super().get_joint_acc_limits(index, **kwargs)

                session = PiperSession('not-a-real-can', CONFIG,
                    driver_factory=lambda *_: JointReadbackDriver(clock, calls), clock=clock, sleep=clock.sleep)
                try:
                    session.connect()
                    queries = [call[1] for call in calls if call[0] == 'angle_query']
                    self.assertEqual(queries, ([1, 1] if recovered else [1, 1, 1]) + [2, 3, 4, 5, 6])
                    report = session.report()
                    self.assertEqual(report['ok'], recovered)
                    self.assertFalse(any(call[0] in ('enable', 'move', 'gripper') for call in calls))
                    retry, = report['limit_readback_retries']
                    self.assertEqual(retry['joint'], 1)
                    self.assertEqual(retry['recovered'], recovered)
                    self.assertEqual(retry['failed_reads'][0]['raw_can']['0x473'], '01ffec8c00006000')
                    if recovered:
                        self.assertAlmostEqual(session.limit_records[0]['min_rad'], math.radians(-150))
                        self.assertAlmostEqual(session.limit_records[0]['max_rad'], math.radians(150))
                        self.assertEqual(retry['accepted_raw_can']['0x473'], '0105dcfa24012c00')
                    else:
                        with self.assertRaisesRegex(HardwareError, 'after 3 attempts'):
                            session.preflight()
                finally:
                    session.disconnect()


class PinnedSDKContractTests(unittest.TestCase):
    """Use real pinned codecs and getters, with CAN replaced by memory responses."""
    def test_real_sdk_frame_decode_firmware_and_limit_query_contract(self):
        try:
            import can
            import pyAgxArm  # noqa: F401
        except ImportError:
            self.skipTest('Pinned SDK is not installed in this interpreter')
        # No connect() call occurs. The factory must respect auto_connect=False.
        with patch('can.Bus', side_effect=AssertionError('A real bus must never open in this test')):
            driver = make_driver('unused-test-interface', 'v189')
            gripper = driver.init_effector(driver.OPTIONS.EFFECTOR.AGX_GRIPPER)
            monitor = FrameMonitor()
            ctx = driver.get_context()
            ctx.register_parser_packet_fun(monitor.on_frame)
            def receive(identifier, data):
                ctx._run_parser_packet_funs(can.Message(arbitration_id=identifier,
                    data=data, is_extended_id=False, timestamp=time.time()))
            sent = []
            class MemoryComm:
                last_error = None
                def send(self, packet):
                    sent.append(packet.arbitration_id)
                    if packet.arbitration_id == 0x4AF:
                        payload = firmware_payload()
                        for offset in range(0, 88, 8):
                            receive(0x4AF, payload[offset:offset + 8])
                    elif packet.arbitration_id == 0x472:
                        joint = packet.data[0]
                        if packet.data[1] == 1:
                            receive(0x473, bytes([joint]) + (1500).to_bytes(2, 'big', signed=True)
                                + (-1500).to_bytes(2, 'big', signed=True) + (1500).to_bytes(2, 'big') + bytes(1))
                        else:
                            receive(0x47C, bytes([joint]) + (500).to_bytes(2, 'big') + bytes(5))
                def close(self):
                    pass
            ctx.comm = MemoryComm()
            driver.get_fps = lambda: 30
            receive(0x2A1, bytes(8))
            expected_joints = tuple(math.radians(x) for x in (10, 45, -45, 20, 10, 15))
            for index, key in enumerate(JOINT_IDS):
                data = b''.join(round(math.degrees(x) * 1000).to_bytes(4, 'big', signed=True)
                    for x in expected_joints[index * 2:index * 2 + 2])
                receive(key, data)
            for identifier in DRIVER_IDS:
                receive(identifier, bytes(5) + bytes([0x40]) + bytes(2))
            receive(GRIPPER_ID, (30000).to_bytes(4, 'big') + bytes(2) + bytes([0x40, 0]))
            pose = monitor.pose(.25)
            for actual, expected in zip(driver.get_joint_angles().msg, pose.joints, strict=True):
                self.assertAlmostEqual(actual, expected)
            self.assertAlmostEqual(gripper.get_gripper_status().msg.value, pose.gripper_m)
            self.assertTrue(all(driver.get_joints_enable_status_list()))
            self.assertTrue(all(pose.enabled))
            self.assertEqual(driver.get_arm_status().msg.err_code, 0)
            info = driver.get_firmware(timeout=.1, min_interval=0)
            self.assertEqual(info['software_version'], 'S-V1.8-9')
            angle = driver.get_joint_angle_vel_limits(1, timeout=.1, min_interval=0)
            acceleration = driver.get_joint_acc_limits(1, timeout=.1, min_interval=0)
            self.assertAlmostEqual(angle.msg.min_angle_limit, math.radians(-150))
            self.assertAlmostEqual(angle.msg.max_angle_limit, math.radians(150))
            # Pin the actual codec contract: raw1500 is *0.01=15, despite an
            # older message-class comment describing a *0.001 scale.
            self.assertAlmostEqual(angle.msg.max_joint_spd, 15.)
            self.assertAlmostEqual(acceleration.msg.max_joint_acc, 5.)
            self.assertEqual(set(sent), {0x4AF, 0x472})
            # Reproduce the actual quiet-leader bug without opening a CAN bus:
            # SDK rejects a complete reply while its FPS estimate is zero, but
            # the same bounded raw query record remains fully recoverable.
            driver.get_fps = lambda: 0
            monitor.begin_firmware_query()
            self.assertIsNone(driver.get_firmware(timeout=.01, min_interval=0))
            self.assertEqual(monitor.firmware_reply()['software_version'], 'S-V1.8-9')
            self.assertEqual(set(sent), {0x4AF, 0x472})
            driver.disconnect()


if __name__ == '__main__':
    unittest.main()
