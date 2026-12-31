"""Exercise torque and posture commands using the existing CAN feedback simulator."""
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from capstone_mobile.arm_cli import check_entry_tracking, finish_park_target, hold, joint_report, main, park, release, save_drop, save_park
from capstone_mobile.canbus import HardwareError
from capstone_mobile.piper import GRIPPER_ID, PiperSession
from test_piper import Clock, Driver


class ArmDriver(Driver):
    pending_joints = None

    def enable(self, joint):
        self.calls.append(('enable', joint))
        if joint == 6:
            self.enabled = True
            if self.pending_joints is not None:
                self.degrees = list(map(math.degrees, self.pending_joints))

    def disable(self, joint):
        self.calls.append(('disable', joint))
        if joint == 6:
            self.enabled = False
        return True  # SDK success alone is insufficient.

    def disable_gripper(self):
        self.calls.append(('disable_gripper',))
        self.gripper_enabled = False
        return True

    def move_j(self, joints):
        super().move_j(joints)
        self.pending_joints = joints
        if self.enabled:
            self.degrees = list(map(math.degrees, joints))

    def move_gripper_m(self, *, value, force):
        super().move_gripper_m(value=value, force=force)
        self.grip = value
        self.emit()


class LaggingArmDriver(ArmDriver):
    """Tiny one-shot goals undershoot; repeated final goals reach the target."""
    finish_repeated_goal = True

    def __init__(self, *args):
        super().__init__(*args)
        self.previous_goal = None
        self.repetitions = 0

    def move_j(self, joints):
        self.calls.append(('move', tuple(joints)))
        self.pending_joints = tuple(joints)
        self.repetitions = self.repetitions+1 if self.previous_goal == tuple(joints) else 0
        self.previous_goal = tuple(joints)
        if not self.enabled:
            return
        if self.finish_repeated_goal and self.repetitions >= 3:
            self.degrees = list(map(math.degrees, joints))
        else:
            actual = list(map(math.radians, self.degrees))
            for i, target in enumerate(joints):
                difference = target-actual[i]
                if abs(difference) > .004:
                    actual[i] = target-math.copysign(.004, difference)
            self.degrees = list(map(math.degrees, actual))


class SlowArmDriver(ArmDriver):
    """A motor continues moving during sleeps, behind the command stream."""
    def __init__(self, *args):
        super().__init__(*args)
        self.updated_at = self.clock()
        self.maximum_lag = 0.

    def enable(self, joint):
        self.calls.append(('enable', joint))
        if joint == 6:
            self.enabled = True

    def move_j(self, joints):
        self.calls.append(('move', tuple(joints)))
        self.pending_joints = tuple(joints)
        self.maximum_lag = max(self.maximum_lag, *(abs(q-math.radians(a))
            for q, a in zip(joints, self.degrees)))

    def emit(self, skip=()):
        elapsed = self.clock()-self.updated_at
        self.updated_at = self.clock()
        if self.enabled and self.pending_joints is not None:
            step = .008*elapsed
            self.degrees = [math.degrees(a+max(-step, min(step, q-a)))
                for a, q in zip(map(math.radians, self.degrees), self.pending_joints)]
        super().emit(skip)


class ArmCommandTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.calls = []
        self.config = {'piper': {'adapter_serial': 'test-park', 'gripper_required': False}, 'teleop': {}}
        self.session = PiperSession('fake', self.config,
            driver_factory=lambda *_: ArmDriver(self.clock, self.calls),
            clock=self.clock, sleep=self.clock.sleep)
        self.session.connect()
        self.addCleanup(self.session.disconnect)
        self.driver = self.session.driver
        self.calls.clear()

    def replace_driver(self, driver_class):
        self.session.disconnect()
        self.session = PiperSession('fake', self.config,
            driver_factory=lambda *_: driver_class(self.clock, self.calls),
            clock=self.clock, sleep=self.clock.sleep)
        self.session.connect()
        self.addCleanup(self.session.disconnect)
        self.driver = self.session.driver
        self.calls.clear()

    def test_limit_excess_reports_and_releases_but_blocks_hold(self):
        self.driver.degrees[2] = .16
        self.driver.enabled = True
        self.driver.emit()
        row = joint_report(self.session)['joints'][2]
        self.assertFalse(row['within_limits'])
        self.assertAlmostEqual(row['signed_margin_deg'], -.16)
        with self.assertRaisesRegex(HardwareError, 'Joint 3'):
            hold(self.session, self.config)
        self.assertEqual(self.calls, [])
        self.driver.gripper_enabled = True
        self.driver.grip = -.00007
        self.driver.emit()
        release(self.session)
        self.assertEqual(self.calls, [('disable', joint) for joint in range(1, 7)]+[('disable_gripper',)])
        self.assertFalse(self.driver.gripper_enabled)
        self.assertFalse(any(row['torque_enabled'] for row in joint_report(self.session)['joints']))

    def test_release_needs_new_feedback_for_all_six_motors(self):
        self.driver.emit_enable_packets = False
        with self.assertRaisesRegex(HardwareError, 'release unconfirmed'):
            release(self.session)

    def test_release_rejects_gripper_disable_success_without_disabled_feedback(self):
        self.driver.gripper_enabled = True
        self.driver.emit()
        self.driver.disable_gripper = lambda: True
        with self.assertRaisesRegex(HardwareError, 'Torque release unconfirmed'):
            release(self.session)
        self.assertFalse(self.driver.enabled)
        self.assertTrue(self.driver.gripper_enabled)

    def test_release_needs_fresh_gripper_feedback_after_disable(self):
        original_emit = self.driver.emit
        self.driver.emit = lambda skip=(): original_emit((*skip, GRIPPER_ID))
        with self.assertRaisesRegex(HardwareError, 'Torque release unconfirmed'):
            release(self.session)

    def test_hold_uses_measured_position_and_leaves_torque_on(self):
        goal_deg = self.driver.degrees.copy()
        result = hold(self.session, self.config)
        self.assertTrue(all(result.enabled))
        self.session.disconnect()
        self.assertTrue(self.driver.enabled)
        self.assertEqual([call[1] for call in self.calls if call[0] == 'enable'], list(range(1, 7)))
        goal = [call[1] for call in self.calls if call[0] == 'move']
        self.assertEqual(len(goal), 1)
        for a, b in zip(goal[0], goal_deg):
            self.assertAlmostEqual(math.degrees(a), b)
        self.assertFalse(any(call[0] in ('gripper', 'disable') for call in self.calls))

    def test_saved_pose_preview_and_checked_motion(self):
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path') as check:
            check.return_value = {'minimum_extra_clearance_mm': 9.}
            path = Path(directory)/'park.json'
            goal_deg = self.driver.degrees.copy()
            save_park(self.session, path, tray_yaw_deg=0.)
            self.assertEqual(save_park(self.session, path, replace=True)['tray_yaw_deg'], 0.)
            self.driver.degrees[0] += 2
            self.driver.enabled = True
            self.driver.emit()
            self.assertFalse(park(self.session, path, move=False)['motion_commands_sent'])
            self.assertEqual(self.calls, [])
            check.side_effect = HardwareError('collision')
            with self.assertRaisesRegex(HardwareError, 'collision'):
                park(self.session, path, move=True)
            self.assertEqual(self.calls, [])
            check.side_effect = None
            result = park(self.session, path, move=True)
            self.assertTrue(result['torque_enabled'])
            for a, b in zip(result['reached_deg'], goal_deg):
                self.assertAlmostEqual(a, b)
            self.assertIn(('gripper', .08, 1.), self.calls)
            self.assertTrue(result['gripper_opened'])
            self.assertAlmostEqual(result['gripper_opening_mm'], 80.)
            opening = next(i for i, call in enumerate(self.calls) if call[0] == 'gripper')
            self.assertEqual(self.calls[opening-1], ('move', tuple(map(math.radians, goal_deg))))
            self.assertFalse(any(call[0] == 'disable' for call in self.calls))

    def test_park_speed_scale_shortens_motion_and_preserves_arrival_before_opening(self):
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path', return_value={}):
            path = Path(directory)/'park.json'
            saved = save_park(self.session, path, tray_yaw_deg=0.)
            durations = []
            for scale in (1., 2.):
                self.driver.degrees[0] = 0.
                self.driver.enabled = True
                self.driver.emit()
                preview = park(self.session, path, move=False, speed_scale=scale)
                self.calls.clear()
                started = self.clock()
                result = park(self.session, path, move=True, speed_scale=scale)
                durations.append(self.clock()-started)
                self.assertEqual(result['speed_scale'], scale)
                self.assertEqual(preview['estimated_move_s'], result['estimated_move_s'])
                self.assertIn(('speed', round(5*scale)), self.calls)
                opening = next(i for i, call in enumerate(self.calls) if call[0] == 'gripper')
                self.assertEqual(self.calls[opening-1], ('move', tuple(saved['joints_rad'])))
            self.assertLess(durations[1], .7*durations[0])

    def test_save_drop_records_each_side_without_motion_or_geometry_checks(self):
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path') as check:
            for index, side in enumerate(('left', 'right')):
                self.driver.degrees[0] = 10.+index
                self.driver.enabled = bool(index)
                self.driver.emit()
                path = Path(directory)/f'drop_{side}.json'
                save_drop(self.session, path, side)
                saved = json.loads(path.read_text())
                self.assertEqual(saved['side'], side)
                self.assertEqual(saved['joint_space'], 'encoder')
                self.assertEqual(saved['joint_names'], [f'joint{i}' for i in range(1, 7)])
                self.assertAlmostEqual(math.degrees(saved['joints_rad'][0]), 10.+index)
                self.assertEqual(self.driver.enabled, bool(index))
            check.assert_not_called()
            self.assertEqual(self.calls, [])

    def test_save_drop_requires_replace_and_leaves_other_side_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            left, right = (Path(directory)/f'drop_{side}.json' for side in ('left', 'right'))
            save_drop(self.session, left, 'left')
            save_drop(self.session, right, 'right')
            original = left.read_bytes()
            right_original = right.read_bytes()
            self.driver.degrees[0] += 2.
            self.driver.emit()
            with self.assertRaisesRegex(HardwareError, 'save-drop left --replace'):
                save_drop(self.session, left, 'left')
            self.assertEqual(left.read_bytes(), original)
            save_drop(self.session, left, 'left', replace=True)
            self.assertAlmostEqual(math.degrees(json.loads(left.read_text())['joints_rad'][0]), 12.)
            self.assertEqual(right.read_bytes(), right_original)
            self.assertEqual(self.calls, [])

    def test_save_drop_cli_uses_separate_default_files_and_reports_no_motion(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch('capstone_mobile.arm_cli.load_config', return_value=self.config),
            patch('capstone_mobile.arm_cli.adapter_lock', return_value=contextlib.nullcontext()),
            patch('capstone_mobile.arm_cli.find_adapter', return_value='fake'),
            patch('capstone_mobile.arm_cli.require_link'),
            patch('capstone_mobile.arm_cli.PiperSession', return_value=self.session),
            patch.object(self.session, 'connect'),
            patch.object(self.session, 'disconnect'),
        ):
            for side in ('left', 'right'):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    code = main(['--config', str(Path(directory)/'mobile.toml'), 'save-drop', side])
                self.assertEqual(code, 0)
                report = json.loads(output.getvalue())
                self.assertEqual(Path(report['pose_file']), Path(directory)/f'drop_{side}.json')
                self.assertFalse(report['motion_commands_sent'])
                self.assertEqual(report['side'], side)
                self.assertEqual(len(report['joints_deg']), 6)
            self.assertFalse((Path(directory)/'park_pose.json').exists())
            self.assertEqual(self.calls, [])

    def test_park_checks_open_gripper_geometry_before_moving(self):
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path') as check:
            check.return_value = {}
            path = Path(directory)/'park.json'
            save_park(self.session, path, tray_yaw_deg=0.)
            def clearance(samples, grip, yaw, **kwargs):
                if grip == .08:
                    raise HardwareError('Open gripper collides at park')
                return {}
            check.side_effect = clearance
            with self.assertRaisesRegex(HardwareError, 'Open gripper collides'):
                park(self.session, path, move=True)
            self.assertEqual(self.calls, [])

    def test_park_confirms_opening_with_twenty_mm_feedback_tolerance(self):
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path', return_value={}):
            path = Path(directory)/'park.json'
            save_park(self.session, path, tray_yaw_deg=0.)
            def open_with_offset(*, value, force):
                self.calls.append(('gripper', value, force))
                self.driver.grip = .07
                self.driver.gripper_enabled = True
                self.driver.emit()
            self.driver.move_gripper_m = open_with_offset
            result = park(self.session, path, move=True)
            self.assertIn(('gripper', .08, 1.), self.calls)
            self.assertTrue(result['gripper_opened'])
            self.assertAlmostEqual(result['gripper_opening_mm'], 70.)

    def test_park_reports_gripper_that_does_not_open_enough(self):
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path', return_value={}):
            path = Path(directory)/'park.json'
            save_park(self.session, path, tray_yaw_deg=0.)
            def blocked_opening(*, value, force):
                self.calls.append(('gripper', value, force))
                self.driver.grip = .05453
                self.driver.gripper_enabled = True
                self.driver.emit()
            self.driver.move_gripper_m = blocked_opening
            with self.assertRaisesRegex(HardwareError, '80.*20 mm.*54.53 mm'):
                park(self.session, path, move=True)
            self.assertTrue(self.driver.enabled)
            openings = [call for call in self.calls if call[0] == 'gripper']
            self.assertEqual(len(openings), 2)
            self.assertEqual(openings[0], ('gripper', .08, 1.))
            self.assertAlmostEqual(openings[1][1], .05453)

    def test_park_allows_release_drift_up_to_tracking_margin_but_reports_larger_drift(self):
        original_open = self.driver.move_gripper_m
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path', return_value={}):
            path = Path(directory)/'park.json'
            saved = save_park(self.session, path, tray_yaw_deg=0.)
            for drift, accepted in ((.004, True), (.0179, True), (.0181, False)):
                with self.subTest(drift=drift):
                    self.driver.degrees = list(map(math.degrees, saved['joints_rad']))
                    self.driver.enabled = True
                    self.driver.emit()
                    def open_with_drift(*, value, force):
                        original_open(value=value, force=force)
                        self.driver.degrees[2] += math.degrees(drift)
                        self.driver.emit()
                    self.driver.move_gripper_m = open_with_drift
                    if accepted:
                        result = park(self.session, path, move=True)
                        self.assertTrue(result['target_reached'])
                        self.assertTrue(result['gripper_opened'])
                        self.assertGreater(abs(result['goal_error_deg'][2]), math.degrees(.003))
                    else:
                        with self.assertRaisesRegex(HardwareError, r'opening the gripper .*J3 error .*limit 0.018000 rad'):
                            park(self.session, path, move=True)

    def test_pose_with_assumed_tray_yaw_is_preview_only(self):
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path', return_value={}):
            path = Path(directory)/'park.json'
            save_park(self.session, path)
            self.assertFalse(park(self.session, path, move=False)['motion_commands_sent'])
            with self.assertRaisesRegex(HardwareError, 'tray yaw is unset'):
                park(self.session, path, move=True)
            self.assertEqual(self.calls, [])

    def test_save_park_cli_replaces_unset_yaw_with_explicit_zero(self):
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path', return_value={}) as check:
            path = Path(directory)/'park.json'
            save_park(self.session, path)
            self.assertIsNone(json.loads(path.read_text())['tray_yaw_deg'])
            check.reset_mock()
            with (
                patch('capstone_mobile.arm_cli.load_config', return_value=self.config),
                patch('capstone_mobile.arm_cli.adapter_lock', return_value=contextlib.nullcontext()),
                patch('capstone_mobile.arm_cli.find_adapter', return_value='fake'),
                patch('capstone_mobile.arm_cli.require_link'),
                patch('capstone_mobile.arm_cli.PiperSession', return_value=self.session),
                patch.object(self.session, 'connect'),
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                result = main(['--config', str(Path(directory)/'mobile.toml'),
                               '--pose-file', str(path), 'save-park', '--replace',
                               '--tray-yaw-deg', '0'])
            self.assertEqual(result, 0)
            self.assertEqual(json.loads(path.read_text())['tray_yaw_deg'], 0.)
            self.assertEqual(json.loads(output.getvalue())['tray_yaw_deg'], 0.)
            check.assert_called_once()
            self.assertEqual(check.call_args.args[2], 0.)
            self.assertFalse(any(call[0] in ('move', 'enable', 'disable', 'gripper') for call in self.calls))

    def test_park_enables_torque_after_checking_an_in_range_start(self):
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path') as check:
            check.return_value = {}
            path = Path(directory)/'park.json'
            save_park(self.session, path, tray_yaw_deg=0.)
            self.driver.degrees[0] += 2.
            self.driver.emit()
            preview = park(self.session, path, move=False)
            self.assertTrue(preview['will_enable'])
            self.assertEqual(self.calls, [])
            self.assertTrue(park(self.session, path, move=True)['torque_enabled'])
            self.assertEqual(self.calls[1][0], 'move')
            self.assertAlmostEqual(math.degrees(self.calls[1][1][0]), 12.)
            self.assertEqual(self.calls[2:8], [('enable', joint) for joint in range(1, 7)])

    def test_park_streams_past_undershooting_waypoints_from_torque_off(self):
        self.replace_driver(LaggingArmDriver)
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path', return_value={}):
            path = Path(directory)/'park.json'
            saved = save_park(self.session, path, tray_yaw_deg=0.)
            self.driver.degrees[0] += 6.
            self.driver.emit()
            with patch('capstone_mobile.arm_cli.stable_pose', side_effect=AssertionError('park must not wait for tiny-waypoint settling')):
                result = park(self.session, path, move=True)
            self.assertTrue(result['target_reached'])
            self.assertEqual(result['status'], 'reached')
            self.assertTrue(result['torque_enabled'])
            self.assertEqual([call for call in self.calls if call[0] == 'enable'],
                             [('enable', joint) for joint in range(1, 7)])
            final_move = [call[1] for call in self.calls if call[0] == 'move'][-1]
            self.assertEqual(final_move, tuple(saved['joints_rad']))
            self.assertIn(('gripper', .08, 1.), self.calls)
            self.assertFalse(any(call[0] == 'disable' for call in self.calls))

    def test_park_streams_with_existing_torque_and_reports_goal_error(self):
        self.replace_driver(LaggingArmDriver)
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path', return_value={}):
            path = Path(directory)/'park.json'
            save_park(self.session, path, tray_yaw_deg=0.)
            self.driver.enabled = True
            self.driver.degrees[0] += 6.
            self.driver.emit()
            result = park(self.session, path, move=True)
            self.assertTrue(result['target_reached'])
            self.assertLessEqual(max(map(abs, result['goal_error_deg'])), math.degrees(.003))
            self.assertFalse(any(call[0] == 'enable' for call in self.calls))

    def test_stationary_residual_is_reported_without_replacing_saved_target(self):
        self.replace_driver(LaggingArmDriver)
        self.driver.finish_repeated_goal = False
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path', return_value={}):
            path = Path(directory)/'park.json'
            saved = save_park(self.session, path, tray_yaw_deg=0.)
            self.driver.enabled = True
            self.driver.degrees[0] += 6.
            self.driver.emit()
            result = park(self.session, path, move=True)
            self.assertTrue(result['target_reached'])
            self.assertLessEqual(max(map(abs, result['goal_error_deg'])), math.degrees(.075))
            self.assertGreater(max(map(abs, result['goal_error_deg'])), math.degrees(.003))
            moves = [call[1] for call in self.calls if call[0] == 'move']
            self.assertEqual(moves[-1], tuple(saved['joints_rad']))
            self.assertNotEqual(moves[-1], tuple(map(math.radians, self.driver.degrees)))
            self.assertTrue(result['gripper_opened'])
            self.assertIn(('gripper', .08, 1.), self.calls)

    def test_final_target_wait_allows_more_than_ten_seconds_of_progress(self):
        from types import SimpleNamespace
        started = self.clock()
        target = (0.,)*6
        commands = []
        def feedback(require_enabled):
            remaining = max(0., .017-(self.clock()-started)*.001)
            return SimpleNamespace(joints=(remaining, 0., 0., 0., 0., 0.),
                                   gripper_m=.03, enabled=(True,)*6)
        session = SimpleNamespace(clock=self.clock, sleep=self.clock.sleep, pose=feedback,
            command=lambda q, grip, force, **kwargs: commands.append(tuple(q)))
        with patch('capstone_mobile.arm_cli.SETTLE_TOLERANCE',.003):
            final = finish_park_target(session, target, .03)
        self.assertGreater(self.clock()-started, 10.)
        self.assertLessEqual(max(map(abs, final.joints)), .003)
        self.assertTrue(all(q == target for q in commands))

    def test_park_start_uses_075_rad_for_each_joint(self):
        from types import SimpleNamespace
        from capstone_mobile.arm_cli import checked_park_start
        for joint in range(6):
            for delta, accepted in ((.075,True),(.0751,False)):
                with self.subTest(joint=joint,delta=delta):
                    start = SimpleNamespace(joints=(0.,)*6,gripper_m=.08,enabled=(True,)*6)
                    q = [0.]*6; q[joint] = delta
                    recent = SimpleNamespace(joints=q,gripper_m=.08,enabled=(True,)*6)
                    poses = iter((start,recent))
                    session = SimpleNamespace(clock=lambda:0.,observe_pose=lambda:next(poses))
                    with patch('capstone_mobile.arm_cli.park_path',return_value=([start.joints],{})), \
                         patch('capstone_mobile.arm_cli.check_park_goal'), \
                         patch('capstone_mobile.arm_cli.check_path',return_value={}):
                        if accepted:
                            *_,checks = checked_park_start(session,[0.]*6,0.,move=True)
                            self.assertTrue(checks[-1]['accepted'])
                        else:
                            with self.assertRaisesRegex(HardwareError,'Starting pose changed'):
                                checked_park_start(session,[0.]*6,0.,move=True)

    def test_park_arrival_uses_075_rad_for_each_joint(self):
        from types import SimpleNamespace
        for joint in range(6):
            for delta, accepted in ((.075,True),(.0751,False)):
                with self.subTest(joint=joint,delta=delta):
                    q = [0.]*6; q[joint] = delta
                    pose = SimpleNamespace(joints=q,gripper_m=.03,enabled=(True,)*6)
                    session = SimpleNamespace(clock=self.clock,sleep=self.clock.sleep,
                        pose=lambda **kw:pose,command=lambda *a,**kw:None)
                    final = finish_park_target(session,[0.]*6,.03)
                    self.assertEqual(max(map(abs,final.joints)) <= .075,accepted)

    def test_slow_feedback_over_one_degree_reaches_saved_goal_with_torque_on_or_off(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                self.replace_driver(SlowArmDriver)
                with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path', return_value={}), \
                     patch('capstone_mobile.arm_cli.SETTLE_TOLERANCE',.003):
                    path = Path(directory)/'park.json'
                    saved = save_park(self.session, path, tray_yaw_deg=0.)
                    self.driver.enabled = enabled
                    self.driver.degrees[0] += 6.
                    self.driver.degrees[4] += 4.
                    self.driver.emit()
                    result = park(self.session, path, move=True)
                    self.assertGreater(self.driver.maximum_lag, .018)
                    self.assertTrue(result['target_reached'])
                    self.assertLessEqual(max(map(abs, result['goal_error_deg'])), math.degrees(.003))
                    moves = [call[1] for call in self.calls if call[0] == 'move']
                    self.assertEqual(moves[-1], tuple(saved['joints_rad']))
                    self.assertIn(('gripper', .08, 1.), self.calls)
                    self.assertFalse(any(call[0] == 'disable' for call in self.calls))

    def test_stationary_feedback_reports_unreached_goal_without_replacing_target(self):
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path', return_value={}):
            path = Path(directory)/'park.json'
            saved = save_park(self.session, path, tray_yaw_deg=0.)
            self.driver.enabled = True
            self.driver.degrees[0] += 6.
            self.driver.emit()
            self.driver.move_j = lambda joints: self.calls.append(('move', tuple(joints)))
            result = park(self.session, path, move=True)
            self.assertFalse(result['target_reached'])
            self.assertEqual(result['status'], 'target_commanded')
            self.assertAlmostEqual(result['goal_error_deg'][0], 6.)
            moves = [call[1] for call in self.calls if call[0] == 'move']
            self.assertEqual(moves[-1], tuple(saved['joints_rad']))

    def test_torque_loss_during_park_still_stops_commands(self):
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path', return_value={}):
            path = Path(directory)/'park.json'
            save_park(self.session, path, tray_yaw_deg=0.)
            self.driver.enabled = True
            self.driver.degrees[0] += 6.
            self.driver.emit()
            def lose_torque(joints):
                self.calls.append(('move', tuple(joints)))
                self.driver.enabled = False
                self.driver.emit()
            self.driver.move_j = lose_torque
            with self.assertRaisesRegex(HardwareError, 'lost torque enable'), contextlib.redirect_stderr(io.StringIO()):
                park(self.session, path, move=True)
            self.assertEqual(len([call for call in self.calls if call[0] == 'move']), 1)

    def test_torque_on_start_keeps_strict_clearance_check(self):
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path') as check:
            check.return_value = {}
            path = Path(directory)/'park.json'
            save_park(self.session, path, tray_yaw_deg=0.)
            self.driver.degrees[0] += 2.
            self.driver.enabled = True
            self.driver.emit()
            check.side_effect = HardwareError('clearance too small')
            with self.assertRaisesRegex(HardwareError, 'clearance too small'):
                park(self.session, path, move=True)
            self.assertFalse(check.call_args.kwargs['recover_rest'])
            self.assertEqual(self.calls, [])

    def test_park_recovers_a_small_rest_overrun_without_commanding_out_of_range(self):
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path') as check:
            check.return_value = {}
            path = Path(directory)/'park.json'
            save_park(self.session, path, tray_yaw_deg=0.)
            self.driver.degrees[1:3] = [2.314, 2.227]
            self.driver.emit()
            check.side_effect = HardwareError('new interference')
            with self.assertRaisesRegex(HardwareError, 'No checked route'):
                park(self.session, path, move=True)
            self.assertEqual(self.calls, [])
            check.side_effect = None
            preview = park(self.session, path, move=False)
            self.assertTrue(preview['will_enable'])
            self.assertLess(preview['first_command_deg'][2], 0.)
            route = check.call_args_list[-2]
            self.assertAlmostEqual(math.degrees(route.args[0][0][2]), 2.227)
            self.assertTrue(route.kwargs['recover_rest'])
            self.assertTrue(park(self.session, path, move=True)['torque_enabled'])
            self.assertTrue(all(call[1][2] <= 0. for call in self.calls if call[0] == 'move'))

    def test_torque_off_park_recovers_a_small_non_j3_limit_excess(self):
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path', return_value={}):
            path = Path(directory)/'park.json'
            save_park(self.session, path, tray_yaw_deg=0.)
            self.driver.degrees[0] = 150.5
            self.driver.emit()
            self.assertTrue(park(self.session, path, move=True)['torque_enabled'])
            for call in self.calls:
                if call[0] == 'move':
                    self.session.validate_pose(call[1], self.driver.grip)

    def test_startup_tracking_accepts_independent_joint_progress_and_small_enable_drift(self):
        start = (0.,)*6
        target = tuple(map(math.radians, [0., 4., -4., 0., 0., 0.]))
        measured = tuple(map(math.radians, [.35, 1., -3., 0., 0., 0.]))
        check_entry_tracking(measured, start, target)
        with self.assertRaises(HardwareError):
            check_entry_tracking(tuple(map(math.radians, [2., 1., -3., 0., 0., 0.])), start, target)

    def test_torque_off_park_handles_gradual_entry_with_enable_drift(self):
        class GradualDriver(ArmDriver):
            entry_start = None
            entry_ticks = 0

            def enable(self, joint):
                self.calls.append(('enable', joint))
                if joint == 6:
                    self.enabled = True
                    self.entry_start = self.degrees.copy()
                    self.entry_ticks = 0

            def emit(self, skip=()):
                if self.entry_start is not None:
                    self.entry_ticks += 1
                    progress = min(1., self.entry_ticks/8)
                    self.degrees = [a+(math.degrees(b)-a)*progress
                                    for a, b in zip(self.entry_start, self.pending_joints)]
                    self.degrees[0] += .35*(1-progress)
                    if progress == 1.:
                        self.entry_start = None
                super().emit(skip)

        self.session.disconnect()
        self.session = PiperSession('fake', self.config,
            driver_factory=lambda *_: GradualDriver(self.clock, self.calls),
            clock=self.clock, sleep=self.clock.sleep)
        self.session.connect()
        self.addCleanup(self.session.disconnect)
        self.driver = self.session.driver
        self.calls.clear()
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path', return_value={}):
            path = Path(directory)/'park.json'
            save_park(self.session, path, tray_yaw_deg=0.)
            self.driver.degrees[1:3] = [5.218, 1.24]
            self.driver.emit()
            result = park(self.session, path, move=True)
            self.assertTrue(result['torque_enabled'])
            self.assertEqual(self.driver.entry_ticks, 8)
            for call in self.calls:
                if call[0] == 'move':
                    self.session.validate_pose(call[1], self.driver.grip)

    def test_park_recovers_a_larger_j3_rest_overrun_after_collision_check(self):
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path', return_value={}) as check:
            path = Path(directory)/'park.json'
            save_park(self.session, path, tray_yaw_deg=0.)
            self.driver.degrees[1:3] = [2., 6.]
            self.driver.emit()
            check.side_effect = HardwareError('new interference')
            with self.assertRaisesRegex(HardwareError, 'No checked route'):
                park(self.session, path, move=True)
            self.assertEqual(self.calls, [])
            check.side_effect = None
            preview = park(self.session, path, move=False)
            self.assertTrue(preview['will_enable'])
            self.assertLess(preview['first_command_deg'][2], 0.)
            route = check.call_args_list[-2]
            self.assertAlmostEqual(math.degrees(route.args[0][0][2]), 6.)
            self.assertTrue(route.kwargs['recover_rest'])
            self.assertEqual(self.calls, [])
            self.assertTrue(park(self.session, path, move=True)['torque_enabled'])
            self.assertTrue(all(call[1][2] <= 0. for call in self.calls if call[0] == 'move'))

    def test_positive_j3_recovery_retains_other_joint_and_torque_checks(self):
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path', return_value={}):
            path = Path(directory)/'park.json'
            save_park(self.session, path, tray_yaw_deg=0.)
            self.driver.degrees[1:3] = [2., 6.]
            self.driver.enabled = True
            self.driver.emit()
            with self.assertRaisesRegex(HardwareError, 'Joint 3'):
                park(self.session, path, move=True)
            self.assertEqual(self.calls, [])
            self.driver.enabled = False
            self.driver.degrees[0] = 154.
            self.driver.emit()
            with self.assertRaisesRegex(HardwareError, 'Joint 1'):
                park(self.session, path, move=True)
            self.assertEqual(self.calls, [])

    def test_park_recovers_the_observed_torque_off_rest_pose_above_j2_five_degrees(self):
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path', return_value={}) as check:
            path = Path(directory)/'park.json'
            save_park(self.session, path, tray_yaw_deg=0.)
            self.driver.degrees[1:3] = [5.218, 1.24]
            self.driver.emit()
            preview = park(self.session, path, move=False)
            self.assertTrue(preview['will_enable'])
            self.assertLess(preview['first_command_deg'][2], 0.)
            route = check.call_args_list[-2]
            self.assertTrue(route.kwargs['recover_rest'])
            self.assertAlmostEqual(math.degrees(route.args[0][0][2]), 1.24)
            self.assertEqual(self.calls, [])
            self.assertTrue(park(self.session, path, move=True)['torque_enabled'])
            self.assertTrue(all(call[1][2] <= 0. for call in self.calls if call[0] == 'move'))


if __name__ == '__main__':
    unittest.main()
