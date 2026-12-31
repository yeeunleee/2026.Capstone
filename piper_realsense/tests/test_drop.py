"""Basket-drop sequencing using simulated CAN only; never opens real hardware."""
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from capstone_mobile.arm_cli import drop, main, park_feedback, save_drop
from capstone_mobile.canbus import HardwareError
from capstone_mobile.piper import PiperSession
from test_arm_cli import ArmDriver, LaggingArmDriver
from test_piper import Clock


class DropTests(unittest.TestCase):
    def setUp(self):
        self.clock, self.calls = Clock(), []
        self.config = {'piper': {'adapter_serial': 'test-drop', 'gripper_required': False}, 'teleop': {}}
        self.session = PiperSession('fake', self.config,
            driver_factory=lambda *_: ArmDriver(self.clock, self.calls),
            clock=self.clock, sleep=self.clock.sleep)
        self.session.connect()
        self.addCleanup(self.session.disconnect)
        self.driver = self.session.driver
        self.calls.clear()

    def test_preview_and_motion_keep_grip_until_measured_arrival(self):
        with tempfile.TemporaryDirectory() as directory, patch('capstone_mobile.arm_cli.check_path') as check:
            path = Path(directory)/'drop_left.json'
            saved = save_drop(self.session, path, 'left')
            self.driver.degrees[0] -= 3.
            self.driver.enabled = True
            self.driver.gripper_enabled = True
            self.driver.emit()
            self.assertEqual(drop(self.session, path, 'left')['status'], 'preview')
            self.assertEqual(self.calls, [])
            result = drop(self.session, path, 'left', move=True)
            self.assertEqual(result['status'], 'completed')
            self.assertTrue(result['target_reached'])
            self.assertTrue(result['gripper_opened'])
            self.assertFalse(result['collision_checked'])
            self.assertFalse(result['retreat_applied'])
            self.assertAlmostEqual(result['gripper_opening_mm'], 80.)
            opening = next(i for i, call in enumerate(self.calls) if call[0] == 'gripper')
            self.assertEqual(self.calls[opening-1], ('move', tuple(saved['joints_rad'])))
            self.assertEqual([c for c in self.calls if c[0] == 'gripper'], [('gripper', .08, 1.)])
            self.assertTrue(self.driver.enabled)
            self.assertFalse(any(c[0] in ('enable', 'disable', 'disable_gripper') for c in self.calls))
            check.assert_not_called()

    def test_torque_off_start_enables_at_current_pose_before_moving(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'drop_left.json'
            save_drop(self.session, path, 'left')
            self.driver.degrees[0] -= 2.
            self.driver.emit()
            start = tuple(map(math.radians, self.driver.degrees))
            result = drop(self.session, path, 'left', move=True)
            self.assertTrue(result['will_enable'])
            self.assertTrue(result['target_reached'])
            first_move = next(c for c in self.calls if c[0] == 'move')
            for actual, expected in zip(first_move[1], start):
                self.assertAlmostEqual(actual, expected)

    def test_release_drift_is_allowed_through_opening_and_post_drop_confirmation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'drop_left.json'
            save_drop(self.session, path, 'left')
            self.driver.enabled = self.driver.gripper_enabled = True
            self.driver.emit()
            original_open = self.driver.move_gripper_m
            def open_with_drift(*, value, force):
                original_open(value=value, force=force)
                self.driver.degrees[2] += math.degrees(.0179)
                self.driver.emit()
            self.driver.move_gripper_m = open_with_drift
            result = drop(self.session, path, 'left', move=True)
            self.assertEqual(result['status'], 'completed')
            self.assertTrue(result['target_reached'])
            self.assertTrue(result['gripper_opened'])
            self.assertAlmostEqual(math.radians(result['goal_error_deg'][2]), .0179, delta=.00002)

    def test_post_release_drift_uses_the_same_limit_and_reports_joint_on_failure(self):
        original_sleep = self.session.sleep
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'drop_left.json'
            saved = save_drop(self.session, path, 'left')
            for drift, accepted in ((.0179, True), (.0181, False)):
                with self.subTest(drift=drift):
                    self.driver.degrees = list(map(math.degrees, saved['joints_rad']))
                    self.driver.enabled = self.driver.gripper_enabled = True
                    self.driver.emit()
                    def sleep_then_drift(seconds):
                        original_sleep(seconds)
                        if seconds == .5:
                            self.driver.degrees[2] += math.degrees(drift)
                            self.driver.emit()
                    self.session.sleep = sleep_then_drift
                    if accepted:
                        self.assertTrue(drop(self.session, path, 'left', move=True)['target_reached'])
                    else:
                        with self.assertRaisesRegex(HardwareError, r'after opening the gripper .*J3 error .*limit 0.018000 rad'):
                            drop(self.session, path, 'left', move=True)

    def test_drop_allows_gripper_settling_without_sending_an_open_command_early(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'drop_left.json'
            saved = save_drop(self.session, path, 'left')
            self.driver.enabled = self.driver.gripper_enabled = True
            self.driver.degrees[0] -= 3.
            self.driver.emit()
            original = self.driver.move_j
            changed = []
            def squeeze(joints):
                original(joints)
                if not changed:
                    self.driver.grip -= .004
                    self.driver.emit()
                    changed.append(True)
            self.driver.move_j = squeeze
            result = drop(self.session, path, 'left', move=True)
            self.assertTrue(changed)
            self.assertTrue(result['gripper_opened'])
            self.assertFalse(result['gripper_width_lock_checked'])
            opened = next(i for i, c in enumerate(self.calls) if c[0] == 'gripper')
            self.assertEqual(self.calls[opened-1], ('move', tuple(saved['joints_rad'])))
            self.assertEqual([c for c in self.calls if c[0] == 'gripper'], [('gripper', .08, 1.)])

    def test_parking_still_rejects_changed_gripper_width(self):
        self.session.validate_metadata()
        self.driver.enabled = True
        self.driver.grip = .026
        self.driver.emit()
        with self.assertRaisesRegex(HardwareError, 'start 30.00 mm, measured 26.00 mm'):
            park_feedback(self.session, .03)
        self.assertEqual(self.calls, [])

    def test_transport_still_stops_when_required_gripper_torque_is_lost(self):
        self.session.gripper_required = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'drop_left.json'
            save_drop(self.session, path, 'left')
            self.driver.enabled = self.driver.gripper_enabled = True
            self.driver.degrees[0] -= 3.
            self.driver.emit()
            original = self.driver.move_j
            def lose_torque(joints):
                original(joints)
                self.driver.gripper_enabled = False
                self.driver.emit()
            self.driver.move_j = lose_torque
            with self.assertRaisesRegex(HardwareError, 'lost torque enable'):
                drop(self.session, path, 'left', move=True)
            self.assertFalse(any(c[0] == 'gripper' for c in self.calls))

    def test_speed_scale_shortens_both_preview_and_actual_motion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'drop_left.json'
            save_drop(self.session, path, 'left')
            self.driver.degrees[0] -= 10.
            self.driver.enabled = True
            self.driver.emit()
            slow = drop(self.session, path, 'left', speed_scale=1.)
            fast = drop(self.session, path, 'left')
            self.assertAlmostEqual(slow['estimated_move_s'], 2*fast['estimated_move_s'])
            self.assertEqual(fast['speed_scale'], 2.)
            self.assertEqual(self.calls, [])
            durations, targets = [], []
            for scale in (1., 2.):
                self.driver.degrees[0] = 0.
                self.driver.emit()
                self.calls.clear()
                started = self.clock()
                result = drop(self.session, path, 'left', move=True, speed_scale=scale)
                durations.append(self.clock()-started)
                # Consecutive repeated targets are the final settling commands.
                unique = []
                for call in self.calls:
                    if call[0] == 'move' and (not unique or call[1] != unique[-1]):
                        unique.append(call[1])
                targets.append(unique)
                self.assertIn(('speed', round(5*scale)), self.calls)
                self.assertTrue(result['gripper_opened'])
            self.assertLess(durations[1], .7*durations[0])
            self.assertEqual(targets[0], targets[1])

    def test_invalid_speed_scale_sends_no_motion_or_gripper_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'drop_left.json'
            save_drop(self.session, path, 'left')
            for scale in (0., -.5, 4.1, float('nan'), float('inf')):
                with self.subTest(scale=scale):
                    with self.assertRaisesRegex(ValueError, 'speed-scale'):
                        drop(self.session, path, 'left', move=True, speed_scale=scale)
                    self.assertEqual(self.calls, [])

    def test_unreached_goal_never_opens_gripper(self):
        from types import SimpleNamespace
        self.session.disconnect()
        self.session = PiperSession('fake', self.config,
            driver_factory=lambda *_: LaggingArmDriver(self.clock, self.calls),
            clock=self.clock, sleep=self.clock.sleep)
        self.session.connect()
        self.addCleanup(self.session.disconnect)
        self.driver = self.session.driver
        self.driver.finish_repeated_goal = False
        self.calls.clear()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'drop_left.json'
            saved = save_drop(self.session, path, 'left')
            outside = list(saved['joints_rad']); outside[0] -= .0751
            self.driver.degrees[0] -= 3.
            self.driver.enabled = True
            self.driver.emit()
            with patch('capstone_mobile.arm_cli.follow_joint_path',return_value=SimpleNamespace(joints=outside)):
                with self.assertRaisesRegex(HardwareError, 'target not reached'):
                    drop(self.session, path, 'left', move=True)
            self.assertFalse(any(c[0] == 'gripper' for c in self.calls))
            self.assertTrue(self.driver.enabled)
            self.assertEqual(self.calls[-1][0], 'move')

    def test_interrupt_during_motion_holds_without_opening(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'drop_left.json'
            save_drop(self.session, path, 'left')
            self.driver.enabled = True
            self.driver.emit()
            with patch('capstone_mobile.arm_cli.follow_joint_path', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    drop(self.session, path, 'left', move=True)
            self.assertFalse(any(c[0] == 'gripper' for c in self.calls))
            self.assertEqual(self.calls[-1][0], 'move')

    def test_invalid_saved_pose_is_blocked_before_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'drop_left.json'
            original = save_drop(self.session, path, 'left')
            for change in ({'side': 'right'}, {'arm': {}}, {'kind': 'park_pose'},
                           {'joint_space': 'model'}, {'joints_rad': [0.]},
                           {'joints_rad': [100.]*6}):
                with self.subTest(change=change):
                    path.write_text(json.dumps(dict(original, **change)))
                    with self.assertRaises(HardwareError):
                        drop(self.session, path, 'left', move=True)
                    self.assertEqual(self.calls, [])

    def test_cli_uses_left_file_without_requiring_right_pose(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch('capstone_mobile.arm_cli.load_config', return_value=self.config),
            patch('capstone_mobile.arm_cli.adapter_lock', return_value=contextlib.nullcontext()),
            patch('capstone_mobile.arm_cli.find_adapter', return_value='fake'),
            patch('capstone_mobile.arm_cli.require_link'),
            patch('capstone_mobile.arm_cli.PiperSession', return_value=self.session),
            patch.object(self.session, 'connect'), patch.object(self.session, 'disconnect'),
        ):
            path = Path(directory)/'drop_left.json'
            save_drop(self.session, path, 'left')
            self.driver.enabled = True
            self.driver.emit()
            for flags in ([], ['--move', '--speed-scale', '3']):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    code = main(['--config', str(Path(directory)/'mobile.toml'), 'drop', 'left', *flags])
                self.assertEqual(code, 0)
                report = json.loads(output.getvalue())
                self.assertEqual(report['pose_file'], str(path))
                self.assertEqual(report['motion_commands_sent'], bool(flags))
                self.assertEqual(report['speed_scale'], 3. if flags else 2.)
            self.assertFalse((Path(directory)/'drop_right.json').exists())


if __name__ == '__main__':
    unittest.main()
