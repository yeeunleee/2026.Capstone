"""Combined execution using the real session adapter and simulated CAN only."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

# Match the worker's module paths; no real CAN interface is opened.
MOBILE = Path(__file__).resolve().parents[2]/'piper_realsense'
sys.path.insert(0, str(MOBILE/'src'))
sys.path.insert(0, str(MOBILE/'tests'))
from capstone_mobile.arm_cli import follow_joint_path, save_drop
from capstone_mobile.canbus import HardwareError
from capstone_mobile.piper import PiperSession
from test_arm_cli import ArmDriver
from test_piper import Clock
from capstone_curobo.execution import PiperExecutor, JOINTS, validate_plan


class PickDropDriver(ArmDriver):
    OPTIONS = NS(EFFECTOR=ArmDriver.OPTIONS.EFFECTOR, MOTION_MODE=NS(J=1))
    grasp_gap = .02

    def enable(self, joint=None):
        if joint is not None:
            return super().enable(joint)
        self.calls.append(('enable',))
        self.enabled = self.gripper_enabled = True
        self.clock.sleep(.001)

    def set_motion_mode(self, mode):
        self.calls.append(('mode', mode))

    def fk(self, q):
        return [0.]*6

    def move_gripper_m(self, *, value, force):
        self.calls.append(('gripper', value, force))
        self.grip = self.grasp_gap if value == 0 else value
        self.gripper_enabled = True
        self.clock.sleep(.001)


class PickDropTests(unittest.TestCase):
    def setUp(self):
        self.clock, self.calls = Clock(), []
        self.config = {'piper': {'adapter_serial': 'test-combined', 'gripper_required': True}, 'teleop': {}}
        self.session = PiperSession('fake', self.config,
            driver_factory=lambda *_: PickDropDriver(self.clock, self.calls),
            clock=self.clock, sleep=self.clock.sleep)
        self.session.connect()
        self.addCleanup(self.session.disconnect)
        self.driver = self.session.driver
        self.driver.grip = .08
        self.driver.emit()
        self.q0 = np.asarray(self.session.preflight().joints)
        self.context = dict(config_sha256='model', handeye_sha256='eye', aperture_m=.08)
        phases = {}
        for name, start, end in [('approach', 0., .01), ('grasp', .01, .02)]:
            q = np.repeat(self.q0[None], 3, axis=0)
            q[:, 0] += np.linspace(start, end, 3)
            phases[name] = dict(joint_names=JOINTS, position=q.tolist(), dt_s=.1, time_s=[0., .1, .2])
        self.plan = dict(model_sha256='model', physical_model=self.context, phases=phases,
                         observation=dict(q_capture=self.q0.tolist()))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.pose_file = Path(temporary.name)/'drop_left.json'
        self.driver.degrees[0] += 8.
        self.driver.emit()
        save_drop(self.session, self.pose_file, 'left')
        pose = json.loads(self.pose_file.read_text())
        self.target = dict(version=1, side='left', pose_file=str(self.pose_file), pose=pose)
        self.driver.degrees = np.degrees(self.q0).tolist()
        self.driver.emit()
        self.calls.clear()
        self.runner = PiperExecutor(self.session, clock=self.clock, sleep=self.clock.sleep)
        model = NS(fk=lambda q: np.eye(4))
        geometry = NS(PiperModel=lambda p: model, pose=lambda *a: np.eye(4), pose_error=lambda *a: (0., 0.))
        self.geometry = patch.dict('sys.modules', {'capstone_grasp.geometry': geometry})
        self.geometry.start(); self.addCleanup(self.geometry.stop)
        gate = patch('capstone_curobo.execution.readiness', return_value=[])
        gate.start(); self.addCleanup(gate.stop)

    def run_combined(self):
        return self.runner.run(self.plan, self.context, validate_plan(self.plan, self.context, stop_after='grasp'),
                               drop_target=self.target)

    def test_grasp_retreat_and_drop_share_the_session_and_open_only_at_the_goal(self):
        result = self.run_combined()
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['drop_bin'], 'left')
        self.assertTrue(result['drop']['retreat_applied'])
        self.assertTrue(result['drop']['gripper_opened'])
        self.assertEqual([e['phase'] for e in result['events'] if 'phase' in e],
                         ['approach', 'grasp', 'retreat', 'drop'])
        close = next(i for i, c in enumerate(self.calls) if c[0] == 'gripper' and c[1] == 0.)
        after_close = self.calls[close+1:]
        opened = next(i for i, c in enumerate(after_close) if c[0] == 'gripper' and c[1] == .08)
        goal = self.target['pose']['joints_rad']
        np.testing.assert_allclose(after_close[opened-1][1], goal, atol=1e-8)
        retreat_goal = np.asarray(self.plan['phases']['grasp']['position'][0])
        self.assertTrue(any(c[0] == 'move' and np.allclose(c[1], retreat_goal, atol=1e-8)
                            for c in after_close[:opened]))
        self.assertFalse(any(c[0] in ('connect', 'disconnect', 'disable', 'disable_gripper') for c in self.calls))
        self.assertTrue(self.driver.enabled)

    def park_target(self):
        return dict(version=1, arm=copy.deepcopy(self.target['pose']['arm']),
                    joints_rad=self.q0.tolist(), tray_yaw_deg=0.)

    def test_drop_and_collision_checked_return_share_the_same_session(self):
        with patch('capstone_mobile.arm_cli.check_path', return_value=dict(checked_samples=100)) as check:
            result = self.runner.run(self.plan, self.context,
                validate_plan(self.plan, self.context, stop_after='grasp'),
                drop_target=self.target, park_target=self.park_target())
        self.assertEqual([event['phase'] for event in result['events'] if 'phase' in event],
                         ['approach', 'grasp', 'retreat', 'drop', 'return'])
        self.assertTrue(result['return']['target_reached'])
        self.assertTrue(result['return']['gripper_opened'])
        self.assertGreaterEqual(check.call_count, 2)
        np.testing.assert_allclose(self.session.pose().joints, self.q0, atol=.003)
        self.assertFalse(any(call[0] in ('connect', 'disconnect', 'disable') for call in self.calls))

    def test_double_pick_speed_reaches_drop_and_park_without_changing_manual_default(self):
        from capstone_curobo.motion_settings import load_motion_settings, speed_scale_environment
        from capstone_mobile.arm_cli import joint_path_steps
        limits = NS(limit_records=[dict(max_velocity_rad_s=2.)]*6)
        path = [[0.]*6, [.2]*6]
        old = sum(dt for _, dt in joint_path_steps(limits, path, 2.))
        new = sum(dt for _, dt in joint_path_steps(limits, path, 4.))
        self.assertAlmostEqual(old, 2*new)
        with speed_scale_environment(4.), \
             patch('capstone_mobile.arm_cli.drop', return_value=dict(status='completed',
                 target_reached=True, gripper_opened=True)) as drop, \
             patch('capstone_mobile.arm_cli.park', return_value=dict(
                 target_reached=True, gripper_opened=True)) as park, \
             patch.object(self.driver, 'set_speed_percent', wraps=self.driver.set_speed_percent) as controller:
            self.runner.settings = load_motion_settings()
            self.runner.run(self.plan, self.context,
                validate_plan(self.plan, self.context, stop_after='grasp'),
                drop_target=self.target, park_target=self.park_target())
        controller.assert_any_call(40)
        self.assertEqual(drop.call_args.kwargs['speed_scale'], 4.)
        self.assertEqual(park.call_args.kwargs['speed_scale'], 4.)
        self.assertEqual(load_motion_settings().speed_scale, 2.)
        self.assertFalse(any(call[0] in ('connect', 'disconnect', 'disable') for call in self.calls))

    def test_return_collision_failure_records_error_without_another_motion(self):
        with patch('capstone_mobile.arm_cli.check_path', side_effect=ValueError('return collision')):
            with self.assertRaisesRegex(ValueError, 'return collision'):
                self.runner.run(self.plan, self.context,
                    validate_plan(self.plan, self.context, stop_after='grasp'),
                    drop_target=self.target, park_target=self.park_target())
        self.assertEqual(self.runner.events[-1]['phase'], 'return')
        self.assertEqual(self.runner.events[-1]['status'], 'failed')
        self.assertAlmostEqual(self.driver.grip, .08)
        self.assertTrue(self.driver.enabled)

    def test_post_drop_settling_rechecks_return_path_from_the_new_start(self):
        checked_starts = []
        def check(samples, grip, yaw, **kwargs):
            if len(samples) > 1:
                checked_starts.append(tuple(samples[0]))
                if len(checked_starts) == 1:
                    # A late 0.3-degree joint update while CAD is checking the
                    # already-released drop pose must invalidate that path.
                    self.driver.degrees[0] += .3
                    self.driver.emit()
            return dict(checked_samples=len(samples))
        with patch('capstone_mobile.arm_cli.check_path', side_effect=check):
            result = self.runner.run(self.plan, self.context,
                validate_plan(self.plan, self.context, stop_after='grasp'),
                drop_target=self.target, park_target=self.park_target())
        self.assertTrue(result['return']['target_reached'])
        self.assertEqual(len(checked_starts), 2)
        self.assertGreater(abs(checked_starts[1][0]-checked_starts[0][0]), .002)
        return_event = next(event for event in result['events'] if event.get('phase') == 'return')
        checks = return_event['start_checks']
        self.assertFalse(checks[0]['accepted'])
        self.assertTrue(checks[1]['accepted'])
        self.assertEqual(checks[0]['tolerance_rad'], .002)

    def test_continued_return_start_drift_stops_after_three_full_checks(self):
        checked_starts = []
        def check(samples, grip, yaw, **kwargs):
            if len(samples) > 1:
                checked_starts.append(tuple(samples[0]))
                self.driver.degrees[0] += .3
                self.driver.emit()
            return dict(checked_samples=len(samples))
        with patch('capstone_mobile.arm_cli.check_path', side_effect=check), \
             patch('capstone_mobile.arm_cli.follow_joint_path', wraps=follow_joint_path) as follow:
            with self.assertRaisesRegex(HardwareError, r'J1 changed.*3 check'):
                self.runner.run(self.plan, self.context,
                    validate_plan(self.plan, self.context, stop_after='grasp'),
                    drop_target=self.target, park_target=self.park_target())
        self.assertEqual(len(checked_starts), 3)
        checks = self.runner.events[-1]['start_checks']
        self.assertEqual(len(checks), 3)
        self.assertTrue(all(not check['accepted'] and check['tolerance_rad'] == .002 for check in checks))
        # Only the preceding drop move ran; no invalid return path was sent.
        follow.assert_called_once()

    def test_return_recheck_cannot_reuse_an_old_path_when_new_path_collides(self):
        checked = []
        def check(samples, grip, yaw, **kwargs):
            if len(samples) > 1:
                checked.append(tuple(samples[0]))
                if len(checked) == 1:
                    self.driver.degrees[0] += .3
                    self.driver.emit()
                else:
                    raise HardwareError('new return path collides')
            return dict(checked_samples=len(samples))
        with patch('capstone_mobile.arm_cli.check_path', side_effect=check):
            with self.assertRaisesRegex(HardwareError, 'new return path collides'):
                self.runner.run(self.plan, self.context,
                    validate_plan(self.plan, self.context, stop_after='grasp'),
                    drop_target=self.target, park_target=self.park_target())
        self.assertEqual(len(checked), 2)
        self.assertEqual(self.runner.events[-1]['status'], 'failed')
        self.assertEqual(len(self.runner.events[-1]['start_checks']), 1)
        self.assertFalse(self.runner.events[-1]['start_checks'][0]['accepted'])

    def test_torque_loss_during_return_check_is_not_retried_or_reenabled(self):
        checked = []
        def check(samples, grip, yaw, **kwargs):
            if len(samples) > 1:
                checked.append(tuple(samples[0]))
                self.driver.enabled = False
                self.driver.emit()
            return dict(checked_samples=len(samples))
        with patch('capstone_mobile.arm_cli.check_path', side_effect=check):
            with self.assertRaisesRegex(HardwareError, 'Torque state changed'):
                self.runner.run(self.plan, self.context,
                    validate_plan(self.plan, self.context, stop_after='grasp'),
                    drop_target=self.target, park_target=self.park_target())
        self.assertEqual(len(checked), 1)
        self.assertEqual(self.runner.events[-1]['status'], 'failed')
        self.assertFalse(self.driver.enabled)

    def test_wrong_return_controller_is_rejected_before_any_motion(self):
        target = self.park_target()
        target['arm']['adapter_serial'] = 'wrong-arm'
        with self.assertRaisesRegex(ValueError, 'Park pose belongs'):
            self.runner.run(self.plan, self.context,
                validate_plan(self.plan, self.context, stop_after='grasp'),
                drop_target=self.target, park_target=target)
        self.assertEqual(self.calls, [])

    def test_empty_grasp_stops_before_retreat_and_drop_without_reopening(self):
        self.driver.grasp_gap = 0.
        with self.assertRaisesRegex(ValueError, 'No object detected'):
            self.run_combined()
        self.assertFalse(any(e.get('phase') in ('retreat', 'drop') for e in self.runner.events))
        close = next(i for i, c in enumerate(self.calls) if c[0] == 'gripper' and c[1] == 0.)
        self.assertFalse(any(c[0] == 'gripper' for c in self.calls[close+1:]))
        self.assertTrue(self.driver.enabled)

    def test_held_object_can_settle_during_basket_transfer(self):
        original = self.driver.move_j
        changed = []
        def squeeze(joints):
            original(joints)
            if not changed and any(e.get('phase') == 'drop' for e in self.runner.events):
                self.driver.grip -= .004
                self.driver.emit()
                changed.append(True)
        self.driver.move_j = squeeze
        result = self.run_combined()
        self.assertTrue(changed)
        self.assertEqual(result['status'], 'completed')
        self.assertTrue(result['drop']['target_reached'])
        self.assertTrue(result['drop']['gripper_opened'])
        close = next(i for i, c in enumerate(self.calls) if c[0] == 'gripper' and c[1] == 0.)
        self.assertEqual([c for c in self.calls[close+1:] if c[0] == 'gripper'], [('gripper', .08, 1.)])

    def test_retreat_failure_holds_without_starting_drop(self):
        original = self.runner.stream_phase
        def stream(name, *args):
            if name == 'retreat':
                raise TimeoutError('test retreat failure')
            return original(name, *args)
        with patch.object(self.runner, 'stream_phase', side_effect=stream), \
             patch('capstone_mobile.arm_cli.drop') as release:
            with self.assertRaisesRegex(TimeoutError, 'retreat failure'):
                self.run_combined()
        release.assert_not_called()
        self.assertEqual(self.calls[-1][0], 'move')
        self.assertAlmostEqual(self.driver.grip, .02)

    def test_pinned_pose_is_used_even_if_source_file_is_changed(self):
        changed = copy.deepcopy(self.target['pose'])
        changed['joints_rad'][0] -= .4
        self.pose_file.write_text(json.dumps(changed))
        result = self.run_combined()
        np.testing.assert_allclose(np.radians(result['drop']['reached_deg']),
                                   self.target['pose']['joints_rad'], atol=2e-5)

    def test_drop_motion_failure_holds_the_object_and_records_failed_phase(self):
        with patch('capstone_mobile.arm_cli.follow_joint_path', side_effect=TimeoutError('test drop failure')):
            with self.assertRaisesRegex(TimeoutError, 'drop failure'):
                self.run_combined()
        close = next(i for i, c in enumerate(self.calls) if c[0] == 'gripper' and c[1] == 0.)
        self.assertFalse(any(c[0] == 'gripper' for c in self.calls[close+1:]))
        self.assertEqual(self.runner.events[-1]['phase'], 'drop')
        self.assertEqual(self.runner.events[-1]['status'], 'failed')
        self.assertAlmostEqual(self.driver.grip, .02)
        self.assertTrue(self.driver.enabled)

    def test_wrong_controller_is_blocked_before_enabling_or_grasping(self):
        self.target['pose']['arm']['adapter_serial'] = 'another-arm'
        with self.assertRaisesRegex(ValueError, 'different controller'):
            self.run_combined()
        self.assertEqual(self.calls, [])


if __name__ == '__main__':
    unittest.main()
