import copy
import unittest
from unittest.mock import patch
import numpy as np
from capstone_curobo.execution import validate_plan, readiness, PiperExecutor, JOINTS
from types import SimpleNamespace


class Clock:
    def __init__(self, oversleep=0.): self.t = 0.; self.oversleep = oversleep
    def __call__(self): return self.t
    def sleep(self, seconds): self.t += seconds+self.oversleep


class TrackingSession:
    def __init__(self, clock, *, frozen=False, offsets=None, closed_gap=.02):
        self.clock = clock
        self.frozen = frozen
        self.joints = -np.asarray(offsets if offsets is not None else np.zeros(6))
        self.gripper_m = .08
        self.closed_gap = closed_gap
        self.commands = []
    def pose(self, **kwargs):
        return SimpleNamespace(joints=self.joints.tolist(), gripper_m=self.gripper_m,
                               enabled=[True]*6, gripper_enabled=True)
    def command(self, joints, grip, force, *, move_gripper=True):
        self.commands.append((self.clock(), np.array(joints), move_gripper))
        if not self.frozen: self.joints = np.array(joints)
        if move_gripper: self.gripper_m = self.closed_gap if grip == 0 else grip


class ExecutionTests(unittest.TestCase):
    def fixture(self):
        context = {'config_sha256': 'model', 'handeye_sha256': 'eye'}
        phase = dict(joint_names=JOINTS, dt_s=.1, time_s=[0., .1, .2],
                     position=[[0.]*6, [.001]*6, [.002]*6])
        plan = dict(model_sha256='model', physical_model=context,
                    phases={'approach': phase}, observation={})
        return plan, context

    def test_dense_plan_and_nonfinite_rejection(self):
        p, c = self.fixture()
        self.assertEqual(len(validate_plan(p, c)), 1)
        p['phases']['approach']['position'][1][0] = float('nan')
        with self.assertRaises(ValueError):
            validate_plan(p, c)

    def test_stream_retains_original_waypoints_and_settles_once_per_phase(self):
        clock = Clock(); session = TrackingSession(clock)
        runner = PiperExecutor(session, clock=clock, sleep=clock.sleep)
        q = np.zeros((21, 6)); q[:, 0] = np.linspace(0., .1, 21)
        with patch.object(runner, 'settle', wraps=runner.settle) as settled:
            runner.stream_phase('approach', q, .025, np.zeros(6))
        settled.assert_called_once()
        self.assertLess(clock(), .6)
        self.assertEqual(len(session.commands), 60)
        np.testing.assert_allclose(np.stack([x[1] for x in session.commands])[2::3], q[1:], atol=1e-12)
        self.assertAlmostEqual(session.commands[-1][0], .5)
        self.assertTrue(all(not x[2] for x in session.commands))

    def test_shared_velocity_policy_applies_the_selected_multiplier(self):
        from capstone_curobo.motion_settings import speed_scale_environment
        for scale in (1., 2.):
            with self.subTest(scale=scale), speed_scale_environment(scale):
                p, c = self.fixture()
                phase = p['phases']['approach']
                phase['dt_s'] = .05/scale; phase['time_s'] = [0., .05/scale, .1/scale]
                phase['position'] = [[0.]*6, [.01]*6, [.02]*6]
                validate_plan(p, c)
                phase['position'][1][0] = .0101
                with self.assertRaisesRegex(ValueError, 'configured velocity limit'):
                    validate_plan(p, c)

    def test_stream_time_does_not_grow_with_per_point_settle_waits(self):
        elapsed = []
        for count in (6, 21):
            clock = Clock(); session = TrackingSession(clock)
            runner = PiperExecutor(session, clock=clock, sleep=clock.sleep)
            q = np.zeros((count, 6)); q[:, 0] = np.linspace(0., .1, count)
            runner.stream_phase('approach', q, .5/(count-1), np.zeros(6))
            elapsed.append(clock())
        self.assertAlmostEqual(elapsed[0], elapsed[1])

    def test_scheduler_jitter_never_replays_overdue_targets_as_a_burst(self):
        class JitterClock(Clock):
            first = True
            def sleep(self, seconds):
                self.t += seconds
                if self.first:
                    self.t += .02; self.first = False
        clock = JitterClock(); session = TrackingSession(clock)
        runner = PiperExecutor(session, clock=clock, sleep=clock.sleep)
        q = np.zeros((5, 6)); q[:, 0] = np.linspace(0., .02, 5)
        runner.stream_phase('approach', q, .025, np.zeros(6))
        intervals = np.diff([t for t, _, _ in session.commands])
        self.assertTrue(np.all(intervals >= .025/3-1e-9))
        np.testing.assert_allclose(np.stack([p for _, p, _ in session.commands])[2::3], q[1:])

    def test_stream_preserves_encoder_offsets(self):
        off = np.array([.03, -.02, 0, 0, 0, 0])
        clock = Clock(); session = TrackingSession(clock, offsets=off)
        runner = PiperExecutor(session, clock=clock, sleep=clock.sleep)
        q = np.zeros((3, 6)); q[:, 0] = [0., .005, .01]
        runner.stream_phase('approach', q, .05, off)
        np.testing.assert_allclose(session.joints+off, q[-1])

    def test_stream_detects_tracking_error_and_command_deadline_overrun(self):
        for clock, frozen, expected in [(Clock(), True, ValueError), (Clock(.1), False, TimeoutError)]:
            session = TrackingSession(clock, frozen=frozen)
            runner = PiperExecutor(session, clock=clock, sleep=clock.sleep)
            q = np.zeros((41, 6)); q[:, 0] = np.linspace(0., .2, 41)
            with self.assertRaises(expected): runner.stream_phase('approach', q, .025, np.zeros(6))
            self.assertLess(runner.events[-1]['commands_sent'], 120)

    def test_tracking_failure_records_joint_and_encoder_values_without_relaxing_limit(self):
        off = np.array([.02, -.03, .04, 0., 0., 0.])
        clock = Clock()
        session = TrackingSession(clock, frozen=True, offsets=off)
        runner = PiperExecutor(session, clock=clock, sleep=clock.sleep)
        q = np.zeros((41, 6)); q[:, 2] = np.linspace(0., -.12, 41)
        with self.assertRaisesRegex(ValueError, 'phase=grasp, joint=joint3'):
            runner.stream_phase('grasp', q, .025, off)
        failure = runner.events[-1]['tracking_failure']
        self.assertEqual(failure['joint'], 'joint3')
        self.assertEqual(failure['limit_rad'], .075)
        self.assertGreater(failure['error_rad'], .075)
        np.testing.assert_allclose(failure['measured_encoder_rad'], -off)
        np.testing.assert_allclose(np.asarray(failure['measured_encoder_rad'])-failure['target_encoder_rad'],
                                   failure['signed_error_rad'])
        np.testing.assert_allclose(failure['last_command_encoder_rad'], session.commands[-1][1])
        self.assertGreater(failure['signed_error_rad'][2], 0.)
        self.assertTrue(all(not move_gripper for _, _, move_gripper in session.commands))

    def test_stream_failure_in_run_holds_the_current_pose(self):
        from unittest.mock import MagicMock
        clock = Clock(.1); session = TrackingSession(clock)
        session.preflight = session.pose
        session.validate_pose = lambda *args: None
        session.limit_records = [dict(max_velocity_rad_s=1., max_acceleration_rad_s2=2.) for _ in range(6)]
        session.driver = SimpleNamespace(set_speed_percent=MagicMock(), set_motion_mode=MagicMock(),
            enable=MagicMock(), fk=lambda q: np.zeros(6), OPTIONS=SimpleNamespace(MOTION_MODE=SimpleNamespace(J=1)))
        p, c = self.fixture(); c['aperture_m'] = .08; p['observation'] = dict(q_capture=[0.]*6)
        model = SimpleNamespace(fk=lambda q: np.eye(4))
        module = SimpleNamespace(PiperModel=lambda p: model, pose=lambda *a: np.eye(4), pose_error=lambda *a: (0., 0.))
        runner = PiperExecutor(session, clock=clock, sleep=clock.sleep)
        with patch.dict('sys.modules', {'capstone_grasp.geometry': module}), patch('capstone_curobo.execution.readiness', return_value=[]):
            with self.assertRaises(TimeoutError): runner.run(p, c, validate_plan(p, c))
        session.driver.set_speed_percent.assert_called_once_with(20)
        self.assertTrue(runner.armed)
        self.assertFalse(session.commands[-1][2])
        np.testing.assert_array_equal(session.commands[-1][1], session.joints)

    def test_timed_run_reaches_grasp_before_closing_and_finishes_without_lift(self):
        from unittest.mock import MagicMock
        clock = Clock(); session = TrackingSession(clock)
        session.preflight = session.pose
        session.validate_pose = lambda *args: None
        session.limit_records = [dict(max_velocity_rad_s=1., max_acceleration_rad_s2=2.) for _ in range(6)]
        session.driver = SimpleNamespace(set_speed_percent=MagicMock(), set_motion_mode=MagicMock(),
            enable=MagicMock(), fk=lambda q: np.zeros(6), OPTIONS=SimpleNamespace(MOTION_MODE=SimpleNamespace(J=1)))
        p, c = self.fixture(); c['aperture_m'] = .08; p['observation'] = dict(q_capture=[0.]*6)
        p['phases']['grasp'] = copy.deepcopy(p['phases']['approach'])
        p['phases']['grasp']['position'] = (np.asarray(p['phases']['grasp']['position'])+.002).tolist()
        model = SimpleNamespace(fk=lambda q: np.eye(4))
        module = SimpleNamespace(PiperModel=lambda p: model, pose=lambda *a: np.eye(4), pose_error=lambda *a: (0., 0.))
        runner = PiperExecutor(session, clock=clock, sleep=clock.sleep)
        with patch.dict('sys.modules', {'capstone_grasp.geometry': module}), patch('capstone_curobo.execution.readiness', return_value=[]):
            result = runner.run(p, c, validate_plan(p, c, stop_after='grasp'))
        self.assertEqual(result['status'], 'completed')
        self.assertEqual([e['phase'] for e in result['events'] if 'phase' in e], ['approach', 'grasp'])
        close_command = [q for _, q, move in session.commands if move][-1]
        np.testing.assert_allclose(close_command, [.004]*6)
        self.assertEqual(session.gripper_m, .02)

    def test_live_limits_retime_old_capture_before_any_motion_without_changing_input(self):
        from unittest.mock import MagicMock
        from capstone_curobo.firmware_timing import check_firmware_timing
        from test_firmware_timing import sharp_phase, limits
        clock = Clock(); session = TrackingSession(clock)
        session.preflight = session.pose
        session.validate_pose = lambda *args: None
        session.limit_records = limits()
        session.driver = SimpleNamespace(set_speed_percent=MagicMock(), set_motion_mode=MagicMock(),
            enable=MagicMock(), fk=lambda q: np.zeros(6), OPTIONS=SimpleNamespace(MOTION_MODE=SimpleNamespace(J=1)))
        plan, context = self.fixture()
        context['aperture_m'] = .08
        plan['observation'] = dict(q_capture=[0.]*6)  # Older capture has no firmware limit metadata.
        plan['phases']['approach'] = sharp_phase()
        original = copy.deepcopy(plan)
        phases = validate_plan(plan, context)
        model = SimpleNamespace(fk=lambda q: np.eye(4))
        module = SimpleNamespace(PiperModel=lambda p: model, pose=lambda *a: np.eye(4), pose_error=lambda *a: (0., 0.))
        runner = PiperExecutor(session, clock=clock, sleep=clock.sleep)
        original_stream = runner.stream_phase
        def stream(name, samples, dt, offsets):
            check_firmware_timing(runner.effective_plan['phases'], session.limit_records)
            self.assertGreater(dt, phases[0][2])
            original_stream(name, samples, dt, offsets)
        with patch.dict('sys.modules', {'capstone_grasp.geometry': module}), \
             patch('capstone_curobo.execution.readiness', return_value=[]), \
             patch.object(runner, 'stream_phase', side_effect=stream):
            result = runner.run(plan, context, phases)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(plan, original)
        self.assertEqual(runner.effective_plan['phases']['approach']['position'],
                         original['phases']['approach']['position'])
        self.assertGreater(result['firmware_timing']['phases']['approach']['time_scale'], 1.)
        np.testing.assert_allclose(session.joints, original['phases']['approach']['position'][-1])

    def test_fully_closed_gripper_is_allowed_while_insufficient_closing_is_rejected(self):
        from unittest.mock import MagicMock
        model = SimpleNamespace(fk=lambda q: np.eye(4))
        module = SimpleNamespace(PiperModel=lambda p: model, pose=lambda *a: np.eye(4), pose_error=lambda *a: (0., 0.))
        for gap, accepted in ((0., True), (.001, True), (.002, True), (.02, True),
                              (.0779, True), (.078, False), (.08, False)):
            with self.subTest(gap=gap):
                clock = Clock(); session = TrackingSession(clock, closed_gap=gap)
                session.preflight = session.pose
                session.validate_pose = lambda *args: None
                session.limit_records = [dict(max_velocity_rad_s=1., max_acceleration_rad_s2=2.) for _ in range(6)]
                session.driver = SimpleNamespace(set_speed_percent=MagicMock(), set_motion_mode=MagicMock(),
                    enable=MagicMock(), fk=lambda q: np.zeros(6), OPTIONS=SimpleNamespace(MOTION_MODE=SimpleNamespace(J=1)))
                p, c = self.fixture(); c['aperture_m'] = .08; p['observation'] = dict(q_capture=[0.]*6)
                p['phases']['grasp'] = copy.deepcopy(p['phases']['approach'])
                p['phases']['grasp']['position'] = (np.asarray(p['phases']['grasp']['position'])+.002).tolist()
                runner = PiperExecutor(session, clock=clock, sleep=clock.sleep)
                phases = validate_plan(p, c, stop_after='grasp')
                with patch.dict('sys.modules', {'capstone_grasp.geometry': module}), \
                     patch('capstone_curobo.execution.readiness', return_value=[]):
                    if accepted:
                        result = runner.run(p, c, phases)
                        self.assertEqual(result['status'], 'completed')
                        self.assertIn({'measured_grip_gap_m': gap}, result['events'])
                    else:
                        with self.assertRaisesRegex(ValueError, 'No object detected by gripper gap'):
                            runner.run(p, c, phases)

    def test_explicit_open_mesh_policy_replaces_legacy_closing_gate(self):
        from capstone_curobo.gripper_collision import POLICY
        p, c = self.fixture()
        p.update(gripper_collision_policy=POLICY, gripper_collision_checked=True,
                 gripper_collision_check=dict(policy=POLICY, ok=True, reasons=[], model_sha256='model'),
                 closing_sweep_collision_checked=False)
        self.assertFalse(any('gripper' in s for s in readiness(p, c, 'grasp', now=100.)))
        self.assertTrue(any('held-object' in s for s in readiness(p, c, 'lift', now=100.)))
        p['gripper_collision_check'].update(ok=False, reasons=['scene collision'])
        self.assertTrue(any('gripper collision check failed: scene collision' in s for s in readiness(p, c, 'grasp', now=100.)))
        p['gripper_collision_check'].update(ok=True, model_sha256='old')
        self.assertTrue(any('gripper collision check failed' in s for s in readiness(p, c, 'approach', now=100.)))
        p['gripper_collision_check'] = {}
        self.assertTrue(any('unknown gripper collision policy' in s for s in readiness(p, c, 'grasp', now=100.)))

    def test_model_and_joint_order_rejection(self):
        p, c = self.fixture()
        p['model_sha256'] = 'old'
        with self.assertRaises(ValueError):
            validate_plan(p, c)

    def test_different_grasp_and_collision_object_clouds_block_execution(self):
        from capstone_curobo.gripper_collision import POLICY
        p, c = self.fixture()
        p.update(gripper_collision_policy=POLICY, gripper_collision_checked=True,
                 object_cloud=dict(points_sha256='generation'),
                 gripper_collision_check=dict(policy=POLICY, ok=True, model_sha256='model',
                                              target_points_sha256='different'))
        self.assertTrue(any('differs from the grasp-generation object cloud' in s for s in readiness(p, c, 'grasp', now=100.)))
        p['gripper_collision_check']['target_points_sha256'] = 'generation'
        self.assertFalse(any('object cloud' in s for s in readiness(p, c, 'grasp', now=100.)))

    def test_execution_limits_checked_before_hardware(self):
        p, c = self.fixture()
        c['execution_joint_limits_rad'] = [[-.1, .1]]*6
        validate_plan(p, c)
        p['phases']['approach']['position'][0][5] = .11
        with self.assertRaisesRegex(ValueError, 'execution joint limits'):
            validate_plan(p, c)
        p['model_sha256'] = 'model'
        p['phases']['approach']['joint_names'] = JOINTS[::-1]
        with self.assertRaises(ValueError):
            validate_plan(p, c)

    def test_missing_calibration_and_object_checks_block_motion(self):
        p, c = self.fixture()
        reasons = readiness(p, c, 'lift', now=100.)
        self.assertTrue(any('handeye_verified' in s for s in reasons))
        self.assertTrue(any('closing sweep' in s for s in reasons))
        self.assertTrue(any('held-object' in s for s in reasons))

    def test_closing_result_controls_grasp_but_not_approach_or_held_object_gate(self):
        p, c = self.fixture()
        p['closing_sweep_collision_checked'] = False
        p['closing_sweep'] = dict(ok=False, reasons=['gripper_link1: 1 observed obstacle points near sweep'])
        reasons = readiness(p, c, 'grasp', now=100.)
        self.assertTrue(any('closing sweep check failed' in s and 'gripper_link1' in s for s in reasons))
        self.assertFalse(any('closing sweep' in s for s in readiness(p, c, 'approach', now=100.)))
        p['closing_sweep_collision_checked'] = True
        p['closing_sweep'] = dict(ok=True, reasons=[])
        self.assertFalse(any('closing sweep' in s for s in readiness(p, c, 'grasp', now=100.)))
        self.assertTrue(any('held-object' in s for s in readiness(p, c, 'lift', now=100.)))

    def test_start_mismatch_sends_no_commands(self):
        from types import SimpleNamespace
        p, c = self.fixture()
        class Session:
            def preflight(self):
                return SimpleNamespace(joints=[1.]*6)
            def command(self, *args, **kwargs):
                raise AssertionError('Must not send a command')
        runner = PiperExecutor(Session())
        with self.assertRaisesRegex(ValueError, 'planned start'):
            runner.run(p, c, validate_plan(p, c))
        self.assertFalse(runner.armed)


    def test_start_check_converts_encoder_to_model_joints(self):
        from types import SimpleNamespace
        p, c = self.fixture()
        off = [0., 0., .1, 0., 0., -.03]
        p['observation'] = {'q_capture': [0.]*6}
        class Session:
            def preflight(self):
                # Encoder reads q_model - offset at the planned start.
                return SimpleNamespace(joints=[-v for v in off], gripper_m=0.)
            def command(self, *args, **kwargs):
                raise AssertionError('Must not send a command')
        c_off = dict(c, joint_offsets_rad=off, aperture_m=.08)
        runner = PiperExecutor(Session())
        # Offset applied: start check passes, then the gripper check stops it.
        with self.assertRaisesRegex(ValueError, 'gripper'):
            runner.run(p, c_off, validate_plan(p, c))
        # Without the offset the same encoder reading is a start mismatch.
        with self.assertRaisesRegex(ValueError, 'planned start'):
            runner.run(p, dict(c, aperture_m=.08), validate_plan(p, c))
        self.assertFalse(runner.armed)

    def test_gripper_opening_tolerance_is_twenty_mm_before_any_motion(self):
        from types import SimpleNamespace
        class OpeningAccepted(Exception):
            pass
        p, c = self.fixture()
        p['observation'] = {'q_capture': [0.]*6}
        c = dict(c, aperture_m=.08)
        p['physical_model'] = c
        phases = validate_plan(p, c)
        for width, accepted in ((.08, True), (.07, True), (.06, True),
                                (.0599, False), (.05453, False), (0., False)):
            with self.subTest(width=width):
                class Session:
                    limit_records = [dict(max_velocity_rad_s=1., max_acceleration_rad_s2=2.) for _ in range(6)]
                    def preflight(self):
                        return SimpleNamespace(joints=[0.]*6, gripper_m=width)
                    def validate_pose(self, *args):
                        raise OpeningAccepted
                    def command(self, *args, **kwargs):
                        raise AssertionError('Must not send hardware commands')
                runner = PiperExecutor(Session())
                if accepted:
                    with self.assertRaises(OpeningAccepted):
                        runner.run(p, c, phases)
                else:
                    with self.assertRaisesRegex(ValueError, r'plan requires 80.00 \+/- 20.00 mm'):
                        runner.run(p, c, phases)
                self.assertFalse(runner.armed)

    def test_offset_mismatch_blocks_readiness(self):
        p, c = self.fixture()
        c = dict(c, joint_offsets_rad=[0., 0., .1, 0., 0., 0.])
        p['observation'] = {'joint_offsets_rad': [0.]*6}
        self.assertTrue(any('joint offsets' in s for s in readiness(p, c, 'approach', now=1.)))
        p['observation'] = {'joint_offsets_rad': [0., 0., .1, 0., 0., 0.]}
        self.assertFalse(any('joint offsets' in s for s in readiness(p, c, 'approach', now=1.)))

    def test_max_age_option(self):
        p, c = self.fixture()
        p['observation'] = {'host_monotonic_s': 100.}
        old = lambda r: any('old; limit' in s for s in r)
        self.assertTrue(old(readiness(p, c, 'approach', now=200.)))
        self.assertFalse(old(readiness(p, c, 'approach', now=200., max_age=600.)))
        self.assertTrue(any('max_age' in s for s in readiness(p, c, 'approach', now=200., max_age=0.)))

    def test_without_gripper_is_approach_only_and_needs_gap(self):
        from types import SimpleNamespace
        from capstone_curobo.execution import check_without_gripper
        check_without_gripper('approach', 80., .08)
        check_without_gripper('approach', 0., .08)
        for stop, gap in (('grasp', 80.), ('lift', 80.), ('approach', 90.), ('approach', None), ('approach', -1.)):
            with self.assertRaises(ValueError):
                check_without_gripper(stop, gap, .08)
        p, c0 = self.fixture(); c = dict(c0, aperture_m=.08)
        p['observation'] = {'q_capture': [0.]*6}
        class Session:
            gripper_required = False
            def preflight(self):
                return SimpleNamespace(joints=[1.]*6, gripper_m=0.)
            def command(self, *args, **kwargs):
                raise AssertionError('Must not send a command')
        runner = PiperExecutor(Session())
        # Arm-only session is refused unless the approach-only option is given.
        with self.assertRaisesRegex(ValueError, 'needs the gripper'):
            runner.run(p, c, validate_plan(p, c0))
        # With the option, gripper checks are skipped and the next check runs.
        with self.assertRaisesRegex(ValueError, 'planned start'):
            runner.run(p, c, validate_plan(p, c0), finger_gap_mm=78.)
        self.assertFalse(runner.armed)

    def test_settle_accepts_small_static_offset_but_not_large(self):
        from types import SimpleNamespace
        class Clock:
            t = 0.
            def __call__(self): return self.t
            def sleep(self, d): self.t += d
        for reading, ok in (([.005]+[0.]*5, True), ([.02]+[0.]*5, True),
                            ([.075]*6, True), ([.0751]+[0.]*5, False)):
            clock = Clock()
            session = SimpleNamespace(pose=lambda require_enabled=True, r=reading: SimpleNamespace(joints=r))
            runner = PiperExecutor(session, clock=clock, sleep=clock.sleep)
            if ok:
                runner.settle(np.zeros(6), timeout=2.)
            else:
                with self.assertRaisesRegex(ValueError, '0.075 rad'):
                    runner.settle(np.zeros(6), timeout=2.)

    def test_start_and_capture_checks_accept_075_rad_for_each_joint(self):
        for source in ('current', 'capture'):
            for joint in range(6):
                for delta, accepted in ((.075, True), (.0751, False)):
                    with self.subTest(source=source,joint=joint,delta=delta):
                        p,c = self.fixture(); c = dict(c,aperture_m=.08)
                        p['physical_model'] = c
                        current = [0.]*6; captured = [0.]*6
                        (current if source == 'current' else captured)[joint] = delta
                        p['observation'] = dict(q_capture=captured)
                        session = SimpleNamespace(preflight=lambda:SimpleNamespace(joints=current,gripper_m=0.))
                        runner = PiperExecutor(session)
                        expected = 'gripper' if accepted else 'planned start' if source == 'current' else 'capture-time joints'
                        with self.assertRaisesRegex(ValueError,expected):
                            runner.run(p,c,validate_plan(p,c))
                        self.assertFalse(runner.armed)

    def test_joint_offset_validation(self):
        from capstone_curobo.physical import joint_offsets
        self.assertEqual(joint_offsets({}).tolist(), [0.]*6)
        for bad in ([0.]*5, [0., 0., .5, 0., 0., 0.], [float('nan')]*6):
            with self.assertRaises(ValueError):
                joint_offsets({'joint_offsets': {'offsets_rad': bad}})

    def test_urdf_sdk_check_uses_model_angles_and_validates_encoder_commands(self):
        from pathlib import Path
        from types import SimpleNamespace
        import sys
        from scipy.spatial.transform import Rotation
        from capstone_curobo.calibration import load_handeye, flange_model
        root = Path(__file__).resolve().parents[1]
        handeye = root/'calibration/handeye_floorfit_20261125.json'
        if not handeye.is_file():
            self.skipTest('URDF calibration unavailable')
        old = root.parent/'rgbd_capture'
        sys.path.insert(0, str(old/'src'))
        h = load_handeye(handeye)
        off = np.deg2rad(h['urdf_joint_offset_deg'])
        encoder = np.array([.1, .4, -.5, .1, .3, -.2])
        q = encoder+off
        model = flange_model(h, old/'models/piper_mdh.json')
        model.limits += off[:, None]
        expected = model.fk(q)
        sdk_pose = np.r_[expected[:3, 3], Rotation.from_matrix(expected[:3, :3]).as_euler('xyz')].tolist()
        context = dict(h, joint_offsets_rad=off.tolist(), aperture_m=.08)
        observation = dict(q_capture=q.tolist())
        context['config_sha256'] = 'model'
        plan = dict(observation=observation, model_sha256='model', physical_model=context,
                    phases=dict(approach=dict(joint_names=JOINTS, position=np.stack([q,q]).tolist(),
                                             dt_s=.1, time_s=[0.,.1])))
        validated_commands = []

        class Session:
            driver = SimpleNamespace(fk=lambda values: sdk_pose)
            limit_records = [dict(max_velocity_rad_s=1., max_acceleration_rad_s2=2.) for _ in range(6)]
            def preflight(self):
                return SimpleNamespace(joints=encoder.tolist(), gripper_m=.08)
            def validate_pose(self, values, aperture):
                np.testing.assert_allclose(values, encoder, atol=1e-12)
                validated_commands.append(values)
            def command(self, *args, **kwargs):
                raise AssertionError('Must not send hardware commands')

        runner = PiperExecutor(Session())
        phases = [('approach', np.stack([q, q]), .1)]
        with patch('capstone_curobo.execution.readiness', return_value=['test stop before arming']):
            with self.assertRaisesRegex(ValueError, 'test stop before arming'):
                runner.run(plan, context, phases)
        self.assertEqual(len(validated_commands), 2)
        self.assertFalse(runner.armed)


if __name__ == '__main__':
    unittest.main()
