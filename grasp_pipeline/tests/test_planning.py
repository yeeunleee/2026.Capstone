import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import numpy as np
from capstone_curobo.planning import retime, check_start_margin, MotionPlanner, GraspPlanningError, summarize_ik
from capstone_curobo.motion_settings import speed_scale_environment


def phase(q, dt):
    q = np.asarray(q, dtype=float)
    v = np.gradient(q, dt, axis=0)
    return {'position': q.tolist(), 'dt_s': dt, 'time_s': (np.arange(len(q))*dt).tolist(),
            'velocity': v.tolist(), 'acceleration': np.gradient(v, dt, axis=0).tolist()}


class Tensor:
    """Small CPU tensor double for the CUDA-free adapter tests."""
    def __init__(self, value): self.value = np.asarray(value)
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.value
    def reshape(self, *shape): return Tensor(self.value.reshape(*shape))
    def repeat(self, *shape): return Tensor(np.tile(self.value, shape))
    def __getitem__(self, key): return Tensor(self.value[key])
    def unsqueeze(self, axis): return Tensor(np.expand_dims(self.value, axis))


class PlanningTests(unittest.TestCase):
    def test_target_map_update_preserves_the_fixed_floor(self):
        planner = self.planner_fixture()
        floor, grid = object(), object()
        planner.cuboids = [floor]
        with patch.dict('sys.modules', {'curobo.scene': SimpleNamespace(Scene=lambda **kw: SimpleNamespace(**kw))}):
            planner.update_grid(grid)
        self.assertEqual(planner.scene.voxel, [grid])
        self.assertEqual(planner.scene.cuboid, [floor])
        planner.backend.update_world.assert_called_once_with(planner.scene)

    def test_retime_keeps_path_and_caps_velocity(self):
        q = np.linspace(0, .2, 21)[:, None] * np.ones((1, 6))
        phases = {'approach': phase(q, .025), 'grasp': phase(q[::-1], .025)}
        before = [p['position'] for p in phases.values()]
        s = retime(phases, .1)
        self.assertAlmostEqual(s, (.01/.025)/.1)
        for p, original in zip(phases.values(), before):
            self.assertEqual(p['position'], original)
            step = np.max(np.abs(np.diff(p['position'], axis=0)))
            self.assertLessEqual(step/p['dt_s'], .1 + 1e-9)
            self.assertAlmostEqual(p['time_s'][-1], (len(original)-1)*p['dt_s'])

    def test_retime_never_speeds_up(self):
        q = np.linspace(0, .01, 11)[:, None] * np.ones((1, 6))
        phases = {'approach': phase(q, .1)}
        self.assertEqual(retime(phases, .1), 1.)
        self.assertEqual(phases['approach']['dt_s'], .1)

    def test_new_plan_records_shared_speed_policy_without_the_old_half_speed_cap(self):
        planner = self.planner_fixture()
        q = np.zeros((21, 6)); q[:, 0] = np.linspace(0., .095, 21)
        phases = dict(approach=phase(q, .025))
        plan = planner._record_grasp_plan(phases, 0, np.eye(4), 'z', 1., 1, .08, 'approach')
        self.assertEqual(plan['time_scale'], 1.)
        self.assertEqual(plan['execution_max_velocity_rad_s'], .4)
        self.assertEqual(plan['motion_settings']['controller_speed_percent'], 20)

    def test_shared_multiplier_shortens_a_velocity_limited_plan_without_changing_path(self):
        planner = self.planner_fixture()
        q = np.zeros((21, 6)); q[:, 0] = np.linspace(0., .2, 21)
        plans = []
        for scale in (1., 2.):
            with speed_scale_environment(scale):
                plans.append(planner._record_grasp_plan(
                    dict(approach=phase(q, .01)), 0, np.eye(4), 'z', 1., 1, .08, 'approach'))
        slow, fast = (p['phases']['approach'] for p in plans)
        self.assertEqual(slow['position'], fast['position'])
        self.assertAlmostEqual(slow['time_s'][-1], 2*fast['time_s'][-1])
        self.assertEqual(plans[1]['motion_settings']['speed_scale'], 2.)

    def test_start_margin(self):
        limits = np.array([[-1., 1.]]*6)
        check_start_margin([0.]*6, limits)
        with self.assertRaisesRegex(ValueError, 'joint3'):
            check_start_margin([0., 0., .99, 0., 0., 0.], limits)

    def test_pick_scale_four_halves_all_phase_times_without_changing_waypoints(self):
        planner = self.planner_fixture()
        q = np.zeros((21, 6), np.float32)
        q[:, 0] = np.linspace(0., .05, 21)
        plans = []
        for scale in (2., 4.):
            with speed_scale_environment(scale):
                plans.append(planner._record_grasp_plan(
                    dict(approach=phase(q, .025), grasp=phase(q[::-1], .025)),
                    0, np.eye(4), 'z', 1., 1, .08, 'grasp'))
        for name in ('approach', 'grasp'):
            before, after = (plan['phases'][name] for plan in plans)
            self.assertEqual(before['position'], after['position'])
            self.assertAlmostEqual(before['time_s'][-1], 2*after['time_s'][-1])
            np.testing.assert_allclose(after['velocity'], np.asarray(before['velocity'])*2)
        self.assertEqual(plans[1]['trajectory_speedup'], 2.)

    def test_pick_target_speed_is_fitted_to_captured_acceleration_limits_during_planning(self):
        from test_firmware_timing import sharp_phase, limits
        from capstone_curobo.firmware_timing import check_firmware_timing
        planner = self.planner_fixture()
        source = sharp_phase()
        with speed_scale_environment(4.):
            plan = planner._record_grasp_plan(dict(approach=source),
                0, np.eye(4), 'z', 1., 1, .08, 'approach', firmware_limits=limits())
        self.assertEqual(plan['phases']['approach']['position'], sharp_phase()['position'])
        self.assertTrue(plan['firmware_timing']['available'])
        self.assertEqual(plan['trajectory_speedup'], 2.)
        self.assertLess(plan['phase_speedup']['approach'], 2.)
        self.assertGreater(plan['phases']['approach']['dt_s'], .012/2.)
        check_firmware_timing(plan['phases'], limits())

    def test_cached_plan_validation_checks_dense_path_in_shared_current_world(self):
        planner = self.planner_fixture()
        planner.robot_config = 'robot.yml'
        planner.model_sha256 = 'model'
        planner.physical = {}
        checker = MagicMock()
        checker.collision_constraint = object()
        checker.kinematics.joint_names = [f'joint{i}' for i in range(1, 7)]
        checker.validate_trajectory.return_value = np.ones((1, 128), bool)
        cfg = MagicMock()
        ctor = MagicMock(return_value=checker)
        torch = SimpleNamespace(inference_mode=nullcontext, float32=np.float32,
                                as_tensor=lambda value, **kwargs: Tensor(value))
        p = phase(np.linspace(0., .02, 3)[:, None]*np.ones((1, 6)), .05)
        p['joint_names'] = list(checker.kinematics.joint_names)
        from capstone_curobo.motion_settings import load_motion_settings
        plan = dict(model_sha256='model', physical_model={}, motion_settings=load_motion_settings().record(),
                    phases=dict(approach=p), planned_stop_after='approach')
        with patch.dict('sys.modules', {'torch': torch, 'curobo.collision_checking':
                SimpleNamespace(RobotCollisionChecker=ctor, RobotCollisionCheckerCfg=cfg)}):
            result = planner.validate_saved_plan(plan)
            self.assertTrue(result['ok'])
            self.assertTrue(checker.validate_trajectory.call_args.args[0].value.flags.c_contiguous)
            self.assertGreater(result['checked_samples']['approach'], 3)
            cfg.load_from_config.assert_called_once_with(robot_config='robot.yml',
                scene_collision_checker=planner.backend.scene_collision_checker, collision_activation_distance=.005)
            planner.validate_saved_plan(plan)
            ctor.assert_called_once()
            checker.validate_trajectory.return_value = np.zeros((1, 128), bool)
            with self.assertRaisesRegex(ValueError, 'collides'):
                planner.validate_saved_plan(plan)

    def planner_fixture(self):
        planner = MotionPlanner.__new__(MotionPlanner)
        planner.physical = None
        planner.robot_config = 'unit-test-robot.yml'
        planner.model_sha256 = 'model'
        planner.dynamics = False
        planner.backend = MagicMock(tool_frames=['tcp'], joint_names=[f'joint{i}' for i in range(1, 7)])
        return planner

    def preview(self, planner, *, poses=None, scores=None, **kwargs):
        fake_torch = SimpleNamespace(float32=np.float32, Tensor=Tensor,
            as_tensor=lambda data, **kw: np.asarray(data, dtype=np.float32),
            tensor=lambda data, **kw: np.asarray(data, dtype=np.float32))
        fake_types = SimpleNamespace(
            JointState=SimpleNamespace(from_position=lambda *a, **kw: SimpleNamespace(reorder=lambda names: 'start')),
            GoalToolPose=lambda **kw: SimpleNamespace(**kw))
        with patch.dict('sys.modules', {'torch': fake_torch, 'curobo.types': fake_types}):
            return planner.preview_grasps(np.zeros(6), planner.backend.joint_names,
                                          np.repeat(np.eye(4)[None], 2, axis=0) if poses is None else poses,
                                          np.eye(4), np.array([.9, .8]) if scores is None else scores, **kwargs)

    def test_two_hundred_candidates_have_a_forty_candidate_ik_budget(self):
        planner = self.planner_fixture()
        planner.backend.ik_solver.solve_pose.return_value = self.ik_result(False)
        with self.assertRaises(GraspPlanningError) as error:
            self.preview(planner, poses=np.repeat(np.eye(4)[None], 200, axis=0), scores=np.linspace(1., 0., 200))
        self.assertEqual(planner.backend.ik_solver.solve_pose.call_count, 40)
        self.assertEqual(error.exception.diagnostics['planning_attempts'], 40)
        self.assertEqual(error.exception.diagnostics['planning_order'], list(range(40)))

    def test_supplied_view_priority_is_not_resorted_by_score(self):
        planner = self.planner_fixture()
        planner.backend.ik_solver.solve_pose.return_value = self.ik_result(True)
        with patch.object(planner, '_plan_grasp_attempt', return_value={}), \
             patch.object(planner, '_record_grasp_plan', return_value=dict(goalset_index=1, phases={})):
            plan = self.preview(planner, candidate_order=[1, 0])
        self.assertEqual(plan['goalset_index'], 1)
        planner.backend.ik_solver.solve_pose.assert_called_once()

    def test_prefilter_rejections_do_not_consume_the_forty_attempt_budget(self):
        planner = self.planner_fixture()
        planner.backend.ik_solver.solve_pose.return_value = self.ik_result(False)
        metadata = [dict(eligible=i >= 100, gripper_pose_check=dict(ok=i >= 100, reasons=['target'])) for i in range(200)]
        with self.assertRaises(GraspPlanningError) as error:
            self.preview(planner, poses=np.repeat(np.eye(4)[None], 200, axis=0), scores=np.linspace(1., 0., 200),
                         candidate_order=list(range(100, 200)), candidate_metadata=metadata)
        self.assertEqual(planner.backend.ik_solver.solve_pose.call_count, 40)
        self.assertEqual(error.exception.diagnostics['planning_order'], list(range(100, 140)))
        self.assertEqual(len(error.exception.diagnostics['candidates']), 140)

    def ik_result(self, success):
        return SimpleNamespace(success=np.array([[success]]), feasible=np.array([[success]]),
                               position_error=np.array([[0. if success else .05]]), rotation_error=np.array([[.01]]),
                               solution=np.zeros((1, 1, 6)))

    def test_invalid_ik_skips_full_goalset_planning_and_explains_failure(self):
        planner = self.planner_fixture()
        planner.backend.ik_solver.solve_pose.return_value = self.ik_result(False)
        with self.assertRaisesRegex(GraspPlanningError, 'No valid grasp IK.*50.0 mm') as error:
            self.preview(planner)
        planner.backend.plan_cspace.assert_not_called()
        self.assertEqual(error.exception.diagnostics['stage'], 'inverse_kinematics')
        self.assertEqual(len(error.exception.diagnostics['candidates']), 2)
        self.assertFalse(error.exception.diagnostics['motion_commands_sent'])

    def test_ik_feasible_path_failure_is_reported_as_path_failure(self):
        planner = self.planner_fixture()
        planner.backend.ik_solver.solve_pose.return_value = self.ik_result(True)
        def fail(*args):
            args[-1].update(status='approach failed', failed_phase='approach')
        with patch.object(planner, '_plan_grasp_attempt', side_effect=fail) as attempt:
            with self.assertRaisesRegex(GraspPlanningError, 'No collision-free grasp preview') as error:
                self.preview(planner)
        self.assertEqual(error.exception.diagnostics['stage'], 'path')
        self.assertEqual(attempt.call_count, 6)
        self.assertEqual([a['approach_distance_m'] for a in error.exception.diagnostics['candidates'][0]['attempts']], [.08, .06, .04])

    def test_closing_failure_retries_another_pose_for_the_same_object(self):
        planner = self.planner_fixture()
        planner.backend.ik_solver.solve_pose.return_value = self.ik_result(True)
        records = [dict(goalset_index=i, phases={}, held_object_collision_checked=False) for i in range(2)]
        checker = MagicMock(side_effect=[dict(ok=False, reasons=['obstacle']), dict(ok=True, reasons=[])])
        with patch.object(planner, '_plan_grasp_attempt', return_value={}) as attempt, \
             patch.object(planner, '_record_grasp_plan', side_effect=records):
            plan = self.preview(planner, closing_check=checker)
        self.assertEqual(plan['goalset_index'], 1)
        self.assertTrue(plan['closing_sweep_collision_checked'])
        self.assertEqual(attempt.call_count, 2)
        self.assertEqual(checker.call_count, 2)
        self.assertFalse(plan['held_object_collision_checked'])

    def test_all_closing_failures_preserve_only_a_blocked_arm_preview(self):
        planner = self.planner_fixture()
        planner.backend.ik_solver.solve_pose.return_value = self.ik_result(True)
        records = [dict(goalset_index=i, candidates_tried=i+1, phases={}) for i in range(2)]
        with patch.object(planner, '_plan_grasp_attempt', return_value={}) as attempt, \
             patch.object(planner, '_record_grasp_plan', side_effect=records):
            plan = self.preview(planner, closing_check=lambda plan: dict(ok=False, reasons=['blocked']))
        self.assertFalse(plan['closing_sweep_collision_checked'])
        self.assertEqual(plan['candidates_tried'], 2)
        self.assertEqual(attempt.call_count, 2)

    def test_gripper_prefilter_skips_ik_and_plans_the_next_pose(self):
        planner = self.planner_fixture()
        planner.backend.ik_solver.solve_pose.return_value = self.ik_result(True)
        checker = MagicMock(side_effect=[dict(ok=False, reasons=['target penetration']), dict(ok=True)])
        phases = {name: phase(np.zeros((3, 6)), .1) for name in ('approach', 'grasp')}
        with patch.object(planner, '_plan_grasp_attempt', return_value=phases):
            plan = self.preview(planner, pose_check=checker, stop_after='grasp')
        self.assertEqual(plan['goalset_index'], 1)
        planner.backend.ik_solver.solve_pose.assert_called_once()
        self.assertEqual([call.args[0] for call in checker.call_args_list], [0, 1])

    def test_all_prefilter_failures_explain_gripper_failure_without_ik(self):
        planner = self.planner_fixture()
        with self.assertRaisesRegex(GraspPlanningError, 'No open-gripper collision-free') as error:
            self.preview(planner, pose_check=lambda i: dict(ok=False, reasons=['target penetration']))
        planner.backend.ik_solver.solve_pose.assert_not_called()
        self.assertEqual(error.exception.diagnostics['stage'], 'gripper_collision')
        self.assertTrue(all(c['status'] == 'gripper_failed' for c in error.exception.diagnostics['candidates']))

    def test_new_gripper_transit_failure_retries_without_certifying_closing(self):
        from capstone_curobo.gripper_collision import POLICY
        planner = self.planner_fixture()
        planner.backend.ik_solver.solve_pose.return_value = self.ik_result(True)
        records = [dict(goalset_index=i, phases={}) for i in range(2)]
        checker = MagicMock(side_effect=[dict(policy=POLICY, ok=False, reasons=['transit']),
                                         dict(policy=POLICY, ok=True, reasons=[])])
        with patch.object(planner, '_plan_grasp_attempt', return_value={}), \
             patch.object(planner, '_record_grasp_plan', side_effect=records):
            plan = self.preview(planner, stop_after='approach', gripper_check=checker)
        self.assertEqual(plan['goalset_index'], 1)
        self.assertTrue(plan['gripper_collision_checked'])
        self.assertFalse(plan['closing_sweep_collision_checked'])

    def test_all_new_gripper_failures_preserve_blocked_preview(self):
        from capstone_curobo.gripper_collision import POLICY
        planner = self.planner_fixture()
        planner.backend.ik_solver.solve_pose.return_value = self.ik_result(True)
        records = [dict(goalset_index=i, phases={}) for i in range(2)]
        with patch.object(planner, '_plan_grasp_attempt', return_value={}), \
             patch.object(planner, '_record_grasp_plan', side_effect=records):
            plan = self.preview(planner, gripper_check=lambda p: dict(policy=POLICY, ok=False, reasons=['blocked']))
        self.assertFalse(plan['gripper_collision_checked'])
        self.assertEqual(plan['gripper_collision_check']['reasons'], ['blocked'])
        self.assertFalse(plan['closing_sweep_collision_checked'])

    def test_reachable_second_candidate_still_uses_collision_checked_planner(self):
        planner = self.planner_fixture()
        planner.backend.ik_solver.solve_pose.side_effect = [self.ik_result(False), self.ik_result(True)]
        phases = {name: phase(np.zeros((3, 6)), .1) for name in ('approach', 'grasp', 'lift')}
        with patch.object(planner, '_plan_grasp_attempt', return_value=phases) as attempt:
            plan = self.preview(planner)
        self.assertEqual(plan['goalset_index'], 1)
        self.assertEqual(plan['candidates_tried'], 2)
        attempt.assert_called_once()
        self.assertFalse(plan['execution_authorized'])

    def test_ik_diagnostics_handle_missing_and_nonfinite_fields(self):
        result = SimpleNamespace(success=np.array([[False]]), position_error=np.array([[np.nan]]))
        record = summarize_ik(result)
        self.assertFalse(record['success'])
        self.assertIsNone(record['constraints_feasible'])
        self.assertIsNone(record['min_position_error_m'])

    def test_failed_ik_writes_live_diagnostics_with_returned_joint_angles(self):
        import tempfile
        import json
        from pathlib import Path
        planner = self.planner_fixture()
        result = self.ik_result(False)
        result.solution = np.zeros((1, 1, 6), dtype=np.float32)
        planner.backend.ik_solver.solve_pose.return_value = result
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'planning-diagnostics.json'
            with self.assertRaises(GraspPlanningError):
                self.preview(planner, diagnostics_path=path)
            saved = json.loads(path.read_text())
            self.assertEqual(len(saved['candidates']), 2)
            self.assertEqual(saved['candidates'][0]['ik']['returned_q_rad'], [0.]*6)
            self.assertEqual(saved['candidates'][0]['status'], 'ik_failed')
            self.assertEqual(saved['stage'], 'inverse_kinematics')
        planner.backend.plan_cspace.assert_not_called()

    def test_blocked_long_approach_retries_shorter_distance_and_keeps_evidence(self):
        planner = self.planner_fixture()
        planner.backend.ik_solver.solve_pose.return_value = self.ik_result(True)
        def attempt(start, goal, grasp_q, axis, sign, distance, stop, record):
            if distance == .08:
                record.update(status='Approach IK failed.', failed_phase='approach_ik')
                return None
            record['status'] = 'success'
            return {name: phase(np.zeros((3, 6)), .1) for name in ('approach', 'grasp')}
        import tempfile, json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as temp, patch.object(planner, '_plan_grasp_attempt', side_effect=attempt):
            path = Path(temp)/'diagnostics.json'
            plan = self.preview(planner, stop_after='grasp', diagnostics_path=path)
            saved = json.loads(path.read_text())
        self.assertEqual(plan['approach_distance_m'], .06)
        self.assertEqual(list(plan['phases']), ['approach', 'grasp'])
        self.assertEqual(plan['planned_stop_after'], 'grasp')
        attempts = saved['candidates'][0]['attempts']
        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0]['failed_phase'], 'approach_ik')
        self.assertEqual(saved['selected_index'], 0)

    def test_approach_only_does_not_request_closing(self):
        planner = self.planner_fixture()
        planner.backend.ik_solver.solve_pose.return_value = self.ik_result(True)
        check = MagicMock()
        with patch.object(planner, '_plan_grasp_attempt', return_value={'approach': phase(np.zeros((3, 6)), .1)}):
            plan = self.preview(planner, stop_after='approach', closing_check=check)
        self.assertEqual(list(plan['phases']), ['approach'])
        check.assert_not_called()

    def test_approach_uses_final_ik_branch_and_skips_unrequested_lift(self):
        planner = self.planner_fixture()
        b = planner.backend
        b.ik_solver.config.num_seeds = 4
        grasp_q = np.array([-.6, 2.8, -1.3, -1.3, -1.1, -1.7])
        pre_q = grasp_q - .05
        ik = self.ik_result(True)
        ik.solution = Tensor(pre_q.reshape(1, 1, 6))
        b.ik_solver.solve_pose.return_value = ik
        b.plan_cspace.return_value = SimpleNamespace(success=np.array([True]), get_interpolated_plan=lambda: 'approach')
        b.plan_pose_waypoints.return_value = SimpleNamespace(success=np.array([True]), get_interpolated_plan=lambda: 'grasp')
        fake_torch = SimpleNamespace(float32=np.float32, Tensor=Tensor,
            as_tensor=lambda data, **kw: Tensor(data), tensor=lambda data, **kw: Tensor(data))
        fake_types = SimpleNamespace(JointState=SimpleNamespace(from_position=lambda position, **kw:
            SimpleNamespace(position=position, **kw)), GoalToolPose=lambda **kw: SimpleNamespace(**kw))
        records = [phase(np.stack([pre_q, pre_q]), .1), phase(np.stack([pre_q, grasp_q]), .1)]
        attempt = {}
        with patch.dict('sys.modules', {'torch': fake_torch, 'curobo.types': fake_types}), \
             patch('capstone_curobo.planning.trajectory_record', side_effect=records):
            phases = planner._plan_grasp_attempt('start', np.eye(4), grasp_q, 'z', 1., .06, 'grasp', attempt)
        seeds = b.ik_solver.solve_pose.call_args.kwargs['seed_config'].numpy()
        np.testing.assert_array_equal(seeds, np.tile(grasp_q, (1, 4, 1)))
        np.testing.assert_array_equal(b.plan_cspace.call_args.args[0].position.numpy(), pre_q[None])
        self.assertEqual(list(phases), ['approach', 'grasp'])
        b.plan_pose_waypoints.assert_called_once()
        self.assertTrue(b.plan_pose_waypoints.call_args.kwargs['track_orientation'])
        self.assertEqual(b.plan_pose_waypoints.call_args.kwargs['path_tolerance'], (.005, .05))
        b.plan_pose.assert_not_called()
        b.disable_link_spheres.assert_not_called()


if __name__ == '__main__':
    unittest.main()
