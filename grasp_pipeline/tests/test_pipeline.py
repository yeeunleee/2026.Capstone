import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import numpy as np
from capstone_curobo.frames import synthetic_frame
from capstone_curobo.pipeline import preview_pipeline
from capstone_curobo.planning import GraspPlanningError
from capstone_curobo.gripper_collision import POLICY


class AutomaticPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)
        self.frame = synthetic_frame()
        self.frame.depth_m[20:35, 20:35] = .55
        self.frame.meta['q_capture'] = [0.]*6
        self.mapper_class = self.start_patch('capstone_curobo.mapping.SceneMapper')
        self.mapper = self.mapper_class.return_value
        self.planning_mapper = MagicMock()
        self.mapper_class.side_effect = [self.mapper, self.planning_mapper]
        self.mapper.surface.return_value = self.frame.points()[0]
        self.generator = self.start_patch('capstone_curobo.grasping.GraspGenerator').return_value
        self.generator.generate.return_value = (np.eye(4)[None], np.array([.9]))
        self.planner_class = self.start_patch('capstone_curobo.planning.MotionPlanner')
        self.planner = self.planner_class.return_value
        self.planner.preview_grasps.return_value = {'goalset_index': 0, 'phases': {}}
        self.checker_class = self.start_patch('capstone_curobo.gripper_collision.GripperCollisionChecker')
        self.checker = self.checker_class.return_value
        self.checker.check_pose.return_value = dict(policy=POLICY, ok=True, reasons=[])
        self.checker.check_plan.return_value = dict(policy=POLICY, ok=True, reasons=[], model_sha256='model')
        self.geometry = self.start_patch('capstone_curobo.robot_model.RobotGeometry').return_value
        self.geometry.observation_mask.return_value = np.zeros(self.frame.depth_m.shape, bool)
        self.start_patch('capstone_curobo.review.render_review')
        self.start_patch('capstone_curobo.review.render_depth')

    def start_patch(self, name):
        p = patch(name)
        result = p.start()
        self.addCleanup(p.stop)
        return result

    def run_pipeline(self, *, reuse_planner=False, **kwargs):
        return preview_pipeline(self.frame, self.out, self.out/'assets', robot=self.out/'robot.yml',
                                graspbase_to_tool=np.eye(4), reuse_planner=reuse_planner, **kwargs)

    def test_service_result_is_used_without_creating_a_local_planner(self):
        service = dict(reused=True, initialization_s=0., world_update_s=.001, planning_s=.01, pid=123)
        plan = dict(goalset_index=0, phases={}, gripper_collision_check=self.checker.check_plan.return_value)
        with patch('capstone_curobo.planner_service.plan_scene', return_value=(plan, service)) as worker:
            report = self.run_pipeline(reuse_planner=True)
        worker.assert_called_once()
        self.planner_class.assert_not_called()
        self.assertTrue(report['planning_service']['reused'])
        self.assertEqual(report['timings_s']['planner_initialization'], 0.)

    def test_captured_firmware_limits_reach_local_planning(self):
        from test_firmware_timing import limits
        self.frame.meta['firmware_limits'] = limits()
        self.run_pipeline()
        self.assertEqual(self.planner.preview_grasps.call_args.kwargs['firmware_limits'], limits())

    def test_incomplete_firmware_limits_fail_before_mapping_or_planning(self):
        self.frame.meta['firmware_limits'] = []
        with self.assertRaisesRegex(ValueError, 'six measured joint limit records'):
            self.run_pipeline()
        self.mapper.integrate.assert_not_called()
        self.planner.preview_grasps.assert_not_called()

    def test_no_box_detects_objects_and_retries_unreachable_first_object(self):
        self.planner.preview_grasps.side_effect = [ValueError('unreachable'), {'goalset_index': 0, 'phases': {}}]
        result = self.run_pipeline()
        self.assertTrue(result['success'])
        selection = json.loads((self.out/'selection.json').read_text())
        self.assertEqual(selection['mode'], 'automatic')
        self.assertEqual(selection['selected_index'], 1)
        self.assertFalse(selection['attempts'][0]['success'])
        self.assertEqual(selection['attempts'][0]['failed_stage'], 'plan')
        self.assertTrue(selection['attempts'][1]['success'])
        self.assertEqual(self.generator.generate.call_count, 2)
        self.planner_class.assert_called_once()
        self.planner.close.assert_called_once()
        self.assertTrue((self.out/'plan.json').is_file())
        self.assertTrue((self.out/'candidates/000/grasps.npz').is_file())
        with np.load(self.out/'object.npz') as obj:
            self.assertEqual(int(obj['mask'].sum()), 720)
        plan = json.loads((self.out/'plan.json').read_text())
        self.assertFalse(plan['closing_sweep_collision_checked'])
        self.assertTrue(plan['gripper_collision_checked'])

    def test_fixed_rgb_self_mask_restricts_depth_candidates_without_erasing_collision_observations(self):
        from capstone_curobo.rgb_exclusion import RgbExclusion
        self.frame.meta['camera_serial'] = 'REPLACE_WITH_DEVICE_SERIAL'
        fixed = RgbExclusion.for_camera(self.frame.depth_m.shape, self.frame.meta['camera_serial']).mask
        self.frame.depth_m[fixed] = .5
        source = self.out/'snapshot.npz'
        intrinsics = self.frame.intrinsics
        meta = dict(camera_serial=self.frame.meta['camera_serial'],
                    color_intrinsics=dict(fx=float(intrinsics[0, 0]), fy=float(intrinsics[1, 1]),
                                          ppx=float(intrinsics[0, 2]), ppy=float(intrinsics[1, 2])),
                    T_color_depth=np.eye(4).tolist())
        np.savez(source, rgb=np.zeros((*fixed.shape, 3), np.uint8), meta=json.dumps(meta))
        self.frame.meta['source_file'] = str(source)
        report = self.run_pipeline()
        self.assertTrue(report['success'])
        self.assertEqual(len(report['selection']['candidates']), 2)
        with np.load(self.out/'object.npz') as data:
            self.assertFalse(np.any(data['mask'] & fixed))
            self.assertFalse(np.any(data['cleaned_mask'] & fixed))
        collision_excluded = self.mapper.integrate.call_args.kwargs['excluded']
        self.assertFalse(np.any(collision_excluded & fixed))
        self.assertTrue((self.out/'rgb-exclusion-overlay.png').is_file())

    def text_objects(self):
        from capstone_curobo.perception import detect_objects
        return detect_objects(self.frame)[0]

    def test_text_instances_retry_nearest_before_farther_without_clicking(self):
        objects = self.text_objects()
        self.planner.preview_grasps.side_effect = [ValueError('unreachable'), dict(goalset_index=0, phases={})]
        with patch('capstone_curobo.prompt_objects.detect_prompt_objects', return_value=(objects, [], {})), \
             patch('capstone_curobo.object_picker.select_object_interactively') as click:
            report = self.run_pipeline(prompt='object')
        self.assertTrue(report['success'])
        self.assertEqual(report['selection']['selected_index'], 1)
        self.assertEqual(report['selection']['mode'], 'text')
        self.assertIn('centroid_m', report['selection']['attempts'][0])
        self.assertEqual(self.generator.generate.call_count, 2)
        click.assert_not_called()

    def test_empty_text_scene_does_not_initialize_grasp_or_planner(self):
        with patch('capstone_curobo.prompt_objects.detect_prompt_objects', return_value=([], [], {})):
            report = self.run_pipeline(prompt='object', allow_empty=True)
        self.assertEqual(report['status'], 'empty')
        self.generator.generate.assert_not_called()
        self.planner_class.assert_not_called()
        self.assertFalse((self.out/'plan.json').exists())

    def test_skipped_text_objects_are_unpickable_instead_of_empty(self):
        objects = self.text_objects()
        with patch('capstone_curobo.prompt_objects.detect_prompt_objects', return_value=(objects, [], {})):
            report = self.run_pipeline(prompt='object', allow_empty=True,
                                        skip_centers=[obj['centroid_m'] for obj in objects])
        self.assertEqual(report['status'], 'unpickable')
        self.assertEqual(len(report['selection']['candidates']), 2)
        self.generator.generate.assert_not_called()

    def test_text_depth_failure_never_becomes_an_empty_scene(self):
        from capstone_curobo.perception import ObjectDetectionError
        with patch('capstone_curobo.prompt_objects.detect_prompt_objects',
                   side_effect=ObjectDetectionError('depth missing', dict(raw_count=1))):
            with self.assertRaisesRegex(ValueError, 'depth missing'):
                self.run_pipeline(prompt='object', allow_empty=True)
        self.generator.generate.assert_not_called()
        self.assertEqual(json.loads((self.out/'selection.json').read_text())['diagnostics']['raw_count'], 1)

    def test_approach_only_reaches_planner_without_closing_or_lift(self):
        with patch('capstone_curobo.gripper_sweep.check_plan_closing_sweep') as sweep:
            self.run_pipeline(stop_after='approach')
        self.assertEqual(self.planner.preview_grasps.call_args.kwargs['stop_after'], 'approach')
        sweep.assert_not_called()
        self.assertFalse((self.out/'closing-sweep.json').exists())
        self.checker.check_plan.assert_called_once()
        self.assertTrue((self.out/'gripper-collision.json').exists())
        self.checker.check_pose.assert_not_called()

    def test_view_priority_runs_after_gripper_prefilter_and_keeps_low_scores(self):
        self.generator.generate.return_value = (np.repeat(np.eye(4)[None], 3, axis=0), np.array([.99, .8, .2]))
        self.checker.check_pose.side_effect = [dict(ok=False, reasons=['target']), dict(ok=True), dict(ok=True)]
        self.planner.preview_grasps.return_value = dict(goalset_index=2, phases={})
        with patch('capstone_curobo.pipeline.view_angles_deg', return_value=np.array([20., 80., 10.])):
            self.run_pipeline(stop_after='grasp')
        args = self.planner.preview_grasps.call_args.kwargs
        np.testing.assert_array_equal(args['candidate_order'], [2, 1])
        self.assertFalse(args['candidate_metadata'][0]['eligible'])
        self.assertEqual(self.generator.generate.call_args.kwargs['threshold'], -1.)
        with np.load(self.out/'grasps.npz') as data:
            self.assertEqual(len(data['poses']), 3)
        saved = json.loads((self.out/'candidate-selection.json').read_text())
        self.assertEqual(saved['planning_order'], [2, 1])
        self.assertEqual(saved['max_planning_candidates'], 40)

    def test_open_mesh_check_is_recorded_without_claiming_a_closing_sweep(self):
        self.run_pipeline()
        self.checker.check_plan.assert_called_once()
        self.assertIs(self.checker_class.call_args.args[1], self.frame)
        with np.load(self.out/'object.npz') as selected:
            np.testing.assert_array_equal(self.checker_class.call_args.args[2], selected['points'])
        self.assertIs(self.checker_class.call_args.args[2], self.generator.generate.call_args.args[0])
        checked = self.checker.check_plan.return_value
        plan = json.loads((self.out/'plan.json').read_text())
        self.assertTrue(plan['gripper_collision_checked'])
        self.assertFalse(plan['closing_sweep_collision_checked'])
        self.assertEqual(plan['gripper_collision_check'], checked)
        self.assertEqual(json.loads((self.out/'gripper-collision.json').read_text()), checked)
        self.assertEqual(json.loads((self.out/'candidates/000/gripper-collision.json').read_text()), checked)
        self.assertNotIn('held_object_collision_checked', plan)

    def test_failed_open_mesh_check_keeps_preview_and_failure_evidence(self):
        checked = dict(policy=POLICY, ok=False, reasons=['scene: open gripper is within 5 mm'])
        self.checker.check_plan.return_value = checked
        result = self.run_pipeline()
        self.assertTrue(result['success'])
        plan = json.loads((self.out/'plan.json').read_text())
        self.assertFalse(plan['closing_sweep_collision_checked'])
        self.assertFalse(plan['gripper_collision_checked'])
        self.assertEqual(plan['gripper_collision_check']['reasons'], checked['reasons'])

    def test_no_object_stops_before_inference_and_planning(self):
        self.frame.depth_m[:] = .6
        with self.assertRaisesRegex(ValueError, 'No object points'):
            self.run_pipeline()
        self.generator.generate.assert_not_called()
        self.planner_class.assert_not_called()
        report = json.loads((self.out/'pipeline.json').read_text())
        self.assertEqual(report['failed_stage'], 'select')
        self.assertFalse(report['success'])
        selection = json.loads((self.out/'selection.json').read_text())
        self.assertEqual(selection['diagnostics']['candidate_pixels'], 0)
        self.assertEqual(selection['diagnostics']['min_object_pixels'], 100)
        self.assertTrue(selection['support_planes'])
        self.assertEqual(selection['candidates'], [])
        self.assertIn('Check RGB and native depth', selection['error'])

    def test_all_planning_failures_keep_attempts_and_no_chosen_plan(self):
        self.planner.preview_grasps.side_effect = ValueError('blocked')
        with self.assertRaisesRegex(ValueError, 'No detected object has a feasible grasp'):
            self.run_pipeline()
        self.assertFalse((self.out/'plan.json').exists())
        selection = json.loads((self.out/'selection.json').read_text())
        self.assertEqual(len(selection['attempts']), 2)
        self.assertNotIn('selected_index', selection)
        self.planner.close.assert_called_once()

    def test_manual_debug_override_keeps_its_original_object(self):
        self.run_pipeline(box=[50, 35, 110, 85])
        self.assertEqual(self.generator.generate.call_count, 1)
        self.assertEqual(json.loads((self.out/'selection.json').read_text())['mode'], 'manual')
        with np.load(self.out/'object.npz') as obj:
            self.assertEqual(int(obj['mask'].sum()), 720)

    def test_click_selection_sends_only_the_chosen_object_mask_to_graspgenx(self):
        def sam3_selection(frame, objects, surface, out, **kwargs):
            mask = frame.depth_m == .54
            objects.append(dict(mask=mask, box=[68, 45, 92, 75], segmentation='sam3'))
            return 0
        with patch('capstone_curobo.object_picker.select_object_interactively', side_effect=sam3_selection), \
             patch('capstone_curobo.perception.detect_objects') as clusters:
            self.run_pipeline(interactive=True)
        clusters.assert_not_called()
        self.generator.generate.assert_called_once()
        points = self.generator.generate.call_args.args[0]
        self.assertEqual(len(points), 520)
        np.testing.assert_allclose(points[:, 2], .06, atol=1e-6)
        selection = json.loads((self.out/'selection.json').read_text())
        self.assertEqual(selection['mode'], 'interactive')
        self.assertEqual(selection['requested_index'], 0)
        self.assertEqual(selection['segmentation'], 'sam3')
        self.assertEqual([a['index'] for a in selection['attempts']], [0])
        self.assertTrue((self.out/'candidates/000/object.npz').is_file())
        self.mapper.integrate.assert_called_once()

    def test_failed_clicked_object_never_falls_back_to_another_object(self):
        self.planner.preview_grasps.side_effect = ValueError('selected target blocked')
        def sam3_selection(frame, objects, surface, out, **kwargs):
            objects.append(dict(mask=frame.depth_m == .54, box=[68, 45, 92, 75]))
            return 0
        with patch('capstone_curobo.object_picker.select_object_interactively', side_effect=sam3_selection):
            with self.assertRaisesRegex(ValueError, 'selected target blocked'):
                self.run_pipeline(interactive=True)
        self.generator.generate.assert_called_once()
        self.planner.preview_grasps.assert_called_once()
        self.assertFalse((self.out/'plan.json').exists())
        selection = json.loads((self.out/'selection.json').read_text())
        self.assertEqual([a['index'] for a in selection['attempts']], [0])

    def test_planner_receives_target_excluded_map_and_preserves_grasp_input(self):
        self.run_pipeline(box=[50, 35, 110, 85], stop_after='approach')
        target = self.frame.depth_m == .54
        combined = self.planning_mapper.integrate.call_args.kwargs['excluded']
        self.assertTrue(np.all(combined[target]))
        self.assertFalse(combined[0, 0])
        self.assertEqual(self.planner_class.call_args.kwargs['grid'], self.planning_mapper.esdf.return_value)
        self.assertNotEqual(self.planner_class.call_args.kwargs['grid'], self.mapper.esdf.return_value)
        self.assertEqual(len(self.generator.generate.call_args.args[0]), 520)
        self.assertTrue((self.out/'target-exclusion.npz').is_file())

    def test_object_cloud_has_no_dependency_on_tsdf_surface(self):
        self.mapper.surface.side_effect = AssertionError('TSDF must not supply object points')
        self.run_pipeline(box=[50, 35, 110, 85], stop_after='approach')
        self.mapper.surface.assert_not_called()
        points = self.generator.generate.call_args.args[0]
        self.assertIs(points, self.checker_class.call_args.args[2])
        report = json.loads((self.out/'object-cloud.json').read_text())
        self.assertFalse(report['tsdf_used'])
        self.assertEqual(report['points'], len(points))
        self.assertNotIn('pose_check', self.planner.preview_grasps.call_args.kwargs)
        with np.load(self.out/'target-exclusion.npz') as exclusion:
            np.testing.assert_array_equal(exclusion['target_points'], points)

    def test_confirmed_picker_cloud_is_reused_without_reprocessing(self):
        from capstone_curobo.object_cloud import observed_object_cloud
        mask = self.frame.depth_m == .54
        cloud = observed_object_cloud(self.frame, mask)
        def choose(frame, objects, surface, out, **kwargs):
            objects.append(dict(mask=mask, box=[68, 45, 92, 75], object_cloud=cloud))
            return 0
        with patch('capstone_curobo.object_picker.select_object_interactively', side_effect=choose), \
             patch('capstone_curobo.pipeline.observed_object_cloud', side_effect=AssertionError('must reuse confirmed cloud')):
            self.run_pipeline(interactive=True)
        self.assertIs(self.generator.generate.call_args.args[0], cloud.points)
        self.assertIs(self.checker_class.call_args.args[2], cloud.points)

    def test_prepared_sam3_target_uses_exact_cloud_and_future_park_start(self):
        from capstone_curobo.object_cloud import observed_object_cloud
        mask = self.frame.depth_m == .54
        cloud = observed_object_cloud(self.frame, mask)
        obj = dict(mask=mask, points=cloud.points, object_cloud=cloud, box=[68,45,92,75],
                   centroid_m=cloud.points.mean(0).tolist(), source_index=1, scene_index=1)
        future = [.1]*6
        with patch('capstone_curobo.prompt_objects.detect_prompt_objects') as sam3:
            result = self.run_pipeline(prompt='object', prepared_objects=[obj], q=future, render_artifacts=False)
        sam3.assert_not_called()
        self.assertTrue(result['success'])
        self.assertIs(self.generator.generate.call_args.args[0], cloud.points)
        np.testing.assert_allclose(self.planner.preview_grasps.call_args.args[0], future)
        self.assertEqual(self.frame.meta['q_capture'], [0.]*6)

    def test_each_new_target_rebuilds_the_map_and_updates_the_same_planner(self):
        self.planner.preview_grasps.side_effect = [ValueError('unreachable'), {'goalset_index': 0, 'phases': {}}]
        self.run_pipeline(stop_after='approach')
        self.planning_mapper.reset.assert_called_once()
        masks = [call.kwargs['excluded'] for call in self.planning_mapper.integrate.call_args_list]
        first, second = self.frame.depth_m == .55, self.frame.depth_m == .54
        self.assertTrue(np.all(masks[0][first]))
        self.assertFalse(np.any(masks[1][first]))
        self.assertTrue(np.all(masks[1][second]))
        self.planner.update_grid.assert_called_once()

    def test_cancelled_click_selection_stops_before_grasp_generation(self):
        with patch('capstone_curobo.object_picker.select_object_interactively', side_effect=ValueError('cancelled')):
            with self.assertRaisesRegex(ValueError, 'cancelled'):
                self.run_pipeline(interactive=True)
        self.generator.generate.assert_not_called()
        self.planner_class.assert_not_called()

    def test_endpoint_failure_diagnostics_are_saved_for_each_object(self):
        diagnostics = dict(stage='inverse_kinematics', motion_commands_sent=False,
                           candidates=[dict(index=0, ik=dict(success=False, min_position_error_m=.05))])
        self.planner.preview_grasps.side_effect = GraspPlanningError('No valid grasp IK', diagnostics)
        with self.assertRaisesRegex(ValueError, 'No valid grasp IK'):
            self.run_pipeline()
        for index in range(2):
            record = json.loads((self.out/f'candidates/{index:03}/planning-error.json').read_text())
            self.assertEqual(record, diagnostics)
        self.assertFalse((self.out/'plan.json').exists())


if __name__ == '__main__':
    unittest.main()
