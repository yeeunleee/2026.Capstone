import copy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import numpy as np

from capstone_curobo.execution import JOINTS, dispatch
from capstone_curobo.frames import synthetic_frame
from capstone_curobo.physical import digest
from capstone_curobo.picking import pick_rgbd


class PickingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root/'run'
        self.out.mkdir()
        self.setup = self.root/'setup.json'
        self.setup.write_text('{}')
        self.eye = self.root/'eye.json'
        self.eye.write_text(json.dumps({'camera_serial': 'camera'}))
        self.config = self.root/'mobile.toml'
        self.config.write_text('[camera]\nserial = "camera"\n')
        self.robot = self.root/'piper.yml'
        self.robot.write_text('test model')
        self.context = dict(config_sha256=digest(self.robot), handeye_sha256=digest(self.eye),
            sources={str(p): digest(p) for p in (self.setup, self.eye)},
            T_graspbase_tool=np.eye(4).tolist(), joint_offsets_rad=[0.]*6,
            handeye_verified=True, tcp_verified=True, support_verified=True,
            physical_geometry_verified=True, grasp_alignment_verified=True, cable_geometry_included=True)
        self.frame = synthetic_frame()
        self.frame.meta.update(world_frame='base_link', synthetic=False, calibration_verified=True,
            handeye_sha256=digest(self.eye), q_capture=[0.]*6, robot_stationary=True,
            host_monotonic_s=time.monotonic(), joint_offsets_rad=[0.]*6)
        self.closing_checked = False
        self.held_checked = False
        # CLI tests must never write real Thor sysfs or contact a live worker.
        self.clock_limit = self.start_patch('capstone_curobo.app.GpuClockLimit')
        # Review work is covered separately with a real CPU-only worker.
        self.reviews = self.start_patch('capstone_curobo.run_resources.ReviewQueue').return_value

        self.capture = self.start_patch('capstone_curobo.picking.capture_snapshot',
                                       return_value=self.root/'snapshot.npz')
        self.import_frame = self.start_patch('capstone_curobo.picking.import_in_base', return_value=self.frame)
        self.start_patch('capstone_curobo.picking.render_depth')
        self.start_patch('capstone_curobo.picking.save_snapshot_rgb')
        self.start_patch('capstone_curobo.picking.model_context', return_value=self.context)
        self.start_patch('capstone_curobo.execution.model_context', return_value=self.context)
        self.pipeline = self.start_patch('capstone_curobo.picking.preview_pipeline', side_effect=self.write_plan)
        self.dispatch = self.start_patch('capstone_curobo.picking.dispatch', wraps=dispatch)
        self.process = self.start_patch('capstone_curobo.execution.subprocess.Popen',
                                       side_effect=AssertionError('Must not start hardware worker'))

    def start_patch(self, name, **kwargs):
        p = patch(name, **kwargs)
        result = p.start()
        self.addCleanup(p.stop)
        return result

    def write_plan(self, frame, out, assets, **kwargs):
        phase = dict(joint_names=JOINTS, dt_s=.1, time_s=[0., .1, .2],
                     position=[[0.]*6, [.001]*6, [.002]*6])
        phases = {}
        for i, name in enumerate(('approach', 'grasp', 'lift')):
            phases[name] = copy.deepcopy(phase)
            phases[name]['position'] = (np.asarray(phase['position'])+i*.002).tolist()
        plan = dict(model_sha256=self.context['config_sha256'], physical_model=self.context,
                    observation=frame.meta, phases=phases,
                    closing_sweep_collision_checked=self.closing_checked,
                    held_object_collision_checked=self.held_checked)
        (out/'plan.json').write_text(json.dumps(plan))
        return {'success': True}

    def run_pick(self, **kwargs):
        args = dict(box=[50, 35, 110, 85], setup_path=self.setup, handeye_path=self.eye,
                    robot=self.robot, mobile_config=self.config)
        args.update(kwargs)
        return pick_rgbd(self.root, self.out, **args)

    def test_default_previews_and_preserves_closing_block(self):
        result = self.run_pick()
        self.assertEqual(result['status'], 'preview')
        self.assertFalse(result['execution_check']['ready'])
        self.assertIn('gripper closing sweep has not been collision checked', result['execution_check']['reasons'])
        self.capture.assert_called_once_with(self.root, self.out/'capture', with_robot=True,
                                             mobile_config=self.config)
        self.assertEqual(self.dispatch.call_args.kwargs['mobile_config'], self.config)
        self.assertNotIn('move', self.dispatch.call_args.kwargs)

    def test_review_work_is_released_only_after_execution_checks(self):
        original = self.dispatch.side_effect
        def check(*args, **options):
            self.reviews.release.assert_not_called()
            self.assertTrue((self.out/'pipeline/plan.json').is_file())
            return dispatch(*args, **options)
        self.dispatch.side_effect = check
        try:
            result = self.run_pick()
        finally:
            self.dispatch.side_effect = original
        self.assertEqual(result['status'], 'preview')
        self.assertEqual(self.reviews.submit.call_count, 2)
        self.reviews.release.assert_called_once()
        self.reviews.close.assert_called_once_with(cancel=False)
        self.assertEqual(self.pipeline.call_args.kwargs['robot'], self.robot)
        self.assertEqual(self.pipeline.call_args.kwargs['stop_after'], 'grasp')
        np.testing.assert_array_equal(self.pipeline.call_args.kwargs['graspbase_to_tool'], np.eye(4))
        self.assertTrue((self.out/'base-frame.npz').is_file())
        self.assertTrue((self.out/'execution-check.json').is_file())
        self.assertEqual(json.loads((self.out/'pick.json').read_text())['status'], 'preview')
        self.process.assert_not_called()

    def test_next_target_worker_starts_after_checks_before_current_motion(self):
        events = []
        original = self.pipeline.side_effect
        def planned(*args, **options):
            result = original(*args, **options)
            result['prepared_scene'] = str(self.root/'scene.json')
            return result
        self.pipeline.side_effect = planned
        def dispatch_stage(*args, **options):
            events.append('motion' if options.get('move') else 'checked')
            return dict(status='completed') if options.get('move') else dict(ready=True)
        self.dispatch.side_effect = dispatch_stage
        def ahead(report):
            events.append('lookahead_started')
            return dict(started=True)
        result = self.run_pick(move=True, _on_plan_ready=ahead)
        self.assertEqual(events, ['checked', 'lookahead_started', 'motion'])
        self.assertTrue(result['lookahead_next']['started'])
        self.process.assert_not_called()

    def test_rejected_cached_target_falls_back_to_current_scene_planning(self):
        with patch('capstone_curobo.lookahead.reuse_candidate', side_effect=ValueError('target moved')):
            result = self.run_pick(_prepared_candidate=dict(pipeline='cached'))
        self.assertFalse(result['lookahead']['reused'])
        self.assertIn('target moved', result['lookahead']['reason'])
        self.pipeline.assert_called_once()
        self.assertTrue((self.out/'lookahead-rejected').is_dir())

    def test_valid_cached_plan_skips_new_grasp_generation_and_path_search(self):
        def cached(candidate, frame, out, robot, transform, **options):
            return self.write_plan(frame, out, self.root/'assets')
        with patch('capstone_curobo.lookahead.reuse_candidate', side_effect=cached):
            result = self.run_pick(_prepared_candidate=dict(pipeline='cached'))
        self.assertTrue(result['lookahead']['reused'])
        self.pipeline.assert_not_called()
        self.dispatch.assert_called_once()
        self.process.assert_not_called()

    def test_move_refused_before_hardware_when_closing_unchecked(self):
        with self.assertRaisesRegex(ValueError, 'Motion blocked.*closing sweep'):
            self.run_pick(move=True)
        self.dispatch.assert_called_once()
        self.assertEqual(json.loads((self.out/'pick.json').read_text())['status'], 'blocked')
        self.process.assert_not_called()

    def test_held_object_check_still_required_for_lift(self):
        self.closing_checked = True
        with self.assertRaisesRegex(ValueError, 'held-object'):
            self.run_pick(move=True, stop_after='lift')
        self.process.assert_not_called()

    def test_stale_snapshot_cannot_start_motion(self):
        self.frame.meta['host_monotonic_s'] = time.monotonic()-600
        with self.assertRaisesRegex(ValueError, 'old; limit'):
            self.run_pick(snapshot=self.root/'saved.npz', move=True, stop_after='approach')
        self.capture.assert_not_called()
        self.process.assert_not_called()

    def test_nonstationary_snapshot_stops_before_selection_and_planning(self):
        self.frame.meta.update(robot_stationary=False, stationary_feedback=dict(
            reason='joint variation exceeds 0.003 rad', duration_s=.51, max_joint_delta_rad=.01))
        with self.assertRaisesRegex(ValueError, 'stationary check failed.*0.010000 rad'):
            self.run_pick(snapshot=self.root/'saved.npz', move=True)
        self.capture.assert_not_called()
        self.pipeline.assert_not_called()
        self.dispatch.assert_not_called()
        self.process.assert_not_called()
        self.assertEqual(json.loads((self.out/'pick.json').read_text())['failed_stage'], 'import')

    def test_missing_stationary_snapshot_evidence_stops_before_pipeline(self):
        self.frame.meta.pop('robot_stationary')
        with self.assertRaisesRegex(ValueError, 'stationary feedback missing'):
            self.run_pick(snapshot=self.root/'saved.npz')
        self.pipeline.assert_not_called()
        self.dispatch.assert_not_called()

    def test_approach_is_ready_but_does_not_move_by_default(self):
        result = self.run_pick(stop_after='approach')
        self.assertEqual(self.pipeline.call_args.kwargs['stop_after'], 'approach')
        self.assertTrue(result['execution_check']['ready'])
        self.process.assert_not_called()

    def test_explicit_move_passes_same_profile_and_phase_to_executor(self):
        self.closing_checked = True
        def execute_or_check(*args, **kwargs):
            if kwargs.get('move'):
                return {'status': 'completed', 'motion_commands_sent': True}
            return dispatch(*args, **kwargs)
        self.dispatch.side_effect = execute_or_check
        result = self.run_pick(move=True)
        self.assertEqual(result['status'], 'completed')
        call = self.dispatch.call_args
        self.assertTrue(call.kwargs['move'])
        self.assertEqual(call.kwargs['stop_after'], 'grasp')
        self.assertEqual(call.kwargs['mobile_config'], self.config)
        self.assertEqual(call.kwargs['out'], self.out/'execution.json')

    def saved_drop(self):
        self.config.write_text('[camera]\nserial = "camera"\n[piper]\nadapter_serial = "test-drop"\n')
        path = self.root/'drop_left.json'
        path.write_text(json.dumps(dict(version=1, kind='drop_pose', side='left', joint_space='encoder',
            joint_names=JOINTS, joints_rad=[.1]*6, arm=dict(adapter_serial='test-drop'))))
        return path

    def test_drop_preview_pins_destination_without_starting_a_worker(self):
        pose = self.saved_drop()
        self.closing_checked = True
        result = self.run_pick(drop_bin='left', drop_pose_file=pose)
        self.assertEqual(result['status'], 'preview')
        self.assertEqual(result['execution_check']['drop']['post_grasp_phases'], ['retreat', 'drop'])
        target = json.loads((self.out/'drop-target.json').read_text())
        self.assertEqual(target['pose'], json.loads(pose.read_text()))
        self.assertEqual(self.dispatch.call_args.kwargs['drop_target'], self.out/'drop-target.json')
        self.process.assert_not_called()

    def test_missing_drop_pose_stops_before_capture_or_grasp_planning(self):
        with self.assertRaisesRegex(ValueError, 'No saved left drop pose'):
            self.run_pick(move=True, drop_bin='left', drop_pose_file=self.root/'missing.json')
        self.capture.assert_not_called()
        self.pipeline.assert_not_called()
        self.process.assert_not_called()

    def test_drop_bin_rejects_incompatible_stop_phase_before_capture(self):
        with self.assertRaisesRegex(ValueError, 'requires --stop-after grasp'):
            self.run_pick(drop_bin='left', stop_after='approach')
        self.capture.assert_not_called()

    def test_combined_completion_requires_confirmed_drop_result(self):
        pose = self.saved_drop()
        self.closing_checked = True
        def execute_or_check(*args, **kwargs):
            if kwargs.get('move'):
                return dict(status='completed', drop=dict(status='completed', side='left',
                    target_reached=True, gripper_opened=True, retreat_applied=True))
            return dispatch(*args, **kwargs)
        self.dispatch.side_effect = execute_or_check
        result = self.run_pick(move=True, drop_bin='left', drop_pose_file=pose)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['completed_stages'][-2:], ['retreat', 'drop'])
        self.assertTrue(result['drop']['gripper_opened'])
        self.assertEqual(self.dispatch.call_args.kwargs['drop_target'], self.out/'drop-target.json')

    def test_cli_drop_bin_honors_explicit_preview_mode(self):
        from capstone_curobo.app import main
        with patch('capstone_curobo.app.prepare_runtime'), \
             patch('capstone_curobo.picking.pick_rgbd', return_value={}) as run:
            main(['pick-rgbd', '--drop-bin', 'left', '--no-move', '--no-view', '--out', str(self.root/'drop-cli')])
        self.assertEqual(run.call_args.kwargs['drop_bin'], 'left')
        self.assertFalse(run.call_args.kwargs['move'])

    def test_combined_worker_receives_pinned_target_path(self):
        from types import SimpleNamespace
        pose = self.saved_drop()
        self.closing_checked = True
        preview = self.run_pick(drop_bin='left', drop_pose_file=pose)
        target = self.out/'drop-target.json'
        execution = self.out/'worker-execution.json'
        def start(command, **kwargs):
            self.assertEqual(command[command.index('--drop-target')+1], str(target.resolve()))
            self.assertEqual(command[command.index('--mobile-config')+1], str(self.config.resolve()))
            execution.write_text(json.dumps(dict(status='completed')))
            return SimpleNamespace(wait=lambda: 0)
        self.process.side_effect = start
        result = dispatch(self.root, Path(preview['plan']), self.robot, move=True, stop_after='grasp',
                          mobile_config=self.config, drop_target=target, out=execution)
        self.assertEqual(result['status'], 'completed')
        self.process.assert_called_once()

    def test_missing_drop_confirmation_is_not_reported_as_completed(self):
        pose = self.saved_drop()
        self.closing_checked = True
        def execute_or_check(*args, **kwargs):
            if kwargs.get('move'):
                return dict(status='completed')
            return dispatch(*args, **kwargs)
        self.dispatch.side_effect = execute_or_check
        with self.assertRaisesRegex(ValueError, 'did not confirm basket arrival'):
            self.run_pick(move=True, drop_bin='left', drop_pose_file=pose)
        self.assertEqual(json.loads((self.out/'pick.json').read_text())['status'], 'failed')

    def test_wrong_setup_is_rejected_before_capture(self):
        self.setup.write_text('{"different": true}')
        with self.assertRaisesRegex(ValueError, 'rebuild with the selected'):
            self.run_pick()
        self.capture.assert_not_called()
        self.pipeline.assert_not_called()

    def test_wrong_camera_profile_is_rejected_before_capture(self):
        self.config.write_text('[camera]\nserial = "other"\n')
        with self.assertRaisesRegex(ValueError, 'camera serial'):
            self.run_pick()
        self.capture.assert_not_called()

    def test_pipeline_error_keeps_failed_stage_and_never_executes(self):
        self.pipeline.side_effect = ValueError('No collision-free grasp preview')
        with self.assertRaisesRegex(ValueError, 'collision-free'):
            self.run_pick(move=True)
        self.dispatch.assert_not_called()
        log = json.loads((self.out/'pick.json').read_text())
        self.assertEqual(log['failed_stage'], 'pipeline')
        self.assertEqual(log['status'], 'failed')
        self.assertTrue((self.out/'base-frame.npz').is_file())

    def test_invalid_roi_or_age_never_captures(self):
        with self.assertRaisesRegex(ValueError, '--box'):
            self.run_pick(box=[10, 10, 5, 20])
        with self.assertRaisesRegex(ValueError, '--max-age'):
            self.run_pick(max_age=float('nan'))
        self.capture.assert_not_called()

    def test_click_selection_reaches_pipeline_without_requesting_motion(self):
        result = self.run_pick(box=None, interactive=True)
        self.assertTrue(self.pipeline.call_args.kwargs['interactive'])
        self.assertEqual(result['selection_mode'], 'interactive')
        self.assertNotIn('move', self.dispatch.call_args.kwargs)
        self.process.assert_not_called()

    def test_noise_trial_records_history_request_and_still_obeys_execution_gates(self):
        result = self.run_pick(closing_noise_tolerant=True)
        self.assertEqual(result['status'], 'preview')
        self.assertTrue(self.capture.call_args.kwargs['save_history'])
        self.assertTrue(self.pipeline.call_args.kwargs['closing_noise_tolerant'])
        self.assertFalse(result['execution_check']['ready'])
        self.process.assert_not_called()

    def test_cli_noise_trial_keeps_explicit_preview_mode(self):
        from capstone_curobo.app import main
        with patch('capstone_curobo.app.prepare_runtime'), \
             patch('capstone_curobo.picking.pick_rgbd', return_value={}) as run:
            main(['pick-rgbd', '--closing-noise-tolerant', '--no-move', '--no-view', '--out', str(self.root/'noise-cli')])
        self.assertTrue(run.call_args.kwargs['closing_noise_tolerant'])
        self.assertFalse(run.call_args.kwargs['move'])

    def test_click_selection_and_manual_box_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, '--select and --box'):
            self.run_pick(interactive=True)
        self.capture.assert_not_called()

    def test_roi_must_fit_the_captured_native_depth(self):
        with self.assertRaisesRegex(ValueError, '160x120'):
            self.run_pick(box=[50, 35, 600, 400])
        self.pipeline.assert_not_called()
        self.dispatch.assert_not_called()

    def test_cli_defaults_to_move_click_selection_native_inference_and_120_seconds(self):
        from capstone_curobo.app import ROOT, main
        self.dispatch.reset_mock()
        with patch('capstone_curobo.app.prepare_runtime'), \
             patch('capstone_curobo.picking.pick_rgbd', return_value={}) as run:
            main(['pick-rgbd', '--no-view', '--out', str(self.root/'cli')])
        args = run.call_args.kwargs
        self.assertTrue(args['move'])
        self.assertTrue(args['interactive'])
        self.assertTrue(args['fast'])
        self.assertEqual(args['max_age'], 120.)
        self.assertIsNone(args['box'])
        self.assertEqual(args['stop_after'], 'grasp')
        from capstone_curobo.profiles import active_profile
        profile = active_profile(ROOT)
        self.assertEqual(args['setup_path'], profile['setup'])
        self.assertEqual(args['handeye_path'], profile['handeye_file'])
        self.assertEqual(args['robot'], profile['robot'])
        self.assertEqual(args['mobile_config'], profile['mobile_config'])

    def test_cli_all_defaults_to_object_prompt_without_clicking(self):
        from capstone_curobo.app import main
        with patch('capstone_curobo.app.prepare_runtime'), \
             patch('capstone_curobo.picking.pick_rgbd', return_value={}) as run:
            self.assertEqual(main(['pick-rgbd', '--all', '--drop-bin', 'left', '--no-move',
                                   '--no-view', '--out', str(self.root/'batch-cli')]), 0)
        self.assertTrue(run.call_args.kwargs['pick_all'])
        self.assertEqual(run.call_args.kwargs['prompt'], 'object')
        self.assertEqual(run.call_args.kwargs['object_confidence'], .05)
        self.assertFalse(run.call_args.kwargs['interactive'])
        self.assertFalse(run.call_args.kwargs['move'])

    def test_cli_default_pick_speed_is_four_and_does_not_change_manual_default(self):
        from capstone_curobo.app import main
        from capstone_curobo.motion_settings import load_motion_settings
        observed = []
        def run(*args, **options):
            observed.append(load_motion_settings().record())
            self.assertTrue(options['lookahead'])
            return {}
        with patch('capstone_curobo.app.prepare_runtime'), \
             patch('capstone_curobo.picking.pick_rgbd', side_effect=run):
            self.assertEqual(main(['pick-rgbd','--no-view','--out',str(self.root/'double-default')]),0)
        self.assertEqual(observed[0]['speed_scale'],4.)
        self.assertEqual(observed[0]['max_velocity_rad_s'],.8)
        self.assertEqual(observed[0]['controller_speed_percent'],40)
        self.assertEqual(load_motion_settings().speed_scale,2.)

    def test_cli_text_prompt_can_pick_one_object_without_clicking(self):
        from capstone_curobo.app import main
        with patch('capstone_curobo.app.prepare_runtime'), \
             patch('capstone_curobo.picking.pick_rgbd', return_value={}) as run:
            main(['pick-rgbd', '--prompt', 'object', '--no-move', '--no-view',
                  '--out', str(self.root/'prompt-cli')])
        self.assertFalse(run.call_args.kwargs['interactive'])
        self.assertFalse(run.call_args.kwargs['pick_all'])

    def test_cli_prompt_starts_segmentation_viewer_alongside_3d(self):
        from capstone_curobo.app import main
        with patch('capstone_curobo.app.prepare_runtime'), \
             patch('capstone_curobo.picking.pick_rgbd', return_value={}), \
             patch('capstone_curobo.diagnostics.start_viewer', return_value=dict(pid=11, log='3d.log')) as three_d, \
             patch('capstone_curobo.diagnostics.start_prompt_viewer', return_value=dict(pid=12)) as two_d:
            main(['pick-rgbd', '--prompt', 'object', '--no-move', '--out', str(self.root/'prompt-with-view')])
        three_d.assert_called_once()
        two_d.assert_called_once_with(self.root/'prompt-with-view')

    def test_cli_no_view_also_suppresses_segmentation_window(self):
        from capstone_curobo.app import main
        with patch('capstone_curobo.app.prepare_runtime'), \
             patch('capstone_curobo.picking.pick_rgbd', return_value={}), \
             patch('capstone_curobo.diagnostics.start_prompt_viewer') as two_d:
            main(['pick-rgbd', '--all', '--drop-bin', 'left', '--no-move', '--no-view',
                  '--out', str(self.root/'prompt-without-view')])
        two_d.assert_not_called()

    def test_reopening_segmentation_does_not_prepare_gpu_or_devices(self):
        from capstone_curobo.app import main
        with patch('capstone_curobo.app.prepare_runtime') as runtime, \
             patch('capstone_curobo.prompt_viewer.serve') as serve:
            main(['review-segmentation', str(self.out), '--no-browser'])
        serve.assert_called_once_with(self.out, port=0, open_browser=False)
        runtime.assert_not_called()
        self.clock_limit.assert_not_called()
        self.capture.assert_not_called()

    def test_cli_incomplete_batch_exits_nonzero(self):
        from capstone_curobo.app import main
        with patch('capstone_curobo.app.prepare_runtime'), \
             patch('capstone_curobo.picking.pick_rgbd', return_value=dict(status='incomplete')):
            code = main(['pick-rgbd', '--all', '--drop-bin', 'left', '--no-move',
                         '--no-view', '--out', str(self.root/'incomplete-cli')])
        self.assertEqual(code, 2)

    def test_cli_invalid_batch_stops_before_gpu_or_hardware(self):
        from capstone_curobo.app import main
        for args in [['--all'], ['--all', '--drop-bin', 'left', '--select'],
                     ['--all', '--drop-bin', 'left', '--snapshot', '/saved.npz']]:
            with self.subTest(args=args), self.assertRaises(SystemExit):
                main(['pick-rgbd', *args])
        self.capture.assert_not_called()
        self.clock_limit.assert_not_called()

    def test_text_empty_scene_does_not_dispatch_a_plan(self):
        self.pipeline.side_effect = None
        self.pipeline.return_value = dict(status='empty', selection=dict(candidates=[]))
        result = self.run_pick(box=None, prompt='object', allow_empty=True)
        self.assertEqual(result['status'], 'empty')
        self.dispatch.assert_not_called()
        self.assertFalse((self.out/'pipeline/plan.json').exists())

    def test_pinned_park_target_reaches_execution_and_requires_return_confirmation(self):
        pose = self.saved_drop()
        park = self.root/'park.json'
        park.write_text(json.dumps(dict(version=1, arm=dict(adapter_serial='test-drop'),
                                       joints_rad=[0.]*6, tray_yaw_deg=0.)))
        self.closing_checked = True
        def execute_or_check(*args, **kwargs):
            if kwargs.get('move'):
                return dict(status='completed', drop=dict(status='completed', target_reached=True,
                    gripper_opened=True), **{'return': dict(target_reached=True, gripper_opened=True)})
            return dispatch(*args, **kwargs)
        self.dispatch.side_effect = execute_or_check
        result = self.run_pick(move=True, drop_bin='left', drop_pose_file=pose,
                              return_to_park=True, park_pose_file=park)
        self.assertTrue(result['return']['target_reached'])
        self.assertEqual(self.dispatch.call_args.kwargs['park_target'], self.out/'park-target.json')
        self.assertEqual(json.loads((self.out/'park-target.json').read_text()), json.loads(park.read_text()))

    def test_cli_negative_switches_restore_preview_automatic_and_regular_inference(self):
        from capstone_curobo.app import main
        with patch('capstone_curobo.app.prepare_runtime'), \
             patch('capstone_curobo.picking.pick_rgbd', return_value={}) as run:
            main(['pick-rgbd', '--no-move', '--no-select', '--no-fast', '--max-age', '30',
                  '--no-view', '--out', str(self.root/'explicit-preview')])
        options = run.call_args.kwargs
        self.assertFalse(options['move'])
        self.assertFalse(options['interactive'])
        self.assertFalse(options['fast'])
        self.assertEqual(options['max_age'], 30.)

    def test_cli_manual_box_bypasses_default_click_selection(self):
        from capstone_curobo.app import main
        with patch('capstone_curobo.app.prepare_runtime'), \
             patch('capstone_curobo.picking.pick_rgbd', return_value={}) as run:
            main(['pick-rgbd', '--box', '50', '35', '110', '85', '--no-move', '--no-view',
                  '--out', str(self.root/'manual-box')])
        self.assertEqual(run.call_args.kwargs['box'], [50, 35, 110, 85])
        self.assertFalse(run.call_args.kwargs['interactive'])

    def test_cli_legacy_positive_switches_are_still_accepted(self):
        from capstone_curobo.app import main
        with patch('capstone_curobo.app.prepare_runtime'), \
             patch('capstone_curobo.picking.pick_rgbd', return_value={}) as run:
            main(['pick-rgbd', '--move', '--select', '--max-age', '120', '--fast', '--no-view',
                  '--out', str(self.root/'legacy-options')])
        options = run.call_args.kwargs
        self.assertTrue(options['move'])
        self.assertTrue(options['interactive'])
        self.assertTrue(options['fast'])
        self.assertEqual(options['max_age'], 120.)

    def test_cli_speed_override_applies_during_pick_and_is_restored(self):
        from capstone_curobo.app import main
        from capstone_curobo.motion_settings import load_motion_settings
        observed = []
        def run(*args, **kwargs):
            observed.append(load_motion_settings().max_velocity_rad_s)
            return {}
        before = load_motion_settings().record()
        with patch('capstone_curobo.app.prepare_runtime'), \
             patch('capstone_curobo.picking.pick_rgbd', side_effect=run):
            self.assertEqual(main(['pick-rgbd', '--no-view', '--speed-scale', '1',
                                   '--out', str(self.root/'speed-cli')]), 0)
        self.assertEqual(observed, [.2])
        self.assertEqual(load_motion_settings().record(), before)

    def test_no_coordinates_requests_automatic_selection(self):
        result = self.run_pick(box=None)
        self.assertEqual(result['selection_mode'], 'automatic')
        self.assertIsNone(self.pipeline.call_args.kwargs['box'])
        self.assertIsNone(self.pipeline.call_args.kwargs['support_z'])
        self.process.assert_not_called()

    def test_cli_starts_independent_viewer_by_default(self):
        from capstone_curobo.app import main
        with patch('capstone_curobo.app.prepare_runtime'), \
             patch('capstone_curobo.diagnostics.start_viewer', return_value=dict(pid=123, log='viewer.log')) as viewer, \
             patch('capstone_curobo.picking.pick_rgbd', return_value={}):
            main(['pick-rgbd', '--out', str(self.root/'with-viewer')])
        viewer.assert_called_once()
        self.assertEqual(viewer.call_args.args[0], self.root/'with-viewer')
        self.process.assert_not_called()


if __name__ == '__main__':
    unittest.main()
