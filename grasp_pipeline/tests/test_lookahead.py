import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from capstone_curobo.frames import synthetic_frame
from capstone_curobo.gripper_collision import POLICY
from capstone_curobo.lookahead import save_scene, load_objects, verify_target, reuse_candidate, LookaheadPlanner
from capstone_curobo.motion_settings import load_motion_settings
from capstone_curobo.object_cloud import observed_object_cloud


class LookaheadTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name)
        self.source = self.out/'source'
        self.source.mkdir()
        self.frame = synthetic_frame()
        self.frame.meta.update(world_frame='base_link', camera_serial='camera', handeye_sha256='eye',
                               q_capture=[0.]*6, robot_stationary=True, host_monotonic_s=100.,
                               joint_offsets_rad=[0.]*6, synthetic=False, calibration_verified=True)
        self.frame.depth_m[20:40, 20:40] = .55
        self.frame.depth_m[80:100, 115:140] = .56
        self.frame.save(self.source/'frame.npz')
        self.objects = []
        for index, depth in enumerate((.54, .55, .56)):
            mask = self.frame.depth_m == np.float32(depth)
            cloud = observed_object_cloud(self.frame, mask)
            uv = self.frame.points(mask)[1]
            self.objects.append(dict(mask=mask, points=cloud.points, object_cloud=cloud,
                box=[*uv.min(0).tolist(), *(uv.max(0)+1).tolist()], seed=uv[len(uv)//2].tolist(),
                centroid_m=cloud.points.mean(0).tolist(), distance_m=.2+index*.1,
                pixels=int(mask.sum()), source_index=index, sam3=dict(prompt='object', score=.9)))
        self.scene = save_scene(self.frame, self.objects, self.source)
        self.context = dict(config_sha256='model')

    def fresh(self):
        frame = copy.deepcopy(self.frame)
        frame.meta['host_monotonic_s'] = 200.
        return frame

    def prepared(self):
        out = self.out/'prepared'
        out.mkdir()
        phase = dict(joint_names=[f'joint{i}' for i in range(1, 7)],
                     position=[[0.]*6, [.001]*6], dt_s=.025, time_s=[0., .025])
        plan = dict(model_sha256='model', physical_model=self.context,
                    motion_settings=load_motion_settings().record(),
                    phases=dict(approach=phase, grasp=copy.deepcopy(phase)),
                    planned_stop_after='grasp', observation=copy.deepcopy(self.frame.meta),
                    object_cloud=self.objects[0]['object_cloud'].report,
                    gripper_collision_policy=POLICY, gripper_collision_checked=True)
        (out/'plan.json').write_text(json.dumps(plan))
        (out/'selection.json').write_text('{"prompt":"object"}')
        np.savez(out/'grasps.npz', poses=np.eye(4)[None], scores=[.9], points=self.objects[0]['points'],
                 meta=json.dumps(self.frame.meta))
        return dict(pipeline=str(out), scene=str(self.scene), scene_index=0), plan

    def test_prepared_cloud_and_masks_remain_identical_to_initial_sam3_input(self):
        scene, objects = load_objects(self.scene, [1])
        self.assertEqual(len(objects), 1)
        np.testing.assert_array_equal(objects[0]['points'], self.objects[1]['points'])
        np.testing.assert_array_equal(objects[0]['mask'], self.objects[1]['mask'])
        self.assertEqual(objects[0]['object_cloud'].report, self.objects[1]['object_cloud'].report)

    def test_unchanged_target_passes_new_observation_geometry_check(self):
        obj, mask, check = verify_target(self.scene, 0, self.fresh())
        self.assertEqual(obj['scene_index'], 0)
        self.assertEqual(check['coverage'], 1.)
        self.assertGreaterEqual(mask.sum(), 80)

    def test_removed_or_moved_target_is_never_reused(self):
        for removed in (True, False):
            frame = self.fresh()
            mask = self.objects[0]['mask']
            frame.depth_m[mask] = .6
            if not removed:
                frame.depth_m[45:75, 83:107] = .54
            with self.subTest(removed=removed), self.assertRaisesRegex(ValueError, 'disappeared|changed'):
                verify_target(self.scene, 0, frame)

    def test_different_calibration_rejects_cache_before_any_planner_call(self):
        frame = self.fresh()
        frame.meta['handeye_sha256'] = 'other'
        with self.assertRaisesRegex(ValueError, 'calibration/device changed'):
            verify_target(self.scene, 0, frame)

    def test_next_initial_target_is_selected_and_background_process_is_started(self):
        manager = LookaheadPlanner(self.out, self.out/'run')
        process = Mock(pid=123, returncode=0)
        with patch('capstone_curobo.lookahead.subprocess.Popen', return_value=process) as spawn:
            status = manager.start(self.scene, [self.objects[0]['centroid_m']])
            self.assertEqual(status['scene_index'], 1)
            spawn.assert_called_once()
            process.wait.assert_not_called()  # Parent can immediately execute the current pick.
            directory = Path(status['directory'])
            (directory/'result.json').write_text(json.dumps(dict(ready=True, pipeline='prepared')))
            self.assertEqual(manager.take()['pipeline'], 'prepared')
            process.wait.assert_called_once_with(timeout=300.)

    def test_completed_initial_targets_do_not_start_another_worker(self):
        manager = LookaheadPlanner(self.out, self.out/'run')
        with patch('capstone_curobo.lookahead.subprocess.Popen') as spawn:
            result = manager.start(self.scene, [obj['centroid_m'] for obj in self.objects])
        self.assertFalse(result['started'])
        spawn.assert_not_called()

    def test_pending_lookahead_can_be_checked_without_waiting(self):
        manager = LookaheadPlanner(self.out, self.out/'run')
        manager.process = process = Mock()
        process.poll.return_value = None
        self.assertIsNone(manager.take(wait=False))
        process.wait.assert_not_called()
        self.assertIs(manager.process, process)

    def test_cancelled_worker_is_reaped_before_queued_gpu_requests_are_drained(self):
        manager=LookaheadPlanner(self.out,self.out/'run')
        manager.job=self.out/'job'
        manager.job.mkdir()
        process=Mock()
        process.poll.return_value=None
        manager.process=process
        with patch('capstone_curobo.gpu_clock.wait_for_gpu_idle') as drain:
            manager.close(cancel=True)
        process.terminate.assert_called_once()
        process.wait.assert_called_once_with(timeout=10.)
        drain.assert_called_once_with(cancel=True)
        self.assertIsNone(manager.process)
        self.assertTrue(json.loads((manager.job/'result.json').read_text())['cancelled'])

    def test_fixed_sort_cancels_lookahead_without_stopping_resident_models(self):
        manager = LookaheadPlanner(self.out, self.out/'run', retain_runtime=True)
        manager.job = self.out/'job'
        manager.job.mkdir()
        manager.process = process = Mock()
        process.poll.return_value = None
        with patch('capstone_curobo.gpu_clock.drain_gpu_requests') as drain, \
             patch('capstone_curobo.gpu_clock.wait_for_gpu_idle') as stop_workers:
            drain.side_effect = lambda **_: process.wait.assert_called_once_with(timeout=10.)
            manager.close(cancel=True)
        process.terminate.assert_called_once()
        drain.assert_called_once_with(cancel=True)
        stop_workers.assert_not_called()

    def test_cached_plan_gets_fresh_observation_only_after_complete_revalidation(self):
        candidate, original = self.prepared()
        out = self.out/'accepted'
        out.mkdir()
        gripper = dict(policy=POLICY, ok=True, model_sha256='model',
                       target_points_sha256=self.objects[0]['object_cloud'].report['points_sha256'])
        responses = [dict(service=dict(reused=True)),
                     dict(ok=True, gripper=gripper, current_gripper=gripper,
                          trajectory=dict(ok=True), service=dict(reused=True))]
        with patch('capstone_curobo.physical.model_context', return_value=self.context), \
             patch('capstone_curobo.robot_model.RobotGeometry') as geometry, \
             patch('capstone_curobo.planner_service.ensure_service'), \
             patch('capstone_curobo.planner_service.rpc', side_effect=responses) as rpc, \
             patch('capstone_curobo.lookahead.publish_current_review'):
            geometry.return_value.observation_mask.return_value = np.zeros(self.frame.depth_m.shape, bool)
            result = reuse_candidate(candidate, self.fresh(), out, self.out/'robot.yml', np.eye(4))
        self.assertTrue(result['lookahead']['reused'])
        self.assertEqual([call.args[0]['action'] for call in rpc.call_args_list], ['map', 'validate'])
        plan = json.loads((out/'plan.json').read_text())
        self.assertEqual(plan['observation']['host_monotonic_s'], 200.)
        self.assertEqual(plan['lookahead']['original_observation']['host_monotonic_s'], 100.)
        self.assertEqual(plan['phases'], original['phases'])
        self.assertEqual(json.loads((out/'candidates/000/plan.json').read_text()), plan)
        self.assertTrue((out/'candidates/000/grasps.npz').is_file())

    def test_current_collision_rejects_cached_path_without_refreshing_old_plan(self):
        candidate, original = self.prepared()
        out = self.out/'rejected'
        out.mkdir()
        with patch('capstone_curobo.physical.model_context', return_value=self.context), \
             patch('capstone_curobo.robot_model.RobotGeometry') as geometry, \
             patch('capstone_curobo.planner_service.ensure_service'), \
             patch('capstone_curobo.planner_service.rpc', side_effect=[dict(service={}), dict(ok=False)]):
            geometry.return_value.observation_mask.return_value = np.zeros(self.frame.depth_m.shape, bool)
            with self.assertRaisesRegex(ValueError, 'current scene collision'):
                reuse_candidate(candidate, self.fresh(), out, self.out/'robot.yml', np.eye(4))
        self.assertFalse((out/'plan.json').exists())
        self.assertEqual(json.loads((out/'prepared-plan.json').read_text())['observation'], original['observation'])

    def test_cached_path_is_retimed_to_fresh_firmware_limits_before_revalidation(self):
        from test_firmware_timing import sharp_phase, limits
        from capstone_curobo.firmware_timing import check_firmware_timing
        candidate, plan = self.prepared()
        plan['phases']['approach'] = sharp_phase()
        source = Path(candidate['pipeline'])/'plan.json'
        source.write_text(json.dumps(plan))
        original = source.read_text()
        fresh = self.fresh()
        fresh.meta['firmware_limits'] = limits()
        out = self.out/'retimed'
        out.mkdir()
        gripper = dict(policy=POLICY, ok=True, model_sha256='model',
                       target_points_sha256=self.objects[0]['object_cloud'].report['points_sha256'])
        responses = [dict(service={}), dict(ok=True, gripper=gripper, current_gripper=gripper,
                                           trajectory=dict(ok=True), service={})]
        with patch('capstone_curobo.physical.model_context', return_value=self.context), \
             patch('capstone_curobo.robot_model.RobotGeometry') as geometry, \
             patch('capstone_curobo.planner_service.ensure_service'), \
             patch('capstone_curobo.planner_service.rpc', side_effect=responses), \
             patch('capstone_curobo.lookahead.publish_current_review'):
            geometry.return_value.observation_mask.return_value = np.zeros(self.frame.depth_m.shape, bool)
            reuse_candidate(candidate, fresh, out, self.out/'robot.yml', np.eye(4))
        saved = json.loads((out/'plan.json').read_text())
        check_firmware_timing(saved['phases'], limits())
        self.assertGreater(saved['phases']['approach']['dt_s'], .012)
        self.assertEqual(saved['phases']['approach']['position'], plan['phases']['approach']['position'])
        self.assertEqual(source.read_text(), original)
        self.assertEqual(saved['observation']['firmware_limits'], limits())

    def test_park_start_mismatch_never_reaches_gpu_validation(self):
        candidate, _ = self.prepared()
        fresh = self.fresh()
        fresh.meta['q_capture'][0] = .0751
        with patch('capstone_curobo.physical.model_context', return_value=self.context), \
             patch('capstone_curobo.planner_service.rpc') as rpc:
            with self.assertRaisesRegex(ValueError, 'Park return differs'):
                reuse_candidate(candidate, fresh, self.out, self.out/'robot.yml', np.eye(4))
        rpc.assert_not_called()


if __name__ == '__main__':
    unittest.main()
