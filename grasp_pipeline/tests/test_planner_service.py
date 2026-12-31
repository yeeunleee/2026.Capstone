from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import tempfile
import json
import threading
import time
import unittest
import numpy as np

from capstone_curobo.planner_service import PlannerPool, rpc, status, stop, serve, source_signature
from capstone_curobo.motion_settings import speed_scale_environment


class PlannerServiceTests(unittest.TestCase):
    def test_resident_planning_receives_captured_joint_dynamic_limits(self):
        from capstone_curobo.frames import synthetic_frame
        from test_firmware_timing import limits
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            frame = synthetic_frame()
            frame.meta['firmware_limits'] = limits()
            frame.save(out/'frame.npz')
            np.savez(out/'object.npz', points=np.zeros((5, 3)))
            np.savez(out/'grasps.npz', poses=np.eye(4)[None], scores=[.9])
            (out/'selection.json').write_text(json.dumps(dict(planning_order=[0], candidates=[])))
            pool = PlannerPool()
            planner = MagicMock()
            planner.preview_grasps.return_value = {}
            pool.acquire = MagicMock(return_value=(planner, {}))
            with patch('capstone_curobo.runtime_client.require_gpu_clock_limit'), \
                 patch('capstone_curobo.app.prepare_runtime'), \
                 patch('capstone_curobo.planning.load_esdf', return_value=('grid', frame.meta['world_frame'])), \
                 patch('capstone_curobo.gripper_collision.GripperCollisionChecker'):
                result = pool.plan(dict(robot='robot.yml', frame=str(out/'frame.npz'), map='map.npz',
                    object=str(out/'object.npz'), grasps=str(out/'grasps.npz'), selection=str(out/'selection.json'),
                    diagnostics=str(out/'diagnostics.json'), q=[0.]*6, transform=np.eye(4).tolist(), stop_after='grasp'))
            self.assertEqual(planner.preview_grasps.call_args.kwargs['firmware_limits'], limits())
            self.assertEqual(result['plan']['observation']['firmware_limits'], limits())

    def test_cached_validation_checks_world_path_and_both_original_and_current_target(self):
        from capstone_curobo.frames import synthetic_frame
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            frame = synthetic_frame()
            frame.save(out/'frame.npz')
            (out/'plan.json').write_text('{"phases": {}}')
            original = np.array([[0.,0.,.5],[.01,0.,.5],[0.,.01,.5],[0.,0.,.51]],np.float32)
            current = original+.001
            np.savez(out/'object.npz',points=original,current_points=current)
            pool = PlannerPool()
            planner = MagicMock()
            planner.validate_saved_plan.return_value = dict(ok=True)
            pool.acquire = MagicMock(return_value=(planner, {}))
            with patch('capstone_curobo.runtime_client.require_gpu_clock_limit'), \
                 patch('capstone_curobo.app.prepare_runtime'), \
                 patch('capstone_curobo.planning.load_esdf', return_value=('grid',frame.meta['world_frame'])), \
                 patch('capstone_curobo.gripper_collision.GripperCollisionChecker') as checker:
                checker.return_value.check_plan.return_value = dict(ok=True)
                result = pool.validate(dict(robot='robot.yml',frame=str(out/'frame.npz'),map='map.npz',
                    plan=str(out/'plan.json'),object=str(out/'object.npz'),transform=np.eye(4).tolist()))
            self.assertTrue(result['ok'])
            planner.validate_saved_plan.assert_called_once_with(dict(phases={}))
            self.assertEqual(checker.call_count, 2)
            np.testing.assert_array_equal(checker.call_args_list[0].args[2], original)
            np.testing.assert_array_equal(checker.call_args_list[1].args[2], current)

    def test_resident_mapper_resets_every_observation_and_exclusion_mask(self):
        from capstone_curobo.frames import synthetic_frame
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/'frame.npz'
            frame = synthetic_frame()
            frame.save(source)
            first = np.zeros(frame.depth_m.shape, bool)
            second = np.ones(frame.depth_m.shape, bool)
            pool = PlannerPool()
            with patch('capstone_curobo.runtime_client.require_gpu_clock_limit'), \
                 patch('capstone_curobo.app.prepare_runtime'), \
                 patch('capstone_curobo.mapping.SceneMapper') as factory:
                factory.return_value.save.return_value = {'frames': 1}
                for index, mask in enumerate([first, second]):
                    excluded = root/f'excluded-{index}.npy'
                    np.save(excluded, mask)
                    stats = pool.map_frame(dict(frame=str(source), excluded=str(excluded), out=str(root/str(index))))
                    self.assertEqual(stats['service']['reused'], index == 1)
                    np.testing.assert_array_equal(factory.return_value.integrate.call_args.kwargs['excluded'], mask)
                factory.assert_called_once()
                factory.return_value.reset.assert_called_once()

    def test_speed_override_invalidates_the_existing_service(self):
        with speed_scale_environment(1.):
            slow = source_signature()
        with speed_scale_environment(2.):
            fast = source_signature()
        self.assertNotEqual(slow, fast)

    def test_same_model_reuses_planner_and_always_replaces_observed_world(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            urdf = root/'robot.urdf'; urdf.write_text('first geometry')
            robot = root/'robot.yml'; robot.write_text(f'robot_cfg:\n  kinematics:\n    urdf_path: {urdf}\n')
            factory = MagicMock(side_effect=lambda *a, **k: MagicMock())
            pool = PlannerPool(factory)
            first, cold = pool.acquire(robot, 'old scene')
            second, warm = pool.acquire(robot, 'new scene')
            self.assertIs(first, second)
            self.assertFalse(cold['reused']); self.assertTrue(warm['reused'])
            factory.assert_called_once()
            first.update_grid.assert_called_once_with('new scene')
            urdf.write_text('changed geometry')
            third, changed = pool.acquire(robot, 'third scene')
            self.assertIsNot(third, first)
            self.assertFalse(changed['reused'])
            first.close.assert_called_once()
            pool.close(); third.close.assert_called_once()

    def test_private_rpc_stays_responsive_and_serializes_planning(self):
        class Engine:
            planner = None
            active = maximum = 0
            started = threading.Event()
            closed = False
            def plan(self, request):
                if request['value'] < 0:
                    from capstone_curobo.planning import GraspPlanningError
                    raise GraspPlanningError('No path', dict(stage='path', motion_commands_sent=False))
                self.active += 1; self.maximum = max(self.maximum, self.active)
                self.started.set()
                time.sleep(.1)
                self.active -= 1
                return dict(value=request['value'])
            def close(self): self.closed = True
        engine = Engine()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'private/service.sock'
            thread = threading.Thread(target=lambda: serve(path=path, engine=engine, idle_timeout=5), daemon=True)
            thread.start()
            deadline = time.monotonic()+5
            while not status(path=path)['running']:
                if time.monotonic() > deadline: self.fail('RPC startup timeout')
                time.sleep(.01)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            with self.assertRaisesRegex(RuntimeError, 'already owns'):
                serve(path=path, engine=Engine(), idle_timeout=5)
            self.assertTrue(status(path=path)['running'])
            answers = []
            workers = [threading.Thread(target=lambda i=i: answers.append(rpc(dict(action='plan', value=i), path=path))) for i in range(2)]
            try:
                for worker in workers: worker.start()
                self.assertTrue(engine.started.wait(1))
                self.assertTrue(status(path=path)['running'])
                for worker in workers: worker.join(3)
                self.assertEqual(sorted(x['value'] for x in answers), [0, 1])
                self.assertEqual(engine.maximum, 1)
                with self.assertRaisesRegex(ValueError, 'Unknown planner action'):
                    rpc(dict(action='invalid'), path=path)
                from capstone_curobo.planning import GraspPlanningError
                with self.assertRaises(GraspPlanningError) as error:
                    rpc(dict(action='plan', value=-1), path=path)
                self.assertEqual(error.exception.diagnostics['stage'], 'path')
                self.assertTrue(status(path=path)['running'])
            finally:
                stop(path=path); thread.join(3)
            self.assertTrue(engine.closed)
            self.assertFalse(path.exists())

    def test_grid_layout_change_rebuilds_incompatible_cuda_planner(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            urdf = root/'robot.urdf'; urdf.write_text('geometry')
            robot = root/'robot.yml'; robot.write_text(f'robot_cfg:\n  kinematics:\n    urdf_path: {urdf}\n')
            factory = MagicMock(side_effect=lambda *a, **k: MagicMock())
            pool = PlannerPool(factory)
            first = SimpleNamespace(dims=[1., 1., 1.], voxel_size=.02, feature_tensor=np.zeros(10, np.float32))
            changed = SimpleNamespace(dims=[2., 1., 1.], voxel_size=.02, feature_tensor=np.zeros(20, np.float32))
            planner, _ = pool.acquire(robot, first)
            replacement, state = pool.acquire(robot, changed)
            self.assertFalse(state['reused'])
            self.assertIsNot(planner, replacement)
            planner.close.assert_called_once()
            pool.close()
