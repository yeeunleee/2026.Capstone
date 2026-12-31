import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
from contextlib import nullcontext

import numpy as np

from capstone_curobo.diagnostics import atomic_json, ik_details, save_npz
from capstone_curobo.viewer import candidate_rows, filtered_rows
from capstone_curobo.grasping import GraspGenerator


class ViewerDataTests(unittest.TestCase):
    def test_raw_ids_keep_actual_topk_order_and_untried_candidates(self):
        raw = dict(poses=np.repeat(np.eye(4)[None], 4, axis=0),
                   scores=np.array([.2, .95, .9, .8]), source_ids=np.array([10, 20, 30, 40]),
                   selected_source_ids=np.array([20, 30]), threshold=np.array(.7))
        diag = dict(candidates=[dict(index=0, ik=dict(success=False), failed_stage='inverse_kinematics')])
        rows = candidate_rows({}, raw, diag, {})
        by_id = {row['source_id']: row for row in rows}
        self.assertEqual(by_id[10]['state'], 'threshold')
        self.assertEqual(by_id[40]['state'], 'outside_topk')
        self.assertEqual(by_id[20]['state'], 'ik_failed')
        self.assertEqual(by_id[30]['state'], 'untried')
        self.assertEqual([row['source_id'] for row in filtered_rows(rows, '상위 20개')], [20, 30])

    def test_success_stops_search_without_marking_later_candidates_failed(self):
        grasps = dict(poses=np.repeat(np.eye(4)[None], 3, axis=0), scores=np.array([.95, .9, .8]))
        rows = candidate_rows(grasps, {}, dict(candidates=[dict(index=0, status='selected')]),
                              dict(goalset_index=0))
        self.assertEqual([row['state'] for row in rows], ['selected', 'untried', 'untried'])
        self.assertFalse(any(row['raw_available'] for row in rows))

    def test_arm_preview_with_failed_closing_is_not_shown_as_selected(self):
        grasps = dict(poses=np.eye(4)[None], scores=np.array([.9]))
        rows = candidate_rows(grasps, {}, dict(candidates=[dict(index=0, status='closing_failed')]),
                              dict(goalset_index=0, closing_sweep_collision_checked=False))
        self.assertEqual(rows[0]['state'], 'closing_failed')

    def test_failed_gripper_prefilter_and_preview_have_their_own_state(self):
        grasps = dict(poses=np.repeat(np.eye(4)[None], 2, axis=0), scores=np.array([.9, .8]))
        diag = dict(candidates=[dict(index=i, status='gripper_failed', failed_stage='gripper_collision') for i in range(2)])
        rows = candidate_rows(grasps, {}, diag, dict(goalset_index=1, gripper_collision_checked=False))
        self.assertTrue(all(row['state'] == 'gripper_failed' for row in rows))
        self.assertEqual(len(filtered_rows(rows, '그리퍼 충돌')), 2)

    def test_legacy_path_status_and_missing_diagnostics(self):
        grasps = dict(poses=np.eye(4)[None], scores=np.array([.9]))
        rows = candidate_rows(grasps, {}, dict(candidates=[dict(index=0, failed_stage='path', status='approach failed')]), {})
        self.assertEqual(rows[0]['state'], 'path_failed')
        self.assertEqual(candidate_rows({}, {}, {}, {}), [])

    def test_new_policy_shows_view_order_and_budget_exclusions(self):
        grasps = dict(poses=np.repeat(np.eye(4)[None], 3, axis=0), scores=np.array([.99, .8, .2]))
        diag = dict(planning_order=[1], candidate_metadata=[
            dict(score=.99, view_angle_deg=80., eligible=True),
            dict(score=.8, view_angle_deg=55., eligible=True),
            dict(score=.2, view_angle_deg=5., eligible=True)], candidates=[dict(index=1, status='selected')])
        rows = candidate_rows(grasps, {}, diag, dict(goalset_index=1))
        self.assertEqual([r['rank'] for r in rows], [1, 2, 0])
        self.assertEqual(rows[0]['state'], 'selected')
        self.assertEqual(rows[1]['state'], 'budget_excluded')
        self.assertEqual([r['rank'] for r in filtered_rows(rows, '계획 후보')], [1])

    def test_ik_details_copy_solution_and_handle_missing_fields(self):
        q = np.arange(6, dtype=np.float32).reshape(1, 1, 6)
        result = SimpleNamespace(solution=q)
        detail = ik_details(result, [f'joint{i}' for i in range(1, 7)])
        q[:] = 99
        self.assertEqual(detail['returned_q_rad'], [0., 1., 2., 3., 4., 5.])
        self.assertNotIn('returned_q_rad', ik_details(SimpleNamespace(), ['joint1']))

    def test_atomic_archives_are_readable_and_leave_no_partial_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            atomic_json(root/'live.json', dict(stage='failed'))
            save_npz(root/'raw.npz', poses=np.eye(4)[None])
            self.assertEqual(json.loads((root/'live.json').read_text())['stage'], 'failed')
            with np.load(root/'raw.npz', allow_pickle=False) as data:
                np.testing.assert_array_equal(data['poses'], np.eye(4)[None])
            self.assertEqual(list(root.glob('*.tmp')), [])

    def test_trace_uses_one_inference_and_keeps_ids_when_poses_are_identical(self):
        class Tensor:
            def __init__(self, value): self.value = np.asarray(value)
            def detach(self): return self
            def cpu(self): return self
            def numpy(self): return self.value
            def __len__(self): return len(self.value)
        calls = []
        poses = np.repeat(np.eye(4, dtype=np.float32)[None], 3, axis=0)
        scores = np.array([.8, .95, .2], dtype=np.float32)

        def infer(points, sampler, **kwargs):
            calls.append(kwargs)
            sampler.trace_callback(Tensor(poses), Tensor(scores), Tensor(points))
            return Tensor(poses[:2]), Tensor(scores[:2])

        generator = GraspGenerator.__new__(GraspGenerator)
        generator.candidates = 100
        generator.sampler = SimpleNamespace()
        modules = {'torch': SimpleNamespace(inference_mode=nullcontext),
                   'graspgenx.grasp_server': SimpleNamespace(GraspGenXSampler=SimpleNamespace(run_inference=infer))}
        with tempfile.TemporaryDirectory() as temp, patch.dict('sys.modules', modules):
            path = Path(temp)/'raw.npz'
            generator.generate(np.zeros((100, 3)), trace_path=path)
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(len(data['poses']), 3)
                self.assertEqual(data['selected_source_ids'].tolist(), [1, 0])
        self.assertEqual(len(calls), 1)
        self.assertIsNone(generator.sampler.trace_callback)


if __name__ == '__main__':
    unittest.main()
