import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from capstone_curobo.batch import pick_all_rgbd
from capstone_curobo.pipeline import ObjectPlanningError


def completed(center):
    return dict(status='completed',
        drop=dict(status='completed', target_reached=True, gripper_opened=True),
        **{'return': dict(target_reached=True, gripper_opened=True)},
        selection=dict(selected_index=0, candidates=[dict(centroid_m=center)],
                       attempts=[dict(index=0, success=True)]))


class BatchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.out = self.root/'run'
        self.out.mkdir()
        self.config = self.root/'mobile.toml'
        self.config.write_text('[piper]\nadapter_serial="arm"\n')
        self.options = dict(prompt='object', robot=self.root/'robot.yml', mobile_config=self.config,
                            drop_bin='left', move=True, stop_after='grasp')
        park = dict(version=1, arm=dict(adapter_serial='arm'), joints_rad=[0.]*6, tray_yaw_deg=0.)
        self.start_patch('capstone_curobo.batch.model_context', return_value={})
        self.start_patch('capstone_curobo.batch.prepare_park_target', return_value=park)
        self.start_patch('capstone_curobo.batch.prepare_drop_target', return_value=dict(pose=dict(version=1)))
        self.run_cycle = self.start_patch('capstone_curobo.picking.pick_rgbd')

    def start_patch(self, name, **kwargs):
        p = patch(name, **kwargs)
        result = p.start()
        self.addCleanup(p.stop)
        return result

    def run_batch(self, **kwargs):
        return pick_all_rgbd(self.root, self.out, **dict(self.options, **kwargs))

    def test_two_picks_then_two_empty_fresh_observations_complete(self):
        seen = []
        results = [completed([.3, 0., .1]), completed([.5, 0., .1]), dict(status='empty'), dict(status='empty')]
        def cycle(root, out, **options):
            seen.append((out, copy.deepcopy(options)))
            return results[len(seen)-1]
        self.run_cycle.side_effect = cycle
        result = self.run_batch()
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['picked_count'], 2)
        self.assertEqual(result['empty_observations'], 2)
        self.assertEqual(len({out for out, _ in seen}), 4)
        self.assertTrue(all(options['return_to_park'] for _, options in seen))
        self.assertTrue(all(options.get('snapshot') is None for _, options in seen))
        self.assertEqual(json.loads((self.out/'batch.json').read_text())['status'], 'completed')

    def test_preview_never_repeats_the_same_recorded_scene(self):
        self.run_cycle.return_value = dict(status='preview')
        result = self.run_batch(move=False, snapshot=self.root/'snapshot.npz')
        self.assertEqual(result['status'], 'preview')
        self.run_cycle.assert_called_once()

    def test_zero_detections_from_the_start_cannot_claim_all_objects_picked(self):
        self.run_cycle.side_effect = [dict(status='empty'), dict(status='empty')]
        result = self.run_batch()
        self.assertEqual(result['status'], 'incomplete')
        self.assertEqual(result['reason'], 'no_initial_detections')
        self.assertEqual(result['picked_count'], 0)
        self.assertEqual(self.run_cycle.call_count, 2)

    def test_missing_unprocessed_objects_stay_pending_after_two_empty_frames(self):
        first = completed([.3, 0., .1])
        first['selection']['candidates'].extend([dict(centroid_m=[.5, 0., .1]), dict(centroid_m=[.7, 0., .1])])
        self.run_cycle.side_effect = [first, dict(status='empty'), dict(status='empty')]
        result = self.run_batch()
        self.assertEqual(result['status'], 'incomplete')
        self.assertEqual(result['reason'], 'previous_targets_missing')
        self.assertEqual([obj['centroid_m'] for obj in result['remaining_objects']], [[.5, 0., .1], [.7, 0., .1]])

    def test_temporarily_missing_target_can_reappear_and_be_picked(self):
        first = completed([.3, 0., .1])
        first['selection']['candidates'].extend([dict(centroid_m=[.5, 0., .1]), dict(centroid_m=[.7, 0., .1])])
        self.run_cycle.side_effect = [first, completed([.5, 0., .1]), completed([.7, 0., .1]),
                                      dict(status='empty'), dict(status='empty')]
        result = self.run_batch()
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['picked_count'], 3)
        self.assertEqual(result['remaining_objects'], [])
        self.assertEqual(len(result['target_inventory']), 3)

    def test_same_object_is_bounded_and_cannot_be_reported_as_empty(self):
        seen = []
        def cycle(root, out, **options):
            seen.append(copy.deepcopy(options))
            if len(seen) <= 2:
                return completed([.3, 0., .1])
            return dict(status='unpickable', selection=dict(candidates=[dict(centroid_m=[.3, 0., .1])]))
        self.run_cycle.side_effect = cycle
        result = self.run_batch()
        self.assertEqual(result['status'], 'incomplete')
        self.assertEqual(seen[-1]['skip_centers'], [[.3, 0., .1]])
        self.assertEqual(result['reason'], 'object_attempt_limit')

    def test_empty_count_resets_after_another_object_is_detected(self):
        self.run_cycle.side_effect = [dict(status='empty'), completed([.3, 0., .1]),
                                      dict(status='empty'), dict(status='empty')]
        self.assertEqual(self.run_batch()['status'], 'completed')
        self.assertEqual(self.run_cycle.call_count, 4)

    def test_planning_failure_is_incomplete_and_never_recaptures(self):
        self.run_cycle.side_effect = ObjectPlanningError('all unreachable')
        result = self.run_batch()
        self.assertEqual(result['status'], 'incomplete')
        self.assertEqual(result['reason'], 'no_feasible_grasp')
        self.run_cycle.assert_called_once()

    def test_execution_or_return_failure_stops_before_next_capture(self):
        self.run_cycle.side_effect = TimeoutError('return failed')
        with self.assertRaisesRegex(TimeoutError, 'return failed'):
            self.run_batch()
        self.run_cycle.assert_called_once()
        self.assertEqual(json.loads((self.out/'batch.json').read_text())['status'], 'failed')

    def test_unconfirmed_return_is_never_followed_by_a_capture(self):
        result = completed([.3, 0., .1])
        result['return']['target_reached'] = False
        self.run_cycle.return_value = result
        with self.assertRaisesRegex(ValueError, 'confirmed drop'):
            self.run_batch()
        self.run_cycle.assert_called_once()

    def test_cycle_limit_does_not_claim_everything_was_picked(self):
        self.run_cycle.return_value = completed([.3, 0., .1])
        result = self.run_batch(max_picks=1)
        self.assertEqual(result['status'], 'incomplete')
        self.assertEqual(result['reason'], 'max_picks_reached')

    def test_invalid_batch_requests_stop_before_any_capture(self):
        for options, message in [(dict(drop_bin=None), '--drop-bin'),
                (dict(snapshot=self.root/'saved.npz'), 'fresh captures'),
                (dict(interactive=True), 'text selection'), (dict(max_picks=0), '--max-picks'),
                (dict(prompt=' '), 'empty'), (dict(stop_after='lift'), '--stop-after grasp')]:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                self.run_batch(**options)
        self.run_cycle.assert_not_called()

    def test_ready_next_target_is_only_used_on_the_following_cycle(self):
        seen = []
        cached = dict(pipeline='prepared', scene='initial', scene_index=1)
        def cycle(root, out, **options):
            seen.append(dict(options))
            if len(seen) <= 2:
                result = completed([.3 if len(seen) == 1 else .5, 0., .1])
                if len(seen) == 1:
                    options['_on_plan_ready'](dict(selection=result['selection'], prepared_scene='initial'))
                return result
            return dict(status='empty')
        self.run_cycle.side_effect = cycle
        with patch('capstone_curobo.lookahead.LookaheadPlanner') as factory, \
             patch('capstone_curobo.batch.model_context', return_value=dict(
                 T_graspbase_tool=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]])):
            factory.return_value.take.side_effect = [None, cached, None, None]
            result = self.run_batch()
        self.assertEqual(result['status'], 'completed')
        self.assertNotIn('_prepared_candidate', seen[0])
        self.assertEqual(seen[1]['_prepared_candidate'], cached)
        self.assertNotIn('_prepared_candidate', seen[2])
        factory.return_value.start.assert_called_once()
        call = factory.return_value.start.call_args
        self.assertEqual(call.kwargs['q'], [0.]*6)
        self.assertIn([.3, 0., .1], call.args[1])
        factory.return_value.close.assert_called_once_with(cancel=False)


if __name__ == '__main__':
    unittest.main()
