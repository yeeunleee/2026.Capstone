"""Classified target identity and basket remain bound across lookahead reuse."""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from capstone_curobo.frozen_target import (bind_reviewed_target, validate_reviewed_target,
                                          resolve_reviewed_target, ReviewedTargetChanged)
from capstone_curobo.lookahead import LookaheadPlanner


class ReviewedLookaheadTests(unittest.TestCase):
    def setUp(self):
        from test_lookahead import LookaheadTests
        self.fixture=LookaheadTests(methodName='runTest')
        self.fixture.setUp();self.addCleanup(self.fixture.doCleanups)
        self.binding=bind_reviewed_target(self.fixture.scene,2,17,'lost_property')

    def test_explicit_classified_index_selects_exact_target_and_returns_immediately(self):
        f=self.fixture;manager=LookaheadPlanner(f.out,f.out/'run')
        process=Mock(pid=10,returncode=0)
        with patch('capstone_curobo.lookahead.subprocess.Popen',return_value=process) as spawn:
            status=manager.start(f.scene,[],scene_index=2,target_binding=self.binding)
        self.assertEqual(status['scene_index'],2)
        process.wait.assert_not_called();spawn.assert_called_once()
        request=json.loads((Path(status['directory'])/'request.json').read_text())
        self.assertEqual(request['target_binding'],self.binding)
        self.assertEqual(request['target_binding']['drop_bin'],'right')
        manager.log.close()

    def test_unknown_or_wrong_index_cannot_launch_a_worker(self):
        f=self.fixture
        with self.assertRaises(ValueError):bind_reviewed_target(f.scene,0,3,'unknown')
        manager=LookaheadPlanner(f.out,f.out/'run')
        with patch('capstone_curobo.lookahead.subprocess.Popen') as spawn:
            with self.assertRaises(ValueError):manager.start(f.scene,[],scene_index=0,target_binding=self.binding)
        spawn.assert_not_called()

    def test_other_target_or_basket_cache_cannot_be_accepted(self):
        candidate=dict(scene=str(self.fixture.scene),scene_index=2,target_binding=self.binding)
        validate_reviewed_target(self.binding,drop_bin='right',candidate=candidate)
        for key,value in [('target_id',99),('drop_bin','left'),('scene_index',0)]:
            bad=copy.deepcopy(candidate);bad['target_binding'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                validate_reviewed_target(self.binding,drop_bin='right',candidate=bad)
        with self.assertRaises(ValueError):validate_reviewed_target(self.binding,drop_bin='left')

    def test_changed_source_masks_or_clouds_invalidate_the_classification(self):
        f=self.fixture
        scene=json.loads(f.scene.read_text());path=Path(scene['objects_file'])
        path.write_bytes(path.read_bytes()+b'modified')
        with self.assertRaisesRegex(ValueError,'source scene'):
            validate_reviewed_target(self.binding)

    def test_fresh_unchanged_surface_preserves_semantic_id_and_changed_surface_rejects(self):
        f=self.fixture
        obj,check=resolve_reviewed_target(self.binding,f.fresh(),drop_bin='right')
        self.assertEqual(obj['reviewed_target']['target_id'],17)
        self.assertEqual(obj['scene_index'],2)
        self.assertEqual(check['coverage'],1.)
        changed=f.fresh();changed.depth_m[f.objects[2]['mask']]=.6
        with self.assertRaises(ReviewedTargetChanged):
            resolve_reviewed_target(self.binding,changed,drop_bin='right')

    def test_partial_surface_can_retain_category_for_fresh_planning(self):
        frame = self.fixture.fresh()
        frame.depth_m[80:100, 133:140] = .6
        with self.assertRaises(ReviewedTargetChanged):
            resolve_reviewed_target(self.binding, frame, drop_bin='right')
        obj, check = resolve_reviewed_target(self.binding, frame, drop_bin='right', allow_partial=True)
        self.assertEqual(obj['reviewed_target'], self.binding)
        self.assertGreaterEqual(check['coverage'], .60)
        self.assertLess(check['coverage'], .95)
        self.assertLessEqual(check['correspondence_displacement_m'], .003)
        frame.depth_m[self.fixture.objects[2]['mask']] = .6
        with self.assertRaises(ReviewedTargetChanged):
            resolve_reviewed_target(self.binding, frame, drop_bin='right', allow_partial=True)

    def test_wrong_cache_falls_back_to_only_the_reviewed_target(self):
        from test_picking import PickingTests
        f=PickingTests(methodName='runTest');f.setUp();self.addCleanup(f.doCleanups)
        obj=dict(identity='reviewed-object')
        wrong=dict(pipeline='old-cache',scene=str(self.fixture.scene),scene_index=0,
                   target_binding=bind_reviewed_target(self.fixture.scene,0,999,'trash'))
        with patch('capstone_curobo.frozen_target.resolve_reviewed_target',return_value=(obj,{})), \
             patch('capstone_curobo.picking.prepare_drop_target',return_value={}), \
             patch('capstone_curobo.picking.dispatch',return_value=dict(ready=True)), \
             patch('capstone_curobo.lookahead.reuse_candidate') as reuse:
            result=f.run_pick(snapshot=f.root/'saved.npz',box=None,seed=None,reviewed_target=self.binding,
                              drop_bin='right',_prepared_candidate=wrong)
        reuse.assert_not_called()
        self.assertFalse(result['lookahead']['reused'])
        self.assertEqual(f.pipeline.call_args.kwargs['prepared_objects'],[obj])
        self.assertEqual(result['reviewed_target']['binding']['drop_bin'],'right')

    def test_matching_cache_uses_revalidation_without_new_grasp_generation(self):
        from test_picking import PickingTests
        f=PickingTests(methodName='runTest');f.setUp();self.addCleanup(f.doCleanups)
        candidate=dict(pipeline='old-cache',scene=str(self.fixture.scene),scene_index=2,target_binding=self.binding)
        validation = dict(coverage=1.)
        def cached(c,frame,out,robot,transform,**kw):
            return dict(f.write_plan(frame,out,f.root/'assets'),
                        lookahead=dict(target_validation=validation))
        with patch('capstone_curobo.frozen_target.resolve_reviewed_target') as resolve, \
             patch('capstone_curobo.picking.prepare_drop_target',return_value={}), \
             patch('capstone_curobo.picking.dispatch',return_value=dict(ready=True)), \
             patch('capstone_curobo.lookahead.reuse_candidate',side_effect=cached) as reuse:
            result=f.run_pick(snapshot=f.root/'saved.npz',box=None,seed=None,reviewed_target=self.binding,
                              drop_bin='right',_prepared_candidate=candidate)
        reuse.assert_called_once();f.pipeline.assert_not_called()
        resolve.assert_not_called()
        self.assertTrue(result['lookahead']['reused'])
        self.assertEqual(result['reviewed_target']['validation'], validation)

    def test_classified_pick_starts_next_plan_from_the_saved_scene_before_motion(self):
        from test_picking import PickingTests
        f=PickingTests(methodName='runTest');f.setUp();self.addCleanup(f.doCleanups)
        events = []
        callback = Mock(side_effect=lambda report: events.append('lookahead') or dict(started=True))
        def dispatch(*args, **options):
            if not options.get('move'):
                events.append('check')
                return dict(ready=True)
            events.append('motion')
            return dict(drop=dict(status='completed', target_reached=True, gripper_opened=True))
        with patch('capstone_curobo.frozen_target.resolve_reviewed_target',
                   return_value=({'centroid_m': [.50, 0., -.17]}, {})), \
             patch('capstone_curobo.picking.prepare_drop_target', return_value={}), \
             patch('capstone_curobo.picking.dispatch', side_effect=dispatch):
            result = f.run_pick(snapshot=f.root/'saved.npz', box=None, reviewed_target=self.binding,
                                drop_bin='right', move=True, max_target_range_m=.50, _on_plan_ready=callback)
        self.assertEqual(events, ['check', 'lookahead', 'motion'])
        self.assertEqual(result['target_range'], {'distance_m': .50, 'limit_m': .50})
        self.assertNotIn('export_objects', f.pipeline.call_args.kwargs)
        self.assertTrue(result['lookahead_next']['started'])

    def test_fresh_target_over_range_blocks_planning_and_cached_execution(self):
        from capstone_curobo.picking import TargetOutsideRange
        from test_picking import PickingTests
        for cached in (False, True):
            with self.subTest(cached=cached):
                f = PickingTests(methodName='runTest')
                f.setUp(); self.addCleanup(f.doCleanups)
                obj = {'centroid_m': [.56, 0., -.176]}
                candidate = dict(pipeline='old-cache', scene=str(self.fixture.scene), scene_index=2,
                                 target_binding=self.binding) if cached else None
                with patch('capstone_curobo.frozen_target.resolve_reviewed_target', return_value=(obj, {})), \
                     patch('capstone_curobo.picking.prepare_drop_target', return_value={}), \
                     patch('capstone_curobo.picking.dispatch') as dispatch, \
                     patch('capstone_curobo.lookahead.reuse_candidate') as reuse:
                    with self.assertRaisesRegex(TargetOutsideRange, '56.0cm'):
                        f.run_pick(snapshot=f.root/'saved.npz', box=None, reviewed_target=self.binding, drop_bin='right',
                                   max_target_range_m=.50, move=True, _prepared_candidate=candidate)
                dispatch.assert_not_called()
                reuse.assert_not_called()
                f.pipeline.assert_not_called()


if __name__=='__main__':unittest.main()
