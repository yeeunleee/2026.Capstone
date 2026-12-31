"""Reviewed mask must never silently select another capture or object."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from capstone_curobo.frames import DepthFrame
from capstone_curobo.frozen_target import load_target, snapshot_digest


class FrozenTargetTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name); self.source=self.root/'snapshot.npz'
        self.archive=self.root/'mask.npz'
        meta=dict(color_intrinsics=dict(fx=100.,fy=100.,ppx=32.,ppy=32.,coeffs=[]),T_color_depth=np.eye(4).tolist())
        np.savez(self.source,rgb=np.zeros((64,64,3),np.uint8),meta=json.dumps(meta))
        self.frame=DepthFrame(np.full((64,64),.5,np.float32),
            np.array([[100.,0.,32.],[0.,100.,32.],[0.,0.,1.]]),np.eye(4),
            dict(world_frame='base_link',source_file=str(self.source))).validate()
        self.mask=np.zeros((64,64),bool); self.mask[12:52,12:52]=True

    def write(self,mask=None,digest=None):
        np.savez(self.archive,rgb_mask=self.mask if mask is None else mask,
                 snapshot_sha256=digest or snapshot_digest(self.source))

    def test_mask_is_used_as_only_target_and_respects_robot_exclusion(self):
        self.write(); excluded=np.zeros((64,64),bool); excluded[:32]=True
        obj=load_target(self.archive,self.frame,excluded)
        self.assertEqual(obj['segmentation'],'reviewed_sam3')
        self.assertFalse(obj['mask'][:32].any())
        self.assertGreater(len(obj['points']),80)
        self.assertTrue(np.all(obj['points'][:,1]>=0))

    def test_modified_or_different_capture_is_rejected(self):
        self.write()
        self.source.write_bytes(self.source.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'different RGB-D'):
            load_target(self.archive,self.frame)

    def test_mask_shape_type_and_empty_are_rejected(self):
        for bad in (np.zeros((64,64),bool),self.mask.astype(np.uint8),np.ones((32,32),bool)):
            with self.subTest(shape=bad.shape,dtype=bad.dtype):
                self.write(bad)
                with self.assertRaises(ValueError): load_target(self.archive,self.frame)

    def test_no_depth_is_not_a_pickable_target(self):
        self.write();self.frame.depth_m[:]=0
        with self.assertRaises(ValueError): load_target(self.archive,self.frame)

    def test_reviewed_pipeline_never_falls_back_to_another_object(self):
        from test_pipeline import AutomaticPipelineTests
        from capstone_curobo.perception import detect_objects
        from capstone_curobo.pipeline import ObjectPlanningError
        fixture = AutomaticPipelineTests(methodName='runTest')
        fixture.setUp(); self.addCleanup(fixture.doCleanups)
        objects, _ = detect_objects(fixture.frame)
        chosen = objects[-1]
        fixture.planner.preview_grasps.side_effect = ValueError('reviewed target unreachable')
        with patch('capstone_curobo.frozen_target.load_target', return_value=chosen) as load, \
             patch('capstone_curobo.perception.detect_objects', side_effect=AssertionError('must not reselect')):
            with self.assertRaises(ObjectPlanningError):
                fixture.run_pipeline(target_mask=self.archive)
        load.assert_called_once()
        self.assertEqual(fixture.generator.generate.call_count, 1)
        selection = json.loads((fixture.out/'selection.json').read_text())
        self.assertEqual(selection['mode'], 'reviewed')
        self.assertEqual(len(selection['attempts']), 1)


if __name__=='__main__': unittest.main()
