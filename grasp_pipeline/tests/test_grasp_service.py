from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from capstone_curobo.grasp_service import GraspEngine


class GraspServiceTests(unittest.TestCase):
    def test_reuses_model_and_retains_each_requests_native_trace_and_source_ids(self):
        class Generator:
            closed = False
            def __init__(self, assets, fast):
                self.selected_source_ids = np.array([7])
            def generate(self, points, **kwargs):
                poses = np.eye(4)[None]
                poses[0, :3, 3] = points.mean(0)
                np.savez(kwargs['trace_path'], points=points)
                return poses, np.array([.8])
            def close(self):
                self.closed = True

        engine = GraspEngine(Generator)
        with tempfile.TemporaryDirectory() as temporary, \
             patch('capstone_curobo.grasp_service.asset_signature', return_value=('same',)):
            root = Path(temporary)
            for i in range(2):
                points = np.full((10, 3), i, np.float32)
                source = root/f'points-{i}.npy'
                np.save(source, points)
                result = root/f'result-{i}.npz'
                trace = root/f'trace-{i}.npz'
                stats = engine.handle(dict(action='generate', assets=str(root), fast=True,
                    points=str(source), output=str(result), trace=str(trace), threshold=-1.))
                self.assertEqual(stats['loads'], 1)
                self.assertEqual(stats['reused'], i == 1)
                with np.load(result) as data:
                    np.testing.assert_array_equal(data['source_ids'], [7])
                    np.testing.assert_array_equal(data['poses'][0, :3, 3], [i]*3)
                with np.load(trace) as data:
                    np.testing.assert_array_equal(data['points'], points)
            first = engine.generator
            engine.prepare(root, False)
            self.assertTrue(first.closed)
            self.assertEqual(engine.loads, 2)
            engine.close()
            self.assertFalse(engine.initialized)
