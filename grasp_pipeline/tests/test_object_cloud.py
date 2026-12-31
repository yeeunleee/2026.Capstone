import unittest
from types import SimpleNamespace
from pathlib import Path
from contextlib import redirect_stdout
import tempfile
import json
import io

import numpy as np

from capstone_curobo.frames import DepthFrame
from capstone_curobo.object_cloud import observed_object_cloud, points_sha256


class ObjectCloudTests(unittest.TestCase):
    def frame(self, size=60, focal=500.):
        return DepthFrame(np.full((size, size), .5, np.float32), np.diag([focal, focal, 1.]),
                          np.eye(4), dict(world_frame='base_link')).validate()

    def test_mask_erosion_and_depth_outlier_rejection_before_xyz(self):
        frame = self.frame()
        mask = np.zeros((60, 60), bool); mask[10:50, 10:50] = True
        frame.depth_m[20, 20] = .2
        frame.depth_m[21, 21] = 1.
        frame.depth_m[22, 22] = 4.5
        frame.depth_m[23, 23] = 0.
        cloud = observed_object_cloud(frame, mask)
        self.assertFalse(cloud.mask[11, 30])
        self.assertTrue(cloud.mask[12, 30])
        self.assertFalse(any(cloud.mask[i, i] for i in range(20, 24)))
        self.assertEqual(cloud.report['cleaned_depth_points'], 36*36-4)
        self.assertEqual(cloud.report['reference_depth_m'], .5)
        self.assertFalse(cloud.report['tsdf_used'])
        np.testing.assert_allclose(cloud.points[:, 2], .5)

    def test_voxel_thinning_is_two_point_five_mm_in_camera_coordinates(self):
        frame = self.frame()
        mask = np.zeros((60, 60), bool); mask[10:50, 10:50] = True
        cloud = observed_object_cloud(frame, mask)
        self.assertLess(len(cloud.points), int(cloud.mask.sum()))
        # Coordinate changes happen after thinning, so changing the world
        # origin does not select a different set of camera observations.
        frame.T_world_depth[0, 3] = .123
        shifted = observed_object_cloud(frame, mask)
        np.testing.assert_allclose(shifted.points, cloud.points+[.123, 0, 0], atol=2e-8)
        self.assertEqual(cloud.report['points_sha256'], points_sha256(cloud.points))

    def test_rgb_erosion_is_done_before_mapping_to_native_depth(self):
        frame = self.frame(size=30)
        rgb = np.zeros((60, 60), bool); rgb[10:50, 10:50] = True
        mask = rgb[::2, ::2].copy()
        projection = SimpleNamespace(rgb=np.zeros((60, 60, 3), np.uint8), depth_mask=lambda m: m[::2, ::2])
        cloud = observed_object_cloud(frame, mask, rgb_mask=rgb, projection=projection)
        self.assertEqual(cloud.report['erosion_frame'], 'rgb')
        self.assertTrue(cloud.mask[6, 6])
        self.assertFalse(cloud.mask[5, 5])
        self.assertEqual(int(cloud.mask.sum()), 18*18)

    def test_cap_is_4096_points_and_sampling_is_reproducible(self):
        frame = self.frame(size=100, focal=100.)
        mask = np.zeros((100, 100), bool); mask[1:99, 1:99] = True
        first = observed_object_cloud(frame, mask)
        second = observed_object_cloud(frame, mask)
        self.assertEqual(len(first.points), 4096)
        np.testing.assert_array_equal(first.points, second.points)

    def test_small_or_missing_depth_is_rejected_after_cleanup(self):
        frame = self.frame()
        mask = np.zeros((60, 60), bool); mask[10:20, 10:20] = True
        with self.assertRaisesRegex(ValueError, 'at least 80'):
            observed_object_cloud(frame, mask)

    def test_select_cli_uses_depth_even_when_a_tsdf_map_is_supplied(self):
        from capstone_curobo.app import main
        from capstone_curobo.frames import synthetic_frame
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frame = synthetic_frame()
            frame.save(root/'frame.npz')
            np.savez(root/'map.npz', world_frame=frame.meta['world_frame'],
                     surface_points=np.full((100, 3), 1000.))
            with redirect_stdout(io.StringIO()):
                status = main(['select', str(root/'frame.npz'), '--box', '50', '35', '110', '85',
                               '--map', str(root/'map.npz'), '--out', str(root/'selected')])
            self.assertEqual(status, 0)
            with np.load(root/'selected/object.npz') as data:
                self.assertFalse(json.loads(str(data['point_cloud']))['tsdf_used'])
                self.assertLess(float(np.abs(data['points']).max()), 1.)


if __name__ == '__main__':
    unittest.main()
