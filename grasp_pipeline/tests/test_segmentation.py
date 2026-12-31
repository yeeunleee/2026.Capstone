import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from capstone_curobo.frames import DepthFrame
from capstone_curobo.segmentation import RgbDepthProjection, target_exclusion_mask


class SegmentationGeometryTests(unittest.TestCase):
    def test_exclusion_is_metric_and_keeps_points_beyond_fifteen_mm(self):
        frame = DepthFrame(np.array([[.5, .5149, .5151]], np.float32),
            np.diag([1e6, 1., 1.]), np.eye(4), {'world_frame': 'base_link'}).validate()
        target = np.array([[True, False, False]])
        mask, report = target_exclusion_mask(frame, target)
        np.testing.assert_array_equal(mask, [[True, True, False]])
        self.assertEqual(report['surrounding_pixels'], 1)
        self.assertEqual(report['radius_m'], .015)
        np.testing.assert_array_equal(target, [[True, False, False]])

    def test_empty_target_cannot_erase_a_scene(self):
        frame = DepthFrame(np.full((1, 2), .5), np.eye(3), np.eye(4),
                           {'world_frame': 'base_link'}).validate()
        with self.assertRaisesRegex(ValueError, 'no valid depth'):
            target_exclusion_mask(frame, np.zeros((1, 2), bool))

    def test_rgb_projection_removes_occluded_farther_depth(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/'snapshot.npz'
            transform = np.eye(4)
            transform[0, 3] = 1.
            meta = dict(color_intrinsics=dict(fx=1., fy=1., ppx=0., ppy=0., coeffs=[]),
                        T_color_depth=transform.tolist())
            np.savez(source, rgb=np.zeros((1, 4, 3), np.uint8), meta=json.dumps(meta))
            frame = DepthFrame(np.array([[.5, 1.]], np.float32), np.eye(3), np.eye(4),
                dict(world_frame='base_link', source_file=str(source))).validate()
            projection = RgbDepthProjection(frame)
            mask = np.array([[False, False, True, False]])
            np.testing.assert_array_equal(projection.depth_mask(mask), [[True, False]])
            self.assertEqual(projection.color_pixel(0, 0), (2, 0))
            with self.assertRaises(ValueError):
                projection.color_pixel(1, 0)


if __name__ == '__main__':
    unittest.main()
