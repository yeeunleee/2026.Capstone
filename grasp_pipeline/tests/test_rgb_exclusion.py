import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from capstone_curobo.frames import DepthFrame
from capstone_curobo.object_cloud import observed_object_cloud
from capstone_curobo.rgb_exclusion import RgbExclusion
from capstone_curobo.segmentation import RgbDepthProjection


SERIAL = 'REPLACE_WITH_DEVICE_SERIAL'


class RgbExclusionTests(unittest.TestCase):
    def test_calibrated_polygons_cover_robot_but_preserve_objects_and_lower_gaps(self):
        exclusion = RgbExclusion.for_camera((480, 640), SERIAL)
        for x, y in [(20, 460), (610, 440), (330, 475)]:
            self.assertTrue(exclusion.mask[y, x])
        for x, y in [(280, 250), (480, 250), (145, 450), (540, 450), (320, 400)]:
            self.assertFalse(exclusion.mask[y, x])
        rgb = np.full((480, 640, 3), 100, np.uint8)
        masked = exclusion.input_rgb(rgb)
        self.assertTrue(np.all(masked[exclusion.mask] == 0))
        np.testing.assert_array_equal(masked[~exclusion.mask], rgb[~exclusion.mask])
        self.assertTrue(np.all(rgb == 100))

    def test_mask_is_camera_specific_and_resolution_changes_cannot_silently_shift_it(self):
        self.assertFalse(RgbExclusion.for_camera((480, 640), 'other').mask.any())
        with self.assertRaisesRegex(ValueError, '4:3'):
            RgbExclusion.for_camera((720, 1280), SERIAL)
        scaled = RgbExclusion.for_camera((960, 1280), SERIAL)
        self.assertTrue(scaled.mask[920, 40])
        self.assertFalse(scaled.mask[500, 560])

    def test_robot_proposals_with_stray_pixels_are_rejected_and_partial_overlap_is_clipped(self):
        exclusion = RgbExclusion.for_camera((480, 640), SERIAL)
        robot = exclusion.mask.copy()
        robot[100, 100] = True
        object_mask = np.zeros_like(robot)
        object_mask[210:280, 265:310] = True
        object_mask[470:475, 320:325] = True
        original = np.stack([robot, object_mask])
        filtered, stats = exclusion.filter_masks(original)
        np.testing.assert_array_equal(stats['rejected'], [True, False])
        self.assertFalse(filtered[0].any())
        self.assertFalse(np.any(filtered & exclusion.mask))
        np.testing.assert_array_equal(filtered[1, 210:280, 265:310], True)
        self.assertTrue(original[0, 100, 100])
        self.assertTrue(original[1, 470, 320])

    def test_empty_predictions_remain_well_shaped(self):
        exclusion = RgbExclusion.for_camera((480, 640), SERIAL)
        masks, stats = exclusion.filter_masks(np.zeros((0, 480, 640), bool))
        self.assertEqual(masks.shape, (0, 480, 640))
        self.assertEqual(stats['rejected'].shape, (0,))

    def test_native_depth_exclusion_uses_calibration_instead_of_rgb_pixel_indices(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/'snapshot.npz'
            transform = np.eye(4); transform[0, 3] = .1
            meta = dict(camera_serial=SERIAL,
                        color_intrinsics=dict(fx=160., fy=160., ppx=80., ppy=60.),
                        T_color_depth=transform.tolist())
            np.savez(source, rgb=np.zeros((120, 160, 3), np.uint8), meta=json.dumps(meta))
            frame = DepthFrame(np.ones((120, 160), np.float32),
                np.array([[160., 0., 80.], [0., 160., 60.], [0., 0., 1.]]), np.eye(4),
                dict(world_frame='base_link', source_file=str(source), camera_serial=SERIAL)).validate()
            projection = RgbDepthProjection(frame)
            self.assertTrue(projection.excluded_depth[110, 125])
            self.assertFalse(projection.exclusion.mask[110, 125])
            allowed = projection.depth_mask(np.ones((120, 160), bool))
            self.assertFalse(np.any(allowed & projection.excluded_depth))
            self.assertTrue(allowed[60, 60])
            cloud = observed_object_cloud(frame, np.ones_like(allowed), projection=projection)
            self.assertFalse(np.any(cloud.mask & projection.excluded_depth))
            with self.assertRaisesRegex(ValueError, 'at least 80'):
                observed_object_cloud(frame, projection.excluded_depth)


if __name__ == '__main__':
    unittest.main()
