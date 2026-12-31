import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from capstone_curobo.frames import synthetic_frame
from capstone_curobo.perception import ObjectDetectionError
from capstone_curobo.prompt_objects import detect_prompt_objects, points_in_regions
from capstone_curobo.rgb_exclusion import RgbExclusion


class PromptObjectsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name)
        self.frame = synthetic_frame()
        self.frame.depth_m[20:40, 20:40] = .55
        source = self.out/'snapshot.npz'
        k = self.frame.intrinsics
        meta = dict(color_intrinsics=dict(fx=float(k[0, 0]), fy=float(k[1, 1]),
                    ppx=float(k[0, 2]), ppy=float(k[1, 2])), T_color_depth=np.eye(4).tolist())
        np.savez(source, rgb=np.zeros((*self.frame.depth_m.shape, 3), np.uint8), meta=json.dumps(meta))
        self.frame.meta['source_file'] = str(source)
        self.near = self.frame.depth_m == .55
        self.far = self.frame.depth_m == .54
        self.segmenter = Mock()

    def detect(self, masks, scores=None, **kwargs):
        masks = np.asarray(masks, bool).reshape(-1, *self.frame.depth_m.shape)
        scores = np.full(len(masks), .9) if scores is None else np.asarray(scores)
        self.segmenter.predict_text.return_value = masks, scores, dict(event='objects')
        return detect_prompt_objects(self.frame, self.out, segmenter=self.segmenter, **kwargs)

    def test_distance_order_is_independent_of_confidence_and_reuses_rgb_cloud(self):
        objects, planes, details = self.detect([self.far, self.near], [.99, .6])
        self.assertEqual([obj['source_index'] for obj in objects], [1, 0])
        self.assertLess(objects[0]['distance_m'], objects[1]['distance_m'])
        self.assertEqual(objects[0]['object_cloud'].report['erosion_frame'], 'rgb')
        self.assertIs(objects[0]['points'], objects[0]['object_cloud'].points)
        self.assertTrue(planes)
        self.assertEqual(details['raw_count'], 2)
        self.assertTrue((self.out/'objects.png').is_file())
        self.segmenter.predict_text.assert_called_once_with('object', confidence=.05)

    def test_generic_object_scores_above_default_threshold_are_preserved(self):
        objects, _, _ = self.detect([self.far, self.near], [.06, .051])
        self.assertEqual(len(objects), 2)

    def test_explicit_detection_threshold_is_still_respected(self):
        objects, _, details = self.detect([self.far], [.36], confidence=.5)
        self.assertEqual(objects, [])
        self.assertEqual(details['rejected'][0]['reason'], 'empty_or_low_confidence')

    def test_whole_object_wider_than_aperture_reaches_grasp_candidate_stage(self):
        objects, _, _ = self.detect([self.far], max_width_m=.01)
        self.assertEqual(len(objects), 1)
        self.assertGreater(objects[0]['observed_width_m'], .01)

    def test_duplicate_masks_do_not_create_two_targets(self):
        objects, _, details = self.detect([self.far, self.far, self.near], [.95, .8, .9])
        self.assertEqual(len(objects), 2)
        self.assertEqual(details['rejected'][0]['reason'], 'duplicate')

    def test_valid_empty_scene_is_distinct_from_depth_failure(self):
        self.frame.depth_m[:] = .6
        objects, _, _ = self.detect([])
        self.assertEqual(objects, [])
        review = json.loads((self.out/'prompt-review.json').read_text())
        self.assertEqual(review['raw_count'], 0)
        self.assertTrue((self.out/'prompt-raw.png').is_file())
        self.frame.depth_m[:] = 0
        with self.assertRaisesRegex(ObjectDetectionError, 'Too few valid depth'):
            self.detect([])

    def test_rgb_object_without_depth_blocks_completion(self):
        self.frame.depth_m[self.far] = 0
        with self.assertRaisesRegex(ObjectDetectionError, 'without usable depth'):
            self.detect([self.far])
        record = json.loads((self.out/'prompt-detection.json').read_text())
        self.assertTrue(record['rejected'][0]['blocks_completion'])

    def test_segmented_robot_is_excluded_without_a_depth_error(self):
        objects, _, details = self.detect([self.far], excluded=self.far)
        self.assertEqual(objects, [])
        self.assertEqual(details['rejected'][0]['reason'], 'robot_excluded')

    def test_fixed_rgb_robot_regions_never_become_targets_or_block_empty_completion(self):
        self.frame.meta['camera_serial'] = 'REPLACE_WITH_DEVICE_SERIAL'
        robot = RgbExclusion.for_camera(self.frame.depth_m.shape, self.frame.meta['camera_serial']).mask
        self.frame.depth_m[robot] = .55
        objects, _, details = self.detect([robot, self.far], [.95, .6])
        self.assertEqual([obj['source_index'] for obj in objects], [1])
        self.assertFalse(np.any(objects[0]['mask'] & robot))
        self.assertFalse(np.any(objects[0]['object_cloud'].mask & robot))
        self.assertEqual(details['rejected'][0]['reason'], 'fixed_robot_excluded')
        review = json.loads((self.out/'prompt-review.json').read_text())
        self.assertEqual(review['rows'][0]['status'], 'fixed_robot_excluded')
        self.assertTrue((self.out/'rgb-exclusion-overlay.png').is_file())
        objects, _, details = self.detect([robot], [.95])
        self.assertEqual(objects, [])
        self.assertFalse(details['rejected'][0].get('blocks_completion', False))

    def test_workspace_support_and_basket_are_not_targets(self):
        region = dict(lower=[.1, -.3, -.1], upper=[.35, .3, .3])
        objects, _, details = self.detect([np.ones_like(self.far), self.near, self.far],
                                         [.55, .9, .95], exclusion_regions=[region])
        self.assertEqual([obj['source_index'] for obj in objects], [2])
        self.assertTrue(any(item['reason'] == 'outside_workspace_support_or_basket'
                            for item in details['rejected']))

    def test_low_confidence_and_bad_output_do_not_reach_planning(self):
        objects, _, _ = self.detect([self.far], [.049])
        self.assertEqual(objects, [])
        with self.assertRaisesRegex(ObjectDetectionError, 'invalid instance'):
            self.detect([self.far], [float('nan')])

    def test_rotated_basket_bounds_use_base_frame_yaw(self):
        region = dict(lower=[0., -.1, 0.], upper=[.3, .1, .3], yaw_deg=90.)
        inside = points_in_regions(np.array([[0., .2, .1], [.2, 0., .1]]), [region])
        np.testing.assert_array_equal(inside, [True, False])


if __name__ == '__main__':
    unittest.main()
