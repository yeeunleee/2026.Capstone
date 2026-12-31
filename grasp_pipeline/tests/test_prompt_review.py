import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from capstone_curobo.prompt_review import publish_prompt_review
from capstone_curobo.sam3_worker import text_arrays


class PromptReviewTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name)
        self.rgb = np.full((40, 60, 3), 50, np.uint8)
        self.masks = np.zeros((3, 40, 60), bool)
        self.masks[0, 5:15, 5:15] = True
        self.masks[1, 18:28, 20:30] = True
        self.masks[2, 29:39, 40:50] = True

    def publish(self, scores, *, objects=(), rejected=()):
        arrays = text_arrays(self.masks[:len(scores)], scores, np.zeros((len(scores), 4)), .3, self.rgb.shape[:2])
        source = self.out/'sam3-output.npz'
        np.savez(source, **arrays)
        details = dict(prompt='object', confidence=.3, rejected=list(rejected),
                       runtime=dict(mask_file=str(source), diagnostic_confidence=.05))
        publish_prompt_review(self.out, self.rgb, arrays['masks'], arrays['scores'], objects, details)
        return arrays, json.loads((self.out/'prompt-review.json').read_text())

    def test_diagnostic_candidates_never_enter_actual_thresholded_outputs(self):
        arrays, review = self.publish([.2, .4, .3])
        np.testing.assert_allclose(arrays['scores'], [.4])
        np.testing.assert_array_equal(arrays['selected_indices'], [1])
        self.assertEqual(review['raw_count'], 1)
        self.assertEqual(review['proposal_count'], 3)
        self.assertEqual([row['status'] for row in review['rows']],
                         ['below_confidence', 'not_selected', 'below_confidence'])

    def test_torch_threshold_decision_is_not_recomputed_after_dtype_conversion(self):
        arrays = text_arrays(self.masks[:2], [.30078125, .35], np.zeros((2, 4)), .3,
                             self.rgb.shape[:2], keep=[False, True])
        np.testing.assert_allclose(arrays['scores'], [.35])
        np.testing.assert_array_equal(arrays['selected_indices'], [1])

    def test_zero_selected_masks_still_show_rgb_and_low_score_segmentation(self):
        arrays, review = self.publish([.18, .24])
        self.assertEqual(len(arrays['masks']), 0)
        self.assertEqual(review['raw_count'], 0)
        original = cv2.imread(str(self.out/'prompt-rgb.png'))
        np.testing.assert_array_equal(original, cv2.imread(str(self.out/'prompt-raw.png')))
        self.assertFalse(np.array_equal(original, cv2.imread(str(self.out/'prompt-low-confidence.png'))))
        np.testing.assert_array_equal(original, cv2.imread(str(self.out/'prompt-accepted.png')))

    def test_empty_model_output_keeps_all_images_available(self):
        arrays, review = self.publish([])
        self.assertEqual(arrays['masks'].shape, (0, 40, 60))
        self.assertEqual(review['rows'], [])
        self.assertTrue(review['diagnostic_available'])
        self.assertTrue(all((self.out/name).is_file() for name in
            ['prompt-rgb.png', 'prompt-raw.png', 'prompt-low-confidence.png', 'prompt-accepted.png']))

    def test_rejection_and_distance_rank_reference_the_same_model_masks(self):
        _, review = self.publish([.2, .4, .8], objects=[dict(source_index=1, distance_m=.45)],
            rejected=[dict(source_index=0, reason='insufficient_depth')])
        self.assertEqual(review['accepted_count'], 1)
        self.assertEqual(review['rows'][1]['status_label'], '유효 깊이 부족')
        self.assertEqual(review['rows'][2]['rank'], 1)
        self.assertEqual(review['rows'][2]['mask_id'], 3)
        self.assertEqual(review['rows'][2]['distance_m'], .45)


if __name__ == '__main__':
    unittest.main()
