import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from capstone_curobo.frames import synthetic_frame
from capstone_curobo.perception import ObjectDetectionError, detect_objects


class AutomaticPerceptionTests(unittest.TestCase):
    def test_object_and_support_are_found_without_coordinates(self):
        objects, planes = detect_objects(synthetic_frame())
        self.assertEqual(len(objects), 1)
        self.assertEqual(objects[0]['box'], [68, 45, 92, 75])
        self.assertEqual(objects[0]['pixels'], 720)
        self.assertEqual(objects[0]['seed'], [80, 60])
        self.assertAlmostEqual(planes[0]['offset'], 0., places=5)

    def test_multiple_objects_are_ordered_by_base_distance(self):
        frame = synthetic_frame()
        frame.depth_m[20:35, 20:35] = .55
        objects, _ = detect_objects(frame)
        self.assertEqual(len(objects), 2)
        self.assertLess(objects[0]['distance_m'], objects[1]['distance_m'])
        self.assertEqual(objects[0]['box'], [20, 20, 35, 35])
        self.assertEqual(sorted(o['pixels'] for o in objects), [225, 720])

    def test_floor_and_table_are_removed_without_a_height_input(self):
        frame = synthetic_frame()
        frame.depth_m[:, :80] = .6
        frame.depth_m[:, 80:] = .5
        frame.depth_m[45:75, 100:124] = .44
        objects, planes = detect_objects(frame)
        self.assertEqual(len(planes), 2)
        self.assertEqual(len(objects), 1)
        self.assertEqual(objects[0]['box'], [100, 45, 124, 75])

    def test_slightly_tilted_work_surface_is_estimated(self):
        frame = synthetic_frame()
        rotate = Rotation.from_euler('y', 5, degrees=True).as_matrix()
        frame.T_world_depth[:3, :3] = rotate @ frame.T_world_depth[:3, :3]
        objects, planes = detect_objects(frame)
        self.assertEqual(len(objects), 1)
        self.assertGreater(abs(planes[0]['normal'][0]), .05)

    def test_robot_pixels_cannot_become_object_candidates(self):
        frame = synthetic_frame()
        robot = np.zeros(frame.depth_m.shape, bool)
        robot[45:75, 68:92] = True
        with self.assertRaisesRegex(ValueError, 'No object points'):
            detect_objects(frame, excluded=robot)

    def test_empty_scene_does_not_select_the_floor(self):
        frame = synthetic_frame()
        frame.depth_m[:] = .6
        with self.assertRaisesRegex(ValueError, 'No object points'):
            detect_objects(frame)

    def test_missing_target_depth_keeps_counts_and_support_diagnostics(self):
        frame = synthetic_frame()
        frame.depth_m[45:75, 68:92] = 0
        with self.assertRaises(ObjectDetectionError) as caught:
            detect_objects(frame)
        diagnostic = caught.exception.diagnostics
        self.assertEqual(diagnostic['missing_depth_pixels'], 720)
        self.assertEqual(diagnostic['valid_depth_pixels'], frame.depth_m.size-720)
        self.assertEqual(diagnostic['robot_excluded_pixels'], 0)
        self.assertEqual(diagnostic['candidate_pixels'], 0)
        self.assertTrue(diagnostic['support_planes'])
        self.assertIn('0 usable points', str(caught.exception))

    def test_oversized_surface_is_not_a_grasp_candidate(self):
        frame = synthetic_frame()
        frame.depth_m[25:95, 40:120] = .54
        with self.assertRaises(ValueError):
            detect_objects(frame)

    def test_invalid_or_untransformed_input_is_rejected(self):
        frame = synthetic_frame()
        frame.depth_m[:] = 0
        with self.assertRaisesRegex(ValueError, 'Too few valid'):
            detect_objects(frame)
        frame.meta['world_frame'] = 'color_optical'
        with self.assertRaisesRegex(ValueError, 'robot-base'):
            detect_objects(frame)


if __name__ == '__main__':
    unittest.main()
