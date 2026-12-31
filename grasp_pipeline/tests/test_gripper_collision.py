import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from capstone_curobo.gripper_collision import GripperCollisionChecker, observed_obstacles, penetrates_target


def cube(center):
    return np.array([[x, y, z] for x in (-.01, .01) for y in (-.01, .01)
                     for z in (-.01, .01)])+center


class GripperCollisionTests(unittest.TestCase):
    def checker(self):
        checker = GripperCollisionChecker.__new__(GripperCollisionChecker)
        checker.surface = checker.few = np.zeros((1, 3))
        checker.target_hull = ConvexHull(cube([10., 10., 10.])).equations
        checker.target_points = cube([10., 10., 10.]).astype(np.float32)
        checker.scene_tree = checker.transit_tree = None
        checker.model_sha256 = 'model'
        checker.context = dict(aperture_m=.08)
        checker.transform = np.eye(4)
        return checker

    def test_five_mm_open_mesh_margin_replaces_ten_mm_closing_margin(self):
        checker = self.checker()
        checker.scene_tree = cKDTree([[.008, 0., 0.]])
        self.assertTrue(checker.check_pose(np.eye(4))['ok'])
        checker.scene_tree = cKDTree([[.004, 0., 0.]])
        checked = checker.check_pose(np.eye(4))
        self.assertFalse(checked['ok'])
        self.assertTrue(any(reason.startswith('scene:') for reason in checked['reasons']))
        self.assertFalse(checked['closing_sweep_checked'])

    def test_single_pose_does_not_inspect_unplanned_fixed_offsets(self):
        checker = self.checker()
        checker.scene_tree = cKDTree([[0., 0., -.06]])
        checked = checker.check_pose(np.eye(4))
        self.assertGreater(checked['grasp_clearance_m'], .005)
        self.assertTrue(checked['ok'])
        self.assertFalse(checked['fixed_offset_checks'])

    def test_target_penetration_requires_more_than_two_mm_inside_all_planes(self):
        hull = ConvexHull(cube([0., 0., 0.])).equations
        self.assertFalse(penetrates_target(np.array([[.009, 0., 0.]]), hull))
        self.assertFalse(penetrates_target(np.array([[.007, .02, 0.]]), hull))
        self.assertTrue(penetrates_target(np.array([[.007, 0., 0.]]), hull))
        checker = self.checker()
        checker.target_hull = hull
        self.assertFalse(checker.check_pose(np.eye(4))['ok'])

    def test_obstacle_exclusion_is_metric_fifteen_mm_after_depth_stride(self):
        scene = np.array([[.010, 0., 0.], [.016, 0., 0.], [.03, 0., 0.], [.05, 0., 0.]])
        uv = np.array([[0, 0], [2, 0], [3, 0], [4, 1]])
        frame = SimpleNamespace(points=lambda: (scene, uv))
        np.testing.assert_allclose(observed_obstacles(frame, np.zeros((1, 3))), [[.016, 0., 0.]])

    def test_transit_uses_actual_trajectory_fk_and_twenty_mm_margin(self):
        checker = self.checker()
        def transforms(q, names):
            tool = np.eye(4)
            tool[0, 3] = q[0]
            return dict(tcp=tool)
        checker.geometry = SimpleNamespace(tool='tcp', transforms=transforms)
        q = np.zeros((2, 6)); q[1, 0] = 1.
        plan = dict(model_sha256='model', phases=dict(approach=dict(position=q.tolist(), joint_names=['joint1'])))
        checker.transit_tree = cKDTree([[.1, .025, 0.]])
        self.assertTrue(checker.check_plan(plan)['ok'])
        checker.transit_tree = cKDTree([[.1, .015, 0.]])
        checked = checker.check_plan(plan)
        self.assertFalse(checked['ok'])
        self.assertEqual(checked['checked_phases']['approach']['samples'], 20)
        self.assertTrue(any(reason.startswith('approach:') for reason in checked['reasons']))
        plan['model_sha256'] = 'old'
        with self.assertRaisesRegex(ValueError, 'different physical models'):
            checker.check_plan(plan)

    def test_approach_only_does_not_test_the_future_grasp_pose(self):
        checker = self.checker()
        checker.target_hull = ConvexHull(cube([0., 0., 0.])).equations
        def transforms(q, names):
            pose = np.eye(4); pose[0, 3] = q[0]
            return dict(tcp=pose)
        checker.geometry = SimpleNamespace(tool='tcp', transforms=transforms)
        q = np.zeros((2, 6)); q[:, 0] = [.1, .2]
        plan = dict(model_sha256='model', planned_stop_after='approach',
                    phases=dict(approach=dict(position=q.tolist())))
        self.assertFalse(checker.check_pose(np.eye(4))['ok'])
        checked = checker.check_plan(plan)
        self.assertTrue(checked['ok'])
        self.assertEqual(list(checked['checked_phases']), ['approach'])
        grasp = q.copy(); grasp[:, 0] = [.2, 0.]
        plan['phases']['grasp'] = dict(position=grasp.tolist())
        plan['planned_stop_after'] = 'grasp'
        checked = checker.check_plan(plan)
        self.assertFalse(checked['ok'])
        self.assertTrue(any(reason.startswith('grasp:') for reason in checked['reasons']))


if __name__ == '__main__':
    unittest.main()
