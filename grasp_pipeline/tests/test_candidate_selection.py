import unittest
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import nullcontext

import numpy as np
from scipy.spatial.transform import Rotation

from capstone_curobo.candidate_selection import view_angles_deg, priority_order
from capstone_curobo.grasping import GraspGenerator


class Tensor:
    def __init__(self, value): self.value = np.asarray(value)
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.value
    def __len__(self): return len(self.value)


class CandidateSelectionTests(unittest.TestCase):
    def test_view_angle_means_camera_to_object_versus_gripper_approach(self):
        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        poses[:, :3, :3] = Rotation.from_euler('y', np.array([[0], [90], [180]]), degrees=True).as_matrix()
        frame = SimpleNamespace(T_world_depth=np.eye(4), meta={})
        points = np.array([[0., 0., 1.]])
        np.testing.assert_allclose(view_angles_deg(frame, points, poses), [0, 90, 180], atol=1e-6)
        world = np.eye(4); world[:3, :3] = Rotation.from_euler('x', 37, degrees=True).as_matrix()
        world[:3, 3] = [2, 3, 4]
        frame.T_world_depth = world
        moved = points @ world[:3, :3].T+world[:3, 3]
        np.testing.assert_allclose(view_angles_deg(frame, moved, world @ poses), [0, 90, 180], atol=1e-6)

    def test_rgb_camera_origin_uses_depth_to_color_extrinsics(self):
        t = np.eye(4); t[0, 3] = .1
        frame = SimpleNamespace(T_world_depth=np.eye(4), meta=dict(T_color_depth=t.tolist()))
        angle = view_angles_deg(frame, [[.3, 0, 1.]], np.eye(4)[None])
        np.testing.assert_allclose(angle, [np.degrees(np.arctan(.4))], atol=1e-6)

    def test_sixty_degree_group_then_score_not_smallest_angle(self):
        scores, angles = [.2, .8, .99], [5., 55., 61.]
        np.testing.assert_array_equal(priority_order(scores, angles), [1, 0, 2])
        np.testing.assert_array_equal(priority_order(scores, angles, [True, False, True]), [0, 2])

    def test_generation_keeps_all_two_hundred_including_low_scores(self):
        generator = GraspGenerator.__new__(GraspGenerator)
        generator.candidates = 200; generator.sampler = SimpleNamespace()
        poses = np.repeat(np.eye(4)[None], 200, axis=0)
        scores = np.linspace(.01, .99, 200)
        calls = []
        def infer(points, sampler, **kwargs):
            calls.append(kwargs)
            return Tensor(poses), Tensor(scores)
        modules = {'torch': SimpleNamespace(inference_mode=nullcontext),
                   'graspgenx.grasp_server': SimpleNamespace(GraspGenXSampler=SimpleNamespace(run_inference=infer))}
        with patch.dict('sys.modules', modules):
            kept, confidence = generator.generate(np.zeros((100, 3)))
        self.assertEqual(len(kept), 200)
        self.assertAlmostEqual(float(confidence.min()), .01)
        self.assertEqual(calls[0]['grasp_threshold'], -1.)
        self.assertEqual(calls[0]['num_grasps'], 200)
        self.assertEqual(calls[0]['topk_num_grasps'], 200)
        self.assertEqual(calls[0]['max_tries'], 1)


if __name__ == '__main__':
    unittest.main()
