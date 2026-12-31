import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from capstone_curobo.frames import DepthFrame, import_snapshot, select_object, synthetic_frame, robot_mask, surface_in_mask, cluster_objects


class FrameTests(unittest.TestCase):
    def test_optical_to_world_projection(self):
        f = synthetic_frame()
        points, uv = f.points()
        center = points[np.all(uv == [80, 60], axis=1)][0]
        np.testing.assert_allclose(center, [.4, 0, .06], atol=1e-6)

    def test_roi_cluster_excludes_background_plane(self):
        f = synthetic_frame()
        points, mask = select_object(f, (50, 35, 110, 85), seed=(80, 60))
        self.assertEqual(len(points), 30*24)
        np.testing.assert_allclose(points[:, 2], .06, atol=1e-6)
        self.assertFalse(mask[40, 60])

    def test_zero_depth_and_invalid_transforms_rejected(self):
        f = synthetic_frame()
        f.depth_m[:] = 0
        with self.assertRaises(ValueError):
            select_object(f, (0, 0, 160, 120))
        f.T_world_depth[0, 0] = 2
        with self.assertRaises(ValueError):
            f.validate()

    def test_roundtrip_preserves_frame_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = synthetic_frame()
            path = Path(tmp)/'frame.npz'
            f.save(path)
            g = DepthFrame.load(path)
            self.assertEqual(g.meta, f.meta)
            np.testing.assert_array_equal(g.depth_m, f.depth_m)

    def test_snapshot_uses_depth_intrinsics_and_extrinsics(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'snapshot.npz'
            extrinsic = np.eye(4)
            extrinsic[0, 3] = .025
            meta = {'depth_intrinsics': {'fx': 100, 'fy': 100, 'ppx': 1, 'ppy': 1, 'coeffs': [0]*5},
                    'depth_scale_m': .001, 'T_color_depth': extrinsic.tolist()}
            np.savez(path, depth_raw=np.full((3, 3), 500, np.uint16), meta=json.dumps(meta))
            f = import_snapshot(path)
            points, uv = f.points()
            center = points[np.all(uv == [1, 1], axis=1)][0]
            np.testing.assert_allclose(center, [.025, 0, .5], atol=1e-6)
            self.assertEqual(f.meta['world_frame'], 'color_optical')
            self.assertFalse(f.meta['calibration_verified'])
            with self.assertRaises(ValueError):
                import_snapshot(path, world_frame='base_link')

    def test_surface_selection_rejects_points_behind_target(self):
        f = synthetic_frame()
        points, mask = select_object(f, (50, 35, 110, 85), seed=(80, 60))
        hidden = points.copy()
        hidden[:, 2] -= .10
        selected = surface_in_mask(np.vstack((points, hidden)), f, mask)
        self.assertEqual(len(selected), len(points))
        np.testing.assert_allclose(selected[:, 2], .06, atol=1e-6)

    def test_robot_mask_uses_world_space_spheres(self):
        f = synthetic_frame()
        mask = robot_mask(f, [[.4, 0, .06, .01]], margin_m=0)
        self.assertTrue(mask[60, 80])
        self.assertFalse(mask[0, 0])
        self.assertLess(mask.sum(), 100)

    def test_components_separate_two_objects_above_plane(self):
        f = synthetic_frame()
        f.depth_m[20:35, 20:35] = .55
        objects = cluster_objects(f, support_z=0)
        self.assertEqual(len(objects), 2)
        self.assertEqual(sorted(len(x[0]) for x in objects), [225, 720])


if __name__ == '__main__':
    unittest.main()
