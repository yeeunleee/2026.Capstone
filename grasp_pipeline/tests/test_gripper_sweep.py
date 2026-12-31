import unittest
import sys
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from capstone_curobo.frames import DepthFrame, synthetic_frame
from capstone_curobo.gripper_sweep import check_plan_closing_sweep, check_sweep, filter_transient_target_noise, link_transforms, sphere_box_clearance


class SweepTests(unittest.TestCase):
    def test_sphere_box_contact_and_clearance(self):
        got = sphere_box_clearance([[0, 0, 0], [2, 0, 0], [2, 2, 0]], [.1, 1., .1],
                                   np.array([-1., -1., -1.]), np.array([1., 1., 1.]))
        np.testing.assert_allclose(got, [-.1, 0., np.sqrt(2)-.1])

    def test_urdf_matches_calibrated_fk_and_finger_opening(self):
        root = Path(__file__).resolve().parents[2]
        urdf = root/'grasp_pipeline/models/physical_cad_gap3mm_test/piper_nominal.urdf'
        if not urdf.is_file():
            self.skipTest('Physical test URDF not built')
        sys.path.insert(0, str(root/'rgbd_capture/src'))
        from capstone_grasp.geometry import PiperModel
        model = PiperModel(root/'rgbd_capture/models/piper_mdh.json')
        for q in ([0., .5, -.6, 0., .3, 0.], [.2, 1., -1.2, -.2, .6, .4]):
            closed = link_transforms(urdf, q, 0.)
            opened = link_transforms(urdf, q, .08)
            # URDF and MDH round nominal link lengths differently (<0.2 mm).
            np.testing.assert_allclose(opened['flange_link'][:3, :3], model.fk(q)[:3, :3], atol=1e-6)
            self.assertLess(np.linalg.norm(opened['flange_link'][:3, 3]-model.fk(q)[:3, 3]), .0002)
            inv = np.linalg.inv(opened['flange_link'])
            for name, sign in [('gripper_link1', -1), ('gripper_link2', 1)]:
                a, b = inv @ closed[name], inv @ opened[name]
                np.testing.assert_allclose(b[:3, 3]-a[:3, 3], [0., sign*.04, 0.], atol=1e-7)


class ClosingPlanTests(unittest.TestCase):
    def setUp(self):
        import trimesh
        import yaml
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        mesh = root/'finger.stl'
        trimesh.creation.box(extents=[.02, .01, .04]).export(mesh)
        links = ['base_link', 'flange_link', 'gripper_base', 'd435_body', 'gripper_link1', 'gripper_link2']
        parts = [f'<link name="{name}"/>' for name in links[:4]]
        for name in links[4:]:
            parts.append(f'<link name="{name}"><collision><geometry><mesh filename="{mesh}"/></geometry></collision></link>')
        joints = [('flange', 'base_link', 'flange_link', '.4 0 0'),
                  ('body', 'flange_link', 'gripper_base', '0 0 0'),
                  ('camera', 'flange_link', 'd435_body', '0 0 .05'),
                  ('gripper_joint1', 'gripper_base', 'gripper_link1', '0 -.04 .05'),
                  ('gripper_joint2', 'gripper_base', 'gripper_link2', '0 .04 .05')]
        for name, parent, child, xyz in joints:
            parts.append(f'<joint name="{name}" type="fixed"><parent link="{parent}"/><child link="{child}"/><origin xyz="{xyz}"/></joint>')
        urdf = root/'robot.urdf'
        urdf.write_text('<robot name="sweep-test">'+''.join(parts)+'</robot>')
        self.config = root/'robot.yml'
        self.kin = dict(urdf_path=str(urdf), collision_spheres={'base_link': [], 'd435_body': []})
        self.save_config = lambda: self.config.write_text(yaml.safe_dump(dict(robot_cfg=dict(kinematics=self.kin))))
        self.save_config()
        self.frame = synthetic_frame()
        self.mask = self.frame.depth_m < .6
        self.plan = dict(model_sha256='model', physical_model=dict(aperture_m=.08, floor_z_m=0.),
                         phases=dict(grasp=dict(joint_names=[f'joint{i}' for i in range(1, 7)],
                                                position=[[0.]*6, [.1]*6])))

    def check(self):
        return check_plan_closing_sweep(self.config, self.plan, self.frame, self.mask)

    def test_selected_target_contact_is_allowed_and_background_is_retained(self):
        # Target points intersect the closed fingers, so contact separation matters.
        all_points, _ = self.frame.points()
        unseparated = check_sweep(self.config, [.1]*6, .08, 0., all_points, floor_z=0.)
        self.assertFalse(unseparated['ok'])
        result = self.check()
        self.assertTrue(result['ok'], result['reasons'])
        self.assertEqual(result['target_observed_points'], 720)
        self.assertEqual(result['observed_points'], self.frame.depth_m.size-720)
        self.assertFalse(result['unobserved_space_certified'])

    def test_non_target_obstacle_inside_target_box_blocks_closing(self):
        # A nearby component inside the same ROI must not be excluded as contact.
        self.mask[60, 80] = False
        self.frame.depth_m[60, 80] = .55
        result = self.check()
        self.assertFalse(result['ok'])
        self.assertTrue(any('observed obstacle' in reason for reason in result['reasons']))
        self.assertGreater(sum(f['obstacle_points'] for f in result['fingers']), 0)

    def slanted_fingers(self, *, flange_tilt=False):
        import trimesh
        mesh = trimesh.creation.box(extents=[.02, .01, .04])
        mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi/4, [0, 1, 0]))
        mesh.export(Path(self.temp.name)/'finger.stl')
        if flange_tilt:
            import xml.etree.ElementTree as ET
            path = Path(self.kin['urdf_path'])
            tree = ET.parse(path)
            tree.getroot().find("joint[@name='flange']/origin").set('rpy', f'0 {np.pi/4} 0')
            tree.write(path)

    def test_empty_corner_of_finger_box_is_not_an_obstacle(self):
        self.slanted_fingers()
        # Inside the old swept AABB, but >18 mm from the actual convex sweep.
        result = check_sweep(self.config, [.1]*6, .08, 0., [[.42, -.02, .03]], floor_z=-.1)
        self.assertTrue(result['ok'], result['reasons'])

    def test_floor_clearance_uses_cad_vertices_instead_of_empty_box_corners(self):
        self.slanted_fingers(flange_tilt=True)
        # Two 45-degree rotations make the true bottom .05/sqrt(2)-.01.
        # Rotating the enclosing AABB invents a lower corner outside the mesh.
        result = check_sweep(self.config, [.1]*6, .08, 0., np.empty((0, 3)), floor_z=.01)
        self.assertTrue(result['ok'], result['reasons'])
        for finger in result['fingers']:
            self.assertAlmostEqual(finger['floor_clearance_m'], .05/np.sqrt(2)-.02, places=7)

    def test_floor_and_camera_self_collision_block_closing(self):
        self.plan['physical_model']['floor_z_m'] = .04
        result = self.check()
        self.assertFalse(result['ok'])
        self.assertTrue(any('floor clearance' in reason for reason in result['reasons']))
        self.plan['physical_model']['floor_z_m'] = 0.
        self.kin['collision_spheres']['d435_body'] = [dict(center=[0., 0., 0.], radius=.005)]
        self.save_config()
        result = self.check()
        self.assertFalse(result['ok'])
        self.assertTrue(any('self collision' in reason for reason in result['reasons']))

    def test_last_reached_grasp_configuration_is_used(self):
        with patch('capstone_curobo.gripper_sweep.check_sweep', return_value=dict(ok=True, reasons=[])) as sweep:
            result = self.check()
        self.assertTrue(result['ok'])
        np.testing.assert_array_equal(sweep.call_args.args[1], [.1]*6)
        self.assertEqual(sweep.call_args.args[2:4], (.08, 0.))

    def test_missing_inputs_and_unavailable_geometry_remain_unchecked(self):
        for change in ('context', 'joints', 'mask', 'geometry'):
            with self.subTest(change=change):
                plan = json.loads(json.dumps(self.plan))
                mask = self.mask.copy()
                config = self.config
                if change == 'context': plan['physical_model'] = None
                if change == 'joints': plan['phases']['grasp']['joint_names'].reverse()
                if change == 'mask': mask[:] = False
                if change == 'geometry': config = self.config.with_name('missing.yml')
                result = check_plan_closing_sweep(config, plan, self.frame, mask)
                self.assertFalse(result['ok'])
                self.assertTrue(result['reasons'])

    def test_trial_does_not_reduce_floor_margin_or_erase_unproven_obstacle(self):
        self.plan['physical_model']['floor_z_m'] = .022
        report = check_plan_closing_sweep(self.config, self.plan, self.frame, self.mask,
                                         noise_tolerant=True)
        self.assertFalse(report['ok'])
        self.assertEqual(report['margin_m'], .005)
        self.assertEqual(report['floor_margin_m'], .01)
        self.assertTrue(any('floor' in reason for reason in report['reasons']))
        self.plan['physical_model']['floor_z_m'] = 0.
        self.mask[60, 80] = False
        self.frame.depth_m[60, 80] = .55
        report = check_plan_closing_sweep(self.config, self.plan, self.frame, self.mask,
                                         noise_tolerant=True)
        self.assertFalse(report['ok'])
        self.assertEqual(report['noise_filter']['ignored_points'], 0)
        self.assertIn('strict_result', report)

    def test_protected_observed_floor_points_keep_ten_mm_margin(self):
        # This point is 7 mm outside a finger box: trial margin alone passes,
        # but a protected observed support point must still block it.
        point = np.array([[.417, .02, .05]])
        trial = check_sweep(self.config, [.1]*6, .08, 0., point, floor_z=0., margin_m=.005)
        self.assertTrue(trial['ok'])
        protected = check_sweep(self.config, [.1]*6, .08, 0., point, floor_z=0., margin_m=.005,
                                obstacle_margins_m=np.array([.01]))
        self.assertFalse(protected['ok'])


class TemporalNoiseTests(unittest.TestCase):
    def setUp(self):
        depth = np.full((201, 201), .65, np.float32)
        depth[92:109, 124:145] = .5
        k = np.array([[1000., 0, 100], [0, 1000., 100], [0, 0, 1]])
        meta = dict(world_frame='base_link', robot_stationary=True, q_capture=[0.]*6,
                    host_monotonic_s=100., camera_serial='test')
        self.frame = DepthFrame(depth.copy(), k, np.eye(4), meta).validate()
        mask = np.zeros(depth.shape, bool)
        mask[92:109, 124:145] = True
        self.target, _ = self.frame.points(mask)
        self.history = [DepthFrame(depth.copy(), k, np.eye(4), dict(meta, host_monotonic_s=t)).validate()
                        for t in (98., 99.)]
        self.planes = [dict(normal=[0., 0., 1.], offset=-.4)]
        self.probe = np.array([[0., 0., .5]])

    def filter(self, points=None):
        return filter_transient_target_noise(self.probe if points is None else points,
                                             self.target, self.frame, self.history, self.planes)

    def test_isolated_transient_target_adjacent_point_requires_free_space_evidence(self):
        keep, report = self.filter()
        self.assertFalse(keep[0])
        self.assertEqual(report['ignored_points'], 1)
        self.assertEqual(report['usable_history_frames'], 2)

    def test_persistent_or_unobserved_point_is_never_ignored(self):
        for depth in (.5, 0.):
            with self.subTest(depth=depth):
                for old in self.history:
                    old.depth_m[99:102, 99:102] = depth
                keep, report = self.filter()
                self.assertTrue(keep[0])
                self.assertEqual(report['ignored_points'], 0)

    def test_cluster_and_more_than_three_isolated_probes_are_retained(self):
        cluster = np.array([[0., 0., .5], [.001, 0., .5]])
        keep, report = self.filter(cluster)
        self.assertTrue(keep.all())
        probes = np.array([[0., y, z] for y in (-.0035, .0035) for z in (.4965, .5035)])
        keep, report = self.filter(probes)
        self.assertTrue(keep.all())
        self.assertIn('More than three', report['note'])

    def test_floor_adjacent_and_non_target_points_are_retained(self):
        self.planes = [dict(normal=[0., 0., 1.], offset=-.495)]
        keep, _ = self.filter()
        self.assertTrue(keep.all())
        self.planes = [dict(normal=[0., 0., 1.], offset=-.4)]
        keep, _ = self.filter(np.array([[-.05, 0., .5]]))
        self.assertTrue(keep.all())

    def test_missing_moving_duplicate_or_changed_scene_history_is_not_evidence(self):
        for mode in ('missing', 'moving', 'duplicate', 'scene'):
            with self.subTest(mode=mode):
                self.setUp()
                if mode == 'missing': self.history = []
                if mode == 'moving': self.history[0].meta['q_capture'] = [.01]+[0.]*5
                if mode == 'duplicate': self.history[1].meta['host_monotonic_s'] = 98.
                if mode == 'scene': self.history[0].depth_m[:] = .65
                keep, report = self.filter()
                self.assertTrue(keep.all())
                self.assertEqual(report['ignored_points'], 0)


if __name__ == '__main__':
    unittest.main()
