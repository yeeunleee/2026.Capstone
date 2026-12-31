from pathlib import Path
import tempfile
import unittest
import numpy as np
from capstone_curobo.planning import approach_axis
from capstone_curobo.robot_model import structural_collision_ignores, cover_cad_triangles, prepare_piper
from capstone_curobo.frames import synthetic_frame, select_object


class ContractTests(unittest.TestCase):
    def test_approach_tracks_grasp_axis_after_tool_rotation(self):
        transform = np.array([[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, .13], [0, 0, 0, 1.]])
        self.assertEqual(approach_axis(transform), ('x', -1.))
        angle = np.pi/4
        transform[:3, :3] = [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]
        with self.assertRaisesRegex(ValueError, 'aligned'):
            approach_axis(transform)

    def test_fixed_assemblies_and_neighbours_only(self):
        xml = '''<robot name="test">
          <link name="a"/><link name="b"/><link name="c"/><link name="d"/><link name="e"/>
          <joint name="j1" type="fixed"><parent link="a"/><child link="b"/></joint>
          <joint name="j2" type="revolute"><parent link="b"/><child link="c"/></joint>
          <joint name="j3" type="revolute"><parent link="c"/><child link="d"/></joint>
          <joint name="j4" type="fixed"><parent link="d"/><child link="e"/></joint>
        </robot>'''
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.urdf'
            path.write_text(xml)
            pairs = structural_collision_ignores(path)
        self.assertEqual(set(pairs['a']), {'b', 'c'})
        self.assertNotIn('e', pairs['a'])
        self.assertEqual(set(pairs['c']), {'a', 'b', 'd', 'e'})
        for a, neighbours in pairs.items():
            for b in neighbours:
                self.assertIn(a, pairs[b])

    def test_support_height_cannot_be_used_in_optical_frame(self):
        frame = synthetic_frame()
        frame.meta['world_frame'] = 'color_optical'
        with self.assertRaisesRegex(ValueError, 'robot base'):
            select_object(frame, (50, 35, 110, 85), support_z=0.)

    def test_skew_requires_rectification(self):
        frame = synthetic_frame()
        frame.intrinsics[0, 1] = 1.
        with self.assertRaisesRegex(ValueError, 'rectification'):
            frame.validate()

    def test_supplemental_spheres_cover_large_faces(self):
        import trimesh
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            mesh = trimesh.creation.box(extents=[.12, .03, .02])
            mesh.export(folder/'box.stl')
            (folder/'test.urdf').write_text(f'<robot name="test"><link name="a"><collision><geometry><mesh filename="{folder}/box.stl"/></geometry></collision></link></robot>')
            spheres = {'a': [{'center': [0, 0, 0], 'radius': .002}]}
            report = cover_cad_triangles(folder/'test.urdf', spheres)
            self.assertEqual(report['a']['uncovered_surface_triangles'], 0)
            self.assertGreater(report['a']['supplemental_spheres'], 0)
            points = trimesh.sample.sample_surface(mesh, 2000, seed=41)[0]
            values = np.asarray([s['center']+[s['radius']] for s in spheres['a']])
            distance = np.linalg.norm(points[:, None]-values[None, :, :3], axis=-1)-values[None, :, 3]
            self.assertTrue(np.all(distance.min(1) <= 0))

    def test_nominal_gripper_resolves_mimics_before_gpu_loading(self):
        import xml.etree.ElementTree as ET
        source = Path(__file__).resolve().parents[2]/'rgbd_capture/models/piper_visual'
        if not source.is_dir():
            self.skipTest('Existing PiPER CAD asset bundle unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            root = ET.parse(prepare_piper(source, Path(tmp))).getroot()
            moving = [j.get('name') for j in root.findall('joint') if j.get('type') != 'fixed']
            self.assertEqual(moving, [f'joint{i}' for i in range(1, 7)])
            self.assertFalse(root.findall('.//mimic'))
            for name, y in [('gripper_joint1', -.035), ('gripper_joint2', .035)]:
                xyz = np.fromstring(root.find(f"joint[@name='{name}']/origin").get('xyz'), sep=' ')
                np.testing.assert_allclose(xyz, [0, y, .138], atol=1e-7)
