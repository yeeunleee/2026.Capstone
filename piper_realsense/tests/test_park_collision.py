"""Check the two operator exclusions without CAN or the physical robot."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from capstone_mobile.park_collision import assess, file_digest


class ParkCollisionTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.workspace = Path(self.folder.name)
        model = self.workspace/'grasp_pipeline/models/physical_cad_gap3mm_test/piper_physical.yml'
        model.parent.mkdir(parents=True)
        model.write_text('test model')
        urdf = model.with_name('robot.urdf')
        urdf.write_text('<robot/>')
        model.with_name('physical_model.json').write_text(json.dumps(dict(
            config_sha256=file_digest(model), urdf_sha256=file_digest(urdf),
            joint_offsets_rad=[0.]*6, sources={})))
        setup = self.workspace/'grasp_pipeline/calibration/physical_setup_cad_gap3mm_test.json'
        setup.parent.mkdir(parents=True)
        setup.write_text(json.dumps({'joint_offsets': {'offsets_rad': [0.]*6}}))
        scene = self.workspace/'robot_stack/arm_default/assembly/scene.json'
        scene.parent.mkdir(parents=True)
        scene.write_text('{"display_basket_support": {"lift_m": 0.0}}')
        self.gaps = np.array([[.02, -.0169, .02], [.02, -.0169, .02]])
        self.front_gap = .02
        self.gate = SimpleNamespace(kin={'urdf_path': str(urdf)}, joints=[],
            spheres={'gripper_link1': [], 'gripper_link2': []}, boxes=[
                dict(name='basket_back', center=[0., 0., 0.], dims=[1., 1., 1.], margin_m=.01),
                dict(name='basket_front', center=[2., 0., 0.], dims=[1., 1., 1.], margin_m=.01),
                dict(name='scout_cad_envelope', center=[0., 0., -1.], dims=[1., 1., 1.])])
        self.geometry = SimpleNamespace(
            keys=[('environment', 'link2', 'scout_floor_height', .03),
                  ('self', 'link1', 'link5', 0.), ('self', 'link2', 'link4', 0.)],
            env_links=['link2'], radii={'link2': np.zeros(1)},
            batch=lambda q: (self.gaps[:len(q)].copy(), None),
            transformed=lambda q: ({'link2': np.zeros((len(q), 1, 3))}, None))
        guard_path = Path(__file__).resolve().parents[2]/'robot_stack/arm_default/recovery_guard.py'
        spec = importlib.util.spec_from_file_location('_park_test_recovery_guard', guard_path)
        guard_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(guard_module)
        self.modules = {
            'clearance': SimpleNamespace(ClearanceGate=lambda _: self.gate,
                box_clearance=lambda points, radii, center, dims:
                    np.full(len(points), (-.0218 if center[0] == 0 else self.front_gap)+.01)),
            'recovery_planner': SimpleNamespace(PairGeometry=lambda _: self.geometry),
            'recovery_guard': guard_module}
        old_path = sys.path.copy()
        self.addCleanup(lambda: sys.path.__setitem__(slice(None), old_path))

    def check(self, *, recover_rest=False):
        with patch.dict('sys.modules', self.modules):
            return assess(self.workspace, np.zeros((2, 6)), 0., 0., recover_rest=recover_rest)

    def test_only_the_two_reported_pairs_are_excluded(self):
        result = self.check()
        self.assertEqual(result['checked_samples'], 2)
        self.assertEqual(result['excluded_collision_pairs'],
                         [['link1', 'link5'], ['link2', 'basket_back']])
        self.assertAlmostEqual(result['minimum_extra_clearance_mm'], 20.)

    def test_other_self_collision_pairs_still_block(self):
        self.gaps[0, 2] = -.01
        with self.assertRaisesRegex(ValueError, 'link2 / link4 clearance too small'):
            self.check()

    def test_other_basket_pairs_still_block(self):
        self.front_gap = -.01
        with self.assertRaisesRegex(ValueError, 'link2 / basket_front clearance too small'):
            self.check()

    def test_chassis_and_floor_clearance_still_block(self):
        self.gaps[0, 0] = -.01
        with self.assertRaisesRegex(ValueError, 'scout_floor_height clearance too small'):
            self.check()

    def test_recovery_reports_the_correct_remaining_pair_after_filtering(self):
        self.gaps[1, 2] = -.01
        with self.assertRaisesRegex(ValueError, 'recovery would worsen or add interference between link2 and link4'):
            self.check(recover_rest=True)


if __name__ == '__main__':
    unittest.main()
