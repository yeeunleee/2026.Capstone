import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import sys

import numpy as np

from capstone_curobo.calibration import import_in_base, load_handeye, flange_model


class CalibrationSelectionTests(unittest.TestCase):
    def test_mdh_trial_uses_supplied_matrix_without_urdf_offsets(self):
        root = Path(__file__).resolve().parents[1]
        handeye = root/'calibration/handeye_floorfit_mdh_20261125.json'
        model_path = root.parent/'rgbd_capture/models/piper_mdh.json'
        if not handeye.is_file() or not model_path.is_file():
            self.skipTest('MDH calibration assets unavailable')
        h = load_handeye(handeye)
        source = json.loads((root/'calibration/handeye_floorfit_20261125.json').read_text())
        self.assertEqual(h['fk_backend'], 'mdh')
        self.assertEqual(h['T_E_C'], source['T_link6_cam'])
        self.assertNotIn('urdf_joint_offset_deg', h)
        setup = json.loads((root/'calibration/physical_setup_floorfit_mdh_20261125.json').read_text())
        self.assertEqual(setup['joint_offsets']['offsets_rad'], [0.]*6)
        q = [0., .5, -.5, 0., .3, 0.]
        with tempfile.TemporaryDirectory() as folder:
            snapshot = Path(folder)/'snapshot.npz'
            meta = dict(camera_serial=h['camera_serial'], q_capture=q, synthetic=False,
                depth_intrinsics=dict(fx=100, fy=100, ppx=1, ppy=1, coeffs=[0]*5),
                depth_scale_m=.001, T_color_depth=np.eye(4).tolist())
            np.savez(snapshot, depth_raw=np.full((3, 3), 500, np.uint16), meta=json.dumps(meta))
            frame = import_in_base(snapshot, handeye, model_path, setup)
        expected = flange_model(h, model_path).fk(q) @ np.asarray(h['T_E_C'])
        np.testing.assert_allclose(frame.T_world_depth, expected, atol=1e-7)
        np.testing.assert_array_equal(frame.meta['q_capture'], q)
        np.testing.assert_array_equal(frame.meta['q_capture_encoder'], q)
        self.assertEqual(frame.meta['joint_offsets_rad'], [0.]*6)
        self.assertEqual(frame.meta['fk_backend'], 'mdh')

    def test_urdf_handeye_uses_offsets_once_and_preserves_native_depth_intrinsics(self):
        from scipy.spatial.transform import Rotation
        import xml.etree.ElementTree as ET
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            root = ET.Element('robot', name='six_joint_fixture')
            ET.SubElement(root, 'link', name='base_link')
            for index in range(1, 7):
                ET.SubElement(root, 'link', name=f'link{index}')
                j = ET.SubElement(root, 'joint', name=f'joint{index}', type='revolute')
                ET.SubElement(j, 'parent', link='base_link' if index == 1 else f'link{index-1}')
                ET.SubElement(j, 'child', link=f'link{index}')
                xyz = '.1 .2 .3' if index == 1 else '.25 0 0' if index == 3 else '0 0 0'
                ET.SubElement(j, 'origin', xyz=xyz, rpy='0 0 0')
                axis = '0 1 0' if index == 2 else '1 0 0' if index == 3 else '0 0 1'
                ET.SubElement(j, 'axis', xyz=axis)
                ET.SubElement(j, 'limit', lower='0' if index == 2 else '-3', upper='3')
            urdf = folder/'piper.urdf'
            ET.ElementTree(root).write(urdf)
            q_encoder = np.array([.1, 0., -.5, .2, .3, -.1])
            offsets_deg = [0, -2, 2, 0, 0, 0]
            offsets = np.deg2rad(offsets_deg)
            q = q_encoder+offsets
            t = np.eye(4)
            t[:3, 3] = [-.083958, .0057, .032435]
            handeye = folder/'handeye.json'
            record = dict(T_link6_cam=t.tolist(), camera=dict(serial='test', width=1280, height=720,
                K=[[912.3134, 0, 646.9579], [0, 911.6784, 366.0508], [0, 0, 1]]),
                urdf_joint_offset_deg=offsets_deg, fk_urdf_path='piper.urdf',
                fk_urdf_sha256=hashlib.sha256(urdf.read_bytes()).hexdigest(), verified=False)
            handeye.write_text(json.dumps(record))
            original = handeye.read_bytes()
            tc = np.eye(4); tc[0, 3] = .014
            snapshot = folder/'snapshot.npz'
            meta = dict(camera_serial='test', q_capture=q_encoder.tolist(), synthetic=False,
                depth_intrinsics=dict(fx=100, fy=101, ppx=1, ppy=1, coeffs=[0]*5),
                depth_scale_m=.001, T_color_depth=tc.tolist())
            np.savez(snapshot, depth_raw=np.full((3, 3), 500, np.uint16), meta=json.dumps(meta))
            setup = dict(joint_offsets=dict(offsets_rad=offsets.tolist()),
                handeye_acceptance=dict(accepted=True, handeye_sha256=hashlib.sha256(original).hexdigest()))
            frame = import_in_base(snapshot, handeye, folder/'unused-mdh.json', setup)
            rz = lambda angle: Rotation.from_euler('z', angle).as_matrix()
            ry = Rotation.from_euler('y', q[1]).as_matrix()
            expected = np.eye(4)
            expected[:3, :3] = rz(q[0]) @ ry @ Rotation.from_euler('x', q[2]).as_matrix() @ rz(sum(q[3:]))
            expected[:3, 3] = [.1, .2, .3] + rz(q[0]) @ ry @ np.array([.25, 0, 0])
            np.testing.assert_allclose(frame.T_world_depth, expected @ t @ tc, atol=1e-7)
            np.testing.assert_allclose(frame.meta['q_capture'], q)
            np.testing.assert_array_equal(frame.meta['q_capture_encoder'], q_encoder)
            self.assertEqual(frame.meta['fk_backend'], 'urdf')
            self.assertEqual(frame.intrinsics[0, 0], 100)
            self.assertEqual(frame.meta['world_frame'], 'base_link')
            self.assertFalse(frame.meta['handeye_independently_verified'])
            self.assertEqual(handeye.read_bytes(), original)
            with self.assertRaisesRegex(ValueError, 'offset'):
                import_in_base(snapshot, handeye, folder/'unused-mdh.json', dict(joint_offsets=dict(offsets_rad=[0.]*6)))
            urdf.write_text(urdf.read_text()+'\n')
            with self.assertRaisesRegex(ValueError, 'URDF changed'):
                flange_model(load_handeye(handeye), folder/'unused-mdh.json')

    def test_selected_matrix_and_zero_offsets_preserve_verification_status(self):
        model = Path(__file__).resolve().parents[2]/'rgbd_capture/models/piper_mdh.json'
        if not model.is_file():
            self.skipTest('PiPER model unavailable')
        sys.path.insert(0, str(model.parent.parent/'src'))
        from capstone_grasp.geometry import PiperModel
        q = [0., .5, -.5, 0., .3, 0.]
        x = np.eye(4); x[:3, 3] = [.02, -.03, .04]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            handeye = folder/'handeye.json'
            original = json.dumps(dict(T_E_C=x.tolist(), verified=False, synthetic=False,
                camera_frame='color_optical', units='m_rad', camera_serial='test',
                model_sha256=hashlib.sha256(model.read_bytes()).hexdigest()))
            handeye.write_text(original)
            snapshot = folder/'snapshot.npz'
            meta = dict(camera_serial='test', q_capture=q, synthetic=False,
                depth_intrinsics=dict(fx=100, fy=100, ppx=1, ppy=1, coeffs=[0]*5),
                depth_scale_m=.001, T_color_depth=np.eye(4).tolist())
            np.savez(snapshot, depth_raw=np.full((3, 3), 500, np.uint16), meta=json.dumps(meta))
            setup = dict(joint_offsets={'offsets_rad': [0.]*6},
                handeye_acceptance={'accepted': True, 'handeye_sha256': hashlib.sha256(handeye.read_bytes()).hexdigest()})
            f = import_in_base(snapshot, handeye, model, setup)
            np.testing.assert_allclose(f.T_world_depth, PiperModel(model).fk(q) @ x, atol=1e-7)
            self.assertEqual(f.meta['q_capture'], q)
            self.assertEqual(f.meta['joint_offsets_rad'], [0.]*6)
            self.assertFalse(f.meta['handeye_independently_verified'])
            self.assertEqual(f.meta['world_frame'], 'base_link')
            self.assertEqual(handeye.read_text(), original)
            setup['handeye_acceptance']['handeye_sha256'] = 'another-calibration'
            f = import_in_base(snapshot, handeye, model, setup)
            self.assertFalse(f.meta['calibration_verified'])
            self.assertEqual(f.meta['world_frame'], 'base_link_inspection')


if __name__ == '__main__':
    unittest.main()
