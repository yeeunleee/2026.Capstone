"""Model convention changes must affect perception, planning and execution equally."""
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from capstone_curobo.calibration import flange_model, load_handeye
from capstone_curobo.physical import model_context
from capstone_curobo.profiles import ROOT, active_profile, execution_settings
from capstone_curobo.review_geometry import ReviewGeometry


class OldUrdfTests(unittest.TestCase):
    def test_planner_chain_equals_official_old_at_100_poses(self):
        p = active_profile(name='urdf-old')
        source = flange_model(load_handeye(p['handeye_file']), None)
        geometry = ReviewGeometry(p['robot'])
        lower = np.maximum(source.limits[:, 0], geometry.limits[:, 0])
        upper = np.minimum(source.limits[:, 1], geometry.limits[:, 1])
        for q in np.random.default_rng(25).uniform(lower, upper, size=(100, 6)):
            np.testing.assert_allclose(geometry.transforms(q)['flange_link'], source.fk(q), atol=1e-12)
        self.assertEqual(geometry.limits[0, 1], 2.168)

    def test_supplied_matrix_and_zero_offsets_preserved(self):
        old = active_profile(name='urdf-old')
        mdh = active_profile(name='mdh')
        np.testing.assert_array_equal(load_handeye(old['handeye_file'])['T_E_C'],
                                      load_handeye(mdh['handeye_file'])['T_E_C'])
        context = model_context(old['robot'])
        self.assertEqual(context['fk_backend'], 'urdf')
        self.assertEqual(context['joint_offsets_rad'], [0.]*6)
        self.assertEqual(old['robot'], old['park_robot'])
        self.assertEqual(old['robot'], old['navigation_robot'])

    def test_mdh_originals_match_pre_switch_backup(self):
        from capstone_curobo.physical import digest
        backup = ROOT/'backups/mdh_before_urdf_old_20261125T171103+0900/manifest.json'
        record = json.loads(backup.read_text())['files']
        p = active_profile(name='mdh')
        for path in (p['setup'], p['handeye_file'], p['robot'],
                     p['robot'].with_name('piper_nominal.urdf'), ROOT.parent/'rgbd_capture/models/piper_mdh.json'):
            self.assertEqual(digest(path), record[str(path.relative_to(ROOT.parent))])

    def test_mobile_and_planner_select_same_official_bounds(self):
        sys.path.insert(0, str(ROOT.parent/'piper_realsense/src'))
        from capstone_mobile.config import load_config
        p = active_profile()
        cfg = load_config(p['mobile_config'])['piper']
        settings = execution_settings()
        self.assertEqual(cfg['robot_profile'], p['name'])
        if p['fk_backend'] == 'urdf':
            self.assertEqual(cfg['kinematic_urdf_sha256'], model_context(p['robot'])['fk_urdf_sha256'])
            self.assertEqual(cfg['model_limits_rad'], settings['model_limits_rad'])

    def test_execution_checks_old_chain_and_rejects_profile_mismatch_before_motion(self):
        sys.path.insert(0, str(ROOT.parent/'rgbd_capture/src'))
        from capstone_curobo.execution import PiperExecutor
        p = active_profile(name='urdf-old')
        context = model_context(p['robot'])
        q = np.array([.1, 1.2, -1.2, 0., .6, 0.])
        phases = [('approach', np.stack([q, q]), .1)]
        class Session:
            config = {'piper': {'kinematic_urdf_sha256': context['fk_urdf_sha256']}}
            limit_records = [dict(max_velocity_rad_s=1., max_acceleration_rad_s2=2.) for _ in range(6)]
            def preflight(self):
                return SimpleNamespace(joints=q.tolist(), gripper_m=.08)
            def validate_pose(self, *args):
                pass
            def command(self, *args, **kwargs):
                raise AssertionError('No hardware commands allowed')
        session = Session()  # No SDK FK method: the old chain must be authoritative.
        plan = dict(model_sha256=context['config_sha256'], physical_model=context,
                    observation=dict(q_capture=q.tolist()),
                    phases=dict(approach=dict(joint_names=[f'joint{i}' for i in range(1,7)],
                                             position=np.stack([q,q]).tolist(), dt_s=.1, time_s=[0.,.1])))
        with patch('capstone_curobo.execution.readiness', return_value=['test stop before arming']):
            runner = PiperExecutor(session)
            with self.assertRaisesRegex(ValueError, 'test stop before arming'):
                runner.run(plan, context, phases)
            self.assertFalse(runner.armed)
        session.config['piper']['kinematic_urdf_sha256'] = 'different-model'
        with self.assertRaisesRegex(ValueError, 'profile disagree'):
            PiperExecutor(session).run(plan, context, phases)


if __name__ == '__main__':
    unittest.main()
