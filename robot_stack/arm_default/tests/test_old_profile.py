"""The saved MDH goal must be checked again after changing the arm model."""
import unittest
from unittest.mock import patch

import numpy as np

import default_pose as d
from capstone_curobo.profiles import active_profile
from clearance import ClearanceGate
from live_preview import build


class OldProfileTests(unittest.TestCase):
    def test_old_goal_collision_remains_blocked_without_changing_margins(self):
        selected = active_profile(name='urdf-old')
        with patch.object(d, 'MODEL', selected['navigation_robot']):
            reference, _, offsets, _, _ = d.configuration()
            # Keep the old collision fixture independent of the operator's active default.
            reference = dict(reference, joints_deg=[-3.893, 8.999, -47.068, -5.127, 37.091, -2.528])
            goal = np.radians(reference['joints_deg'])
            report = ClearanceGate(d.MODEL).assess(goal + offsets)
            self.assertTrue(any(v['link'] == 'link2' and v['obstacle'] == 'basket_back'
                                for v in report['violations']))
            source = {'arm': dict(capture_ready=True, connected=True, age=.001,
                                 joints_deg=reference['joints_deg'], reference=reference)}
            with self.assertRaisesRegex(ValueError, 'Goal violates'):
                build(source)


    def test_captured_return_clear_with_shared_cad_and_measured_width(self):
        from execute_return import verify_hashes
        from execution_profile import validate_execution_plan

        selected = active_profile(name='urdf-old')
        with patch.object(d, 'MODEL', selected['navigation_robot']):
            reference, _, _, _, _ = d.configuration()
            reference = dict(reference, joints_deg=[-3.838, 12.066, -47.06, -5.123, 27.146, 4.62])
            source = {'captured_at': 0., 'arm': {
                'capture_ready': True, 'connected': True, 'age': .005,
                'joints_deg': [-7.738, 6.643, -6.504, -.71, 42.071, 16.498],
                'reference': reference, 'gripper_age': .01,
                'gripper': {'position_valid': True, 'unit': 'm', 'value': .03668},
            }}
            result = build(source)
            self.assertEqual(result['status'], 'clear')
            self.assertEqual(result['gripper_aperture_m'], .03668)
            self.assertTrue(all(not sample['violations'] for sample in result['sample_checks']))
            self.assertTrue(any(path.endswith('/cad_clearance.py') for path in result['source_hashes']))
            self.assertTrue(any(path.endswith('.stl') for path in result['source_hashes']))
            validate_execution_plan(result)
            verify_hashes(result)


    def test_installed_park_pairs_are_applied_to_the_folded_return(self):
        from recovery_planner import return_geometry

        profile = active_profile(name='urdf-old')
        with patch.object(d, 'MODEL', profile['navigation_robot']), patch(
                'capstone_curobo.profiles.active_profile', return_value=profile):
            reference, _, offsets, _, _ = d.configuration()
            reference = dict(reference, joints_deg=[-3.838, 12.066, -47.06, -5.123, 27.146, 4.62])
            arm = {'capture_ready': True, 'connected': True, 'age': .005,
                   'joints_deg': [-8.003, 4.661, -4.372, .377, 39.402, -3.298],
                   'reference': reference, 'gripper_age': .01,
                   'gripper': {'position_valid': True, 'unit': 'm', 'value': .03668}}
            result = build({'captured_at': 0., 'arm': arm})
            self.assertEqual(result['status'], 'clear')
            self.assertEqual(result['collision_excluded_pairs'], [['link1', 'link5'], ['link2', 'basket_back']])
            self.assertTrue(all(not sample['violations'] for sample in result['sample_checks']))
            geometry = return_geometry(d.MODEL, .03668)
            start = np.radians(arm['joints_deg']) + offsets
            np.testing.assert_allclose(geometry.distances(start), geometry.path_distances([start])[0][0])
            self.assertIn(('environment', 'link2', 'basket_front', .01), geometry.keys)
            self.assertIn(('environment', 'link2', 'ground', .05), geometry.keys)
            self.assertIn(('self', 'link1', 'link6', 0.), geometry.keys)

        with patch('capstone_curobo.profiles.active_profile', return_value=active_profile(name='mdh')):
            geometry = return_geometry(profile['navigation_robot'], .03668)
            self.assertIn(('environment', 'link2', 'basket_back', .01), geometry.keys)
            self.assertFalse(geometry.excluded_pairs)


if __name__ == '__main__':
    unittest.main()
