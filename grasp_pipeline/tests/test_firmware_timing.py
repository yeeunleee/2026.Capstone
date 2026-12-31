import copy
import unittest

import numpy as np

from capstone_curobo.execution import JOINTS, validate_plan
from capstone_curobo.firmware_timing import normalize_limits, phase_peaks, retime_to_firmware, check_firmware_timing


def limits(acceleration=2., velocity=1.):
    return [dict(joint=i, max_velocity_rad_s=velocity, max_acceleration_rad_s2=acceleration) for i in range(1, 7)]


def sharp_phase():
    q = np.zeros((5, 6))
    q[:, 4] = [0., .0002, .0015, .0041, .0067]
    return dict(joint_names=JOINTS, position=q.tolist(), dt_s=.012,
                time_s=(np.arange(5)*.012).tolist())


class FirmwareTimingTests(unittest.TestCase):
    def test_velocity_compliant_acceleration_violation_is_fitted_without_changing_path(self):
        phase = sharp_phase()
        original = copy.deepcopy(phase)
        _, velocity, acceleration = phase_peaks(phase)
        self.assertLess(velocity.max(), .4)
        self.assertGreater(acceleration[4], 7.)
        with self.assertRaisesRegex(ValueError, 'acceleration limit: grasp joint5'):
            check_firmware_timing(dict(grasp=phase), limits())
        report = retime_to_firmware(dict(grasp=phase), limits(), .8)
        self.assertEqual(phase['position'], original['position'])
        self.assertGreater(report['phases']['grasp']['time_scale'], 1.)
        check_firmware_timing(dict(grasp=phase), limits())
        self.assertLessEqual(phase_peaks(phase)[2].max(), 1.9)

    def test_only_limited_phase_slows_and_derivatives_use_same_time_scale(self):
        gentle = dict(joint_names=JOINTS, position=np.linspace(0.,.001,5)[:,None].repeat(6,1).tolist(),
                      dt_s=.1, time_s=[0.,.1,.2,.3,.4])
        sharp = sharp_phase()
        q = np.asarray(sharp['position'])
        sharp['velocity'] = np.gradient(q,.012,axis=0).tolist()
        sharp['acceleration'] = np.gradient(np.gradient(q,.012,axis=0),.012,axis=0).tolist()
        before = copy.deepcopy(sharp)
        phases = dict(approach=gentle,grasp=sharp)
        report = retime_to_firmware(phases,limits(),.8)
        factor = report['phases']['grasp']['time_scale']
        self.assertEqual(report['phases']['approach']['time_scale'],1.)
        self.assertEqual(gentle['dt_s'],.1)
        np.testing.assert_allclose(sharp['velocity'],np.asarray(before['velocity'])/factor)
        np.testing.assert_allclose(sharp['acceleration'],np.asarray(before['acceleration'])/factor**2)
        self.assertAlmostEqual(sharp['time_s'][-1],before['time_s'][-1]*factor)

    def test_each_joint_uses_its_own_limits_and_refitting_is_idempotent(self):
        phase = sharp_phase()
        records = limits()
        records[4]['max_acceleration_rad_s2'] = .5
        records[4]['max_velocity_rad_s'] = .02
        retime_to_firmware(dict(grasp=phase),records,.8)
        _, velocity, acceleration = phase_peaks(phase)
        self.assertLessEqual(velocity[4],.019)
        self.assertLessEqual(acceleration[4],.475)
        before = copy.deepcopy(phase)
        report = retime_to_firmware(dict(grasp=phase),records,.8)
        self.assertEqual(report['phases']['grasp']['time_scale'],1.)
        self.assertEqual(before,phase)

    def test_invalid_or_reordered_firmware_records_are_rejected(self):
        for records in ([], limits()[:5], [dict(max_velocity_rad_s=1.)]*6,
                        limits(acceleration=0.), limits(acceleration=float('nan')), limits(velocity=float('inf')), limits(velocity=True),
                        list(reversed(limits()))):
            with self.subTest(records=records), self.assertRaises(ValueError):
                normalize_limits(records)

    def test_stored_derivatives_and_minimum_command_interval_are_also_respected(self):
        phase = sharp_phase()
        phase['acceleration'] = np.full((5,6), 20.).tolist()
        phase['velocity'] = np.full((5,6), 1.2).tolist()
        phase['jerk'] = np.full((5,6), 8.).tolist()
        report = retime_to_firmware(dict(grasp=phase), limits(), .8)
        scale = report['phases']['grasp']['time_scale']
        check_firmware_timing(dict(grasp=phase), limits())
        self.assertLessEqual(phase_peaks(phase)[2].max(), 1.9)
        np.testing.assert_allclose(phase['jerk'], np.full((5,6), 8.)/scale**3)
        phase = dict(joint_names=JOINTS, position=np.zeros((2,6)).tolist(), dt_s=.001, time_s=[0.,.001])
        retime_to_firmware(dict(approach=phase), limits(), .8)
        self.assertGreaterEqual(phase['dt_s'], .005)

    def test_preflight_uses_captured_firmware_limits_before_opening_devices(self):
        context=dict(config_sha256='model')
        plan=dict(model_sha256='model',physical_model=context,
                  phases=dict(approach=sharp_phase()),observation=dict(firmware_limits=limits()))
        with self.assertRaisesRegex(ValueError,'firmware acceleration limit'):
            validate_plan(plan,context)
        retime_to_firmware(plan['phases'],limits(),.4)
        self.assertEqual(len(validate_plan(plan,context)),1)


if __name__ == '__main__':
    unittest.main()
