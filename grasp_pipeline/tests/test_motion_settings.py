from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

from capstone_curobo.motion_settings import MotionSettings, load_motion_settings, speed_scale_environment, SPEED_SCALE_ENV, default_pick_speed_scale


class MotionSettingsTests(unittest.TestCase):
    def test_default_speed_and_controller_policy(self):
        settings = load_motion_settings()
        self.assertEqual(settings.speed_scale, 2.)
        self.assertEqual(settings.max_velocity_rad_s, .4)
        self.assertEqual(settings.controller_speed_percent, 20)
        self.assertEqual(settings.command_rate_hz, 100.)

    def test_per_command_override_is_inherited_and_restored(self):
        with patch.dict(os.environ, {SPEED_SCALE_ENV: '2'}):
            with speed_scale_environment(1.):
                settings = load_motion_settings()
                self.assertEqual(os.environ[SPEED_SCALE_ENV], '1.0')
                self.assertEqual(settings.max_velocity_rad_s, .2)
                self.assertEqual(settings.controller_speed_percent, 10)
            self.assertEqual(os.environ[SPEED_SCALE_ENV], '2')

    def test_new_pick_default_doubles_previous_velocity_and_controller_rate(self):
        self.assertEqual(default_pick_speed_scale(), 4.)
        with speed_scale_environment(4.):
            settings = load_motion_settings()
            self.assertEqual(settings.max_velocity_rad_s, .8)
            self.assertEqual(settings.controller_speed_percent, 40)

    def test_invalid_policy_is_rejected(self):
        for values in [dict(max_velocity_rad_s=float('nan')), dict(max_velocity_rad_s=1.),
                       dict(controller_speed_percent=0), dict(controller_speed_percent=41),
                       dict(command_rate_hz=1000), dict(max_schedule_lag_s=-1),
                       dict(speed_scale=float('nan')), dict(speed_scale=0), dict(speed_scale=True)]:
            with self.assertRaises(ValueError): MotionSettings(**values)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'settings.toml'
            path.write_text('unknown = 1\n')
            with self.assertRaises(ValueError): load_motion_settings(path)
