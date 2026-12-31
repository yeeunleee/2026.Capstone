import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from capstone_curobo.capture import ResidentCapture


class ResidentCaptureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.out = self.root/'run'
        self.config = self.root/'mobile.toml'
        self.session = ResidentCapture(self.root, self.out, self.config)
        self.stationary = True
        self.sensor_number = 0
        self.sequence = 0
        self.repeat_sensor = False
        self.pending = None
        self.process = Mock(returncode=0)
        self.process.poll.return_value = None
        self.process.stdin.write.side_effect = self.write
        self.spawn = patch('capstone_curobo.capture.subprocess.Popen', return_value=self.process).start()
        self.addCleanup(patch.stopall)
        self.addCleanup(self.session.close)
        self.receive = patch.object(self.session, '_receive', side_effect=self.reply).start()

    def reply(self, timeout):
        return self.pending or dict(event='ready')

    def write(self, line):
        request = json.loads(line)
        if request['action'] == 'stop':
            return
        self.sequence += 1
        if not self.repeat_sensor:
            self.sensor_number += 1
        raw = Path(request['out'])
        raw.mkdir(parents=True, exist_ok=True)
        meta = dict(capture_request_id=request['id'], camera_sequence=self.sequence,
                    color_frame_number=self.sensor_number, depth_frame_number=self.sensor_number,
                    robot_stationary=self.stationary)
        np.savez(raw/'native.npz', meta=json.dumps(meta))
        status = dict(can_released=True, robot_feedback_available=True, robot_stationary=self.stationary)
        self.pending = dict(ok=True, id=request['id'], result=status)

    def capture(self, index=0, **options):
        return self.session.capture(self.out/str(index), with_robot=True,
                                    mobile_config=options.get('mobile_config', self.config))

    def test_two_captures_reuse_one_process_and_acknowledge_can_release(self):
        self.capture()
        self.capture(1)
        self.spawn.assert_called_once()
        self.assertEqual(self.session.last_frame_numbers, (2, 2))
        status = json.loads((self.out/'1/raw/worker_status.json').read_text())
        self.assertTrue(status['reused'])
        self.assertTrue(status['can_released'])
        self.session.close()
        self.process.wait.assert_called_once_with(timeout=8.)
        summary = json.loads((self.out/'camera-session.json').read_text())
        self.assertEqual(summary['status'], 'closed')

    def test_repeated_sensor_frame_is_rejected_even_with_a_new_reply_id(self):
        self.capture()
        self.repeat_sensor = True
        with self.assertRaisesRegex(ValueError, 'repeated sensor'):
            self.capture(1)

    def test_failed_stationarity_is_rejected_before_snapshot_use(self):
        self.stationary = False
        with self.assertRaisesRegex(ValueError, 'stationary check failed'):
            self.capture()
        self.assertTrue((self.out/'0/raw/native.npz').is_file())

    def test_profile_cannot_change_while_camera_is_running(self):
        self.capture()
        with self.assertRaisesRegex(ValueError, 'cannot switch'):
            self.capture(1, mobile_config=self.root/'other.toml')
        self.spawn.assert_called_once()

    def test_unresponsive_worker_is_terminated_and_reaped(self):
        self.capture()
        self.process.wait.side_effect = [subprocess.TimeoutExpired('camera', 8.), 0]
        self.session.close()
        self.process.terminate.assert_called_once()
        summary = json.loads((self.out/'camera-session.json').read_text())
        self.assertEqual(summary['status'], 'terminated')

    def test_ctrl_c_during_cleanup_still_reaps_the_camera_process(self):
        self.capture()
        self.process.wait.side_effect = [KeyboardInterrupt(), 0]
        with self.assertRaises(KeyboardInterrupt):
            self.session.close()
        self.process.terminate.assert_called_once()
        self.assertEqual(self.process.wait.call_count, 2)


if __name__ == '__main__':
    unittest.main()
