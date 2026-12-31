import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import numpy as np
from capstone_curobo.capture import capture_snapshot, remember_native
from capstone_curobo.stationary import CaptureNotStationary, require_stationary, stationary_failure


class CaptureTests(unittest.TestCase):
    def test_trial_capture_retains_frames_while_mock_worker_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = root/'capture/raw'
            raw.mkdir(parents=True)
            (raw/'worker_status.json').write_text('{"robot_feedback_available": true}')
            meta = dict(depth_intrinsics=dict(fx=100, fy=100, ppx=1, ppy=1),
                        depth_scale_m=.001, T_color_depth=np.eye(4).tolist(), robot_stationary=True)
            np.savez(raw/'snapshot.npz', depth_raw=np.full((3, 3), 500, np.uint16), meta=json.dumps(meta))

            def worker(command, **kwargs):
                if not any('hardware_worker.py' in str(part) for part in command):
                    return
                for frame_id in (1, 2, 3):
                    temporary = raw/'native.tmp.npz'
                    np.savez(temporary, depth_raw=np.full((3, 3), 500, np.uint16),
                             meta=json.dumps(dict(meta, depth_frame_number=frame_id)))
                    temporary.replace(raw/'native.npz')
                    deadline = time.monotonic()+2.
                    while not (raw/f'history/{frame_id:09d}.npz').exists():
                        if time.monotonic() > deadline:
                            raise AssertionError('History collector missed a published frame')
                        time.sleep(.01)

            with patch('capstone_curobo.capture.subprocess.run', side_effect=worker), \
                 patch('capstone_curobo.capture.render_depth'):
                capture_snapshot(root, root/'capture', with_robot=True, save_history=True)
            self.assertEqual(len(list((raw/'history').glob('*.npz'))), 3)

    def test_history_retains_unique_atomic_depth_frames_without_devices(self):
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder)
            for frame_id in (1, 1, 2):
                np.savez(raw/'native.npz', depth_raw=np.full((3, 3), frame_id, np.uint16),
                         meta=json.dumps(dict(depth_frame_number=frame_id)))
                remember_native(raw)
            files = sorted((raw/'history').glob('*.npz'))
            self.assertEqual(len(files), 2)
            for path, expected in zip(files, (1, 2)):
                with np.load(path, allow_pickle=False) as data:
                    self.assertTrue(np.all(data['depth_raw'] == expected))

    def test_selected_device_profile_and_feedback_reach_worker(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)/'grasp_pipeline'
            out = root/'capture'
            raw = out/'raw'
            raw.mkdir(parents=True)
            (raw/'worker_status.json').write_text('{"robot_feedback_available": true}')
            config = root/'new-arm.toml'
            meta = dict(depth_intrinsics=dict(fx=100, fy=100, ppx=1, ppy=1),
                        depth_scale_m=.001, T_color_depth=np.eye(4).tolist(), robot_stationary=True)
            np.savez(raw/'snapshot.npz', depth_raw=np.full((3, 3), 500, np.uint16), meta=json.dumps(meta))
            np.savez(raw/'native.npz', meta=json.dumps(meta))
            with patch('capstone_curobo.capture.subprocess.run') as run, \
                 patch('capstone_curobo.capture.render_depth') as render:
                result = capture_snapshot(root, out, with_robot=True, mobile_config=config)
            command = run.call_args_list[0].args[0]
            self.assertEqual(command[command.index('--mobile-config')+1], str(config))
            self.assertIn('--robot-feedback', command)
            self.assertEqual(result, raw/'snapshot.npz')
            self.assertTrue((out/'frame.npz').is_file())
            render.assert_called_once()

    def test_missing_joint_feedback_stops_before_conversion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = root/'capture/raw'
            raw.mkdir(parents=True)
            (raw/'worker_status.json').write_text('{"robot_feedback_available": false}')
            with patch('capstone_curobo.capture.subprocess.run') as run:
                with self.assertRaisesRegex(ValueError, 'Robot feedback unavailable'):
                    capture_snapshot(root, root/'capture', with_robot=True)
            run.assert_called_once()

    def test_failed_stationary_check_stops_before_conversion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = root/'capture/raw'
            raw.mkdir(parents=True)
            (raw/'worker_status.json').write_text('{"robot_feedback_available": true}')
            meta = dict(robot_stationary=False, stationary_feedback=dict(
                reason='joint variation exceeds 0.003 rad', duration_s=.51,
                samples=27, max_joint_delta_rad=.004))
            np.savez_compressed(raw/'native.npz', meta=json.dumps(meta))
            with patch('capstone_curobo.capture.subprocess.run') as run:
                with self.assertRaisesRegex(ValueError, 'stationary check failed.*0.004000 rad'):
                    capture_snapshot(root, root/'capture', with_robot=True)
            run.assert_called_once()
            self.assertTrue((raw/'native.npz').is_file())

    def test_missing_stationary_metadata_stops_before_conversion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = root/'capture/raw'
            raw.mkdir(parents=True)
            (raw/'worker_status.json').write_text('{"robot_feedback_available": true}')
            np.savez(raw/'native.npz', meta='{}')
            with patch('capstone_curobo.capture.subprocess.run') as run:
                with self.assertRaisesRegex(ValueError, 'stationary feedback missing'):
                    capture_snapshot(root, root/'capture', with_robot=True)
            run.assert_called_once()

    def test_stationary_failure_distinguishes_missing_and_failed_evidence(self):
        self.assertIsNone(stationary_failure(dict(robot_stationary=True)))
        self.assertIn('missing', stationary_failure({}))
        self.assertIn('check failed', stationary_failure(dict(robot_stationary=False)))
        reason = stationary_failure(dict(robot_stationary=False, stationary_feedback=dict(
            reason='observation shorter than 0.5 s', duration_s=.1, max_joint_delta_rad=0.)))
        self.assertIn('observed 0.100 s / required 0.500 s', reason)

    def test_only_reported_nonstationarity_has_a_retryable_exception(self):
        require_stationary(dict(robot_stationary=True))
        with self.assertRaises(CaptureNotStationary):
            require_stationary(dict(robot_stationary=False))
        with self.assertRaises(ValueError) as missing:
            require_stationary({})
        self.assertNotIsInstance(missing.exception, CaptureNotStationary)


if __name__ == '__main__':
    unittest.main()
