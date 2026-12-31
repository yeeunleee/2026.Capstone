import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zipfile

import cv2
import numpy as np

from capstone_curobo.gpu_clock import GpuClockLimit
from capstone_curobo.rgb_exclusion import RgbExclusion
from capstone_curobo.sam3_live import Frame, Laboratory, LabServer, export_result, mask_rows, run_laboratory, validate_options


class FakeCamera:
    def __init__(self):
        self.number = 1
        self.closed = False

    def start(self):
        pass

    def read(self):
        return Frame(self.number, time.time(), np.full((20, 30, 3), self.number, np.uint8),
                     np.full((20, 30), 400, np.uint16), .001)

    def close(self):
        self.closed = True


class FakeSession:
    instances = []

    def __init__(self, rgb, out, **kwargs):
        self.images = [rgb.copy()]
        self.calls = []
        self.closed = False
        self.instances.append(self)

    def set_image(self, rgb):
        self.images.append(rgb.copy())

    def predict_text(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        masks = np.zeros((2, 20, 30), bool)
        masks[0, 1:6, 3:9] = True
        masks[1, 8:12, 15:21] = True
        return masks, np.array([.2, .8]), dict(inference_s=.01)

    def close(self):
        self.closed = True


class LabTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.out = Path(self.temporary.name)
        FakeSession.instances = []
        self.camera = FakeCamera()
        self.lab = Laboratory(self.camera, self.out, session_factory=FakeSession)
        self.lab.start()
        self.addCleanup(self.lab.close)
        self.wait(lambda: self.lab.state()['camera_ready'])

    def wait(self, condition):
        deadline = time.monotonic()+3
        while time.monotonic() < deadline:
            if condition():
                return
            time.sleep(.01)
        self.fail('Timed out waiting for lab state')

    def infer(self, prompt='object'):
        previous = self.lab.state()['result_id']
        self.lab.request(dict(prompt=prompt))
        self.wait(lambda: self.lab.state()['result_id'] != previous and not self.lab.state()['busy'])
        return self.lab.result()

    def test_frozen_frame_reuses_embedding_and_live_frame_replaces_it(self):
        self.lab.freeze(True)
        self.infer()
        self.camera.number = 2
        self.wait(lambda: self.lab.state()['frame_number'] == 2)
        frozen = self.infer('cup')
        self.assertEqual(frozen['metadata']['frame_number'], 1)
        self.assertEqual(len(FakeSession.instances), 1)
        self.assertEqual(len(FakeSession.instances[0].images), 1)
        self.lab.freeze(False)
        current = self.infer('bottle')
        self.assertEqual(current['metadata']['frame_number'], 2)
        self.assertEqual(len(FakeSession.instances[0].images), 2)
        self.assertTrue(np.all(current['frame'].rgb == 2))

    def test_lossless_mask_runs_reconstruct_edges_holes_and_empty_masks(self):
        masks = np.zeros((3, 7, 9), bool)
        masks[0, :, :] = True
        masks[0, 2:5, 2:6] = False
        masks[1, 0, 0] = masks[1, -1, -1] = True
        rows = mask_rows(masks, [.7, .3, .1])
        for mask, row in zip(masks, rows):
            restored = np.zeros(mask.size, bool)
            for start, length in np.array(row['runs']).reshape(-1, 2):
                restored[start:start+length] = True
            np.testing.assert_array_equal(restored.reshape(mask.shape), mask)

    def test_export_preserves_all_masks_and_rgbd_with_threshold_metadata(self):
        result = self.infer('red cup')
        with zipfile.ZipFile(io.BytesIO(export_result(result, .5))) as archive:
            metadata = json.loads(archive.read('metadata.json'))
            self.assertEqual(metadata['prompt'], 'red cup')
            self.assertEqual(metadata['threshold'], .5)
            self.assertFalse(metadata['depth_aligned_to_rgb'])
            with np.load(io.BytesIO(archive.read('masks-and-rgbd.npz'))) as arrays:
                np.testing.assert_array_equal(arrays['masks'], result['masks'])
                np.testing.assert_allclose(arrays['scores'], [.2, .8])
                np.testing.assert_array_equal(arrays['rgb'], result['frame'].rgb)
            image = cv2.imdecode(np.frombuffer(archive.read('rgb.png'), np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(image[:, :, ::-1], result['frame'].rgb)

    def test_live_inference_masks_input_and_removes_robot_proposals_from_result_and_export(self):
        mask = np.zeros((20, 30), bool)
        mask[1:6, 3:9] = True
        exclusion = RgbExclusion(mask, dict(enabled=True, sha256='test', excluded_pixels=int(mask.sum())))
        with patch('capstone_curobo.sam3_live.RgbExclusion.for_camera', return_value=exclusion):
            result = self.infer()
        self.assertTrue(np.all(FakeSession.instances[0].images[0][mask] == 0))
        np.testing.assert_allclose(result['scores'], [.8])
        self.assertFalse(np.any(result['masks'] & mask))
        self.assertEqual(result['metadata']['rgb_exclusion']['rejected_candidates'], 1)
        with zipfile.ZipFile(io.BytesIO(export_result(result, .5))) as archive:
            with np.load(io.BytesIO(archive.read('masks-and-rgbd.npz'))) as arrays:
                np.testing.assert_array_equal(arrays['fixed_rgb_excluded'], mask)

    def test_stale_camera_cannot_start_live_inference_but_frozen_frame_can(self):
        self.lab.freeze(True)
        with self.lab.condition:
            self.lab.camera_error = 'disconnected'
        self.lab.request(dict(prompt='object'))
        self.wait(lambda: not self.lab.state()['busy'])
        self.assertIsNotNone(self.lab.state()['result_id'])
        self.lab.freeze(False)
        with self.lab.condition:
            self.lab.camera_error = 'disconnected'
            with self.assertRaises(ValueError):
                self.lab.request(dict(prompt='object'))

    def test_http_auth_errors_validation_and_paired_result_images(self):
        server = LabServer(self.lab, port=0)
        thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=.01), daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f'http://127.0.0.1:{server.server_port}'
        with self.assertRaises(HTTPError) as error:
            urlopen(base+'/api/state')
        self.assertEqual(error.exception.code, 403)
        def request(path, value=None):
            return urlopen(Request(base+path+'?token='+server.token,
                data=None if value is None else json.dumps(value).encode(),
                headers={'Content-Type': 'application/json'}))
        with request('/') as response:
            self.assertIn(b'maskCanvas', response.read())
        with self.assertRaises(HTTPError) as error:
            request('/api/infer', dict(prompt=' ', floor=.01))
        self.assertEqual(error.exception.code, 400)
        with request('/api/infer', dict(prompt='cup')) as response:
            self.assertEqual(response.status, 202)
        self.wait(lambda: self.lab.state()['result_id'] is not None)
        with request('/api/result') as response:
            metadata = json.load(response)
        with urlopen(base+f'/result.jpg?token={server.token}&id={metadata["id"]}') as response:
            image = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(image.shape, (metadata['height'], metadata['width'], 3))
        with self.assertRaises(HTTPError) as error:
            urlopen(base+f'/api/export?token={server.token}&threshold=nan')
        self.assertEqual(error.exception.code, 400)

    def test_bad_options_and_busy_jobs_do_not_reach_model(self):
        for options in [dict(prompt=''), dict(floor=float('nan')), dict(floor=True),
                        dict(interval=0), dict(automatic='yes')]:
            with self.assertRaises(ValueError):
                validate_options(options)
        with self.lab.condition:
            self.lab.busy = True
            with self.assertRaises(BlockingIOError):
                self.lab.request(dict(prompt='object'))
            self.lab.busy = False
        self.assertEqual(FakeSession.instances, [])


class LiveClockTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.device = self.root/'devfreq'
        self.device.mkdir()
        for name, value in dict(min_freq=314000000, max_freq=1386000000,
                                available_frequencies='54000000 693000000 1386000000').items():
            (self.device/name).write_text(str(value))
        self.lab = MagicMock(out=self.root)
        self.server = MagicMock(url='http://127.0.0.1:8097/?token=test')
        self.events = []

    def guard(self, ratio, **kwargs):
        return GpuClockLimit(ratio, devfreq=self.device, lock_path=self.root/'clock.lock', **kwargs)

    def check_cap(self, event):
        self.assertEqual(int((self.device/'max_freq').read_text()), 693000000)
        self.events.append(event)

    def test_limit_is_applied_before_camera_and_restored_after_sam3_shutdown(self):
        self.lab.start.side_effect = lambda: self.check_cap('start')
        self.lab.close.side_effect = lambda: self.check_cap('close')
        self.lab.require_stopped.side_effect = lambda **_: self.check_cap('confirm_stopped')
        self.server.serve_forever.side_effect = lambda **_: self.check_cap('serve')
        with patch('capstone_curobo.sam3_live.GpuClockLimit', side_effect=self.guard):
            run_laboratory(self.lab, self.server, open_browser=False)
        self.assertEqual(self.events, ['start', 'serve', 'close', 'confirm_stopped'])
        self.assertEqual(int((self.device/'max_freq').read_text()), 1386000000)
        self.assertEqual(json.loads((self.root/'gpu-clock.json').read_text())['status'], 'restored')

    def test_failed_clock_write_never_starts_camera_or_model(self):
        with patch('capstone_curobo.sam3_live.GpuClockLimit', side_effect=self.guard), \
             patch('capstone_curobo.gpu_clock._write_frequency', side_effect=RuntimeError('no permission')):
            with self.assertRaisesRegex(RuntimeError, 'no permission'):
                run_laboratory(self.lab, self.server, open_browser=False)
        self.lab.start.assert_not_called()
        self.server.serve_forever.assert_not_called()
        self.server.server_close.assert_called_once()

    def test_interrupt_closes_model_before_restoring_clock(self):
        self.server.serve_forever.side_effect = KeyboardInterrupt
        self.lab.close.side_effect = lambda: self.check_cap('close')
        self.lab.require_stopped.side_effect = lambda **_: self.check_cap('confirm_stopped')
        with patch('capstone_curobo.sam3_live.GpuClockLimit', side_effect=self.guard):
            run_laboratory(self.lab, self.server, open_browser=False)
        self.assertEqual(self.events, ['close', 'confirm_stopped'])
        self.assertEqual(int((self.device/'max_freq').read_text()), 1386000000)

    def test_unconfirmed_shutdown_keeps_lower_clock(self):
        self.lab.require_stopped.side_effect = RuntimeError('SAM3 still running')
        with patch('capstone_curobo.sam3_live.GpuClockLimit', side_effect=self.guard):
            with self.assertRaisesRegex(RuntimeError, 'restoration failed'):
                run_laboratory(self.lab, self.server, open_browser=False)
        self.assertEqual(int((self.device/'max_freq').read_text()), 693000000)

    def test_cli_always_forwards_default_or_custom_clock_ratio(self):
        from capstone_curobo.app import main
        with patch('capstone_curobo.sam3_live.main', return_value=0) as live:
            for arguments, expected in [([], '0.5'), (['--gpu-clock-ratio', '.25'], '0.25')]:
                self.assertEqual(main(['sam3-live', '--no-browser', *arguments]), 0)
                options = live.call_args.args[0]
                self.assertEqual(options[options.index('--gpu-clock-ratio')+1], expected)


if __name__ == '__main__':
    unittest.main()
