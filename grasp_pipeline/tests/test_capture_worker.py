from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from capstone_curobo.capture_worker import CaptureEngine, CameraStream, atomic_npz, snapshot_arrays


class CaptureEngineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.out = Path(temporary.name)
        self.now = 100.
        self.leased = False
        self.stationary = True
        self.sequence = 0
        self.requests = []
        self.feedback_info = {}
        outer = self

        class Sampler:
            window_s = .5
            def sample(self):
                return dict(host_monotonic_s=outer.now, q_capture=[0.]*6,
                    gripper_m_capture=.08, robot_stationary=outer.stationary,
                    stationary_feedback=dict(duration_s=.51, samples=27, max_joint_delta_rad=0.),
                    robot_error=None)

        @contextmanager
        def feedback(with_robot):
            self.leased = with_robot
            try:
                yield Sampler() if with_robot else None, self.feedback_info
            finally:
                self.leased = False

        def frame_after(after):
            self.requests.append(after)
            self.now = after+.01
            self.sequence += 1
            return self.sequence, self.now, None, None

        def encode(packet, sampled, request_id):
            meta = dict(T_color_depth=np.eye(4).tolist(), camera_sequence=packet[0],
                host_monotonic_s=packet[1], capture_request_id=request_id,
                depth_frame_number=packet[0], camera_serial='camera',
                depth_scale_m=.001, depth_intrinsics=dict(fx=100, fy=100, ppx=1, ppy=1),
                **{key: sampled.get(key) for key in ('q_capture', 'robot_stationary', 'stationary_feedback')})
            return dict(rgb=np.zeros((3, 3, 3), np.uint8), depth_raw=np.full((3, 3), 500, np.uint16),
                        vertices=np.array([[0., 0., .5]], np.float32),
                        texture=np.array([[0., 0.]], np.float32), meta=json.dumps(meta))

        self.camera = SimpleNamespace(frame_after=frame_after, encode=encode)
        self.engine = CaptureEngine(self.camera, feedback, clock=lambda: self.now)

    def capture(self, index=0, **options):
        return self.engine.capture(dict(id=str(index), out=str(self.out/str(index)),
                                        with_robot=True, **options))

    def test_cycles_use_distinct_post_stationary_frames_and_release_can_before_saving(self):
        def save(path, **arrays):
            self.assertFalse(self.leased)
            return atomic_npz(path, **arrays)
        with patch('capstone_curobo.capture_worker.atomic_npz', side_effect=save):
            for index in range(2):
                requested = self.now
                result = self.capture(index)
                self.assertEqual(self.requests[-1], requested+.5)
                self.assertTrue(result['can_released'])
                self.assertEqual(result['frames'], 1)
                self.assertEqual(result['captures'], index+1)
                with np.load(self.out/str(index)/'native.npz') as data:
                    meta = json.loads(str(data['meta']))
                    self.assertGreater(meta['host_monotonic_s'], self.requests[-1])
                    self.assertEqual(meta['camera_sequence'], index+1)
                    self.assertEqual(meta['capture_request_id'], str(index))
                self.assertTrue((self.out/str(index)/'snapshot.npz').is_file())

    def test_failed_stationarity_retains_raw_evidence_without_publishing_snapshot(self):
        self.stationary = False
        result = self.capture()
        self.assertFalse(result['robot_stationary'])
        self.assertTrue(result['can_released'])
        self.assertTrue((self.out/'0/native.npz').is_file())
        self.assertFalse((self.out/'0/snapshot.npz').exists())

    def test_measured_firmware_limits_are_saved_in_native_snapshot_and_status(self):
        records=[dict(joint=i,max_velocity_rad_s=1.,max_acceleration_rad_s2=2.) for i in range(1,7)]
        self.feedback_info['firmware_limits']=records
        status=self.capture()
        self.assertEqual(status['firmware_limits'],records)
        for filename in ('native.npz','snapshot.npz'):
            with np.load(self.out/'0'/filename,allow_pickle=False) as data:
                self.assertEqual(json.loads(str(data['meta']))['firmware_limits'],records)

    def test_old_frame_and_duplicate_sequence_cannot_authorize_another_cycle(self):
        self.capture()
        for packet in ((1, 102., None, None), (2, 0., None, None)):
            with self.subTest(packet=packet):
                self.camera.frame_after = lambda after: packet
                with self.assertRaisesRegex(ValueError, 'reused or pre-request'):
                    self.capture(2)
                self.assertFalse(self.leased)
                self.assertFalse((self.out/'2/snapshot.npz').exists())

    def test_stream_failure_returns_can_and_records_failure(self):
        def fail(after):
            raise TimeoutError('camera disconnected')
        self.camera.frame_after = fail
        with self.assertRaisesRegex(TimeoutError, 'disconnected'):
            self.capture()
        self.assertFalse(self.leased)
        status = json.loads((self.out/'0/worker_status.json').read_text())
        self.assertEqual(status['state'], 'error')

    def test_capture_does_not_overwrite_previous_observation(self):
        self.capture()
        with self.assertRaisesRegex(ValueError, 'already contains'):
            self.capture()

    def test_mismatched_feedback_timestamp_is_rejected(self):
        self.camera.frame_after = lambda after: (1, after+.01, None, None)
        with self.assertRaisesRegex(ValueError, 'not synchronized'):
            self.capture()
        self.assertFalse(self.leased)


class CameraFreshnessTests(unittest.TestCase):
    def test_stream_starts_once_drains_during_motion_and_releases_camera_lock(self):
        stopped = threading.Event()
        pipeline = Mock()
        pipeline.start.return_value = SimpleNamespace(get_device=lambda: SimpleNamespace(
            first_depth_sensor=lambda: SimpleNamespace(get_depth_scale=lambda: .001)))
        pipeline.stop.side_effect = stopped.set
        counter = 0

        def frames(timeout):
            nonlocal counter
            if stopped.wait(.003):
                raise RuntimeError('stopped')
            counter += 1
            number = counter
            frame = SimpleNamespace(get_frame_number=lambda: number,
                get_frame_timestamp_domain=lambda: 'hardware_clock', get_timestamp=lambda: number*1000/30)
            return SimpleNamespace(get_color_frame=lambda: frame, get_depth_frame=lambda: frame)

        pipeline.wait_for_frames.side_effect = frames
        settings = SimpleNamespace(serial='camera', width=640, height=480, fps=30, warmup_s=0.)
        rs = SimpleNamespace(context=lambda options: object(), pipeline=lambda context: pipeline,
            config=Mock(), pointcloud=lambda: object(), stream=SimpleNamespace(color=1, depth=2),
            format=SimpleNamespace(rgb8=1, z16=2))
        ownership = []
        @contextmanager
        def lock(name):
            ownership.append('acquired')
            try:
                yield
            finally:
                ownership.append('released')

        stream = CameraStream(settings, rs, lock, select_device=lambda *args: None)
        try:
            first = stream.frame_after(time.monotonic(), timeout=1.)
            second = stream.frame_after(time.monotonic(), timeout=1.)
            self.assertGreater(second[0], first[0])
            self.assertGreater(second[3].get_frame_number(), first[3].get_frame_number())
            pipeline.start.assert_called_once()
            self.assertEqual(ownership, ['acquired'])
        finally:
            stream.close()
        pipeline.stop.assert_called_once()
        self.assertFalse(stream.thread.is_alive())
        self.assertEqual(ownership, ['acquired', 'released'])

    def test_request_waits_for_a_new_frame_instead_of_reusing_cached_image(self):
        stream = CameraStream.__new__(CameraStream)
        stream.clock = time.monotonic
        stream.condition = threading.Condition()
        stream.error = None
        stream.stop = threading.Event()
        stream.latest = (1, time.monotonic()-1., None, None)
        requested = time.monotonic()
        def publish():
            time.sleep(.03)
            with stream.condition:
                stream.latest = (2, time.monotonic(), None, None)
                stream.condition.notify_all()
        thread = threading.Thread(target=publish)
        thread.start()
        try:
            packet = stream.frame_after(requested, timeout=1.)
            self.assertEqual(packet[0], 2)
            self.assertGreater(packet[1], requested)
        finally:
            thread.join()

    def test_stream_error_is_not_hidden_by_a_cached_frame(self):
        stream = CameraStream.__new__(CameraStream)
        stream.clock = time.monotonic
        stream.condition = threading.Condition()
        stream.error = RuntimeError('unplugged')
        stream.stop = threading.Event()
        stream.latest = (1, time.monotonic(), None, None)
        with self.assertRaisesRegex(RuntimeError, 'unplugged'):
            stream.frame_after(0.)


class SnapshotConversionTests(unittest.TestCase):
    def test_color_projection_retains_occlusion_and_out_of_view_rules(self):
        native = dict(rgb=np.zeros((2, 2, 3), np.uint8), depth_raw=np.ones((2, 2), np.uint16),
            vertices=np.array([[0, 0, .5], [0, 0, .51], [0, 0, .502], [0, 0, 0], [0, 0, .4]]),
            texture=np.array([[0, 0], [0, 0], [0, 0], [.5, 0], [1., 0]]),
            meta=json.dumps(dict(T_color_depth=np.eye(4).tolist())))
        result = snapshot_arrays(native)
        np.testing.assert_allclose(result['xyz'][:, 2], [.5, .502])
        np.testing.assert_array_equal(result['uv'], [[0, 0], [0, 0]])
        self.assertEqual(result['masks'].shape, (0, 2, 2))
        self.assertEqual(result['detections'], '[]')


if __name__ == '__main__':
    unittest.main()
