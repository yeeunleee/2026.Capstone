"""Behavioral camera tests: health criteria, serial selection and cleanup."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from capstone_mobile.camera import CameraSettings, RerunPreview, StreamStats, capture_session, validate_intrinsics


def intrinsics():
    return SimpleNamespace(width=640, height=480, fx=600.0, fy=600.0, ppx=320.0, ppy=240.0, coeffs=[0.0] * 5, model="brown_conrady")


class FakeFrame:
    def __init__(self, number, depth=False):
        self.number, self.depth = number, depth

    def get_data(self):
        return np.ones((480, 640), dtype=np.uint16) * 500 if self.depth else np.ones((480, 640, 3), dtype=np.uint8) * 127

    def get_frame_number(self):
        return self.number

    def get_timestamp(self):
        return self.number * 1000 / 30

    def get_frame_timestamp_domain(self):
        return "hardware_clock"


class FakeFrames:
    def __init__(self, number):
        self.number = number

    def get_color_frame(self):
        return FakeFrame(self.number)

    def get_depth_frame(self):
        return FakeFrame(self.number, depth=True)


class FakeDevice:
    def __init__(self, serial="REPLACE_WITH_DEVICE_SERIAL", model="Intel RealSense D435"):
        self.serial, self.model = serial, model

    def supports(self, option):
        return True

    def get_info(self, option):
        return {"serial_number": self.serial, "name": self.model}.get(option, "test")

    def first_depth_sensor(self):
        return self

    def get_depth_scale(self):
        return 0.001


class FakePipeline:
    def __init__(self, dev):
        self.dev, self.number, self.stops, self.starts = dev, 0, 0, 0
        self.calibration = intrinsics()
        self.repeat = False

    def start(self, config):
        self.starts += 1
        return self

    def stop(self):
        self.stops += 1

    def get_stream(self, stream):
        return self

    def as_video_stream_profile(self):
        return self

    def get_intrinsics(self):
        return self.calibration

    def fps(self):
        return 30

    def format(self):
        return "test"

    def get_device(self):
        return self.dev

    def wait_for_frames(self, timeout_ms):
        if not self.repeat:
            self.number += 1
        return FakeFrames(self.number)


class FakeRS:
    camera_info = SimpleNamespace(**{key: key for key in ("name", "serial_number", "firmware_version", "usb_type_descriptor", "physical_port")})
    stream = SimpleNamespace(color="color", depth="depth")
    format = SimpleNamespace(rgb8="rgb8", z16="z16")

    def __init__(self, device=None):
        self.device = device or FakeDevice()
        self.owned_pipeline = FakePipeline(self.device)
        self.context_options = None
        self.selected_serial = None

    def context(self, options):
        self.context_options = options
        return self

    def query_devices(self):
        return [self.device]

    def pipeline(self, context):
        return self.owned_pipeline

    def config(self):
        return self

    def enable_device(self, serial):
        self.selected_serial = serial

    def enable_stream(self, *args):
        pass


class TickClock:
    def __init__(self):
        self.value = 0

    def __call__(self):
        self.value += 0.01
        return self.value


class CameraTests(unittest.TestCase):
    def test_health_rejects_duplicates_regressions_and_drops(self):
        stat = StreamStats()
        for number in (1, 2, 2, 4, 3):
            stat.add(number, number * 33.3, number / 30, "hardware")
        summary = stat.summary(0.15, 30, 0.9)
        self.assertFalse(summary["passed"])
        self.assertEqual(summary["duplicate_frames"], 0)
        self.assertEqual(summary["frameset_reuses"], 1)
        self.assertEqual(summary["unique_frames"], 3)
        self.assertEqual(summary["frame_drops"], 1)
        self.assertEqual(summary["frame_regressions"], 1)
        self.assertGreater(summary["timestamp_regressions"], 0)

    def test_health_uses_wall_time_not_camera_timestamp(self):
        stat = StreamStats()
        for number in range(30):
            stat.add(number, number * 33.3, number / 30, "hardware")
        self.assertTrue(stat.summary(1, 30, 0.9)["passed"])
        self.assertFalse(stat.summary(2, 30, 0.9)["passed"])

    def test_frameset_reuse_is_visible_and_does_not_inflate_fps(self):
        stat = StreamStats()
        for number in range(30):
            stat.add(number, number * 33.3, number / 30, "hardware")
            stat.add(number, number * 33.3, number / 30, "hardware")
        result = stat.summary(1, 30, 0.9)
        self.assertEqual(result["count"], 60)
        self.assertEqual(result["unique_frames"], 30)
        self.assertEqual(result["frameset_reuses"], 30)
        self.assertEqual(result["fps"], 30)
        self.assertTrue(result["passed"])
        stuck = StreamStats()
        for _ in range(30):
            stuck.add(1, 1, 1, "hardware")
        self.assertFalse(stuck.summary(1, 30, 0.9)["passed"])
        changed = StreamStats()
        changed.add(1, 1.0, 0.0, "hardware")
        changed.add(1, 2.0, 0.1, "hardware")
        self.assertEqual(changed.summary(0.1, 30, 0.9)["duplicate_frames"], 1)
        backwards_time = StreamStats()
        backwards_time.add(1, 2.0, 0.0, "hardware")
        backwards_time.add(2, 1.0, 0.1, "hardware")
        self.assertEqual(backwards_time.summary(0.1, 30, 0.9)["timestamp_regressions"], 1)

    def test_invalid_calibration_and_preview_host_rejected(self):
        bad = intrinsics()
        bad.fx = float("nan")
        with self.assertRaises(RuntimeError):
            validate_intrinsics(bad, 640, 480)
        with self.assertRaises(ValueError):
            CameraSettings(host="0.0.0.0").validate()
        with self.assertRaises(ValueError):
            CameraSettings(grpc_port=9090).validate()

    def _run(self, rs, callback=None, settings=None):
        result = {}
        with tempfile.TemporaryDirectory() as directory, patch("capstone_mobile.camera.time.monotonic", TickClock()):
            capture_session(rs, settings or CameraSettings(warmup_s=0, duration_s=0.2), result, Path(directory), callback)
        return result

    def test_exact_serial_and_model_fail_before_opening(self):
        for dev in (FakeDevice(serial="wrong"), FakeDevice(model="Intel RealSense D455")):
            rs = FakeRS(dev)
            result = self._run(rs)
            self.assertFalse(result["passed"])
            self.assertEqual(rs.owned_pipeline.starts, 0)
            self.assertEqual(rs.owned_pipeline.stops, 0)
            self.assertTrue(result["errors"])

    def test_normal_capture_stops_pipeline_and_records_both_streams(self):
        rs = FakeRS()
        result = self._run(rs)
        self.assertEqual(rs.context_options, {"inherit": False})
        self.assertEqual(rs.selected_serial, "REPLACE_WITH_DEVICE_SERIAL")
        self.assertEqual(rs.owned_pipeline.stops, 1)
        self.assertGreater(result["color"]["count"], 2)
        self.assertEqual(result["color"]["count"], result["depth"]["count"])
        self.assertEqual(result["depth_valid_fraction_mean"], 1)
        self.assertTrue(result["passed"])

    def test_failure_after_start_and_callback_failure_cleanup(self):
        rs = FakeRS()
        rs.owned_pipeline.calibration.fx = float("nan")
        self.assertFalse(self._run(rs)["passed"])
        self.assertEqual(rs.owned_pipeline.stops, 1)
        rs = FakeRS()

        def broken(*args):
            raise RuntimeError("viewer failed")

        result = self._run(rs, broken)
        self.assertFalse(result["passed"])
        self.assertIn("viewer failed", result["errors"][0])
        self.assertEqual(rs.owned_pipeline.stops, 1)

    def test_viewer_serialization_warms_up_before_measured_frames(self):
        sequences = []
        rs = FakeRS()
        result = self._run(
            rs,
            lambda rgb, depth, scale, sequence, now: sequences.append(sequence),
            CameraSettings(warmup_s=0.05, duration_s=0.2),
        )
        self.assertEqual(sequences[0], 0)
        self.assertGreater(max(sequences), 0)
        self.assertEqual(result["color"]["count"], max(sequences))

    def test_keyboard_interrupt_and_repeated_frames_are_not_success(self):
        rs = FakeRS()

        def interrupt(*args):
            raise KeyboardInterrupt

        result = self._run(rs, interrupt)
        self.assertTrue(result["interrupted"])
        self.assertFalse(result["passed"])
        self.assertEqual(rs.owned_pipeline.stops, 1)
        rs = FakeRS()
        rs.owned_pipeline.repeat = True
        result = self._run(rs)
        self.assertFalse(result["passed"])
        self.assertGreater(result["color"]["frameset_reuses"], 0)

    def test_viewer_cleanup_terminates_owned_group_even_if_launcher_exited(self):
        preview = RerunPreview(CameraSettings(), Path("unused"))
        preview.process = Mock(pid=12345)
        preview.process.poll.return_value = 0
        preview.log_file = Mock()
        preview.rr = Mock()
        preview.rr.disconnect.side_effect = RuntimeError("logger cleanup failed")
        with patch("capstone_mobile.camera.os.killpg") as kill_group:
            with self.assertRaisesRegex(RuntimeError, "logger cleanup failed"):
                preview.close()
        kill_group.assert_called_once()
        self.assertEqual(kill_group.call_args.args[0], 12345)
        preview.process.wait.assert_called_once_with(timeout=5)
        preview.log_file.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
