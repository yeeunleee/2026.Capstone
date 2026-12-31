from collections import deque
from pathlib import Path
import sys
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip('cv_bridge')
from rclpy.clock import ClockType

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import depth_mission_input as depth_input


@pytest.mark.parametrize('target_frame', ['odom', 'map'])
def test_approach_uses_newest_frame_with_both_transforms(monkeypatch, target_frame):
    camera_frame = 'camera_color_optical_frame'
    valid_stamp, newest_stamp = 1_800_000_000, 1_900_000_000

    def image(stamp_ns):
        stamp = depth_input.Time(nanoseconds=stamp_ns).to_msg()
        frame = SimpleNamespace(header=SimpleNamespace(stamp=stamp, frame_id=camera_frame))
        return frame, SimpleNamespace(k=np.eye(3).ravel())

    transform_ready = False

    def lookup(target, source, stamp):
        assert target == 'base_link'
        transform = np.eye(4)
        if source == target_frame and stamp.nanoseconds == newest_stamp and not transform_ready:
            raise depth_input.TransformException('target transform has not arrived')
        if source == target_frame:
            transform[:2, 3] = [.10, -.20]
        return SimpleNamespace(transform=transform)

    worker = depth_input.DepthMissionInput.__new__(depth_input.DepthMissionInput)
    worker.node = Mock()
    worker.node.get_clock().now.return_value = depth_input.Time(
        nanoseconds=2_000_000_000, clock_type=ClockType.ROS_TIME)
    worker.frames = deque([image(valid_stamp), image(newest_stamp)], maxlen=24)
    worker.frames_lock, worker.stopped = Lock(), Event()
    worker.bridge = SimpleNamespace(imgmsg_to_cv2=lambda *_: np.zeros((2, 2), dtype=np.uint16))
    worker.transforms = SimpleNamespace(lookup_transform=lookup)
    worker.inspect_camera = lambda: True
    worker.approach_target = lambda: (target_frame, (1., 0.), .18)
    worker.stationary_window = lambda: None
    worker.anchor_pending = []
    worker.yolo = worker.fusion_log = None
    worker.approach_log = Mock()
    worker.observe_approach, worker.save_preview = Mock(), Mock()
    monkeypatch.setattr(depth_input, 'transform_matrix', lambda transform: transform)
    candidates = [{'center_base_m': np.array([1.15, -.18, 0.])},
                  {'center_base_m': np.array([1.13, -.18, 0.])}]
    monkeypatch.setattr(depth_input, 'find_depth_candidates', lambda *_, **kw: candidates)

    worker.process()

    _, report, stamp_ns, *_ = worker.observe_approach.call_args.args
    assert report['status'] == 'nearby'
    assert report['candidate_index'] == 1
    assert stamp_ns == valid_stamp
    if target_frame == 'odom':
        assert report['candidate_frame'] == 'odom'
        assert report['candidate_frame_xy'] == pytest.approx([1.03, .02])
    else:
        assert 'candidate_frame_xy' not in report
    assert len(worker.frames) == 1

    worker.process()

    _, report, stamp_ns, *_ = worker.observe_approach.call_args.args
    assert report['status'] == 'waiting_pose' and stamp_ns == newest_stamp
    warning = worker.node.get_logger().warning.call_args.args[0]
    assert target_frame in warning and 'target transform has not arrived' in warning

    transform_ready = True
    worker.process()
    _, report, stamp_ns, *_ = worker.observe_approach.call_args.args
    assert report['status'] == 'nearby' and stamp_ns == newest_stamp
    assert not worker.frames


