from pathlib import Path
import struct
import sys
import threading

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from base_feedback import select_feedback
import scout_feedback


@pytest.fixture
def receiver(monkeypatch):
    clock = [10.]
    monkeypatch.setattr(scout_feedback, 'time', type('Clock', (), {'monotonic': lambda: clock[0]}))
    scout = scout_feedback.ScoutFeedback.__new__(scout_feedback.ScoutFeedback)
    scout.enabled = lambda: True
    scout.lock = threading.RLock()
    scout.frames = {}
    scout.interface = 'can-test'
    scout.error = ''
    scout.decode(0x211, bytes([0, 1, 0, 250, 0, 0, 0, 0]), clock[0] - .7)
    scout.decode(0x221, struct.pack('>hhhh', 0, 0, 0, 0), clock[0] - .1)
    return scout, clock


def test_status_frame_can_be_older_than_fresh_motion(receiver):
    scout, clock = receiver
    base = select_feedback(None, 0., clock[0], scout.snapshot())
    assert base['fresh'] and not base['moving'] and base['source'] == 'passive_can_v2'


@pytest.mark.parametrize('age,speed,expected_fresh,expected_moving', [
    (.06, 0., True, False),
    (.06, .04, True, True),
    (.26, 0., False, False),
])
def test_stale_primary_uses_only_fresh_wheel_motion(receiver, age, speed, expected_fresh, expected_moving):
    scout, clock = receiver
    clock[0] += .2
    wheel = {'age_s': age, 'linear_velocity': speed, 'angular_velocity': 0.}
    base = select_feedback(None, 0., clock[0], scout.snapshot(), wheel)
    assert base['fresh'] is expected_fresh and base['moving'] is expected_moving
    if expected_fresh:
        assert base['source'] == 'wheel_can_odom'


def test_wheel_feedback_cannot_hide_invalid_primary_can_status(receiver):
    scout, clock = receiver
    scout.decode(0x211, bytes([0, 1, 0, 250, 0, 1, 0, 0]), clock[0])
    wheel = {'age_s': .03, 'linear_velocity': 0., 'angular_velocity': 0.}
    base = select_feedback(None, 0., clock[0], scout.snapshot(), wheel)
    assert not base['fresh'] and base['feedback_issue'] == 'invalid_can_feedback'
