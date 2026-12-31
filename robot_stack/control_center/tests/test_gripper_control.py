import contextlib, socket, struct, sys, time
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gripper_control as gc


class FakeArm:
    """Simulated PiPER controller on a socket: standby ignores gripper targets, CAN mode moves the gripper."""
    def __init__(self, ctrl=0, joints_on=(), width=0.2, obstacle=None, error=0):
        self.ctrl, self.joints_on, self.width, self.obstacle, self.error = ctrl, set(joints_on), width, obstacle, error
        self.enabled = False; self.target = width; self.sent = []; self.queue = []; self.closed = False; self.t = 0

    def send(self, raw):
        cid, length, data = struct.unpack('=IB3x8s', raw); self.sent.append((cid, data))
        if cid == 0x151: self.ctrl = data[0]
        if cid == 0x159:
            width_um, force, code, zero = struct.unpack('>iHBB', data)
            assert zero == 0x00
            self.enabled = bool(code & 1)
            if self.enabled and self.ctrl == 1: self.target = width_um / 1000

    def recv(self, n):
        if not self.queue:
            self.step()
            st = bytes([self.ctrl, 0, 0, 0, 0, 0]) + self.error.to_bytes(2, 'big')
            g = struct.pack('>ihBB', int(self.width * 1000), 100, 0x40 if self.enabled else 0, 0)
            self.queue = [(0x2A1, st), (0x2A8, g)] + [(0x261 + i, bytes([0] * 5 + [0x40 if i + 1 in self.joints_on else 0, 0, 0])) for i in range(6)]
        cid, data = self.queue.pop(0)
        return struct.pack('=IB3x8s', cid, 8, data)

    def step(self):
        if not self.enabled: return
        goal = self.target if self.obstacle is None or self.target > self.obstacle else max(self.target, self.obstacle)
        self.width += max(-3, min(3, goal - self.width))

    def close(self): self.closed = True


class Clock:
    def __init__(self): self.t = 0.
    def __call__(self):
        self.t += .005; return self.t


def make(arm, busy=lambda: None):
    clock = Clock()
    g = gc.GripperControl(busy=busy, resolve=lambda s: 'can1', open_socket=lambda i: arm, lock=lambda s: contextlib.nullcontext(),
                          clock=clock, sleep=lambda s: None)
    return g


def run(g, **data):
    g.request(data); g.thread.join(5); return g.snapshot()


def frames(arm, cid): return [d for c, d in arm.sent if c == cid]


def test_open_switches_to_can_mode_moves_and_restores_standby():
    arm = FakeArm()
    s = run(make(arm), command='open')
    assert s['result'] == 'reached' and abs(s['width_mm'] - gc.OPEN_MM) <= 1.5 and not s['busy']
    modes = frames(arm, 0x151)
    assert modes[0] == gc.CAN_MODE and modes[-1] == gc.STANDBY and arm.ctrl == 0
    assert all(m[5] == 0 for m in modes)                      # installation position never written
    assert arm.enabled                                          # keeps holding after standby
    assert not arm.joints_on


def test_close_on_object_reports_blocked_and_keeps_force():
    arm = FakeArm(width=50, obstacle=20)
    s = run(make(arm), command='close', force_n=1.5)
    assert s['result'] == 'blocked' and 19 <= s['width_mm'] <= 21 and arm.enabled
    assert struct.unpack('>iHBB', frames(arm, 0x159)[-1])[1] == 1500


def test_release_only_disables_and_never_changes_mode():
    arm = FakeArm(width=30); arm.enabled = True
    s = run(make(arm), command='release')
    assert s['result'] == 'released' and not arm.enabled
    assert frames(arm, 0x151) == []
    assert all(struct.unpack('>iHBB', d)[2] == 0 for d in frames(arm, 0x159))


def test_refuses_when_joints_are_on_in_standby():
    arm = FakeArm(joints_on=[2])
    s = run(make(arm), command='open')
    assert s['result'] == 'failed' and '관절' in s['message'] and frames(arm, 0x159) == [] and frames(arm, 0x151) == []


def test_active_can_mode_is_left_alone():
    arm = FakeArm(ctrl=1, joints_on=range(1, 7))
    s = run(make(arm), command='width', width_mm=25)
    assert s['result'] == 'reached' and frames(arm, 0x151) == [] and arm.ctrl == 1


def test_arm_error_blocks_and_busy_refuses():
    arm = FakeArm(error=4)
    assert run(make(arm), command='open')['result'] == 'failed' and frames(arm, 0x159) == []
    with pytest.raises(ValueError):
        make(FakeArm(), busy=lambda: '팔 이동 중').request({'command': 'open'})


def test_input_validation():
    g = make(FakeArm())
    for bad in [{'command': 'zero'}, {'command': 'width', 'width_mm': 90}, {'command': 'open', 'force_n': 5}, {'command': 'width'}]:
        with pytest.raises(ValueError): g.request(bad)


def test_frame_layout():
    assert gc.gripper_frame(20, 1, True) == bytes([0, 0, 0x4E, 0x20, 0x03, 0xE8, 0x01, 0x00])
    assert gc.gripper_frame(99, 1, True)[:4] == struct.pack('>i', 70000)
    assert gc.gripper_frame(10, 1, False)[4:] == bytes([0, 0, 0, 0])
