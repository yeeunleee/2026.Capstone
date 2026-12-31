"""PiPER gripper open / close / release for the operator page and the brain.

Frames this module sends (SocketCAN on the PiPER USB-CAN, found by its USB serial):
  0x151 [01 01 0A 00 00 00 00 00]  CAN command mode. Sent only when the arm is in standby (0x00) with all six joint
                                   drivers off, and the arm is put back to standby [00 x8] afterwards. Byte 5
                                   (installation position) is always 0x00 = "no change": the controller stores non-zero
                                   values permanently.
  0x159 [width_um int32, force_mN uint16, code, 0x00]
                                   code 0x01 = enable + go to width, 0x00 = disable (torque off). Byte 7 (set zero) is
                                   always 0x00; 0xAE would store a new gripper zero.
Never sent: joint enable/disable, gripper zero set, stroke or other parameter writes (0x47x), firmware anything.

Measured 2026-11-25 on the attached S-V1.5-8 arm: in standby the gripper accepts enable but ignores the target (the cause
of the 11-24 "enables but does not open" report); in CAN mode it moves (0.2 -> 59 mm in about 1 s, 49 -> 0.2 mm in 0.75 s);
after the arm goes back to standby it keeps holding its last target while enabled; disable works in standby.

The adapter lock is the same one arm execution (execute_return / hold_position) holds, so a gripper command never
overlaps an arm move; while an arm worker owns the adapter, gripper requests are refused.
"""
import importlib.util
import socket
import struct
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PIPER_SERIAL = 'REPLACE_WITH_DEVICE_SERIAL'
WIDTH_MAX_MM = 70.0            # stored gripper stroke read back from 0x47E on 2026-11-25 (max_range_config = 70)
OPEN_MM = 60.0                 # "open" target, inside the stroke
FORCE_RANGE_N = (0.3, 2.0)
DEFAULT_FORCE_N = 1.0
CAN_MODE = bytes([0x01, 0x01, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00])
STANDBY = bytes(8)
FEEDBACK_IDS = [0x2A1, 0x2A8, *range(0x261, 0x267)]


def _load_canbus():
    path = ROOT.parent / 'arm_default/execution_vendor/capstone_mobile/canbus.py'
    spec = importlib.util.spec_from_file_location('capstone_mobile_canbus_for_gripper', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def gripper_frame(width_mm, force_n, enable):
    """0x159 payload. set_zero (byte 7) is fixed at 0x00."""
    width_um = int(round(max(0., min(WIDTH_MAX_MM, float(width_mm))) * 1000))
    force_mn = int(round(force_n * 1000)) if enable else 0
    return struct.pack('>iHBB', width_um, force_mn, 0x01 if enable else 0x00, 0x00)


class Feedback:
    """Latest arm status / gripper / joint-driver frames read from the socket."""
    def __init__(self):
        self.status = None; self.gripper = None; self.drivers = {}

    def feed(self, cid, data):
        if cid == 0x2A1: self.status = data
        elif cid == 0x2A8: self.gripper = data
        elif 0x261 <= cid <= 0x266: self.drivers[cid - 0x261] = bool(data[5] & 0x40)

    @property
    def ctrl(self): return self.status[0]
    @property
    def arm_error(self): return int.from_bytes(self.status[6:8], 'big')
    @property
    def arm_status(self): return self.status[1]
    @property
    def joints_on(self): return [i + 1 for i, on in sorted(self.drivers.items()) if on]
    @property
    def width_mm(self): return struct.unpack('>i', self.gripper[0:4])[0] / 1000
    @property
    def force_n(self): return struct.unpack('>h', self.gripper[4:6])[0] / 1000
    @property
    def enabled(self): return bool(self.gripper[6] & 0x40)
    @property
    def faults(self): return self.gripper[6] & 0x3F


class GripperControl:
    def __init__(self, busy=lambda: None, serial=PIPER_SERIAL, resolve=None, open_socket=None, lock=None,
                 clock=time.monotonic, sleep=time.sleep):
        """busy() returns a reason string when another arm job runs (checked before each command)."""
        self.busy, self.serial, self.clock, self.sleep = busy, serial, clock, sleep
        if resolve is None:
            from arm_feedback import interface_for_serial
            resolve = interface_for_serial
        self.resolve = resolve
        self.open_socket = open_socket or self._open_socket
        self.adapter_lock = lock or _load_canbus().adapter_lock
        self.guard = threading.Lock(); self.stop_event = threading.Event(); self.thread = None
        self.state = {'busy': False, 'command': None, 'target_mm': None, 'message': '대기', 'result': None,
                      'width_mm': None, 'enabled': None, 'finished_at': None}

    # ---- public
    def request(self, data):
        command = data.get('command')
        if command not in ('open', 'close', 'width', 'release'): raise ValueError('그리퍼 명령은 open/close/width/release 중 하나입니다.')
        force = data.get('force_n', DEFAULT_FORCE_N)
        if type(force) not in (int, float) or not FORCE_RANGE_N[0] <= force <= FORCE_RANGE_N[1]:
            raise ValueError(f'잡는 힘은 {FORCE_RANGE_N[0]}~{FORCE_RANGE_N[1]} N 범위입니다.')
        if command == 'width':
            width = data.get('width_mm')
            if type(width) not in (int, float) or not 0 <= width <= WIDTH_MAX_MM: raise ValueError(f'폭은 0~{WIDTH_MAX_MM:.0f} mm 범위입니다.')
        else:
            width = {'open': OPEN_MM, 'close': 0., 'release': None}[command]
        reason = self.busy()
        if reason: raise ValueError(reason)
        with self.guard:
            if self.state['busy']: raise ValueError('그리퍼가 이미 움직이는 중입니다.')
            self.stop_event.clear()
            self.state.update(busy=True, command=command, target_mm=width, result=None, message='그리퍼 명령 준비 중', finished_at=None)
        self.thread = threading.Thread(target=self._run, args=(command, width, float(force)), daemon=True); self.thread.start()
        return {'ok': True, 'command': command, 'target_mm': width}

    def stop(self):
        self.stop_event.set()

    def snapshot(self):
        with self.guard: return dict(self.state)

    # ---- internals
    def _open_socket(self, interface):
        s = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        s.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, b''.join(struct.pack('=II', i, 0xC00007FF) for i in FEEDBACK_IDS))
        s.bind((interface,)); s.settimeout(.02)
        return s

    def _set(self, **kw):
        with self.guard: self.state.update(kw)

    def _pump(self, sock, fb, seconds):
        end = self.clock() + seconds
        while True:
            try:
                raw = sock.recv(16)
                cid, length, data = struct.unpack('=IB3x8s', raw)
                if length == 8: fb.feed(cid & 0x1FFFFFFF, data)
            except socket.timeout:
                pass
            if self.clock() >= end: return

    @staticmethod
    def _send(sock, cid, payload):
        sock.send(struct.pack('=IB3x8s', cid, 8, bytes(payload)))

    def _wait(self, sock, fb, predicate, seconds):
        end = self.clock() + seconds
        while self.clock() < end:
            self._pump(sock, fb, .05)
            if predicate(): return True
        return False

    def _run(self, command, width, force):
        sock = None; switched = False; fb = Feedback()
        try:
            with self.adapter_lock(self.serial):
                interface = self.resolve(self.serial)
                sock = self.open_socket(interface)
                self._pump(sock, fb, .3)
                if fb.status is None or fb.gripper is None: raise RuntimeError('팔 상태/그리퍼 피드백이 들어오지 않습니다. PiPER 전원과 연결을 확인하세요.')
                if fb.arm_error or fb.arm_status: raise RuntimeError(f'팔 오류 상태(0x{fb.arm_status:02X}/0x{fb.arm_error:04X})에서는 그리퍼를 움직이지 않습니다.')
                if fb.faults: raise RuntimeError(f'그리퍼 오류 비트 0b{fb.faults:06b}')
                self._set(width_mm=round(fb.width_mm, 2), enabled=fb.enabled)
                if command == 'release':
                    payload = gripper_frame(max(fb.width_mm, 0.), 0., False)
                    for _ in range(3): self._send(sock, 0x159, payload); self._pump(sock, fb, .05)
                    if not self._wait(sock, fb, lambda: not fb.enabled, 1.): raise RuntimeError('그리퍼 힘 풀기 확인 실패')
                    self._set(result='released', message=f'그리퍼 힘을 풀었습니다 · 폭 {fb.width_mm:.1f} mm')
                    return
                if fb.ctrl == 0x00:
                    if fb.joints_on: raise RuntimeError(f'대기 모드인데 관절 {fb.joints_on}이 켜져 있습니다. 상태를 확인하세요.')
                    self._send(sock, 0x151, CAN_MODE); switched = True
                    if not self._wait(sock, fb, lambda: fb.ctrl == 0x01, 1.): raise RuntimeError('CAN 제어 모드로 바뀌지 않았습니다.')
                elif fb.ctrl != 0x01:
                    raise RuntimeError(f'팔 제어 모드 0x{fb.ctrl:02X}(티칭/다른 입력)에서는 그리퍼를 움직이지 않습니다.')
                self._set(message=f'그리퍼 {width:.0f} mm로 이동 중')
                self._stream(sock, fb, width, force)
        except Exception as exc:
            self._set(result='failed', message=str(exc))
        finally:
            if sock is not None:
                try:
                    if switched:
                        for _ in range(3): self._send(sock, 0x151, STANDBY); self._pump(sock, fb, .05)
                        if not self._wait(sock, fb, lambda: fb.ctrl == 0x00, 1.):
                            self._set(message=self.state['message'] + ' · 대기 모드 복귀 확인 실패')
                    self._pump(sock, fb, .1)
                    if fb.gripper is not None: self._set(width_mm=round(fb.width_mm, 2), enabled=fb.enabled)
                finally:
                    sock.close()
            self._set(busy=False, finished_at=time.time())

    def _stream(self, sock, fb, width, force):
        payload = gripper_frame(width, force, True); history = []; start = self.clock()
        while True:
            self._send(sock, 0x159, payload); self._pump(sock, fb, .05)
            now = self.clock(); w = fb.width_mm
            history = [(t, x) for t, x in history if now - t <= .4] + [(now, w)]
            self._set(width_mm=round(w, 2), enabled=fb.enabled)
            if fb.arm_error or fb.faults: raise RuntimeError('이동 중 팔/그리퍼 오류가 감지되어 멈췄습니다.')
            if self.stop_event.is_set():
                hold = gripper_frame(max(w, 0.), force, True)
                for _ in range(3): self._send(sock, 0x159, hold); self._pump(sock, fb, .05)
                self._set(result='stopped', message=f'정지 요청 · 그리퍼 {w:.1f} mm에서 멈춤')
                return
            settled = now - history[0][0] >= .3 and max(x for _, x in history) - min(x for _, x in history) < .15
            if settled and now - start > .3:
                if abs(w - width) <= 1.5:
                    self._set(result='reached', message=f'그리퍼 {w:.1f} mm 도착 · 힘 유지 중')
                else:
                    self._set(result='blocked', message=f'그리퍼가 {w:.1f} mm에서 멈춤(물체에 닿음) · {force:.1f} N으로 잡는 중')
                return
            if now - start > 4.:
                self._set(result='timeout', message=f'4초 안에 목표에 닿지 않았습니다 · 현재 {w:.1f} mm')
                return
