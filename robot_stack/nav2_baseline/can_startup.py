"""Stationary CAN-only handshake. Never accepts or sends a nonzero velocity.

AgileX Scout Mini manual v2.0 tables 3.4–3.6: 111#0000000000000000,
421#01, and one 441#00 reset only for an isolated RC-loss fault.
Faults are never masked; success requires fresh, healthy CAN-mode feedback.
"""
import fcntl
import json
from pathlib import Path
import socket
import struct
import time

ROOT = Path(__file__).resolve().parent


def initialize(interface):
    (ROOT / 'runs').mkdir(exist_ok=True)
    result = dict(interface=interface, healthy=False, system=None,
                  can_frames_transmitted=0, nonzero_commands_sent=0,
                  reset_attempted=False, max_feedback_v=0., max_feedback_w=0.,
                  checked_at=time.time(), strategy='can_only')
    system_time = motion_time = 0.
    motion_count = 0
    velocity = (0., 0.)
    with (ROOT / 'runs/can-control.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as sock:
            ids = (0x211, 0x221, 0x111, 0x421)
            sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                           b''.join(struct.pack('=II', i, 0xC00007FF) for i in ids))
            sock.bind((interface,))
            sock.settimeout(.005)

            def send(cid, data):
                sock.send(struct.pack('=IB3x8s', cid, len(data), data))
                result['can_frames_transmitted'] += 1

            def receive():
                nonlocal system_time, motion_time, motion_count, velocity
                try:
                    raw = sock.recv(16)
                except socket.timeout:
                    return
                cid, length, data = struct.unpack('=IB3x8s', raw)
                if cid in (0x111, 0x421):
                    raise RuntimeError('Another CAN command sender is active')
                if length != 8:
                    return
                if cid == 0x211:
                    result['system'] = dict(vehicle_state=data[0], control_mode=data[1],
                        battery_voltage=int.from_bytes(data[2:4], 'big') / 10,
                        error_code=int.from_bytes(data[4:6], 'big'))
                    system_time = time.monotonic()
                if cid == 0x221:
                    velocity = tuple(v / 1000. for v in struct.unpack('>hh', data[:4]))
                    motion_time = time.monotonic()
                    motion_count += 1
                    result['max_feedback_v'] = max(result['max_feedback_v'], abs(velocity[0]))
                    result['max_feedback_w'] = max(result['max_feedback_w'], abs(velocity[1]))

            def valid():
                s = result['system']
                return (s and time.monotonic() - system_time < .6 and
                        time.monotonic() - motion_time < .2 and motion_count >= 10)

            def stationary():
                return abs(velocity[0]) < .01 and abs(velocity[1]) < .02

            transmitted = False
            try:
                end = time.monotonic() + 1.
                while time.monotonic() < end:
                    receive()
                if not valid() or not stationary():
                    raise RuntimeError('Missing fresh feedback or chassis is moving')
                s = result['system']
                if s['vehicle_state'] not in (0, 2) or s['error_code'] not in (0, 4) or s['control_mode'] not in (0, 1):
                    raise RuntimeError('Chassis emergency stop, other fault, or other control owner')
                send(0x111, bytes(8)); transmitted = True
                send(0x421, b'\x01')
                end = time.monotonic() + 6.
                next_zero = 0.
                healthy_since = None
                while time.monotonic() < end:
                    now = time.monotonic()
                    if now >= next_zero:
                        send(0x111, bytes(8)); next_zero = now + .02
                    receive()
                    if not valid() or not stationary():
                        raise RuntimeError('Feedback became stale or chassis moved')
                    s = result['system']
                    if s['vehicle_state'] not in (0, 2) or s['error_code'] not in (0, 4) or s['control_mode'] not in (0, 1):
                        raise RuntimeError('Chassis fault or control mode changed')
                    if s['control_mode'] == 1 and s['error_code'] == 4 and not result['reset_attempted']:
                        send(0x441, b'\x00')
                        result['reset_attempted'] = True
                    healthy = s['control_mode'] == 1 and s['vehicle_state'] == 0 and s['error_code'] == 0
                    healthy_since = (healthy_since or now) if healthy else None
                    if healthy_since and now - healthy_since >= 1.:
                        result['healthy'] = True
                        break
                if not result['healthy']:
                    result['error'] = 'CAN mode requested, but chassis did not report a healthy state'
            except Exception as exc:
                result['error'] = str(exc)
            finally:
                if transmitted:
                    send(0x111, bytes(8))
                result['motion_feedback_received'] = motion_count > 0
                result['checked_at'] = time.time()
                path = ROOT / 'runs/chassis-preflight.json'
                tmp = path.with_suffix('.tmp')
                tmp.write_text(json.dumps(result, indent=2) + '\n')
                tmp.replace(path)
    return result


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(ROOT.parent / 'slam_stack'))
    from wheel_odometry import resolve_interface
    result = initialize(resolve_interface('REPLACE_WITH_DEVICE_SERIAL'))
    print(json.dumps(result))
    raise SystemExit(0 if result['healthy'] else 1)
