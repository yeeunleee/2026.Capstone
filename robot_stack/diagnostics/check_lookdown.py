"""Offline checks for the look-down (object-relative) fine approach. No robot interfaces: fakes for nav/camera, pure functions, one local rclpy node.
    cd ~/capstone_ws/robot_stack && source /opt/ros/jazzy/setup.bash && python3 diagnostics/check_lookdown.py
"""
import math, sys, time
from pathlib import Path
import numpy as np

NAV = Path(__file__).resolve().parents[1]   # robot_stack/ (this file lives in robot_stack/diagnostics)
for d in ('localization_runtime', 'nav2_baseline', 'control_center', 'slam_stack'):
    sys.path.insert(0, str(NAV / d))
ok = lambda c, m: (print('PASS', m) if c else (print('FAIL', m), sys.exit(1)))

# ---------------- 1. relocalization camera pause / hold
import ros_node as R
ref = R.drive_camera_reference()
ok(ref.shape == (4, 4), 'drive camera reference from mount model')
a, o = R.camera_pose_deviation(ref, ref); ok(a < 1e-6 and o < 1e-9, 'deviation of reference to itself is zero')
sys.path.insert(0, str(NAV / 'slam_stack')); from mount import Mount
from default_profiles import park_joints_deg
m = Mount()
a, o = R.camera_pose_deviation(m.optical(park_joints_deg()), ref)
ok(a > R.CAMERA_POSE_TOL_DEG, f'park observation pose is detected as off-drive: {a:.1f} deg, {o:.3f} m')
q2 = list(m.reference['joints_deg']); q2[4] += 2.
a2, _ = R.camera_pose_deviation(m.optical(q2), ref); ok(a2 < R.CAMERA_POSE_TOL_DEG, f'small wobble (+2 deg) stays drive: {a2:.1f} deg')
T = np.eye(4); now = 1000.
ok(R.hold_allowed(T, now - 10, now - 5, None, now), 'hold: verified 5 s before pause')
ok(R.hold_allowed(T, now - 40, now - 5, None, now), 'hold: last match 35 s before pause (limit 90 s)')
ok(not R.hold_allowed(T, now - 100, now - 5, None, now), 'no hold: last match 95 s before pause')
ok(not R.hold_allowed(T, now - 300, now - R.HOLD_MAX_S - 1, None, now), 'no hold: pause too long')
ok(R.hold_allowed(T, now - 20, now - 15, now - 10, now), 'hold continues shortly after camera is back up')
ok(not R.hold_allowed(T, now - 100, now - 95, now - R.HOLD_AFTER_RESUME_S - 1, now), 'hold ends after resume window')
ok(not R.hold_allowed(None, now - 10, now - 5, None, now), 'no hold without a transform')

# ---------------- 2. drive gate exemption
import drive_gate as G
st = dict(backend=G.CRICA, session='s1', shadow=False, verified=False, holding_map_odom=True, last_verified_stamp=now - 50)
fine = dict(active=True, camera='look_down')
ok(G.fine_exemption(fine, .1, st, .2, 's1', 10., now), 'exempt: look-down, holding, recent match')
ok(not G.fine_exemption(dict(fine, camera='drive'), .1, st, .2, 's1', 10., now), 'not exempt in drive pose')
ok(not G.fine_exemption(dict(fine, active=False), .1, st, .2, 's1', 10., now), 'not exempt when mission flag inactive')
ok(not G.fine_exemption(fine, .9, st, .2, 's1', 10., now), 'not exempt with stale mission flag')
ok(not G.fine_exemption(fine, .1, dict(st, holding_map_odom=False), .2, 's1', 10., now), 'not exempt without hold/verification')
ok(not G.fine_exemption(fine, .1, st, .2, 's1', 50., now), 'not exempt beyond motion budget')
ok(not G.fine_exemption(fine, .1, st, .2, 'other', 10., now), 'not exempt for another session')
ok(not G.fine_exemption(fine, .1, st, 2., 's1', 10., now), 'not exempt with stale localization status')
ok(not G.fine_exemption(fine, .1, dict(st, last_verified_stamp=now - 300), .2, 's1', 10., now), 'not exempt long after last match')
ok(not G.fine_exemption(fine, .1, dict(st, shadow=True), .2, 's1', 10., now), 'not exempt for shadow localizer')

# ---------------- 3. detector input gate: runtime rate
import rclpy
from rclpy.parameter import Parameter
sys.path.insert(0, str(NAV / 'detection_skill/ros2_ws/src/navigation_perception'))
from navigation_perception.input_gate import InputGate
rclpy.init(); g = InputGate()
r = g.set_parameters([Parameter('max_hz', Parameter.Type.DOUBLE, 4.0)])[0]; ok(r.successful and g.hz == 4.0, 'input gate max_hz 1 -> 4 Hz at runtime')
r = g.set_parameters([Parameter('max_hz', Parameter.Type.DOUBLE, 50.0)])[0]; ok(not r.successful and g.hz == 4.0, 'input gate rejects 50 Hz')
r = g.set_parameters([Parameter('max_hz', Parameter.Type.DOUBLE, 0.0)])[0]; ok(not r.successful, 'input gate rejects 0 Hz')
g.destroy_node(); rclpy.shutdown()

# ---------------- 4. mission flow with fakes
from missions.object_approach import ObjectMission


class Clock:
    t = 0.
    def __call__(self): return self.t


class Nav:
    identity = 'map1'
    def __init__(self, clock):
        self.clock = clock; self.pose = {'x': 0., 'y': 0., 'yaw': 0.}; self.localized = True
        self.preview = {'state': 'idle'}; self.execution = {'state': 'idle'}; self.behavior_state = {'state': 'idle'}
        self.fine_calls = []; self.cleared = 0; self.behaviors = []; self.plans = []
    def snapshot(self):
        return {'pose': dict(self.pose) if self.localized else None, 'raw_pose': dict(self.pose), 'ready': True, 'drive_ready': True,
                'preview': dict(self.preview), 'execution': dict(self.execution), 'behavior': dict(self.behavior_state), 'drive': {}, 'map_odom': [0., 0., 0.]}
    def plan(self, goal, allow_running=False): self.plans.append(goal); self.preview = {'state': 'ready', 'plan_id': len(self.plans), 'goal': goal}
    def execute(self, d): self.execution = {'state': 'running'}; self.preview = {'state': 'idle'}
    def retarget(self, d): self.execution = {'state': 'running'}
    def cancel(self): self.execution = {'state': 'canceled'} if self.execution.get('state') == 'running' else self.execution
    def behavior(self, kind, value, speed=.08): self.behaviors.append((kind, value)); self.behavior_state = {'state': 'running', 'kind': kind, 'value': value}
    def set_fine(self, active, camera, target=None): self.fine_calls.append((self.clock(), active, camera))
    def clear_local(self): self.cleared += 1; return True


class Camera:
    def __init__(self): self.pose = 'drive'; self.until = None; self.goal = None; self.clock = None
    def move(self, name): self.goal = name; self.until = self.clock() + 3.; self.pose = 'moving'
    def state(self):
        if self.until is not None and self.clock() >= self.until: self.pose = self.goal; self.until = None
        return self.pose


clock = Clock(); nav = Nav(clock); cam = Camera(); cam.clock = clock
base = lambda: {'fresh': True, 'moving': False, 'other_control': False}
mis = ObjectMission(nav, base, lambda: None, clock=clock, camera=cam.move, camera_state=cam.state, config={'handoff_wait_s': 1.})
stamp = [0]
def obs(points):
    stamp[0] += 1
    mis.observe([{'label': 'bottle', 'score': .8, 'x': x, 'y': y, 'z': .05, 'id': '1'} for x, y in points], (stamp[0], 0), .05)
def run(seconds, dt=.1, points=None, every=.25):
    end = clock.t + seconds; nxt = clock.t
    while clock.t < end:
        if points is not None and clock.t >= nxt: obs(points()); nxt += every
        mis.step(); clock.t += dt

obs([])
mis.start({'x': 8., 'y': 0., 'yaw': 0.})
run(.3); ok(mis.state['phase'] == 'point_navigation', 'drives to the point goal')
BOTTLE = (2.0, 0.02)
run(4., points=lambda: [BOTTLE], every=.5)
ok(mis.state['phase'] in ('object_approach', 'planning_approach'), f'bottle confirmed, approaching standoff ({mis.state["phase"]})')
nav.execution = {'state': 'succeeded'}; nav.pose = {'x': 1.0, 'y': 0., 'yaw': 0.}
run(2.)
ok(mis.state['phase'] == 'lowering_camera', f'at standoff: lowering camera ({mis.state["phase"]})')
nav.localized = False          # looking down: saved-map pose lapses, raw TF pose (held map->odom) stays
run(3.5, points=lambda: [])
ok(mis.state['phase'] == 'fine_detect' and nav.cleared == 1, 'camera down: local costmap cleared, fine detect')
ok(any(a and c == 'look_down' for _, a, c in nav.fine_calls), 'look-down mode flag published')
run(1.2, points=lambda: [BOTTLE], every=.25)       # ~4 Hz detections
ok(mis.state['phase'] == 'fine_drive' and nav.behaviors[-1][0] == 'drive', f'object-relative step forward {nav.behaviors[-1]}')
first = nav.behaviors[-1][1]; ok(abs(first - (math.hypot(BOTTLE[0] - 1.0, BOTTLE[1]) - .75)) < .02, f'first step to the intermediate range ({first:.3f} m)')
nav.pose['x'] += first; nav.behavior_state = {'state': 'succeeded'}
run(1.5); run(1.2, points=lambda: [BOTTLE], every=.25)
ok(mis.state['phase'] in ('fine_drive', 'fine_align'), f'second step ({mis.state["phase"]}, {nav.behaviors[-1]})')
if nav.behaviors[-1][0] == 'drive': nav.pose['x'] += nav.behaviors[-1][1]
else: nav.pose['yaw'] += nav.behaviors[-1][1]
nav.behavior_state = {'state': 'succeeded'}
for _ in range(4):
    if mis.state['phase'] == 'handoff_ready': break
    run(1.5); run(1.2, points=lambda: [BOTTLE], every=.25)
    if mis.state['phase'] in ('fine_drive', 'fine_align'):
        k, v = nav.behaviors[-1]
        if k == 'drive': nav.pose['x'] += v
        else: nav.pose['yaw'] += v
        nav.behavior_state = {'state': 'succeeded'}
ok(mis.state['phase'] == 'handoff_ready', f'handoff at grasp range: {mis.state["message"]}')
bx = math.hypot(BOTTLE[0] - nav.pose['x'], BOTTLE[1] - nav.pose['y']); ok(abs(bx - .5) <= .05, f'object {bx:.3f} m ahead (target 0.50)')
run(1.5)
ok(mis.state['phase'] == 'raising_camera', 'raising the camera after handoff')
run(3.5)
ok(mis.state['phase'] == 'relocalizing', 'camera up: waiting for saved-map relocalization')
ok(not nav.fine_calls[-1][1], 'look-down flag off after leaving the fine stage')
nav.localized = True; run(.5)
ok(mis.state['phase'] in ('planning_point', 'point_navigation', 'stopping_for_resume'), f'relocalized: back to the goal ({mis.state["phase"]})')
# relocalization timeout path
mis2 = ObjectMission(Nav(clock), base, lambda: None, clock=clock, camera=cam.move, camera_state=lambda: 'drive')
mis2.state.update(active=True, phase='relocalizing'); mis2.phase_since = clock.t; mis2.session = 'map1'; mis2.nav.localized = False
mis2.observation_seen = clock.t
for _ in range(320): mis2.step(); clock.t += .1
ok(mis2.state['phase'] == 'blocked', 'relocalization timeout stops the mission')
print('ALL PASS')
