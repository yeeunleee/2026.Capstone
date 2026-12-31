"""Point goal with automatic object approach (sim design v4, mission_sim mx6). Optional grasp at the handoff.

Drive to the point goal at the selected speed while tracking detections (object_tracker.Tracker).
When an object is confirmed within far_m, retarget Nav2 to a standoff pose standoff_m in front of it
without stopping (inside near_m: stop where we are). At the standoff: stop, spin to face it if it is
more than face_tol off, lower the camera (wrist joint), re-detect, then the fine stage: Spin to align,
DriveOnHeading to grasp_x_m (via fine_intermediate_m), verify -> 'handoff_ready'.
After handoff_wait_s (or the operator's resume) the camera goes back up, the object is marked done and
the next known object is approached, else the original goal is replanned.
grasp (optional) = enabled() / begin(label) -> error or None / busy() / result() / stop(): 'handoff_ready' starts a
grasp (control_center/grasp_jobs.py: plan, or execute) and waits for it to end before raising the camera and moving on.

Same public API as PointMission: start / cancel / resume / observe / step / snapshot.
Needs nav_view: plan(goal, allow_running), execute, retarget, behavior('spin'|'drive', value), cancel, snapshot.
camera(name) / camera_state() -> 'drive' | 'look_down' | 'moving': wrist pose; without them the mission
stops at the standoff. No velocity output; the drive gate stays the only path to the base. Nothing reverses.
"""
import copy
import math
import threading
import time
from .target_collection import WAIT_PHASES
from object_tracker import Tracker
from point_speed import multiplier as speed_multiplier

ACTIVE_NAV = ('requesting', 'running', 'canceling')
DEPTH_RECOVERY_WAIT_S = 10.
DEPTH_RECOVERY_LIMIT = 2
DIRECT_START_RETRY_S = 3.   # dashboard drive status can briefly go stale (>1s) while the drive gate is fine
DIRECT_RECHECK_S = 3.
DIRECT_GRASP_MAX_M = .50
DIRECT_DRIVE_STEP_M = .40
DIRECT_FINE_STEP_M = .18
DIRECT_FINE_TURN_RAD = math.radians(10.)
DIRECT_MAX_MOVES = 20
DIRECT_INTERMEDIATE_CAMERA_M = 1.90
DIRECT_LOOK_DOWN_CAMERA_M = 1.04
DIRECT_LOOK_DOWN_HANDOFF_MARGIN_M = .02
DIRECT_CAMERA_VIEW_MARGIN_M = .08
DIRECT_STOP_MARGIN_M = .02
DEFAULTS = dict(confidence=.4, far_m=3.2, near_m=1.3, standoff_m=1.0, min_target_m=.6, depth_stop=False,
                depth_fine_stop=False, depth_direct_approach=False,
                approach_angles_deg=(0, 30, -30, 60, -60), retarget_shift_m=.2, retarget_period_s=2.,
                face_tol_deg=10., stopped_hold_s=1., phase_timeout_s=90., done_radius_m=.6, exclude_other_m=.25,
                max_skips=2, handoff_wait_s=3., max_target_age_s=.75,
                # fine stage (look-down camera): two-step approach, aim slightly long, the base cannot reverse
                target_radius_m=.3, look_down_near_m=.45, look_down_far_m=1.15, grasp_x_m=.5, grasp_tol_x_m=.05,
                align_tol_deg=4., fine_speed=.08, fine_collision_radius_m=.30,
                fine_attempts=5, fine_intermediate_m=.75, fine_aim_bias_m=.015,
                search_attempts=2, fine_detect_s=3.0, fine_min_rows=3, detection_timeout_s=3.0,   # detector ~1 Hz driving
                # look-down: detector rate raised (operator_view DetectorRate), so decide as soon as enough rows arrive
                fine_settle_s=.8, relocalize_timeout_s=30.,
                # wrist camera in the drive pose (slam_stack/mount.py): ground view used for negative evidence
                drive_cam=dict(x=.07, yaw=-.136, hfov=.43, near=.95, far=3.0))


def wrap(a): return math.atan2(math.sin(a), math.cos(a))


def physical_failure(r):
    """True when the arm was (or may have been) carrying: execute mode after a trash/lost_property decision."""
    d = r.get('decision') or {}
    return r.get('mode') == 'execute' and d.get('category') in ('trash', 'lost_property')


class ObjectMission:
    def __init__(self, nav, base_state, interlock, publish_hint=lambda _: None, config=None, clock=time.monotonic, log=lambda _: None,
                 camera=None, camera_state=None, on_floor=None, grasp=None, collection=None, stop_camera=None,
                 sort=None, sort_mode=lambda: 'plan', intermediate_camera=lambda: False, camera_error=lambda: None,
                 arm_stationary=lambda: True):
        self.nav, self.base_state, self.interlock, self.publish_hint = nav, base_state, interlock, publish_hint
        self.camera, self.camera_state = camera, camera_state or (lambda: 'drive')
        self.camera_error = camera_error
        self.arm_stationary = arm_stationary
        self.stop_camera = stop_camera
        self.grasp = grasp; self.grasp_running = False
        self.collection = collection
        self.sort, self.sort_mode = sort, sort_mode
        self.intermediate_camera = intermediate_camera
        self.on_floor = on_floor or (lambda x, y: True)   # saved map: free floor here (a wall/unknown cell = bad depth)
        self.cfg = {**DEFAULTS, **{k: v for k, v in (config or {}).items() if k in DEFAULTS}}
        self.fine_collision_radius = float(self.cfg['fine_collision_radius_m'])
        if not math.isfinite(self.fine_collision_radius) or self.fine_collision_radius < 0.:
            raise ValueError('근접 충돌 예외 반경은 0 이상의 유한한 값이어야 합니다.')
        self.depth_stop = self.cfg['depth_stop'] is True
        self.depth_direct_approach = self.depth_stop and self.cfg['depth_direct_approach'] is True
        self.depth_fine_stop = self.depth_stop and not self.depth_direct_approach and self.cfg['depth_fine_stop'] is True
        self.clock, self.log = clock, log
        self.lock = threading.RLock()
        self.state = {'phase': 'idle', 'mode': 'idle', 'active': False, 'message': '지도에서 목적지를 선택해 시작하세요.',
                      'original_goal': None, 'target': None, 'standoff': None, 'auto_switch': True, 'speed_multiplier': 2.}
        self.events = []; self.observation_seen = None; self.observation_count = 0; self.last_stamp = None; self.session = None
        self.previous_observation_seen = None
        self.depth_input_reason = lambda: ''
        self.phase_since = clock(); self.still_since = None; self.resume_why = ''; self.exec_speed = None; self.inputs_since = 0.
        self.reset()

    def make_tracker(self):
        if self.depth_stop:
            return Tracker(confirm_r=.90, logit_miss=-.35)
        return Tracker()

    def reset(self):
        self.tracker = self.make_tracker(); self.done = []; self.ignored = []; self.skips = 0; self.last_E = None
        self.depth_recoveries = 0
        self.depth_retry_suppressed = False
        self.clear_target()

    def clear_target(self):
        self.target = None; self.target_label = None; self.target_tid = None; self.target_seen = 0.
        self.depth_stop_error = None
        self.depth_anchor = None; self.depth_recheck_error = None
        self.goal_target = None; self.pending = None; self.candidates = []; self.from_stop = False
        self.last_retarget = 0.; self.face_replanned = False; self.handoff_since = None
        self.fine_rows = []; self.fine_attempts = 0; self.search_count = 0; self.raise_why = ''
        self.direct_target_odom = None; self.direct_refused_since = None
        self.direct_observations = []; self.direct_stamp = None; self.direct_moves = 0
        self.direct_recheck_hits = []  # [2026-12-09 불꽃-2] 재확인 완화용 매칭 기록
        self.direct_has_advanced = False
        self.direct_recheck_status = None
        self.direct_camera_pose = None
        self.direct_camera_handoff = None
        self.state.update(target=None, standoff=None, review=None, fine=None, picked_count=0, picked_categories={}, sort_run=None)

    # ---- bookkeeping
    def transition(self, phase, message, mode=None, active=True):
        if self.depth_fine_stop and phase == 'fine_detect':
            self.fine_rows.clear(); self.depth_recheck_error = None
        self.state.update(phase=phase, message=message, active=active)
        if mode: self.state['mode'] = mode
        self.phase_since = self.clock(); self.still_since = None
        pose = self.nav.snapshot().get('pose') or {}
        self.events = (self.events + [{'t': round(self.clock(), 2), 'phase': phase, 'message': message,
                       'pose': [round(pose.get(k, 0.), 3) for k in ('x', 'y', 'yaw')],
                       'target': [round(v, 3) for v in self.target] if self.target else None}])[-300:]
        self.log(f'[mission] {phase}: {message}')

    def snapshot(self):
        with self.lock:
            s = copy.deepcopy(self.state)
            stop_distance = None
            if self.depth_direct_approach:
                stop_distance = self.direct_grasp_distance()
            elif self.depth_stop:
                stop_distance = self.cfg['grasp_x_m' if self.depth_fine_stop else 'standoff_m']
            return {**s, 'approach_enabled': True, 'approach_goal': s['standoff'], 'approach_distance_m': self.cfg['standoff_m'],
                    'object_source': 'depth' if self.depth_stop else 'yolo',
                    'depth_direct_approach': self.depth_direct_approach,
                    'depth_retry_available': self.depth_retry_available(),
                    'depth_retry_suppressed': self.depth_retry_suppressed,
                    'stop_distance_m': stop_distance,
                    'object_input_fresh': self.observation_seen is not None and self.clock() - self.observation_seen <= self.cfg['max_target_age_s'],
                    'object_input_reason': self.depth_input_reason() if self.depth_stop else None,
                    'object_candidates': self.observation_count,
                    'floor_validated': True, 'target_fresh': bool(self.target_seen and self.clock() - self.target_seen <= self.cfg['max_target_age_s']),
                    'objects': [t.as_dict() for t in self.tracker.confirmed()],
                    'camera': self.camera_state(),
                    'review': self.collection.snapshot() if self.collection is not None and s['phase'] in WAIT_PHASES else None,
                    'resume_available': not self.depth_fine_stop and s['phase'] in ('handoff_ready', 'blocked') and s['original_goal'] is not None}

    # ---- operator API
    def depth_retry_available(self):
        return (self.depth_direct_approach and not self.depth_retry_suppressed and self.state['phase'] == 'depth_stop_failed'
                and self.target is not None and self.state['original_goal'] is not None
                and getattr(self.nav, 'identity', None) == self.session)

    def suppress_depth_retry(self):
        with self.lock:
            self.depth_retry_suppressed = self.depth_direct_approach

    def start(self, goal, auto_switch=True):
        with self.lock:
            if type(auto_switch) is not bool: raise ValueError('자동 전환 설정 형식 오류')
            if self.state['active']: raise ValueError('현재 미션을 먼저 종료하세요.')
            fresh_start = goal.get('fresh_start', False)
            if type(fresh_start) is not bool: raise ValueError('새로 시작 설정 형식 오류')
            collection_patrol = goal.get('collection_patrol', False)
            ignored = goal.get('collection_exclusions', [])
            if type(collection_patrol) is not bool or not isinstance(ignored, list) or len(ignored) > 120:
                raise ValueError('순찰 수거 설정 형식 오류')
            if collection_patrol and not (auto_switch and self.depth_direct_approach):
                raise ValueError('순찰 수거에는 Depth 직선 접근 설정이 필요합니다.')
            if ignored and not collection_patrol: raise ValueError('순찰 수거 대상 목록은 수거 미션에서만 사용할 수 있습니다.')
            if any(not isinstance(row, list) or len(row) != 3 or not all(type(v) in (int, float) and math.isfinite(v) for v in row[:2])
                   or not isinstance(row[2], str) for row in ignored):
                raise ValueError('순찰 수거 대상 위치 형식 오류')
            speed = speed_multiplier(goal.get('speed_multiplier', 2))
            goal = {k: float(goal[k]) for k in ('x', 'y', 'yaw')}
            if not all(math.isfinite(v) for v in goal.values()): raise ValueError('목표 좌표 오류')
            previous_goal = self.state['original_goal']
            if (not fresh_start and not collection_patrol and auto_switch and self.depth_retry_available()
                    and math.hypot(goal['x'] - previous_goal['x'], goal['y'] - previous_goal['y']) <= .05):
                reason = self.interlock()
                if reason: raise ValueError(reason)
                if self.camera_state() not in ('drive', 'approach', 'look_down'):
                    raise ValueError('같은 물체를 재확인할 수 있는 카메라 자세를 먼저 확인하세요.')
                if not self.is_stopped(): raise ValueError('차체 정지 후 같은 물체를 재확인할 수 있습니다.')
                self.direct_moves = 0; self.direct_refused_since = None; self.depth_stop_error = None
                self.direct_has_advanced = False
                self.direct_observations.clear(); self.direct_recheck_hits = []; self.events = []
                self.state.update(original_goal=goal, speed_multiplier=speed, auto_switch=True, collection_patrol=False)
                self.transition('direct_stop', '이전 수거 대상 · 정지한 자리에서 같은 물체를 다시 확인합니다.', 'object')
                return self.snapshot()
            if self.camera_state() != 'drive': raise ValueError('카메라를 주행 자세로 올린 뒤 시작하세요.')
            reason = self.interlock()
            if reason: raise ValueError(reason)
            max_input_age = self.cfg['max_target_age_s'] if self.depth_stop else self.cfg['detection_timeout_s']
            if auto_switch and (self.observation_seen is None or self.clock() - self.observation_seen > max_input_age):
                detail = self.depth_input_reason() if self.depth_stop else ''
                raise ValueError(detail or '지도 좌표의 최신 탐지 입력을 기다리고 있습니다.')
            status = self.nav.snapshot()
            if status.get('execution', {}).get('state') in ACTIVE_NAV or status.get('drive', {}).get('active_goal'):
                raise ValueError('다른 주행 작업이 진행 중입니다.')
            if not status.get('ready') or not status.get('drive_ready'):
                raise ValueError(status.get('reason') or status.get('drive', {}).get('reason') or '주행 준비가 필요합니다.')
            self.nav.plan(goal)
            self.reset(); self.events = []; self.session = getattr(self.nav, 'identity', None)
            self.ignored.extend(tuple(row) for row in ignored)
            self.state.update(original_goal=goal, auto_switch=auto_switch, speed_multiplier=speed, collection_patrol=collection_patrol)
            self.transition('planning_point', '목적지까지 경로를 계산하고 있습니다.', 'point')
            return self.snapshot()

    def cancel(self, message='미션 종료 · 정지 확인 중'):
        with self.lock:
            if not self.state['active']: return self.snapshot()
            if self.collection is not None: self.collection.stop()
            if self.state['phase'] == 'direct_sorting' and self.sort is not None: self.sort.stop()
            if self.grasp_running: self.grasp.stop(); self.grasp_running = False   # plan aborts; an executor holds its pose
            if self.stop_camera and self.camera_state() == 'moving': self.stop_camera()
            self.nav.cancel(); self.transition('canceling', message, 'idle')
            return self.snapshot()

    def resume(self):
        """Operator '계속': handoff -> object done, next object or the goal. blocked -> skip the object, same."""
        with self.lock:
            if not self.snapshot()['resume_available']: raise ValueError('계속할 목적지 이동이 없습니다.')
            reason = self.interlock()
            if reason: raise ValueError(reason)
            if not self.is_stopped(): raise ValueError('차체 정지 확인이 필요합니다.')
            self.finish_target(self.state['phase'] == 'handoff_ready')
            return self.snapshot()

    # ---- perception input: Detection3D rows in the map frame (label, score, x, y, z)
    def depth_detection_paused(self):
        return self.depth_direct_approach and self.state['active'] and self.target is not None

    def depth_preview_target(self):
        with self.lock:
            if not self.depth_detection_paused() or self.state['phase'] not in self.DIRECT_PREVIEW_PHASES:
                return None
            if self.direct_target_odom is not None:
                return 'odom', self.direct_target_odom, self.cfg['target_radius_m']
            return 'map', self.target, self.cfg['target_radius_m']

    def stationary_depth_window(self):
        with self.lock:
            if self.state['phase'] not in self.DIRECT_RECHECK_PHASES or self.still_since is None:
                return None
            ready_since = max(self.phase_since, self.still_since + self.cfg['stopped_hold_s'])
            if self.clock() >= ready_since and self.is_stopped():
                return ready_since, self.still_since

    def observe_direct_depth(self, target, report, stamp, age, queued_at):
        with self.lock:
            phase = self.state['phase']
            if phase not in (*self.DIRECT_RECHECK_PHASES, 'direct_drive') or target != self.depth_preview_target(): return
            now = self.clock()
            age += max(0., now - queued_at)
            captured = now - max(age, 0.)
            if (not 0. <= age <= self.cfg['max_target_age_s'] or captured < self.phase_since
                    or (self.direct_stamp is not None and stamp <= self.direct_stamp)):
                return
            stationary_window = report.get('stationary_window')
            if stationary_window is not None and stationary_window != self.stationary_depth_window():
                return
            # Refresh the odometry target from each matched Depth observation.
            if (report.get('status') == 'nearby' and report.get('candidate_frame') == 'odom'
                    and self.direct_target_odom is not None and report.get('candidate_frame_xy')):
                self.direct_target_odom = tuple(report['candidate_frame_xy'])
            if phase == 'direct_drive':
                if report.get('status') == 'waiting_pose': return
                self.direct_stamp = stamp
                forward = report.get('expected_forward_m', math.inf)
                if report.get('status') == 'nearby':
                    forward = min(forward, report['candidate_xy'][0])
                margin = -DIRECT_STOP_MARGIN_M if self.camera_state() == 'look_down' else DIRECT_STOP_MARGIN_M
                if forward <= self.direct_grasp_distance() + margin:
                    self.nav.cancel()
                    self.transition('direct_stop', '전진 중 50cm 정지 구간 감지 · 차체를 멈추고 재확인합니다.', 'object')
                return
            if self.still_since is None or captured < self.still_since + self.cfg['stopped_hold_s']:
                return
            self.direct_recheck_status = report.get('status')
            if self.direct_recheck_status == 'waiting_pose':
                self.direct_observations.clear(); self.direct_recheck_hits = []
                return
            if self.direct_recheck_status == 'waiting_stationary_pose':
                return
            self.direct_stamp = stamp
            self.direct_observations = (self.direct_observations + [(captured, report)])[-3:]
            if report.get('status') == 'nearby':  # [2026-12-09 불꽃-2] 재확인 완화용 매칭 기록
                self.direct_recheck_hits = (self.direct_recheck_hits + [(captured, tuple(report['candidate_xy'][:2]))])[-8:]

    def observe(self, rows, stamp, age, validated_floor=False, *, queued_at=None):
        with self.lock:
            if self.depth_detection_paused(): return False
            now = self.clock()
            if queued_at is not None:
                age += max(0., now - queued_at)
            if validated_floor != self.depth_stop or not -.05 <= age <= self.cfg['max_target_age_s']: return False
            self.previous_observation_seen = self.observation_seen
            self.observation_seen = now - max(0., age); self.observation_count = len(rows)
            if not self.state['active']: return
            if self.last_stamp is not None and stamp <= self.last_stamp: return
            self.last_stamp = stamp
            cam = self.camera_state()
            s = self.nav.snapshot(); p = s.get('pose') or (s.get('raw_pose') if cam != 'drive' else None)
            if not p: return
            # saved-map floor check only in the drive pose: looking down the map->odom is held, the approach is object-relative
            rows = [r for r in rows if r['score'] >= self.cfg['confidence'] and all(math.isfinite(r[k]) for k in ('x', 'y'))
                    and (cam != 'drive' or self.on_floor(r['x'], r['y']))]
            if self.depth_fine_stop and cam == 'look_down':
                self.observe_depth_near(rows, self.observation_seen)
                return
            # one object can come with two labels (e.g. box + can at the same point): keep the higher score
            rows = [r for r in rows if not any(o is not r and o['label'] != r['label'] and o['score'] > r['score']
                                               and math.hypot(o['x'] - r['x'], o['y'] - r['y']) < self.cfg['exclude_other_m'] for o in rows)]
            matches = self.tracker.update(rows, now, p, lambda x, y: self.in_view(p, x, y)) if cam == 'drive' else {}
            if self.target_tid is not None:
                t = self.tracker.get(self.target_tid)
                if t is not None:
                    self.target = (float(t.x[0]), float(t.x[1]))
                    if t.last == now: self.target_seen = now
                if self.state['phase'] == 'fine_detect' and cam == 'look_down' and self.target:
                    for r in rows:
                        if r['label'] == self.target_label and math.hypot(r['x'] - self.target[0], r['y'] - self.target[1]) <= self.cfg['target_radius_m']:
                            self.fine_rows.append((r['x'], r['y'])); self.target_seen = now
                return
            if self.state['phase'] != 'point_navigation' or not self.state['auto_switch']: return
            ok = [t for t in self.tracker.confirmed() if not self.excluded(t.x[0], t.x[1], t.label)
                  and (not self.depth_stop or now - t.last <= self.cfg['max_target_age_s'])
                  and self.cfg['min_target_m'] <= self.dist(p, t.x) <= self.cfg['far_m']]
            if ok:
                target = min(ok, key=lambda t: self.dist(p, t.x))
                self.engage(p, target, now, s.get('map_odom'))
                if self.depth_stop:
                    return matches.get(target.id)

    def observe_depth_near(self, rows, stamp):
        phase = self.state['phase']
        if self.depth_anchor is None or phase not in ('fine_detect', 'fine_align', 'fine_drive') or stamp < self.phase_since:
            return
        if phase == 'fine_detect' and stamp - self.phase_since < self.cfg['fine_settle_s']:
            return
        radius = self.cfg['target_radius_m']
        points = [(row['x'], row['y']) for row in rows]
        near = sorted((math.dist(point, self.target), point) for point in points
                      if math.dist(point, self.depth_anchor) <= radius and math.dist(point, self.target) <= radius)
        ambiguous = len(near) > 1 and near[1][0] - near[0][0] < .06
        if not near or ambiguous:
            self.fine_rows.clear()
            self.depth_recheck_error = ('인접 Depth 후보와 대상을 구분할 수 없습니다.' if ambiguous else
                                        '내린 카메라에서 같은 Depth 대상을 다시 확인하지 못했습니다.')
            if ambiguous and phase in ('fine_align', 'fine_drive'):
                self.stop_depth(self.depth_recheck_error)
            return
        point = near[0][1]
        if phase == 'fine_detect':
            if stamp - self.target_seen > self.cfg['max_target_age_s'] or any(math.dist(point, earlier) > .06 for earlier in self.fine_rows):
                self.fine_rows.clear()
            self.fine_rows.append(point)
            self.fine_rows = self.fine_rows[-self.cfg['fine_min_rows']:]
        self.target_seen = stamp
        self.depth_recheck_error = None

    # ---- geometry
    def dist(self, p, t): return math.hypot(t[0] - p['x'], t[1] - p['y'])

    def in_base(self, p, t):
        dx, dy = t[0] - p['x'], t[1] - p['y']; c, s = math.cos(p['yaw']), math.sin(p['yaw'])
        return c * dx + s * dy, -s * dx + c * dy

    def in_view(self, p, x, y):
        c = self.cfg['drive_cam']; cx, cy = p['x'] + c['x'] * math.cos(p['yaw']), p['y'] + c['x'] * math.sin(p['yaw'])
        d = math.hypot(x - cx, y - cy); a = wrap(math.atan2(y - cy, x - cx) - p['yaw'] - c['yaw'])
        return abs(a) <= c['hfov'] and c['near'] / math.cos(min(abs(a), 1.2)) <= d <= c['far']

    def excluded(self, x, y, label):
        # a finished/skipped object hides same-label detections nearby; a different object 0.5 m away stays a target
        return any(math.hypot(x - q[0], y - q[1]) < (self.cfg['done_radius_m'] if q[2] == label else self.cfg['exclude_other_m'])
                   for q in self.done + self.ignored)

    def standoff_poses(self, p, t):
        base = math.atan2(p['y'] - t[1], p['x'] - t[0])   # object -> robot
        out = []
        radius = self.cfg['standoff_m']
        # Nav2's position checker can finish 0.5 m from a waypoint. Plan a
        # little inside the desired distance and cancel by measured range.
        if self.depth_stop: radius = max(self.cfg['min_target_m'], radius - .25)
        for d in self.cfg['approach_angles_deg']:
            a = base + math.radians(d); x, y = t[0] + radius * math.cos(a), t[1] + radius * math.sin(a)
            out.append({'x': x, 'y': y, 'yaw': math.atan2(t[1] - y, t[0] - x)})
        return out

    # ---- target handling
    def engage(self, p, t, now, map_odom):
        self.target = (float(t.x[0]), float(t.x[1])); self.target_label = t.label; self.target_tid = t.id; self.target_seen = now
        self.state['target'] = {'label': t.label, 'x': self.target[0], 'y': self.target[1]}
        d = self.dist(p, self.target)
        if self.depth_direct_approach:
            if map_odom is not None:
                x, y, yaw = map_odom
                self.direct_target_odom = self.in_base(dict(x=x, y=y, yaw=yaw), self.target)
            self.nav.cancel()
            self.transition('direct_stop', f'Depth 물체 확인 ({d:.2f}m) · 차체 정지 후 직선 접근합니다.', 'object')
            return
        if d > self.cfg['near_m']:
            self.candidates = self.standoff_poses(p, self.target); self.goal_target = self.target
            self.next_standoff(running=True)
            self.transition('planning_approach', f'{t.label} 확인 ({d:.2f}m) · 멈추지 않고 접근 위치를 계산합니다.', 'object')
        else:
            self.nav.cancel()
            self.transition('stopping_for_object', f'{t.label} 확인 ({d:.2f}m, 접근 거리 안) · 정지합니다.', 'object')

    def next_standoff(self, running):
        self.from_stop = not running; self.pending = None
        while self.candidates:
            g = self.candidates.pop(0)
            try: self.nav.plan(g, allow_running=running)
            except ValueError as exc: self.log(f'[mission] standoff candidate refused: {exc}'); continue   # e.g. pose on an obstacle cell
            self.pending = g; return True
        return False

    def mark(self, lst):
        if self.target: lst.append((self.target[0], self.target[1], self.target_label))

    def finish_target(self, done, why=None):
        self.mark(self.done if done else self.ignored)
        if done: self.skips = 0
        self.next_after_camera('대상 처리 완료' if done else (f'대상 건너뜀 ({why})' if why else '대상 건너뜀'))

    def give_up(self, reason):
        if self.depth_fine_stop:
            self.stop_depth(reason); return
        self.mark(self.ignored); self.skips += 1; self.nav.cancel()
        self.next_after_camera(f'대상 건너뜀 ({reason})')

    def next_after_camera(self, why):
        if self.camera_state() != 'drive':   # raise the camera before driving on
            self.camera('drive'); self.raise_why = why
            self.transition('raising_camera', f'{why} · 카메라를 주행 자세로 올립니다.', 'object'); return
        self.select_next(self.nav.snapshot().get('pose'), why)

    def select_next(self, p, why):
        """Next confirmed object (nearest first), otherwise replan the original goal."""
        self.clear_target()
        if self.skips >= self.cfg['max_skips'] or not p:
            self.resume_goal(f'{why} · 연속 {self.skips}회 건너뜀: 목적지로 이동' if p else why); return
        known = [t for t in self.tracker.confirmed() if not self.excluded(t.x[0], t.x[1], t.label)
                 and self.dist(p, t.x) >= self.cfg['min_target_m']]
        if not known: self.resume_goal(f'{why} · 남은 물체 없음: 원래 목적지로 이동'); return
        t = min(known, key=lambda t: self.dist(p, t.x))
        self.target = (float(t.x[0]), float(t.x[1])); self.target_label = t.label; self.target_tid = t.id
        self.state['target'] = {'label': t.label, 'x': self.target[0], 'y': self.target[1]}
        d = self.dist(p, self.target)
        if d <= self.cfg['near_m']:
            self.transition('settling_object', f'{why} · 다음 대상 {t.label} ({d:.2f}m, 이미 가까움)', 'object'); return
        self.candidates = self.standoff_poses(p, self.target); self.goal_target = self.target
        self.next_standoff(running=False)
        self.transition('planning_approach', f'{why} · 다음 대상 {t.label} ({d:.2f}m)', 'object')

    def resume_goal(self, why):
        if not self.is_stopped():
            self.nav.cancel(); self.resume_why = why
            self.transition('stopping_for_resume', f'{why} · 정지 후 재출발합니다.'); return
        self.skips = 0; self.clear_target()
        self.nav.plan(self.state['original_goal'])
        self.transition('planning_point', why, 'point')

    def reanchor(self, E0, E1):
        """map->odom changed (relocalization): move remembered map positions with it."""
        d = E1[2] - E0[2]; c, n = math.cos(d), math.sin(d)
        tx = E1[0] - (c * E0[0] - n * E0[1]); ty = E1[1] - (n * E0[0] + c * E0[1])
        self.tracker.correct(tx, ty, d, 0., 0.)
        f = lambda q: (c * q[0] - n * q[1] + tx, n * q[0] + c * q[1] + ty)
        self.done = [f(q) + q[2:] for q in self.done]; self.ignored = [f(q) + q[2:] for q in self.ignored]
        if self.target: self.target = f(self.target)
        if self.goal_target: self.goal_target = f(self.goal_target)
        if self.depth_anchor:
            self.depth_anchor = f(self.depth_anchor)
            self.fine_rows = [f(point) for point in self.fine_rows]

    # ---- base state
    def is_stopped(self):
        b = self.base_state(); s = self.nav.snapshot()
        return bool(b.get('fresh') and not b.get('moving') and not b.get('other_control')
                    and not s.get('drive', {}).get('active_goal') and s.get('execution', {}).get('state') not in ACTIVE_NAV
                    and s.get('behavior', {}).get('state') not in ('requesting', 'running'))

    def held_stopped(self):
        if not self.is_stopped(): self.still_since = None; return False
        if self.still_since is None: self.still_since = self.clock()
        return self.clock() - self.still_since >= self.cfg['stopped_hold_s']

    def blocked(self, reason):
        if self.state['phase'] == 'direct_sorting' and self.sort is not None: self.sort.stop()
        if self.state['phase'] in self.DIRECT_PHASES or (self.depth_fine_stop and self.depth_anchor is not None):
            self.stop_depth(reason); return
        if self.collection is not None and self.collection.busy(): self.collection.stop()
        if self.stop_camera and self.camera_state() == 'moving': self.stop_camera()
        self.nav.cancel(); self.transition('blocked', reason, active=False)

    def stop_depth(self, reason=None):
        self.depth_stop_error = reason
        if self.stop_camera and self.camera_state() == 'moving': self.stop_camera()
        self.nav.cancel()
        self.transition('settling_object', reason or 'Depth 접근 거리 도달 · 차체 정지 확인 중', 'object')

    def wait_for_depth(self, status, now):
        detail = self.depth_input_reason() or '최신 Depth 관측 대기'
        if now - self.phase_since >= DEPTH_RECOVERY_WAIT_S:
            self.blocked(f'Depth 관측이 {DEPTH_RECOVERY_WAIT_S:g}초 안에 회복되지 않아 미션을 종료했습니다. ({detail})')
            return
        if not self.held_stopped() or self.camera_state() != 'drive':
            return
        previous = self.previous_observation_seen
        if (previous is None or not self.still_since < previous < self.observation_seen
                or now - previous > self.cfg['max_target_age_s']
                or not status.get('ready') or not status.get('drive_ready')):
            return
        self.tracker = self.make_tracker()
        self.last_stamp = None
        try: self.resume_goal('새 Depth 관측을 확인했습니다. 목적지로 다시 이동합니다.')
        except (ValueError, RuntimeError) as exc: self.blocked(str(exc))

    def handoff(self, now, bx, by):
        self.handoff_since = now
        if self.collection is not None:
            target = dict(id=self.target_tid, label=self.target_label, x=self.target[0], y=self.target[1])
            try:
                self.collection.begin(target)
            except (ValueError, RuntimeError) as exc:
                self.give_up(f'대상 관측 준비 실패: {exc}'); return   # nothing moved yet: skip, keep the mission
            self.transition('preparing_review', f'{self.target_label} 앞 정지 · RGB-D 촬영과 SAM3 대상 분리 중', 'object')
            return
        if self.grasp is not None and self.grasp.enabled():
            error = self.grasp.begin(self.target_label)
            if error is None:
                self.grasp_running = True
                self.transition('handoff_ready', f'{self.target_label} 파지 위치 도착 (전방 {bx:.3f}m, 측면 {by:+.3f}m) · 파지 시도 중', 'grasp'); return
            self.log(f'grasp not started: {error}')
        self.transition('handoff_ready', f'{self.target_label} 파지 위치 도착 (전방 {bx:.3f}m, 측면 {by:+.3f}m) · '
                        + (f'{self.cfg["handoff_wait_s"]:g}초 후 다음으로 이동' if self.cfg['handoff_wait_s'] is not None else '계속을 누르면 다음으로 이동'), 'grasp')

    def execute(self, plan_id, speed, running=False):
        """execute from a stop, or retarget the running goal (keeps its speed: the gate refuses changes while moving)."""
        if running: self.nav.retarget({'plan_id': plan_id, 'speed_multiplier': self.exec_speed})
        else: self.nav.execute({'plan_id': plan_id, 'speed_multiplier': speed}); self.exec_speed = speed

    def start_direct(self, *args, **kwargs):
        """Start a guarded base action; retry a refusal for a few seconds before failing."""
        now = self.clock()
        try:
            self.nav.behavior(*args, **kwargs)
        except ValueError as exc:
            if self.direct_refused_since is None:
                self.direct_refused_since = now
                self.log(f'[mission] direct {args[0]} refused, retrying: {exc}')
            if now - self.direct_refused_since < DIRECT_START_RETRY_S:
                return False
            self.direct_refused_since = None
            raise
        self.direct_refused_since = None
        return True

    def direct_fine_options(self, bx, by):
        options = {'fine': True}
        if self.fine_collision_radius == 0.:
            return options
        center = self.direct_target_odom
        pose = self.nav.odom_pose()
        if pose is not None:
            c, s = math.cos(pose['yaw']), math.sin(pose['yaw'])
            center = (pose['x'] + c * bx - s * by, pose['y'] + s * bx + c * by)
        if center is None:
            raise ValueError('근접 접근에 필요한 대상의 오도메트리 위치를 확인하지 못했습니다.')
        options['fine_region'] = (*center, self.fine_collision_radius)
        return options

    def direct_grasp_distance(self):
        return min(self.cfg['grasp_x_m'], DIRECT_GRASP_MAX_M)

    def begin_direct_recheck(self):
        still_since = self.still_since
        self.direct_observations.clear(); self.direct_recheck_hits = []
        self.direct_recheck_status = None
        self.transition('direct_recheck', '차체 정지 확인 · 새 Depth 영상에서 같은 물체를 확인합니다.', 'object')
        self.still_since = still_since

    def lower_direct_camera(self, camera_pose, message='정지 상태에서 카메라를 내려 물체를 다시 확인합니다.'):
        if self.camera is None or self.sort is None:
            self.transition('depth_sort_failed', '카메라 자세 제어 또는 분류·수거 기능을 사용할 수 없습니다.', 'grasp', False)
            return
        self.log(f'[mission] camera: {self.camera_state()} -> {camera_pose}')
        self.direct_camera_pose = camera_pose
        self.camera(camera_pose)
        self.transition('direct_lowering', message, 'object')

    def step_direct_recheck(self, p):
        now = self.clock()
        camera = self.camera_state()
        if camera not in ('drive', 'approach', 'look_down'):
            self.stop_depth('같은 물체를 확인할 수 있는 카메라 자세가 아닙니다.')
            return
        intermediate = camera == 'drive' and self.intermediate_camera()
        next_camera = 'approach' if intermediate else 'look_down'
        switch_range = DIRECT_INTERMEDIATE_CAMERA_M if intermediate else DIRECT_LOOK_DOWN_CAMERA_M
        handoff_range = switch_range
        recheck_view_range = switch_range + DIRECT_CAMERA_VIEW_MARGIN_M
        if camera == 'approach':
            # The fully lowered view clips the top of the image beyond the handoff.
            handoff_range += DIRECT_LOOK_DOWN_HANDOFF_MARGIN_M
            recheck_view_range = handoff_range
        reports = [report for stamp, report in self.direct_observations if now - stamp <= self.cfg['max_target_age_s']]
        points = [report['candidate_xy'] for report in reports if report.get('status') == 'nearby'][-2:]
        confirmed = (len(points) == 2 and reports[-1].get('status') == 'nearby' and math.dist(*points) <= .06
                     and all(report.get('status') in ('nearby', 'missing') for report in reports))
        # [2026-12-09 05:0x 불꽃-2] 재확인 완화 (사용자: "확정된 이후에는 조금 더 쉽게 낮을 수 있게 할수 있나? threshold 같은걸로?"
        # -> "응 고쳐줘"). 04:44 실패: 1.86 m 앞 물체가 17장 중 3장만 잡힘, 위치는 1 cm 안에서 같았지만 약 1초 간격이라 0.75초 안
        # 연속 두 번을 못 채움. 같은 정지 재확인에서 3초 안에 2번 이상 잡히고 마지막 두 위치가 6 cm 안이면 확정 (사이의 missing 허용,
        # 최근 판정에 화면 밖·그리퍼 겹침 등 다른 상태가 있으면 기존처럼 확정하지 않음). 이전 파일: backups/recheck-relax-20261209/orig/
        hits = self.direct_recheck_hits[-2:]
        if (not confirmed and len(hits) == 2 and hits[1][0] - hits[0][0] <= DIRECT_RECHECK_S
                and math.dist(hits[0][1], hits[1][1]) <= .06 and reports
                and all(report.get('status') in ('nearby', 'missing') for report in reports)):
            points, confirmed = [list(hits[0][1]), list(hits[1][1])], True
        if confirmed and not self.arm_stationary():
            self.direct_observations.clear(); self.direct_recheck_hits = []
            self.direct_recheck_status = 'waiting_stationary_pose'
            reports, confirmed = [], False
        if not confirmed:
            near_view_limit = len(reports) >= 2 and all(
                (report.get('status') in ('outside_image', 'gripper_overlap')
                 or ((intermediate or camera == 'approach') and report.get('status') == 'missing'))
                and report.get('expected_forward_m', 0.) > 0
                and self.cfg['look_down_near_m'] <= report.get('distance_m', 0.) <= recheck_view_range
                for report in reports[-2:])
            if camera != 'look_down' and near_view_limit:
                self.lower_direct_camera(next_camera)
                return
            if (camera == 'drive' and not self.direct_has_advanced and len(reports) >= 2
                    and all(report.get('status') == 'missing' and report.get('floor_visible') is True
                            and report.get('distance_m', 0.) > DIRECT_INTERMEDIATE_CAMERA_M for report in reports[-2:])):
                self.ignored.append((*self.target, 'Depth 오검출'))
                self.inputs_since = now
                self.resume_goal('정지 후 새 Depth 영상 두 장에서 같은 위치의 바닥을 확인해 후보를 건너뛰고 목적지로 계속 이동합니다.')
                return
            waiting = self.state['phase'] == 'direct_waiting_pose'
            if now - self.phase_since >= (DEPTH_RECOVERY_WAIT_S if waiting else DIRECT_RECHECK_S):
                status = self.direct_recheck_status
                if not waiting and status == 'waiting_pose':
                    still_since = self.still_since
                    self.transition('direct_waiting_pose', '차체 정지 유지 · Depth 촬영 시각의 좌표 변환 회복 대기', 'object')
                    self.still_since = still_since
                    return
                reason = {'waiting_pose': '촬영 시각의 대상 좌표를 확인하지 못했습니다.',
                          'waiting_stationary_pose': '정지 상태의 차체 위치 또는 손목 카메라 자세를 확인하지 못했습니다.',
                          'ambiguous': '예상 위치 주변에 후보가 겹쳐 같은 물체를 구분하지 못했습니다.',
                          'outside_image': '예상 물체 위치가 카메라 화면 밖에 있습니다.',
                          'outside_search': '예상 물체 위치가 Depth 탐색 범위 밖에 있습니다.',
                          'gripper_overlap': '예상 물체 위치가 그리퍼 영역과 겹칩니다.',
                          'floor_unavailable': 'Depth 영상에서 바닥을 확인하지 못했습니다.'}.get(
                              status, '정지 후 Depth 영상에서 같은 물체의 위치를 두 장 이상으로 확인하지 못했습니다.')
                self.stop_depth(reason)
            return

        bx, by = ((points[0][i] + points[1][i]) / 2. for i in (0, 1))
        distance, bearing = math.hypot(bx, by), math.atan2(by, bx)
        goal, tolerance = self.direct_grasp_distance(), self.cfg['grasp_tol_x_m']
        if bx <= 0. or distance < goal - tolerance:
            self.stop_depth('확인한 물체가 50cm 정지 거리보다 가깝거나 차체 뒤에 있습니다.')
            return
        if self.direct_moves >= DIRECT_MAX_MOVES:
            self.stop_depth('물체 접근이 정해진 횟수 안에 수렴하지 않았습니다.')
            return
        odom_target = self.direct_target_odom is not None
        if abs(bearing) > math.radians(self.cfg['align_tol_deg']):
            if p is None and camera == 'drive' and not odom_target:
                self.stop_depth('회전을 시작할 수 있는 저장 지도 위치를 확인하지 못했습니다.')
                return
            fine_spin = camera == 'look_down' and getattr(self.nav, 'fine_spinner', None)
            turn = math.copysign(min(abs(bearing), DIRECT_FINE_TURN_RAD), bearing) if fine_spin else bearing
            if self.start_direct('spin', turn, allow_unlocalized=odom_target,
                                 **(self.direct_fine_options(bx, by) if fine_spin else {})):
                self.direct_moves += 1
                self.transition('direct_face', f'Depth 재확인 {distance:.2f}m · {math.degrees(turn):+.1f}° 보정 회전합니다.', 'object')
            return
        if camera != 'look_down' and distance <= handoff_range:
            self.lower_direct_camera(next_camera)
            return
        if max(math.hypot(*point) for point in points) > goal:
            # Stop short of the drive camera's near limit; the lowered view handles the last steps.
            next_distance = max(goal, switch_range - .04) if camera != 'look_down' else goal - DIRECT_STOP_MARGIN_M
            step = min(distance - next_distance, DIRECT_FINE_STEP_M if camera == 'look_down' else DIRECT_DRIVE_STEP_M)
            if camera == 'look_down':
                forward_limit = min(points[0][0], points[1][0], reports[-1].get('expected_forward_m', math.inf)) - next_distance
                step = min(step, forward_limit)
                if step <= 0.:
                    self.stop_depth('Depth 후보 거리와 이전 대상 위치가 달라 50cm 구간 전에 정지했습니다.')
                    return
            fine_drive = camera == 'look_down' and getattr(self.nav, 'fine_driver', None)
            speed = min(self.cfg['fine_speed'], .08) if fine_drive else self.cfg['fine_speed']
            if self.start_direct('drive', step, speed, allow_unlocalized=odom_target,
                                 **(self.direct_fine_options(bx, by) if fine_drive else {})):
                self.direct_has_advanced = True
                self.direct_camera_handoff = None
                if camera != 'look_down' and math.hypot(bx - step, by) <= handoff_range:
                    self.direct_camera_handoff = (camera, next_camera)
                self.direct_moves += 1
                self.transition('direct_drive', f'Depth 재확인 {distance:.2f}m · {step:.2f}m 전진 후 다시 확인합니다.', 'object')
            return
        self.transition('direct_sorting', f'같은 물체 약 {distance:.2f}m 앞 정지 · SAM3로 파지 대상을 확인합니다.', 'grasp')
        mode = 'execute' if self.state.get('collection_patrol') else self.sort_mode()
        try:
            result = self.sort.request({'mode': mode, 'confirmed': mode == 'execute'},
                                       source='mission:depth', mission_owned=True)
            self.state['sort_run'] = result.get('run') if result else None
        except ValueError as exc:
            self.transition('depth_sort_failed', str(exc), 'grasp', False)

    def step_direct_approach(self, phase, p, behavior):
        if phase == 'direct_sorting':
            result = self.sort.snapshot()
            if result['busy']:
                return
            report = result.get('result') or {}
            picked = report.get('picked_count') or 0
            self.state['picked_count'] = picked
            status = result['status']
            objects = report.get('objects') or []
            self.state['picked_categories'] = {category: sum(row.get('status') == 'completed' and row.get('category') == category
                                                             for row in objects)
                                               for category in ('trash', 'lost_property')}
            if self.state.get('collection_patrol'):
                if status in ('completed', 'limit_reached') and picked and self.camera_state() == 'drive':
                    self.transition('depth_sorted', '수거 완료 · 팔이 주행 자세로 복귀했습니다.', 'grasp', False)
                elif status == 'incomplete' and not picked and objects and all(row.get('status') == 'unknown' for row in objects) and self.camera_state() == 'drive':
                    self.transition('depth_skipped', '분류가 어려운 물체를 건너뜁니다.', 'grasp', False)
                else:
                    self.transition('depth_sort_failed', result['message'], 'grasp', False)
                return
            if picked and status in ('completed', 'limit_reached'):
                if self.camera_state() == 'drive':
                    self.transition('depth_sorted', result['message'], 'grasp', False)
                else:
                    self.transition('depth_sort_failed', result['message'] + ' · 카메라 주행 자세 미확인', 'grasp', False)
            else:
                self.transition('depth_stopped' if status == 'preview' else 'depth_sort_failed',
                                result['message'], 'grasp', False)
            return
        if phase == 'direct_lowering':
            cam = self.camera_state()
            if cam == 'moving':
                return
            if cam != self.direct_camera_pose:
                reason = self.camera_error() if cam == 'failed' else None
                self.transition('depth_sort_failed', reason or '접근용 카메라 자세를 확인하지 못했습니다.', 'grasp', False)
                return
            if not self.held_stopped():
                return
            clear = getattr(self.nav, 'clear_local', None)
            if clear: clear()
            self.begin_direct_recheck()
            return

        if phase in ('direct_face', 'direct_drive'):
            if behavior.get('state') in ('failed', 'canceled'):
                self.stop_depth(behavior.get('error') or '직선 접근 동작이 중단되었습니다.')
                return
            if behavior.get('state') != 'succeeded':
                return
        if not self.held_stopped():
            self.direct_observations.clear(); self.direct_recheck_hits = []
            return
        if phase == 'direct_drive' and self.direct_camera_handoff is not None:
            previous_camera, next_camera = self.direct_camera_handoff
            self.direct_camera_handoff = None
            if self.camera_state() == previous_camera:
                # The planned step finished inside the next view's range. Reconfirm the target with that view.
                self.lower_direct_camera(next_camera, '카메라 전환 거리 도착 · 차체 정지 상태에서 카메라를 내립니다.')
                return
        if phase in self.DIRECT_RECHECK_PHASES:
            self.step_direct_recheck(p)
        else:
            self.begin_direct_recheck()

    # ---- main loop (10 Hz)
    DIRECT_RECHECK_PHASES = ('direct_recheck', 'direct_waiting_pose')
    DIRECT_PREVIEW_PHASES = ('direct_stop', *DIRECT_RECHECK_PHASES, 'direct_face', 'direct_drive', 'direct_lowering')
    DIRECT_PHASES = (*DIRECT_PREVIEW_PHASES, 'direct_sorting')
    FINE_PHASES = ('fine_detect', 'fine_align', 'fine_drive', 'handoff_ready') + WAIT_PHASES

    def step(self):
        with self.lock:
            set_fine = getattr(self.nav, 'set_fine', None)   # look-down mode flag for nav_view / drive_gate / input_guard
            if set_fine:
                cam = self.camera_state()
                direct_phase = self.state['phase'] in self.DIRECT_PREVIEW_PHASES
                fine_phase = direct_phase or self.state['phase'] in self.FINE_PHASES
                fine_camera = 'look_down' if direct_phase and cam == 'approach' else cam
                set_fine(bool(self.state['active'] and fine_phase and fine_camera == 'look_down'), fine_camera, self.target)
            if not self.state['active']: return
            phase = self.state['phase']; now = self.clock(); s = self.nav.snapshot(); p = s.get('pose')
            # camera down -> the saved-map check can lapse; robot and object stay consistent in the TF pose
            if p is None and self.camera_state() != 'drive': p = s.get('raw_pose')
            if phase == 'canceling':
                if self.held_stopped() and self.camera_state() != 'moving':
                    self.transition('stopped', '미션을 종료했고 정지를 확인했습니다.', 'idle', False)
                elif now - self.phase_since > 8: self.transition('stop_unconfirmed', '차체 또는 카메라 정지를 확인할 수 없습니다.', 'idle', False)
                return
            if phase == 'settling_object' and self.depth_stop_error:
                if self.held_stopped() and self.camera_state() != 'moving':
                    self.transition('depth_stop_failed', self.depth_stop_error, 'object', False)
                elif now - self.phase_since > 8:
                    self.transition('depth_stop_failed', self.depth_stop_error + ' 정지 확인 시간이 초과되었습니다.', 'object', False)
                return
            reason = self.interlock()
            if reason: self.blocked(reason); return
            if getattr(self.nav, 'identity', None) != self.session: self.blocked('주행 지도 또는 세션이 변경되어 미션을 중단했습니다.'); return
            if phase == 'waiting_depth_input':
                self.wait_for_depth(s, now)
                return
            # detections pause while the wrist camera moves: allow one timeout for them to resume once it is back up
            if self.state['auto_switch'] and phase in ('planning_point', 'point_navigation') and now - max(self.observation_seen or -1e9, self.inputs_since) > self.cfg['detection_timeout_s']:
                if not self.depth_stop:
                    self.blocked('탐지 입력이 끊겨 미션을 정지했습니다.')
                else:
                    detail = self.depth_input_reason() or '최신 Depth 관측 대기'
                    if self.depth_recoveries >= DEPTH_RECOVERY_LIMIT:
                        self.blocked(f'Depth 관측이 반복해서 끊겨 미션을 종료했습니다. ({detail})')
                    else:
                        self.depth_recoveries += 1
                        self.nav.cancel()
                        self.transition('waiting_depth_input', f'Depth 관측 중단 · 차체 정지 후 회복 대기 ({detail})')
                return
            limit = {'point_navigation': 600., 'object_approach': 600., 'direct_lowering': 270.,
                     'direct_sorting': 1900.}.get(phase, self.cfg['phase_timeout_s'])
            if phase not in ('handoff_ready', 'waiting_localization') + WAIT_PHASES and now - self.phase_since > limit: self.blocked(f'{phase} 시간 초과'); return
            E = s.get('map_odom')
            if E is not None:
                L = self.last_E
                if L is not None and (abs(E[0] - L[0]) > 1e-4 or abs(E[1] - L[1]) > 1e-4 or abs(E[2] - L[2]) > 1e-5): self.reanchor(L, E)
                self.last_E = list(E)
            preview, ex, bh = s.get('preview', {}), s.get('execution', {}), s.get('behavior', {})
            try: self.step_phase(phase, now, p, preview, ex, bh)
            except (ValueError, RuntimeError) as exc: self.blocked(str(exc))

    def step_phase(self, phase, now, p, preview, ex, bh):
        if phase in self.DIRECT_PHASES:
            self.step_direct_approach(phase, p, bh)
            return
        if phase in WAIT_PHASES:
            if not self.is_stopped():
                self.blocked('판단·수거 중 차체 정지를 확인할 수 없습니다.'); return
            r = self.collection.snapshot()
            status = r['status']
            if status == 'awaiting_decision':
                if self.clock() > r['expires_monotonic']:   # no arm motion happened: skip this object, keep the mission
                    self.collection.stop(); self.events.append({'t': now, 'collection': r})
                    self.finish_target(False, 'brain 판단 시간 초과'); return
                if phase != 'awaiting_decision':
                    self.transition('awaiting_decision', '물체 앞 정지 · brain의 쓰레기·분실물 판단을 기다립니다.', 'object')
            elif status == 'collecting' and phase != 'collecting':
                self.transition('collecting', r['message'], 'grasp')
            elif status == 'completed':
                self.events.append({'t': now, 'collection': r})
                self.finish_target(True)
            elif status == 'preview' and phase != 'collection_preview':
                self.transition('collection_preview', '분류·파지·바구니 목표 검사 완료 · 실제 구동 없이 정지 유지', 'object')
            elif status == 'skipped':
                self.finish_target(False)
            elif status in ('failed', 'cancelled'):
                self.events.append({'t': now, 'collection': r})
                if physical_failure(r): self.blocked(r.get('message') or '수거 작업 중단')   # stop lock engaged; arm may hold the object
                else: self.finish_target(False, f"수거 준비 실패: {r.get('message') or status}")
            return
        if phase == 'planning_point':
            if preview.get('state') == 'failed': self.blocked(preview.get('error', '경로 계산 실패')); return
            if preview.get('state') == 'ready':
                self.execute(preview['plan_id'], self.state['speed_multiplier'])
                self.transition('point_navigation', f'목적지로 {self.state["speed_multiplier"]:g}배속 이동하며 물체를 탐지합니다.')
            return
        if phase == 'point_navigation':
            if ex.get('state') in ('failed', 'canceled'): self.blocked(ex.get('error') or '주행이 중단됐습니다.'); return
            if ex.get('state') == 'succeeded': self.transition('settling_point', '도착 후 차체 정지를 확인하고 있습니다.')
            return
        if phase == 'settling_point':
            if self.held_stopped(): self.transition('point_reached', '지정한 목적지에 도착했습니다.', 'point', False)
            return
        if phase == 'stopping_for_resume':
            if self.held_stopped(): self.resume_goal(self.resume_why)
            return
        if self.depth_stop and phase in ('planning_approach', 'object_approach') and now - self.target_seen > 1.5:
            self.stop_depth('Depth 대상의 위치를 잃어 정지합니다.'); return
        if self.depth_stop and phase == 'planning_approach' and p and self.dist(p, self.target) <= self.cfg['standoff_m'] + .05:
            self.stop_depth(); return
        if phase == 'planning_approach' and self.pending is None:   # no standoff candidate left
            if self.depth_stop:
                self.stop_depth('Depth 대상 앞에 도달 가능한 경로가 없어 정지합니다.'); return
            self.mark(self.ignored)
            if self.from_stop: self.select_next(p, '도달 가능한 접근 위치 없음'); return
            self.clear_target()   # still driving to the goal: skip this object
            self.transition('point_navigation', '도달 가능한 접근 위치가 없어 물체를 건너뛰고 목적지로 계속 이동합니다.', 'point'); return
        if phase in ('planning_approach', 'object_approach') and self.pending is not None:
            if preview.get('state') == 'failed':
                self.log(f'[mission] standoff candidate rejected: {preview.get("error")}')
                self.next_standoff(running=not self.from_stop)
                return
            if preview.get('state') == 'ready':
                if self.from_stop and not self.held_stopped(): return   # nav_view refuses a new goal until the base is stopped
                speed = 1. if self.from_stop else self.state['speed_multiplier']
                self.execute(preview['plan_id'], speed, running=not self.from_stop)
                self.state['standoff'] = self.pending; self.pending = None; self.last_retarget = now
                if phase == 'planning_approach': self.transition('object_approach', '물체 앞 접근 위치로 이동합니다.')
            return
        if phase == 'planning_approach': return
        if phase == 'object_approach':
            if self.depth_stop and ex.get('state') in ('failed', 'canceled'):
                self.stop_depth('Depth 접근 주행 종료: ' + (ex.get('error') or ex['state'])); return
            if ex.get('state') == 'failed': self.give_up('접근 실패: ' + str(ex.get('error'))); return
            stop_range = self.cfg['standoff_m'] + .05 if self.depth_stop else self.cfg['near_m'] - .25
            if p and self.dist(p, self.target) <= stop_range and ex.get('state') == 'running':
                self.nav.cancel(); self.transition('settling_object', '예상보다 가까움 · 정지합니다.'); return
            if ex.get('state') == 'succeeded': self.transition('settling_object', '접근 위치 도착 · 정지 확인 중'); return
            if (p and self.goal_target and now - self.last_retarget > self.cfg['retarget_period_s']
                    and math.hypot(self.target[0] - self.goal_target[0], self.target[1] - self.goal_target[1]) > self.cfg['retarget_shift_m']
                    and self.dist(p, self.target) > self.cfg['near_m']):
                self.goal_target = self.target; self.candidates = self.standoff_poses(p, self.target)
                self.next_standoff(running=True); self.log('[mission] object estimate moved: replanning standoff')
            return
        if phase in ('stopping_for_object', 'settling_object', 'facing_target'):
            if self.depth_stop:
                if not self.held_stopped(): return
                error = self.depth_stop_error
                distance = self.dist(p, self.target) if p and self.target else None
                if error or distance is None or distance > self.cfg['near_m']:
                    if not error:
                        error = ('정지 후 Depth 대상 거리를 확인할 수 없습니다.' if distance is None else
                                 f'Depth 대상까지 약 {distance:.2f}m 남긴 채 정지했습니다. 목표 정지 범위에 닿지 못했습니다.')
                    self.transition('depth_stop_failed', error, 'object', False)
                    return
                if not self.depth_fine_stop:
                    self.transition('depth_stopped', f'Depth 대상 앞 약 {distance:.2f}m에서 차체 정지를 확인했습니다.', 'object', False)
                    return
                if self.depth_anchor is None: self.depth_anchor = self.target
            if self.target is None or not p: self.select_next(p, '대상 위치를 잃음'); return
            if phase == 'facing_target' and (bh.get('state') == 'failed' or (self.depth_fine_stop and bh.get('state') == 'canceled')):
                if self.depth_fine_stop:
                    self.stop_depth('Depth 대상 방향으로 회전할 수 없습니다.'); return
                if not self.face_replanned and self.dist(p, self.target) > self.cfg['standoff_m'] - .3:
                    # spin refused (footprint would hit something): let the planner find a free standoff pose
                    self.face_replanned = True; self.candidates = self.standoff_poses(p, self.target); self.next_standoff(running=False)
                    self.transition('planning_approach', '제자리 회전 불가 · 다른 접근 위치를 계산합니다.'); return
                self.give_up('제자리 회전 실패: ' + str(bh.get('error'))); return
            if phase == 'facing_target' and bh.get('state') != 'succeeded': return
            if not self.held_stopped(): return
            bx, by = self.in_base(p, self.target); bearing = math.atan2(by, bx)
            if phase != 'facing_target' and abs(bearing) > math.radians(self.cfg['face_tol_deg']):
                self.nav.behavior('spin', bearing)
                self.transition('facing_target', f'물체 방향 {math.degrees(bearing):.1f}° · 제자리 회전합니다.'); return
            if self.camera is None:
                if self.depth_fine_stop: self.stop_depth('내려다보는 카메라 제어를 사용할 수 없습니다.')
                else: self.handoff(now, bx, by)
                return
            self.camera('look_down'); self.transition('lowering_camera', '정지 · 물체를 향함: 카메라를 내립니다.', 'fine')
            return
        if phase == 'lowering_camera':
            cam = self.camera_state()
            if cam == 'look_down':
                clear = getattr(self.nav, 'clear_local', None)
                if clear: clear()   # marks taken while the wrist moved must not block the short approach
                self.fine_rows = []; self.transition('fine_detect', '내린 카메라로 다시 탐지합니다 (물체 기준 접근).')
            elif cam == 'failed': self.give_up('카메라 내리기 실패')
            return
        if phase == 'raising_camera':
            cam = self.camera_state()
            if cam == 'drive': self.inputs_since = now; self.transition('relocalizing', f'{self.raise_why} · 저장 지도에서 위치를 다시 확인합니다.')
            elif cam == 'failed': self.blocked('카메라 올리기 실패 · 기본 자세 버튼으로 복귀하세요.')
            return
        if phase in ('relocalizing', 'waiting_localization'):
            # camera back up: relocalization resumes; drive only once the saved-map pose is verified again
            if p: self.inputs_since = now; self.select_next(p, self.raise_why); return
            self.inputs_since = now   # detections may be sparse while stopped; not a reason to block
            if phase == 'relocalizing' and now - self.phase_since > self.cfg['relocalize_timeout_s']:
                self.transition('waiting_localization', f'{self.raise_why} · 저장 지도 위치 확인 대기 중 (정지 유지, 확인되면 자동으로 이어감 · 종료 가능)')
            return
        if phase == 'fine_detect':
            elapsed = now - self.phase_since
            if elapsed < self.cfg['fine_settle_s']: return
            if not p or not self.target:
                if self.depth_fine_stop and elapsed >= 2 * self.cfg['fine_detect_s']:
                    self.stop_depth('미세 접근에 필요한 현재 위치를 확인하지 못했습니다.')
                return
            bx, by = self.in_base(p, self.target); bearing = math.atan2(by, bx)
            depth_stale = self.depth_fine_stop and now - self.target_seen > self.cfg['max_target_age_s']
            if len(self.fine_rows) < self.cfg['fine_min_rows'] or depth_stale:
                if elapsed < 2 * self.cfg['fine_detect_s']: return
                if self.depth_fine_stop:
                    self.stop_depth(self.depth_recheck_error or '같은 위치의 최신 Depth 관측이 부족합니다.'); return
                # not in the look-down view (slip, relocalization): use the drive-camera estimate to creep / turn, look again
                if self.search_count < self.cfg['search_attempts'] and bx > self.cfg['look_down_far_m']:
                    self.search_count += 1; self.nav.behavior('drive', bx - .95, self.cfg['fine_speed'])
                    self.transition('fine_drive', f'내린 카메라에 안 보임 · 추정 {bx:.2f}m 앞: {bx - .95:.2f}m 전진'); return
                if self.search_count < self.cfg['search_attempts'] and abs(bearing) > math.radians(self.cfg['face_tol_deg']):
                    self.search_count += 1; self.nav.behavior('spin', bearing)
                    self.transition('fine_align', f'내린 카메라에 안 보임 · 추정 방향 {math.degrees(bearing):.1f}°: 회전'); return
                self.give_up('내린 카메라에 물체가 보이지 않음'); return
            if self.depth_fine_stop and not self.is_stopped(): return
            rows = self.fine_rows[-10:]; self.target = (sum(x for x, _ in rows) / len(rows), sum(y for _, y in rows) / len(rows))
            bx, by = self.in_base(p, self.target); bearing = math.atan2(by, bx)
            self.state['fine'] = {'base_x': round(bx, 3), 'base_y': round(by, 3), 'bearing_deg': round(math.degrees(bearing), 1)}
            if bx < self.cfg['look_down_near_m']: self.give_up(f'물체가 {bx:.2f}m로 너무 가까움 (후진 불가)'); return
            max_attempts = 10 if self.depth_fine_stop else self.cfg['fine_attempts']
            if abs(bearing) > math.radians(self.cfg['align_tol_deg']):
                if self.fine_attempts >= max_attempts: self.give_up('미세 정렬이 수렴하지 않음'); return
                self.fine_attempts += 1; self.nav.behavior('spin', bearing)
                self.transition('fine_align', f'물체 x={bx:.3f} y={by:.3f}: {math.degrees(bearing):.1f}° 회전'); return
            rng = math.hypot(bx, by); err = rng - self.cfg['grasp_x_m']
            if err > self.cfg['grasp_tol_x_m']:
                if self.fine_attempts >= max_attempts: self.give_up('미세 접근이 수렴하지 않음'); return
                # far look-down estimates (image edge) are the least accurate: stop at an intermediate range, re-detect
                move = rng - self.cfg['fine_intermediate_m'] if rng > self.cfg['fine_intermediate_m'] + .15 else err - self.cfg['fine_aim_bias_m']
                if self.depth_fine_stop: move = min(move, .18)
                self.fine_attempts += 1; self.nav.behavior('drive', move, self.cfg['fine_speed'])
                self.transition('fine_drive', f'물체 {rng:.3f}m 앞: {move:.3f}m 전진 ({self.cfg["fine_speed"]}m/s)'); return
            if err < -self.cfg['grasp_tol_x_m']: self.give_up(f'물체가 {rng:.2f}m로 파지 범위보다 가까움 (후진 불가)'); return
            if self.depth_fine_stop:
                if self.held_stopped():
                    self.transition('depth_stopped', f'같은 Depth 대상의 정면 약 {rng:.2f}m에서 차체 정지를 확인했습니다.', 'object', False)
                return
            self.handoff(now, bx, by); return
        if phase in ('fine_align', 'fine_drive'):
            if self.depth_fine_stop:
                if bh.get('state') in ('failed', 'canceled'):
                    self.stop_depth(bh.get('error') or 'Depth 미세 접근 동작이 중단되었습니다.'); return
                if bh.get('state') in ('requesting', 'running') and now - self.target_seen > self.cfg['max_target_age_s']:
                    self.stop_depth(self.depth_recheck_error or '이동 중 같은 Depth 대상의 최신 위치를 잃었습니다.'); return
            if bh.get('state') == 'failed':   # e.g. collision ahead: look again and retry (counts as an attempt)
                if self.fine_attempts >= self.cfg['fine_attempts']: self.give_up(f'{phase} 동작 실패: {bh.get("error")}'); return
                if not self.held_stopped(): return
                self.fine_attempts += 1; self.fine_rows = []; self.transition('fine_detect', f'{phase} 동작 실패 ({bh.get("error")}) · 다시 탐지합니다.'); return
            if bh.get('state') == 'succeeded' and self.held_stopped(): self.fine_rows = []; self.transition('fine_detect', '이동 후 다시 탐지합니다.')
            return
        if phase == 'handoff_ready':
            if self.grasp_running:
                if self.grasp.busy(): return
                self.grasp_running = False; r = self.grasp.result()
                self.events.append({'t': now, 'grasp': {k: r.get(k) for k in ('run', 'mode', 'status', 'message')}})
                self.log(f"grasp {r.get('status')}: {r.get('message')}")
                self.finish_target(True); return
            if self.cfg['handoff_wait_s'] is not None and now - self.handoff_since >= self.cfg['handoff_wait_s'] and self.is_stopped():
                self.finish_target(True)
            return
