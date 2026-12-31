"""Point-goal / object interruption coordinator over the existing Nav2 owner.

No velocity publisher. Detection3D is an observation, never an implicit grasp command.
The default commissioning configuration stops in object review until floor validation
and approach distance commissioning are connected.
"""
from point_speed import multiplier as speed_multiplier
import copy
import math
import threading
import time

ACTIVE_NAV = ('requesting', 'running', 'canceling')


def approach_pose(robot, target, distance):
    dx, dy = target['x']-robot['x'], target['y']-robot['y']
    length = math.hypot(dx, dy)
    if length <= distance+.05:
        return None
    return {'x': target['x']-distance*dx/length, 'y': target['y']-distance*dy/length,
            'yaw': math.atan2(dy, dx)}


class PointMission:
    def __init__(self, nav, base_state, interlock, publish_hint=lambda _: None,
                 config=None, clock=time.monotonic):
        self.nav, self.base_state, self.interlock = nav, base_state, interlock
        self.publish_hint, self.clock = publish_hint, clock
        self.config = {'confidence': .4, 'confirmations': 3, 'confirmation_span_s': .4,
                       'max_target_age_s': .75, 'target_radius_m': .18,
                       'target_min_range_m': .4, 'target_max_range_m': 3.,
                       'stopped_hold_s': 1., 'approach_enabled': False,
                       'approach_distance_m': .8, **(config or {})}
        if not .6 <= self.config['approach_distance_m'] <= 1.5:
            raise ValueError('접근 정지 거리는 0.6–1.5m 범위여야 합니다.')
        self.lock = threading.RLock()
        self.state = {'phase': 'idle', 'mode': 'idle', 'active': False,
                      'message': '지도에서 목적지를 선택해 시작하세요.', 'original_goal': None,
                      'target': None, 'auto_switch': True, 'speed_multiplier': 2., 'face_heading': False}
        self.candidate = None; self.target_seen = 0.; self.target_message = None
        self.floor_seen = 0.; self.ignored = []; self.still_since = None
        self.phase_since = clock(); self.started = 0.; self.session = None
        self.last_observation = None; self.approach_target = None; self.observation_seen = None

    def snapshot(self):
        with self.lock:
            return {**copy.deepcopy(self.state), 'candidate_count': (self.candidate or {}).get('count', 0),
                    'approach_enabled': self.config['approach_enabled'],
                    'approach_goal': copy.deepcopy(self.approach_target),
                    'approach_distance_m': self.config['approach_distance_m'],
                    'target_age_s': round(self.clock()-self.target_seen,2) if self.target_seen else None,
                    'target_fresh': bool(self.target_seen and self.clock()-self.target_seen <= self.config['max_target_age_s']),
                    'floor_validated': bool(self.floor_seen and self.clock()-self.floor_seen <= self.config['max_target_age_s']),
                    'resume_available': self.state['phase'] in ('object_review', 'object_lost', 'handoff_ready', 'blocked')
                        and self.state['original_goal'] is not None}

    def transition(self, phase, message, mode=None, active=True):
        self.state.update(phase=phase, message=message, active=active)
        if mode: self.state['mode'] = mode
        self.phase_since = self.clock(); self.still_since = None

    def start(self, goal, auto_switch=True):
        with self.lock:
            if type(auto_switch) is not bool: raise ValueError('자동 전환 설정 형식 오류')
            if self.state['active']: raise ValueError('현재 미션을 먼저 종료하세요.')
            reason = self.interlock()
            if reason: raise ValueError(reason)
            if auto_switch and (self.observation_seen is None or self.clock()-self.observation_seen>1.5):
                raise ValueError('지도 좌표의 최신 탐지 입력을 기다리고 있습니다.')
            status = self.nav.snapshot()
            if status.get('execution', {}).get('state') in ACTIVE_NAV or status.get('drive', {}).get('active_goal'):
                raise ValueError('다른 주행 작업이 진행 중입니다.')
            if not status.get('ready') or not status.get('drive_ready'):
                raise ValueError(status.get('reason') or status.get('drive', {}).get('reason') or '주행 준비가 필요합니다.')
            speed = speed_multiplier(goal.get('speed_multiplier',2))   # default 2x (0.2 m/s), 2026-11-27
            face = goal.get('face_heading', False)   # 2026-12-03: turn in place to goal yaw after arrival
            if type(face) is not bool: raise ValueError('방향 지정 형식 오류')
            goal = {k: float(goal[k]) for k in ('x', 'y', 'yaw')}
            if not all(math.isfinite(x) for x in goal.values()): raise ValueError('목표 좌표 오류')
            self.nav.plan(goal)
            self.started = self.clock(); self.session = getattr(self.nav, 'identity', None)
            self.candidate = None; self.target_seen = 0.; self.floor_seen = 0.; self.ignored = []
            self.last_observation = None; self.target_message = None; self.approach_target = None
            self.state.update(original_goal=goal, target=None, auto_switch=auto_switch, speed_multiplier=speed, face_heading=face)
            self.transition('planning_point', '목적지까지 경로를 계산하고 있습니다.', 'point')
            return self.snapshot()

    def cancel(self, message='미션 종료 · 정지 확인 중'):
        with self.lock:
            if not self.state['active']: return self.snapshot()
            self.nav.cancel()
            self.transition('canceling', message, 'idle')
            return self.snapshot()

    def resume(self):
        with self.lock:
            if not self.snapshot()['resume_available']: raise ValueError('계속할 목적지 이동이 없습니다.')
            reason = self.interlock()
            if reason: raise ValueError(reason)
            if not self.is_stopped(self.nav.snapshot()): raise ValueError('차체 정지 확인이 필요합니다.')
            if self.state['target']: self.ignored.append(copy.deepcopy(self.state['target']))
            self.nav.plan(self.state['original_goal'])
            self.candidate = None; self.state['target'] = None; self.target_seen = 0.; self.floor_seen = 0.
            self.transition('planning_point', '확인한 물체를 건너뛰고 원래 목적지로 이동합니다.', 'point')
            return self.snapshot()

    def observe(self, rows, stamp, age, validated_floor=False):
        """Rows: label, score, x/y/z, id, optional original Detection3D message."""
        with self.lock:
            now = self.clock()
            if not -.05 <= age <= self.config['max_target_age_s']: return
            if not validated_floor: self.observation_seen = now-max(0., age)
            if not self.state['active']: return
            if validated_floor:
                target = self.state['target']
                if target and any(self.matches(target, row) for row in rows): self.floor_seen = now-max(0., age)
                return
            if self.last_observation is not None and stamp <= self.last_observation: return
            self.last_observation = stamp
            rows = [row for row in rows if row['score'] >= self.config['confidence'] and
                    all(math.isfinite(row[k]) for k in ('x', 'y', 'z', 'score'))]
            target = self.state['target']
            if target:
                matching = [row for row in rows if self.matches(target, row)]
                if matching:
                    row = min(matching, key=lambda r: math.hypot(r['x']-target['x'], r['y']-target['y']))
                    self.target_seen = now-max(0., age)
                    self.target_message = row.get('message')
                return
            if self.state['phase'] != 'point_navigation' or not self.state['auto_switch']: return
            pose = self.nav.snapshot().get('pose')
            if not pose: return
            rows = [r for r in rows if self.config['target_min_range_m'] <= math.hypot(r['x']-pose['x'], r['y']-pose['y']) <= self.config['target_max_range_m']
                    and not any(self.matches(old, r, radius=.35) for old in self.ignored)]
            if not rows: self.candidate = None; return
            row = min(rows, key=lambda r: math.hypot(r['x']-pose['x'], r['y']-pose['y']))
            c = self.candidate
            if not c or now-c['last'] > .6 or not self.matches(c['row'], row):
                self.candidate = {'row': row, 'first': now, 'last': now, 'count': 1}
                return
            c.update(last=now, count=c['count']+1)
            if c['count'] < self.config['confirmations'] or now-c['first'] < self.config['confirmation_span_s']: return
            self.state['target'] = {k: v for k, v in row.items() if k != 'message'}
            self.target_seen = now-max(0., age); self.target_message = row.get('message')
            self.nav.cancel()
            self.transition('stopping_for_object', '물체 확인 · 목적지 주행을 취소하고 정지하고 있습니다.', 'object')

    def matches(self, a, b, radius=None):
        if a['label'] != b['label']: return False
        if a.get('id') and b.get('id') and a['id'] != b['id']: return False
        return math.dist((a['x'], a['y'], a['z']), (b['x'], b['y'], b['z'])) <= (radius or self.config['target_radius_m'])

    def is_stopped(self, status):
        base = self.base_state()
        return bool(base.get('fresh') and not base.get('moving') and not base.get('other_control') and
                    not status.get('drive', {}).get('active_goal') and status.get('execution', {}).get('state') not in ACTIVE_NAV)

    def held_stopped(self, status):
        if not self.is_stopped(status): self.still_since = None; return False
        if self.still_since is None: self.still_since = self.clock()
        return self.clock()-self.still_since >= self.config['stopped_hold_s']

    def blocked(self, reason):
        self.nav.cancel()
        self.transition('blocked', reason, active=False)

    def step(self):
        with self.lock:
            if not self.state['active']: return
            phase = self.state['phase']; now = self.clock(); status = self.nav.snapshot()
            if phase == 'canceling':
                if self.held_stopped(status): self.transition('stopped', '미션을 종료했고 차체 정지를 확인했습니다.', 'idle', False)
                elif now-self.phase_since > 8: self.transition('stop_unconfirmed', '차체 정지 피드백을 확인할 수 없습니다.', 'idle', False)
                return
            reason = self.interlock()
            if reason: self.blocked(reason); return
            if getattr(self.nav, 'identity', None) != self.session:
                self.blocked('주행 지도 또는 세션이 변경되어 미션을 중단했습니다.'); return
            if self.state['auto_switch'] and phase in ('planning_point', 'point_navigation') and (self.observation_seen is None or now-self.observation_seen>1.5):
                self.blocked('탐지 입력이 끊겨 미션을 정지했습니다.'); return
            if phase in ('planning_point', 'planning_approach'):
                preview = status.get('preview', {})
                if preview.get('state') == 'failed': self.blocked(preview.get('error', '경로 계산 실패')); return
                if now-self.phase_since > 20: self.blocked('경로 계산 응답 시간 초과'); return
                if preview.get('state') == 'ready':
                    if phase == 'planning_approach' and not self.target_is_fresh():
                        self.blocked('대상 관측이 끊겨 접근을 중단했습니다.'); return
                    try: self.nav.execute({'plan_id': preview['plan_id'], 'speed_multiplier': self.state['speed_multiplier'] if phase == 'planning_point' else 1.})
                    except (ValueError, RuntimeError) as exc: self.blocked(str(exc)); return
                    self.transition('point_navigation' if phase == 'planning_point' else 'object_approach',
                                    '목적지로 이동하며 물체를 탐지합니다.' if phase == 'planning_point' and self.state['auto_switch'] else
                                    '목적지로 이동합니다.' if phase == 'planning_point' else '검증한 물체의 접근 위치로 이동합니다.')
                return
            if phase in ('point_navigation', 'object_approach'):
                execution = status.get('execution', {})
                if phase == 'object_approach' and not self.target_is_fresh():
                    self.blocked('대상을 놓쳐 접근을 중단했습니다.'); return
                if execution.get('state') in ('failed', 'canceled'):
                    self.blocked(execution.get('error') or '주행이 중단됐습니다.'); return
                if now-self.phase_since > 600: self.blocked('미션 주행 시간 제한 초과'); return
                if execution.get('state') == 'succeeded':
                    self.transition('settling_point' if phase == 'point_navigation' else 'settling_object', '도착 후 차체 정지를 확인하고 있습니다.')
                return
            if phase == 'turning_point':
                b = status.get('behavior') or {}
                if b.get('state') == 'failed': self.blocked('도착했지만 지정 방향 회전이 중단됐습니다: ' + str(b.get('error') or '')); return
                if now-self.phase_since > 25: self.blocked('지정 방향 회전 시간 초과'); return
                if b.get('state') == 'succeeded' and self.held_stopped(status):
                    self.transition('point_reached', '지정한 목적지에 도착해 지정 방향을 바라봅니다.', 'point', False)
                return
            if phase in ('stopping_for_object', 'settling_point', 'settling_object'):
                if now-self.phase_since > 8: self.blocked('정지 확인 시간 초과'); return
                if not self.held_stopped(status): return
                if phase == 'settling_point':
                    turn = self.heading_turn(status)
                    if turn is None: self.transition('point_reached', '지정한 목적지에 도착했습니다.', 'point', False); return
                    try: self.nav.behavior('spin', turn)
                    except (ValueError, RuntimeError) as exc: self.blocked('도착했지만 지정 방향으로 회전하지 못했습니다: ' + str(exc)); return
                    self.transition('turning_point', f'도착 · 지정 방향으로 {math.degrees(turn):+.0f}° 회전합니다.'); return
                if not self.target_is_fresh(): self.transition('object_lost', '대상을 다시 확인하지 못했습니다. 원래 목적지 이동을 계속할 수 있습니다.', 'object'); return
                if phase == 'settling_object':
                    self.publish_hint(self.target_message)
                    self.transition('handoff_ready', '접근 완료 · 파지 팀의 자체 재탐지 연결을 기다립니다.', 'object'); return
                self.transition('object_review', '대상 모드로 전환했습니다. 바닥 검증과 접근 거리 설정을 기다립니다.', 'object')
                return
            if phase == 'object_review':
                if not self.target_is_fresh(): self.transition('object_lost', '대상 관측이 끊겼습니다. 차체는 정지 상태로 유지합니다.', 'object'); return
                floor_fresh = self.floor_seen and now-self.floor_seen <= self.config['max_target_age_s']
                if not self.config['approach_enabled'] or not floor_fresh: return
                pose = status.get('pose')
                if not pose: self.blocked('현재 위치 확인이 필요합니다.'); return
                target = approach_pose(pose, self.state['target'], self.config['approach_distance_m'])
                if target is None:
                    self.transition('settling_object', '접근 거리 안에 있습니다. 정지를 확인합니다.'); return
                try: self.nav.plan(target)
                except (ValueError, RuntimeError) as exc: self.blocked(str(exc)); return
                self.approach_target = target
                self.transition('planning_approach', '물체 앞 정지 위치까지 도달 가능한 경로를 확인합니다.')

    def heading_turn(self, status):
        """Relative in-place turn (rad) to the requested goal heading, or None (no heading requested / already within 8°)."""
        goal, pose = self.state.get('original_goal'), status.get('pose')
        if not self.state.get('face_heading') or not goal or not pose: return None
        d = goal['yaw'] - pose['yaw']; d = math.atan2(math.sin(d), math.cos(d))
        return d if abs(d) > math.radians(8) else None

    def target_is_fresh(self):
        return bool(self.target_seen and self.clock()-self.target_seen <= self.config['max_target_age_s'])
