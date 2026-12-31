"""Read-only diagnostics. Never publishes motion or changes safety settings."""
import threading
import time
from collections import deque


def chassis_reason(drive):
    """2026-12-03: explain chassis-side blocks (remote-controller mode, CAN fault) instead of a generic or empty reason."""
    c = (drive or {}).get('chassis') or {}
    if not c: return ''
    if c.get('control_mode') == 3: return '차체가 리모컨 모드입니다(CAN 제어 아님). 리모컨 모드 스위치를 명령(CAN) 모드로 바꾸거나 리모컨을 끄세요.'
    if c.get('control_mode') != 1: return f"차체가 CAN 제어 모드가 아닙니다(control_mode={c.get('control_mode')})."
    if c.get('vehicle_state') or c.get('error_code'): return f"차체 오류 상태입니다(vehicle_state={c.get('vehicle_state')}, error_code={c.get('error_code')})."
    return ''

class SafetyDisplay:
    def __init__(self):
        self.lock = threading.RLock()
        self.events = deque(maxlen=60)
        self.requests = {}
        self.filtered = None
        self.filtered_seen = 0.
        self.last_reason = None
        self.last_auto_reason = None

    def event(self, source, message):
        with self.lock:
            if self.events and self.events[0]['source']==source and self.events[0]['message']==message:
                return
            self.events.appendleft(dict(time=time.time(),source=source,message=str(message)[:1200]))

    @staticmethod
    def stamp(m):
        return m.header.stamp.sec*10**9+m.header.stamp.nanosec

    def raw(self, m):
        with self.lock:
            self.requests[self.stamp(m)] = (m.twist.linear.x,m.twist.angular.z)
            while len(self.requests)>40: self.requests.pop(next(iter(self.requests)))

    def safe(self, m):
        with self.lock:
            requested=self.requests.get(self.stamp(m))
            if requested is None: return
            output=(m.twist.linear.x,m.twist.angular.z)
            limited=any(abs(a-b)>1e-5 for a,b in zip(requested,output))
            previous=self.filtered
            self.filtered=dict(requested=list(requested),output=list(output),limited=limited)
            self.filtered_seen=time.monotonic()
            if limited and (not previous or not previous['limited']):
                self.event('manual_collision_filter',f'수동 충돌 필터 감속/차단: 요청 v={requested[0]:.3f}, w={requested[1]:.3f} → 통과 v={output[0]:.3f}, w={output[1]:.3f}. 원인은 아래 Collision Monitor 로그 확인.')

    def ros_log(self, m):
        if 'collision_monitor' in m.name or 'drive_gate' in m.name:
            self.event(m.name,m.msg)

    def snapshot(self, drive, fresh):
        with self.lock:
            reason=('주행 상태 수신 끊김' if not fresh else
                    '전체 정지 잠금' if drive.get('operator_stopped') else
                    chassis_reason(drive) or drive.get('manual_reason') or ('자동 주행 작업 진행 중' if drive.get('active_goal') else '') or
                    ('수동 제어 연결 또는 팔 작업 상태 확인 필요' if not drive.get('manual_ready') and not drive.get('manual_active') else ''))
            if reason!=self.last_reason:
                self.event('manual_guard',reason or '수동 상태 검사 통과 · 장애물 통과 여부는 명령 시 별도 검사')
                self.last_reason=reason
            auto_reason=drive.get('reason') or (drive.get('latch') if drive.get('active_goal') else None) or (chassis_reason(drive) if fresh else None) or None
            if auto_reason!=self.last_auto_reason:
                self.event('automatic_guard',auto_reason or '자동 주행 상태 제한 해제')
                self.last_auto_reason=auto_reason
            recent=time.monotonic()-self.filtered_seen<.5
            return dict(reason=reason,filtered=self.filtered if recent else None,
                        automatic_reason=auto_reason,
                        events=list(self.events),fresh=fresh)
