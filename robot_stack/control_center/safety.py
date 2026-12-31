import math
import time

class ControlGate:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.owner = None
        self.deadline = 0
        self.last_command = 0
        self.velocity = (0., 0.)
        self.reason = '조종 잠김'

    def stop(self, reason='정지'):
        self.owner = None
        self.velocity = (0., 0.)
        self.reason = reason

    def arm(self, owner, healthy):
        if not healthy:
            raise ValueError('로봇 상태 또는 다른 제어 프로그램을 확인하세요.')
        if self.owner and self.clock() < self.deadline and self.owner != owner:
            raise ValueError('다른 사용자가 조종 중입니다.')
        self.owner = owner
        self.deadline = self.clock() + 10
        self.last_command = 0
        self.velocity = (0., 0.)
        self.reason = '조종 준비'

    def command(self, owner, linear, angular):
        now = self.clock()
        if owner != self.owner or now >= self.deadline:
            raise ValueError('먼저 조종을 활성화하세요.')
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (linear, angular)):
            raise ValueError('유효하지 않은 속도')
        if abs(linear) > .2 or abs(angular) > .4:
            raise ValueError('속도 제한 초과')
        self.velocity = (linear, angular)
        self.last_command = now
        self.deadline = now + 10
        self.reason = '조종 중' if linear or angular else '조종 준비'

    def tick(self, healthy):
        now = self.clock()
        if self.owner and (not healthy or now >= self.deadline):
            self.stop('상태 이상 / 조종 만료')
        if now - self.last_command > .35:
            self.velocity = (0., 0.)
        return self.velocity
