"""Bounded recovery of a witnessed initial map-TF activation timeout. No goals/velocity."""
import json,time
from collections import deque

class Recovery:
    def __init__(self,send,record=None):
        self.send=send;self.record=record;self.session=None;self.events=deque(maxlen=30)
        self.phase='idle';self.attempts=0;self.failure='';self.future=None;self.stage=None
        self.stable=0.;self.next_try=0.;self.detected=0.
    def event(self,message):
        row=dict(time=time.time(),message=message);self.events.appendleft(row)
        if self.record:self.record(row)
    def reset_session(self,session):
        self.session=session;self.phase='idle';self.attempts=0;self.failure='';self.future=None
        self.stage=None;self.stable=0.;self.next_try=0.;self.detected=0.
    def witness(self,name,message):
        if 'global_costmap' in name and 'Failed to activate global_costmap because transform from base_link to map' in message:
            if self.phase in ('idle','ready'):
                self.phase='waiting';self.failure=message;self.detected=time.monotonic()
                self.event('초기 지도 TF 대기 시간 초과 감지: '+message)
    def start(self,stage,now):
        self.stage=stage;self.phase='resetting' if stage=='reset' else 'starting';self.deadline=now+90
        self.event('Nav2 초기화 중' if stage=='reset' else 'Nav2 서버 재활성화 중')
        try:self.future=self.send(stage)
        except Exception as e:self.fail(str(e),now)
    def fail(self,reason,now):
        self.failure=reason;self.future=None;self.stage=None;self.stable=0.;self.next_try=now+30
        self.phase='failed' if self.attempts>=3 else 'waiting';self.event('복구 실패: '+reason)
    def tick(self,session,active,allowed,now=None):
        now=time.monotonic() if now is None else now
        if session!=self.session:self.reset_session(session)
        if self.phase in ('idle','ready','failed'):return
        if not session:return
        if self.future:
            if not self.future.done():
                if now>self.deadline:self.fail('Nav2 lifecycle 응답 시간 초과 (90초). 이전 요청 완료 여부가 불명확해 자동 재시도를 중단합니다.',now);self.phase='failed'
                return
            try:ok=self.future.result().success
            except Exception as e:self.fail(str(e),now);return
            self.future=None
            if not ok:self.fail('Nav2 '+str(self.stage)+' 요청 거절 · 아래 원본 로그 확인',now);return
            if self.stage=='reset':
                if allowed:self.fail('초기화 후 재활성화 보류: '+allowed,now)
                else:self.start('startup',now)
                return
            self.stage=None;self.phase='verifying';self.deadline=now+10
        if self.phase=='verifying':
            if active:self.phase='ready';self.failure='';self.event('복구 완료 · 모든 Nav2 서버 active 확인. 목표는 자동 재실행하지 않습니다.')
            elif now>self.deadline:self.fail('재활성화 응답 후 서버 active 확인 실패',now)
            return
        if active:self.phase='ready';self.failure='';self.event('Nav2 서버 활성화 확인');return
        if allowed:self.wait_reason=allowed;self.stable=0.;return
        self.wait_reason='위치·센서·정지 상태 5초 연속 확인 중'
        if not self.stable:self.stable=now
        if now-self.stable<5 or now<self.next_try or now-self.detected<5:return
        self.attempts+=1;self.start('reset',now)
    def snapshot(self):
        return dict(phase=self.phase,attempts=self.attempts,max_attempts=3,failure=self.failure,
                    wait_reason=getattr(self,'wait_reason',''),events=list(self.events))
