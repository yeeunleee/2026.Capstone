"""Bounded zero-output wait policy. Never changes sensor limits or pose validity."""
TRANSIENT={'odom stale','cloud stale','guard stale','hybrid stale','map transform stale','map transform unavailable','localization status stale','arm feedback unavailable'}
from collections import deque
class InputWait:
 def __init__(self):self.reset()
 def reset(self):self.started=None;self.recovered_since=None;self.reason=None;self.current_reason=None;self.transitions=deque(maxlen=32)
 @property
 def active(self):return self.started is not None
 def update(self,reason,now):
  if reason!=self.current_reason:
   self.transitions.append({'at_mono':now,'reason':reason});self.current_reason=reason
  if reason and reason not in TRANSIENT:return 'hard_stop'
  if reason:
   if not self.active:self.started=now
   self.reason=reason;self.recovered_since=None
   return 'timeout' if now-self.started>=2. else 'waiting'
  if not self.active:return 'ok'
  if now-self.started>=2.:return 'timeout'
  if self.recovered_since is None:self.recovered_since=now
  if now-self.recovered_since<.2:return 'stabilizing'
  self.reset();return 'recovered'
 def status(self,now):return {'active':self.active,'reason':self.reason,'elapsed_s':max(0.,now-self.started) if self.active else 0.,'limit_s':2.,'stable_s':.2,'current_reason':self.current_reason,'healthy_for_s':max(0.,now-self.recovered_since) if self.recovered_since is not None else 0.,'transitions':list(self.transitions)}
