"""Session-bound localization status and planar transform math; no ROS imports."""
import math
import numpy as np

LEGACY = 'rtabmap'
CRICA = 'cricavpr_efficientloftr_opt_fp16'
BACKENDS = (LEGACY, CRICA)
LABELS = {LEGACY: '기존 RTAB-Map', CRICA: 'CricaVPR + EfficientLoFTR opt FP16'}

def checked_backend(value):
    if value not in BACKENDS:
        raise ValueError('지원하지 않는 위치 인식 방식')
    return value

def valid_status(data, session, now):
    try:
        age = now - float(data['stamp'])
        match_age = now - float(data['last_verified_stamp'])
        return (data['backend'] == CRICA and data['session'] == session and bool(session) and data.get('shadow') is False
                and data['verified'] is True and data['state'] == 'tracking'
                and math.isfinite(age) and -.1 <= age < 1.5
                and math.isfinite(match_age) and -.1 <= match_age < 30.)
    except (KeyError, TypeError, ValueError):
        return False

def retain_verified_status(data, session, now, previously_verified):
    """Preserve known pose through an input-status flicker; never certify a new pose.

TF, odometry, depth, arm, CAN and command freshness remain independently gated.
"""
    try:
        observed=float(data['last_verified_stamp']);age=now-float(data['stamp'])
        return (data['backend']==CRICA and data['session']==session and bool(session)
                and data.get('shadow') is False and data.get('pose_verified') is True
                and data.get('input_healthy') is False and data.get('state')=='waiting_for_fresh_input'
                and math.isfinite(age) and -.1<=age<1.5
                and previously_verified>0 and abs(observed-previously_verified)<1e-6
                and 0<=now-observed<30.)
    except (KeyError,TypeError,ValueError):return False

def planar(transform, max_height=.25, max_tilt_deg=15.):
    t = np.asarray(transform, dtype=float)
    if t.shape != (4, 4) or not np.isfinite(t).all():
        raise ValueError('invalid transform')
    tilt = math.acos(float(np.clip(t[2, 2], -1., 1.)))
    if abs(t[2, 3]) > max_height or tilt > math.radians(max_tilt_deg):
        raise ValueError('base height / tilt inconsistent with planar chassis')
    a = math.atan2(t[1, 0], t[0, 0]); c, s = math.cos(a), math.sin(a)
    return np.array([[c,-s,0,t[0,3]],[s,c,0,t[1,3]],[0,0,1,0],[0,0,0,1.]])

def correction(map_camera, odom_base, base_camera):
    map_base = planar(np.asarray(map_camera) @ np.linalg.inv(base_camera))
    return map_base @ np.linalg.inv(planar(odom_base))

def close(a, b, distance=.35, angle=math.radians(12.)):
    delta = np.linalg.inv(a) @ b
    return np.linalg.norm(delta[:2, 3]) <= distance and abs(math.atan2(delta[1,0], delta[0,0])) <= angle

def close_at(a, b, odom_base, distance=.35, angle=math.radians(12.)):
    """F2 (2026-12-08): compare two map->odom corrections where the robot is, not at the odom origin. At the origin a
    small yaw difference between corrections looks like a large translation once the robot is far from it, so correct
    matches were refused (3090 replay: verified share 50 -> 62 %, p90 error 65 -> 20 cm, no wrong confirmations)."""
    try: at = planar(odom_base)
    except ValueError: return close(a, b, distance, angle)
    return close(np.asarray(a) @ at, np.asarray(b) @ at, distance, angle)

class Confirmation:
    def __init__(self, close_at_robot=False): self.close_at_robot=close_at_robot; self.clear()
    def clear(self):
        self.transform=None; self.pending=None; self.last_stamp=0.; self.pending_stamp=0.; self.last_check=None; self.last_reason=None
    def near(self, a, b, odom_base, distance=.35, angle=math.radians(12.)):
        if self.close_at_robot and odom_base is not None: return close_at(a, b, odom_base, distance, angle)
        return close(a, b, distance, angle)
    def offer(self, transform, stamp, odom_base=None):
        # last_reason / last_check are diagnostics for the query log only; they never change the decision
        if stamp <= self.last_stamp: self.last_reason='old_stamp'; return False
        # >=30 s since the last match: re-confirm with two consistent matches, but KEEP the old transform until then
        # (it is what dead reckoning publishes; clearing it on the first new match stopped map->odom, 2026-12-03)
        stale = self.transform is not None and stamp-self.last_stamp >= 30.
        if self.transform is not None and not stale:
            self.last_check=('tracking', self.transform)
            if not self.near(self.transform, transform, odom_base, .75, math.radians(20.)): self.last_reason='tracking_far'; return False
            self.transform=transform; self.last_stamp=stamp; self.last_reason='tracking_ok'; return True
        self.last_check=('pending', self.pending) if self.pending is not None else None
        gap = stamp-self.pending_stamp if self.pending is not None else None
        if self.pending is not None and .15 <= gap <= 3. and self.near(self.pending, transform, odom_base):
            self.transform=transform; self.last_stamp=stamp; self.pending=None; self.last_reason='confirmed'; return True
        self.last_reason=('first' if gap is None else 'pending_too_soon' if gap < .15 else 'pending_expired' if gap > 3.
                          else 'pending_far') + ('_stale' if stale else '')
        if self.pending is None or stamp-self.pending_stamp >= .15:
            self.pending=transform; self.pending_stamp=stamp
        return False
