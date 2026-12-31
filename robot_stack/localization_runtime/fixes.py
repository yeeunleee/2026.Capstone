"""Switchable localization fixes (2026-12-08 batch). Read once at node start from fixes.json next to this file.
Every flag off (or the file missing/unreadable) = the behaviour before this batch. Pure Python + numpy; no ROS/torch.

  log_extra            F0  extra fields in runs/queries-*.jsonl (camera deviation/mode, confirmation distances, flags)
  camera_mode_gate     F1a query only while /navigation/camera_mode says "drive" (the 12 deg angle check stays as a net)
  unknown_means_pause  F1a with no camera_mode message yet, pause instead of falling back to the angle check
  close_at_robot       F2  compare map->odom corrections at the robot's position instead of at the odom origin
  vpr_consistency      F6  extra map-keyframe slots only if their VPR score is close to the top-1 and they lie near the top-k
  verify_relax         F4  "off" | "prior" | "all": accept depth_inconsistent candidates by the relative-depth rule
  relax_global_after   F4b with verify_relax "prior": after this many global-mode queries in a row without an accepted
                           candidate, also apply the relaxed rule in global mode until something is accepted or a
                           prior-mode query runs (0 = never; added 2026-12-08 after a stationary robot facing a far
                           corridor stayed in "searching" for 8 min, all candidates depth_inconsistent at ~5 % scale)
"""
import json, math
from pathlib import Path
import numpy as np

DEFAULTS = {'log_extra': False, 'camera_mode_gate': False, 'unknown_means_pause': False, 'close_at_robot': False,
            'vpr_consistency': False, 'verify_relax': 'off', 'relax_global_after': 0}
PATH = Path(__file__).resolve().parent / 'fixes.json'


def load(path=PATH):
    """(flags, note). Unknown keys are ignored, wrong types fall back to the default for that key."""
    flags = dict(DEFAULTS)
    try:
        data = json.loads(Path(path).read_text())
    except FileNotFoundError:
        return flags, 'fixes.json 없음: 모든 수정 꺼짐'
    except Exception as exc:
        return flags, f'fixes.json 읽기 실패, 모든 수정 꺼짐: {str(exc)[:120]}'
    if not isinstance(data, dict):
        return flags, 'fixes.json 형식 오류, 모든 수정 꺼짐'
    for key, default in DEFAULTS.items():
        value = data.get(key, default)
        if key == 'verify_relax':
            flags[key] = value if value in ('off', 'prior', 'all') else 'off'
        elif key == 'relax_global_after':
            flags[key] = value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else default
        else:
            flags[key] = value if isinstance(value, bool) else default
    return flags, 'ok'


# ---------------------------------------------------------------- F4b escalate the relaxed rule to global mode
def relax_scope(scope, mode, global_misses, after):
    """Scope handed to verify_ext.verify for this query. Only "prior" can escalate; "off" and "all" are unchanged."""
    if scope == 'prior' and mode == 'global' and after > 0 and global_misses >= after:
        return 'all'
    return scope


def next_global_misses(global_misses, mode, accepted):
    """Consecutive global-mode queries without an accepted candidate; any acceptance or prior-mode query resets."""
    return global_misses + 1 if mode == 'global' and not accepted else 0


# ---------------------------------------------------------------- F1a camera mode
CAMERA_MODE_TOPIC = '/navigation/camera_mode'
STUCK_MODE_S = 30.     # mode says "not drive" but the camera has sat in the drive pose this long: distrust the mode
STUCK_ANGLE_DEG = 3.
MISSED_FLAG_DEG = 6.   # mode says "drive" but the camera is this far off: some arm path forgot to publish


def parse_mode(text):
    """{'mode', 'source', 'stamp'} from the camera_mode JSON string; None if unusable."""
    try:
        d = json.loads(text)
        mode = d.get('mode') if isinstance(d, dict) else None
        return {'mode': mode, 'source': str(d.get('source', '')), 'stamp': d.get('stamp')} if isinstance(mode, str) and mode else None
    except (ValueError, TypeError):
        return None


class CameraModeGate:
    """Decides, per query, whether the camera-mode flag pauses localization. The angle check in ros_node runs as before
    and is applied in addition (it is the safety net for arm paths that do not publish the mode)."""

    def __init__(self, enabled, unknown_means_pause):
        self.enabled, self.unknown_means_pause = enabled, unknown_means_pause
        self.mode = None; self.near_drive_since = None; self.warning = None

    def update(self, parsed):
        self.mode = parsed

    def pause(self, angle_deg, now):
        """(pause?, reason). angle_deg = current deviation from the drive pose, or None if unknown."""
        self.warning = None
        if not self.enabled:
            return False, None
        name = self.mode['mode'] if self.mode else None
        near = angle_deg is not None and angle_deg <= STUCK_ANGLE_DEG
        if name is not None and name != 'drive':
            self.near_drive_since = (now if self.near_drive_since is None else self.near_drive_since) if near else None
            if self.near_drive_since is not None and now - self.near_drive_since >= STUCK_MODE_S:
                self.warning = f'카메라 모드가 {name}인데 카메라가 {STUCK_MODE_S:.0f}초 넘게 주행 자세에 있어 모드를 무시합니다.'
                return False, None
            return True, f'카메라 모드 {name}'
        self.near_drive_since = None
        if name == 'drive':
            if angle_deg is not None and angle_deg > MISSED_FLAG_DEG:
                self.warning = f'카메라 모드는 drive인데 주행 자세에서 {angle_deg:.1f}° 벗어나 있습니다.'
            return False, None
        if self.unknown_means_pause:
            return True, '카메라 모드 메시지 없음'
        return False, None

    def snapshot(self):
        return {'mode': self.mode['mode'] if self.mode else None, 'source': self.mode['source'] if self.mode else None,
                'enabled': self.enabled, 'warning': self.warning}


# ---------------------------------------------------------------- F2 diagnostics (decision lives in contract.py)
def delta_planar(a, b, at=None):
    """(distance m, |yaw| deg) between two map->odom corrections, evaluated at the odom origin (at=None) or at the
    robot pose `at` (odom->base_link)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if at is not None:
        at = np.asarray(at, float); a, b = a @ at, b @ at
    d = np.linalg.inv(a) @ b
    return round(float(np.linalg.norm(d[:2, 3])), 3), round(abs(math.degrees(math.atan2(d[1, 0], d[0, 0]))), 2)


# ---------------------------------------------------------------- F6 VPR candidate consistency
SLOT_SCORE_GAP = .05
SLOT_NEAR_M = 5.


def map_slots(top, pool_sorted, scores, base_xy, n_base, k_map, consistency):
    """Extra map-keyframe slots after the VPR top list. consistency=False: the pre-batch rule (best k_map map keyframes
    not already chosen, whatever their score or position). consistency=True: only those whose score is within
    SLOT_SCORE_GAP of the best score among `top` and whose base lies within SLOT_NEAR_M of some `top` keyframe."""
    chosen = [int(i) for i in pool_sorted if i < n_base and int(i) not in top]
    if not consistency or not top:
        return chosen[:k_map]
    best = max(float(scores[i]) for i in top)
    anchor = np.asarray([base_xy[i] for i in top], float)
    keep = []
    for i in chosen:
        if float(scores[i]) < best - SLOT_SCORE_GAP:
            break                                   # pool is score-sorted: nothing further can pass
        if np.min(np.hypot(*(anchor - np.asarray(base_xy[i], float)).T)) <= SLOT_NEAR_M:
            keep.append(i)
        if len(keep) == k_map:
            break
    return keep
