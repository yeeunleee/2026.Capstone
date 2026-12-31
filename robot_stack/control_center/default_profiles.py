"""Two navigation default poses for the wrist camera: the saved pose ('base') and the same pose with the camera tilted
CAMERA_UP_DEG higher ('camera_up', J5 - CAMERA_UP_DEG; J5 negative tilts the D435 up, cf. the 2026-11-13 "J5 -5 degrees,
camera tilt up" adjustment).

The operator chooses which one is THE default. The chosen pose is written to the default pose files every reader already
uses, so nothing else needs to know about profiles:
  control_center/default_pose.json      dashboard arm reference -> default return goal, object-mission 'drive' camera pose
  arm_default/config/default_pose.json  slam_stack/mount.py -> localization camera-pose check, SLAM guard, planners
The saved pose itself is kept in arm_default/config/default_pose.base.json, the choice in default_profile.json.
A default saved later from the dashboard ("현재 자세를 default로 저장") is picked up: it becomes the pose of the active
profile and the other one is derived from it.
"""
import copy, math, hashlib, json, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAV = ROOT.parent

sys.path.append(str(NAV.parent / 'grasp_pipeline/src'))
from capstone_curobo.returning import read_park_target

PARK_POSE = NAV.parent / 'piper_realsense/config/park_pose.json'
FILES = [ROOT / 'default_pose.json', NAV / 'arm_default/config/default_pose.json']   # [0] is the source of truth
BASE = NAV / 'arm_default/config/default_pose.base.json'
STATE = NAV / 'arm_default/config/default_profile.json'
LOCK = NAV / 'arm_default/sources.lock.json'   # the arm planner refuses a default_pose.json whose hash is not pinned here
LOCK_KEY = 'config/default_pose.json'
CAMERA_UP_DEG = 10.
J5 = 4
NAMES = ('base', 'camera_up')
LABELS = {'base': '저장된 자세', 'camera_up': f'카메라 +{CAMERA_UP_DEG:g}° 자세'}
_lock = threading.RLock()


def _read(path):
    return json.loads(path.read_text())


def _write(path, data):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(data, indent=2)); tmp.replace(path)


def _shift(q, name):
    q = [float(x) for x in q]
    if name == 'camera_up': q[J5] -= CAMERA_UP_DEG
    return q


def _same(a, b, tol=1e-6):
    return len(a) == len(b) == 6 and all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def active():
    try: name = _read(STATE).get('default')
    except (OSError, ValueError): name = 'base'
    return name if name in NAMES else 'base'


def base():
    """The saved pose. Created from the current default file on first use; re-derived if a new default was saved."""
    with _lock:
        current = _read(FILES[0]); name = active()
        try: saved = _read(BASE)
        except (OSError, ValueError): saved = None
        if saved is None or not _same(_shift(saved['joints_deg'], name), current['joints_deg']):
            saved = copy.deepcopy(current)
            if name == 'camera_up': saved['joints_deg'][J5] = float(saved['joints_deg'][J5]) + CAMERA_UP_DEG
            saved['name'] = 'default'
            _write(BASE, saved)
        return saved


def pose(name):
    if name not in NAMES: raise ValueError('기본 자세 종류 오류')
    p = copy.deepcopy(base()); p['joints_deg'] = _shift(p['joints_deg'], name)
    if name == 'camera_up':
        p['source'] = f"camera +{CAMERA_UP_DEG:g} deg: saved default with J5 -{CAMERA_UP_DEG:g} deg ({BASE.name}); not measured arrival"
        p['motion_executed'] = False
    p['profile'] = name
    return p


def set_active(name):
    """Make `name` the default everywhere (files only; the arm does not move). Returns the new default pose."""
    with _lock:
        p = pose(name); p['saved_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
        for f in FILES: _write(f, p)
        _write(STATE, {'default': name, 'camera_up_deg': CAMERA_UP_DEG, 'changed_at': p['saved_at']})
        relock(name)
        return p


def save_current(joints_deg):
    """Make the measured joints the default of the ACTIVE profile (files only; the arm does not move).
    With camera_up active the saved pose stores J5 + CAMERA_UP_DEG, so the camera_up default equals the measured joints."""
    q = [float(x) for x in joints_deg]
    if len(q) != 6 or not all(math.isfinite(x) for x in q): raise ValueError('관절값 6개가 필요합니다.')
    with _lock:
        name = active(); saved = copy.deepcopy(base())
        saved['joints_deg'] = q[:J5] + [q[J5] + (CAMERA_UP_DEG if name == 'camera_up' else 0.)] + q[J5 + 1:]
        saved.update(saved_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'), motion_executed=False,
                     source=f'operator: measured joint feedback saved as the {name} default (control_center/default_profiles.save_current)')
        _write(BASE, saved)
        p = copy.deepcopy(saved); p['joints_deg'] = _shift(saved['joints_deg'], name); p['profile'] = name
        if name == 'camera_up': p['source'] = f"camera +{CAMERA_UP_DEG:g} deg: saved default with J5 -{CAMERA_UP_DEG:g} deg ({BASE.name}); measured {p['saved_at']}"
        for f in FILES: _write(f, p)
        _write(STATE, {'default': name, 'camera_up_deg': CAMERA_UP_DEG, 'changed_at': p['saved_at']})
        relock(name)
        return p


def relock(name=None):
    """Pin the current arm_default/config/default_pose.json in the arm planner's source lock (what a manual relock
    does after a deliberate default change). The 2026-11-13 user_target_update entry is kept; this one is separate."""
    with _lock:
        lock = _read(LOCK); new = hashlib.sha256(FILES[1].read_bytes()).hexdigest()
        old = lock['bundle_sha256'].get(LOCK_KEY)
        copies = [c for c in lock.get('copied_sources', []) if Path(c.get('source', '')).resolve() == FILES[0].resolve()]
        for c in copies:          # the bundle copy's origin (control_center/default_pose.json) is pinned as well
            st = FILES[0].stat(); c.update(sha256=hashlib.sha256(FILES[0].read_bytes()).hexdigest(), mtime_ns=st.st_mtime_ns, size=st.st_size)
        stale = any(c != o for c, o in zip(copies, [c for c in _read(LOCK).get('copied_sources', []) if Path(c.get('source', '')).resolve() == FILES[0].resolve()]))
        if old == new and not stale: return False
        name = name or active()
        lock['bundle_sha256'][LOCK_KEY] = new
        lock['default_profile_update'] = {'at': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'profile': name, 'joint': J5 + 1,
                                          'delta_deg_from_saved': -CAMERA_UP_DEG if name == 'camera_up' else 0.,
                                          'saved_pose_file': 'config/' + BASE.name, 'previous_sha256': old,
                                          'motion_executed': False, 'by': 'control_center/default_profiles.py'}
        tmp = LOCK.with_suffix('.tmp'); tmp.write_text(json.dumps(lock, indent=2) + '\n'); tmp.replace(LOCK)
        return True


def park_joints_deg():
    """Read the saved PiPER observation pose used by the fixed-base sorter."""
    try:
        joints = read_park_target(PARK_POSE)['joints_rad']
    except (OSError, ValueError) as exc:
        raise ValueError(f'저장된 관측 자세를 읽을 수 없습니다 ({PARK_POSE}): {exc}') from exc
    return [math.degrees(joint) for joint in joints]


def snapshot():
    try:
        name = active()
        return {'active': name, 'label': LABELS[name], 'camera_up_deg': CAMERA_UP_DEG,
                'poses': {n: [round(x, 3) for x in pose(n)['joints_deg']] for n in NAMES}}
    except Exception as exc:
        return {'active': None, 'error': str(exc)[:200], 'camera_up_deg': CAMERA_UP_DEG}
