"""Grasp integration: snapshot format, override filter, mission hook (no GPU, no hardware)."""
import json, sys, time
from pathlib import Path
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NAV = ROOT.parent
CORE = NAV / 'grasp_skill/upstream/grasp_pipeline/src'


def test_snapshot_matches_upstream_import(tmp_path):
    import grasp_jobs
    depth = np.full((48, 64), 600, np.uint16); color = np.zeros((48, 64, 3), np.uint8); color[..., 2] = 255
    K = [[60., 0, 32.], [0, 60., 24.], [0, 0, 1]]
    meta = grasp_jobs.build_snapshot(tmp_path / 's.npz', color, depth, K, [0.] * 5, [0, 10, -20, 0, 30, 0], .065, True, 123.4)
    d = np.load(tmp_path / 's.npz', allow_pickle=False)
    assert d['rgb'][0, 0, 0] == 255 and d['depth_raw'].dtype == np.uint16
    m = json.loads(str(d['meta']))
    assert m['q_capture'][1] == pytest.approx(np.radians(10)) and m['gripper_m_capture'] == .065 and m['robot_stationary']
    assert m['T_color_depth'] == np.eye(4).tolist() and m['depth_intrinsics']['fx'] == 60.
    if not CORE.exists(): pytest.skip('grasp copy not present')
    sys.path.insert(0, str(CORE))
    try:
        from capstone_curobo.frames import import_snapshot
    except ImportError as exc:
        pytest.skip(f'upstream deps missing: {exc}')
    frame = import_snapshot(tmp_path / 's.npz')
    assert frame.depth_m[0, 0] == pytest.approx(.6)


def test_nonzero_distortion_rejected(tmp_path):
    import grasp_jobs
    with pytest.raises(ValueError):
        grasp_jobs.build_snapshot(tmp_path / 's.npz', np.zeros((4, 4, 3), np.uint8), np.zeros((4, 4), np.uint16),
                                  np.eye(3), [0.1, 0, 0, 0, 0], [0] * 6, .06, True, 0.)


def test_override_skips_only_calibration_reasons():
    if not CORE.exists(): pytest.skip('grasp copy not present')
    sys.path.insert(0, str(CORE))
    try:
        from capstone_curobo.execution import blocking_reasons
    except ImportError as exc:
        pytest.skip(f'upstream deps missing: {exc}')
    reasons = ['handeye_verified is not verified', 'requires a real calibrated base-frame observation',
               'gripper closing sweep has not been collision checked', 'observation is 400 s old; limit is 240 s (--max-age)',
               'capture-time stationary feedback missing', 'observation joint offsets differ from physical model']
    assert blocking_reasons(reasons) == reasons
    assert blocking_reasons(reasons, True) == reasons[3:]


class FakeGrasp:
    def __init__(self): self.started = []; self.running = True; self.stopped = False
    def enabled(self): return True
    def begin(self, label): self.started.append(label); return None
    def busy(self): return self.running
    def result(self): return {'run': 'r1', 'mode': 'plan', 'status': 'preview', 'message': 'ok'}
    def stop(self): self.stopped = True


def test_mission_waits_for_grasp_then_finishes():
    from missions.object_approach import ObjectMission
    class Nav:
        def snapshot(self): return {'pose': {'x': 0, 'y': 0, 'yaw': 0}}
        def cancel(self): pass
    g = FakeGrasp(); t = [0.]
    m = ObjectMission(Nav(), lambda: {'fresh': True, 'moving': False}, lambda: None, clock=lambda: t[0],
                      camera=lambda name: None, camera_state=lambda: 'look_down', grasp=g)
    m.state['active'] = True; m.target_label = 'bottle'; m.target = (1., 0.)
    m.handoff(0., .5, 0.)
    assert g.started == ['bottle'] and m.grasp_running and m.state['phase'] == 'handoff_ready'
    finished = []
    m.finish_target = lambda done: finished.append(done)
    m.is_stopped = lambda: True
    m.step_phase('handoff_ready', 10., None, {}, {}, {})
    assert finished == []                     # still grasping: no camera raise, no next target
    g.running = False
    m.step_phase('handoff_ready', 11., None, {}, {}, {})
    assert finished == [True] and not m.grasp_running and m.events[-1]['grasp']['status'] == 'preview'
