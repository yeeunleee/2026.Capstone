"""missions/stationary_sort.py: interlocks, camera hand-over, command line of brain/fixed_base_sort.bash, result summary. No hardware."""
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from missions import stationary_sort
from detection_targets import DetectionTargets
from missions.stationary_sort import SortJobs, sam3_decision_markup, summarise


class Connections:
    def __init__(self, camera=True):
        self.selected = {'piper': True, 'scout': True, 'camera': camera}
        self.messages = {'camera': ''}; self.releasing = set(); self.calls = []

    def change(self, role, enabled):
        self.calls.append((role, enabled)); self.selected[role] = enabled
        self.messages[role] = '완전 해제됨' if not enabled else '연결됨'


class Camera:
    def __init__(self, pose='look_down'):
        self.pose = pose; self.error = None; self.moves = []
    def state(self): return self.pose
    def busy(self): return False
    def move(self, name): self.moves.append(name); self.pose = name
    def cancel(self): pass


class Proc:
    """Fake fixed_base_sort: writes the run folder line and sort.json, then exits."""
    def __init__(self, command, stdout=None, report=None, code=0, out=None, hang=False, **kw):
        self.command, self.kw, self.pid, self.hang, self.returncode = command, kw, 4242, hang, None
        self.code = code
        if out is not None:
            stdout.write(f'Run directory: {out}\n'.encode()); stdout.flush()
            if report is not None: (out / 'sort.json').write_text(json.dumps(report, ensure_ascii=False))
    def poll(self):
        if self.hang: return None
        self.returncode = self.code; return self.code


def make(tmp_path, *, camera=True, report=None, code=0, hang=False, pose='look_down', unit='inactive'):
    out = tmp_path / 'core-run'; out.mkdir()
    view = SimpleNamespace(stopped=False, owner=None, connections=Connections(camera), arm_camera=Camera(pose),
                           mission=SimpleNamespace(state={'active': False}), task={'busy': False},
                           returning=SimpleNamespace(active=False), physical=SimpleNamespace(busy=lambda: False),
                           grasp_busy=False, gripper=None, base_state=lambda: {'fresh': True, 'moving': False})
    script = tmp_path / 'fixed_base_sort.bash'; script.write_text('#')
    made = []
    def popen(command, **kw):
        p = Proc(command, report=report, code=code, out=out, hang=hang, **kw); made.append(p); return p
    jobs = SortJobs(view, root=tmp_path / 'runs', script=script, popen=popen, unit_state=lambda u: unit, sleep=lambda s: time.sleep(0),
                    output_root=tmp_path)
    return jobs, view, made


def finish(jobs):
    jobs.thread.join(10); assert not jobs.thread.is_alive()
    return jobs.snapshot()


REPORT = dict(status='completed', picked_count=2, remaining_objects=[], classification_calls=1, rounds=[{}, {}], inventory=[
    dict(id=0, status='completed', attempts=1, decision=dict(category='trash', reason='빈 캔', drop_bin='left')),
    dict(id=1, status='completed', attempts=1, decision=dict(category='lost_property', reason='키링', drop_bin='right'))])


def test_execute_runs_the_script_unchanged_and_hands_the_camera_over(tmp_path):
    jobs, view, made = make(tmp_path, report=REPORT)
    jobs.request({'mode': 'execute', 'confirmed': True, 'max_picks': 2, 'intent': '다 치워줘'}, source='brain')
    s = finish(jobs)
    assert made[0].command[1:] == [str(jobs.script), '--move', '--intent', '다 치워줘']
    assert made[0].kw['start_new_session'] is True
    assert view.connections.calls == [('camera', False), ('camera', True)]
    assert s['status'] == 'completed' and not s['busy'] and s['result']['picked_count'] == 2
    assert [o['basket'] for o in s['result']['objects']] == ['left', 'right']
    assert view.arm_camera.moves == ['drive']          # ready to drive again


@pytest.mark.parametrize('cancel', [False, True])
def test_sort_waits_for_startup_warmup_before_releasing_camera(tmp_path, cancel):
    jobs, view, made = make(tmp_path, report=REPORT)
    checked = threading.Event()
    ready = threading.Event()

    def warming():
        checked.set()
        return not ready.is_set()

    view.model_runtime = SimpleNamespace(busy=warming)
    jobs.request({'mode': 'plan'})
    assert checked.wait(2)
    assert not view.connections.calls and not made
    if cancel:
        jobs.stop()
    else:
        ready.set()
    result = finish(jobs)
    if cancel:
        assert result['status'] == 'cancelled'
        assert not view.connections.calls and not made
    else:
        assert result['status'] == 'completed'
        assert view.connections.calls == [('camera', False), ('camera', True)]


def test_sam3_frames_stay_visible_after_sort_and_dashboard_restart(tmp_path):
    first = dict(category='trash', reason='빈 캔')
    second = dict(category='lost_property', reason='키링')
    rechecked = dict(category='unknown', reason='다시 찍은 영상에서 <내용물>을 구분하기 어려움')
    rounds = [dict(observation=str(tmp_path / 'core-run/round-000/observation.json'), decisions={2: first, 1: second}),
              dict(observation=str(tmp_path / 'core-run/round-001/observation.json'), decisions={1: rechecked})]
    jobs, view, _ = make(tmp_path, report=dict(REPORT, rounds=rounds))
    for name, count in [('round-000', 2), ('round-001', 1)]:
        segmentation = tmp_path / 'core-run' / name / 'segmentation'
        segmentation.mkdir(parents=True)
        (segmentation / 'prompt-accepted.png').write_bytes(b'accepted')
        (segmentation / 'prompt-raw.png').write_bytes(b'raw')
        (segmentation / 'prompt-review.json').write_text(json.dumps({'accepted_count': count}))

    run = jobs.request({'mode': 'plan'})['run']
    preview = finish(jobs)['sam3']
    assert preview == {'run': run, 'frames': [
        {'observation': 'round-000', 'accepted_count': 2, 'decisions': [dict(rank=1, **first), dict(rank=2, **second)]},
        {'observation': 'round-001', 'accepted_count': 1, 'decisions': [dict(rank=1, **rechecked)]},
    ]}
    assert jobs.sam3_image(run, 'round-000', 'accepted') == b'accepted'
    with pytest.raises(FileNotFoundError):
        jobs.sam3_image(run, 'round-002', 'accepted')
    with pytest.raises(FileNotFoundError):
        jobs.sam3_image(run, 'round-000', 'prompt-review.json')

    restarted = SortJobs(view, root=jobs.root, output_root=tmp_path)
    assert restarted.snapshot()['sam3'] == preview
    assert restarted.sam3_image(run, 'round-000', 'raw') == b'raw'
    markup = sam3_decision_markup(restarted.snapshot()['sam3'])
    assert '#1 · 분류 보류' in markup and '&lt;내용물&gt;' in markup
    assert '#2 · 분실물' not in markup and '<내용물>' not in markup


def test_only_the_owner_can_start_sort_during_direct_mission(tmp_path):
    jobs, view, _ = make(tmp_path, report=REPORT)
    view.mission.state.update(active=True, phase='direct_drive')
    with pytest.raises(ValueError, match='수거 단계'):
        jobs.request({'mode': 'plan'}, mission_owned=True)
    view.mission.state['phase'] = 'direct_sorting'
    with pytest.raises(ValueError, match='미션'):
        jobs.request({'mode': 'plan'})
    jobs.request({'mode': 'plan'}, source='mission:depth', mission_owned=True)
    assert finish(jobs)['status'] == 'completed'


def test_plan_does_not_move_the_arm_afterwards(tmp_path):
    jobs, view, made = make(tmp_path, report=dict(REPORT, status='preview', picked_count=0))
    jobs.request({'mode': 'plan'})
    s = finish(jobs)
    assert '--no-move' in made[0].command and '--intent' not in made[0].command
    assert s['status'] == 'preview' and view.arm_camera.moves == []


class FakeDetectionTargets(DetectionTargets):
    def __init__(self, root, active=True, owned=True):
        self.active, self.owned = active, owned
        self.calls = []
        self.finished = threading.Event()
        self.frame_available = threading.Event()
        (root / 'config').mkdir(exist_ok=True, parents=True)
        (root / 'config/detection.yaml').write_text('model: test.pt\nclasses: [cup]\ninput_enabled: false\n')
        super().__init__(root, ready=lambda: self.active, enable=self.enable_input, fresh=self.frame_available.is_set)

    def monitor(self):
        pass

    def service(self):
        return ('active', self.owned) if self.active else ('inactive', False)

    def check(self, args, timeout=20):
        assert args[-2:] == ['stop', self.UNIT]
        self.calls.append('stop')
        self.active = False

    def start_service(self):
        self.calls.append('start')
        self.active = True

    def enable_input(self, enabled):
        self.calls.append(('input', enabled))

    def restore_after_sort(self, enabled):
        try:
            super().restore_after_sort(enabled)
        finally:
            self.finished.set()


def test_sort_unloads_owned_detector_before_capture_and_defers_reopening(tmp_path):
    jobs, view, made = make(tmp_path, report=dict(REPORT, status='preview'))
    targets = jobs.detection = FakeDetectionTargets(tmp_path / 'detector')
    view.detect_enabled = True
    view.clear_detection_observations = lambda: targets.calls.append('clear')
    original_popen = jobs.popen

    def popen(*args, **kwargs):
        assert targets.calls == ['stop', 'clear']
        assert targets.sort_restore_pending() and not targets.active
        return original_popen(*args, **kwargs)

    jobs.popen = popen
    jobs.request({'mode': 'plan'})
    assert finish(jobs)['status'] == 'preview'
    assert len(made) == 1 and targets.calls == ['stop', 'clear']

    # A new control-center instance can recover the pre-sort input preference.
    restored = FakeDetectionTargets(targets.root, active=False)
    with pytest.raises(ValueError, match='최신 탐지 입력'):
        restored.request_sort_restore(None)
    assert restored.sort_restore_pending() and not restored.finished.is_set()
    restored.frame_available.set()
    assert restored.finished.wait(3)
    assert restored.calls == ['start', ('input', True)]
    assert not restored.sort_restore_pending()
    assert restored.request_sort_restore(True) is None


def test_sort_leaves_unowned_detector_running_and_does_not_start_capture(tmp_path):
    jobs, view, made = make(tmp_path, report=dict(REPORT, status='preview'))
    targets = jobs.detection = FakeDetectionTargets(tmp_path / 'detector', owned=False)
    view.detect_enabled = True
    jobs.request({'mode': 'plan'})
    state = finish(jobs)
    assert state['status'] == 'failed' and '소유 상태' in state['error']
    assert targets.active and not targets.sort_restore_pending()
    assert not made and not view.connections.calls


def test_failed_detector_restore_keeps_recovery_pending_for_next_drive(tmp_path, monkeypatch):
    targets = FakeDetectionTargets(tmp_path / 'detector')
    assert targets.suspend_for_sort(False)

    def fail():
        raise RuntimeError('test start failure')

    original_start = targets.start_service
    monkeypatch.setattr(targets, 'start_service', fail)
    with pytest.raises(ValueError, match='최신 탐지 입력'):
        targets.request_sort_restore(False)
    assert targets.finished.wait(3)
    assert targets.sort_restore_pending()
    with pytest.raises(ValueError, match='test start failure'):
        targets.request_sort_restore(False)

    monkeypatch.setattr(targets, 'start_service', original_start)
    targets.finished.clear()
    with pytest.raises(ValueError, match='최신 탐지 입력'):
        targets.request_sort_restore(False)
    assert targets.finished.wait(3)
    assert targets.calls == ['stop', 'start', ('input', False)]
    assert not targets.sort_restore_pending()


def test_camera_left_alone_when_it_was_not_connected(tmp_path):
    jobs, view, made = make(tmp_path, camera=False, report=dict(REPORT, status='preview'))
    jobs.request({'mode': 'plan'}); finish(jobs)
    assert view.connections.calls == []


def test_camera_still_held_refuses_before_starting(tmp_path):
    jobs, view, made = make(tmp_path, report=REPORT, unit='active')
    jobs.request({'mode': 'plan'}); s = finish(jobs)
    assert s['status'] == 'failed' and not made and view.connections.calls[-1] == ('camera', True)


def test_failure_reports_script_error_and_reconnects_camera(tmp_path):
    jobs, view, made = make(tmp_path, report=dict(status='failed', error='Firmware joint6 dynamic limits are invalid', inventory=[]), code=2)
    jobs.request({'mode': 'execute', 'confirmed': True}); s = finish(jobs)
    assert s['status'] == 'failed' and 'joint6' in s['error']
    assert view.connections.calls[-1] == ('camera', True) and view.arm_camera.moves == []


def test_incomplete_keeps_per_object_result(tmp_path):
    report = dict(REPORT, status='incomplete', picked_count=1, remaining_objects=[1])
    report['inventory'][1] = dict(id=1, status='recheck_required', attempts=2, decision=dict(category='lost_property', reason='키링', drop_bin='right'))
    jobs, view, made = make(tmp_path, report=report, code=2)
    jobs.request({'mode': 'execute', 'confirmed': True}); s = finish(jobs)
    assert s['status'] == 'incomplete' and '1개 수거' in s['message'] and s['result']['remaining'] == 1
    assert view.arm_camera.moves == ['drive']


@pytest.mark.parametrize('change,text', [
    (lambda v: setattr(v, 'stopped', True), '정지 잠금'),
    (lambda v: v.connections.selected.update(piper=False), 'PiPER'),
    (lambda v: v.mission.state.update(active=True), '미션'),
    (lambda v: setattr(v, 'grasp_busy', True), '팔 작업'),
    (lambda v: setattr(v, 'base_state', lambda: {'moving': True}), '차체'),
    (lambda v: setattr(v, 'owner', 'sid'), '수동')])
def test_interlocks(tmp_path, change, text):
    jobs, view, made = make(tmp_path, report=REPORT); change(view)
    with pytest.raises(ValueError, match=text): jobs.request({'mode': 'plan'})
    assert not made and not jobs.busy()


def test_execute_needs_confirmation_and_valid_arguments(tmp_path):
    jobs, view, made = make(tmp_path, report=REPORT)
    with pytest.raises(ValueError, match='confirmed'): jobs.request({'mode': 'execute'})
    with pytest.raises(ValueError, match='모드'): jobs.request({'mode': 'go'})


def test_stop_interrupts_the_process_group(tmp_path, monkeypatch):
    jobs, view, made = make(tmp_path, hang=True)
    killed = []
    def killpg(pid, sig):
        killed.append((pid, sig)); made[0].hang = False; made[0].code = 130
    monkeypatch.setattr(stationary_sort.os, 'killpg', killpg, raising=False)
    jobs.request({'mode': 'execute', 'confirmed': True})
    deadline = time.time() + 5
    while not made and time.time() < deadline: time.sleep(.01)
    assert jobs.busy() and jobs.arm_busy()
    with pytest.raises(ValueError, match='진행 중'): jobs.request({'mode': 'plan'})
    jobs.stop(); s = finish(jobs)
    assert killed and killed[0][0] == 4242 and s['status'] == 'cancelled'
    assert view.connections.calls[-1] == ('camera', True) and view.arm_camera.moves == []


def test_camera_pose_request(tmp_path):
    jobs, view, made = make(tmp_path)
    assert jobs.camera_pose('drive') == {'ok': True, 'pose': 'drive', 'already': False} and view.arm_camera.moves == ['drive']
    assert jobs.camera_pose('drive')['already'] is True
    with pytest.raises(ValueError): jobs.camera_pose('up')
    view.stopped = True
    with pytest.raises(ValueError, match='정지 잠금'): jobs.camera_pose('look_down')


def test_summarise_drops_paths():
    s = summarise(dict(REPORT, output_dir='/x', inventory=[dict(REPORT['inventory'][0], binding={'scene': '/secret'})]))
    assert 'binding' not in s['objects'][0] and 'output_dir' not in s
