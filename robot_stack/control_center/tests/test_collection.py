"""Decision routing and mission lifecycle, without ROS, GPUs, HTTP or devices."""
import ast
import collections
import http.client
import json
import math
from pathlib import Path
import secrets
import sys
import threading
import time
from types import SimpleNamespace

import pytest

NAV = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(NAV / 'control_center'))
sys.path.insert(0, str(NAV / 'brain'))
from missions.target_collection import CollectionJobs, target_seed, WAIT_PHASES
from missions.object_approach import ObjectMission
from review_events import pending_review, review_prompt, REVIEW_PHASES


@pytest.fixture
def job(tmp_path):
    j = CollectionJobs(SimpleNamespace(stopped=False), tmp_path, clock=lambda: 100.)
    j.folder = tmp_path / 'request'; j.folder.mkdir()
    j.state = dict(busy=True, status='awaiting_decision', request_id='r1', observation_id='o1',
                   expires_monotonic=150., mode='plan', decision=None)
    j.started = []
    j._start = lambda fn: j.started.append(fn)
    return j


@pytest.mark.parametrize('category,side', [('trash','left'), ('lost_property','right')])
def test_decision_routes_once(job, category, side):
    result = job.resolve('r1', 'o1', category, 'visible state and user intent')
    assert result['decision']['drop_bin'] == side and result['status'] == 'collecting'
    job.resolve('r1', 'o1', category, 'visible state and user intent')
    assert len(job.started) == 1
    with pytest.raises(ValueError): job.resolve('r1', 'o1', 'unknown', 'changed')


def test_unknown_never_starts_grasp(job):
    assert job.resolve('r1','o1','unknown','ambiguous')['status'] == 'skipped'
    assert not job.started and not job.busy()


@pytest.mark.parametrize('request_id,observation', [('old','o1'), ('r1','old')])
def test_wrong_target_or_exposure_rejected(job, request_id, observation):
    with pytest.raises(ValueError): job.resolve(request_id, observation, 'trash', 'discarded')
    assert not job.started


def test_expiry_cancel_and_invalid_category(job):
    for category in ('left', 'bottle', [], None):
        with pytest.raises(ValueError): job.resolve('r1','o1',category,'reason')
    job.state['expires_monotonic'] = 99
    with pytest.raises(ValueError): job.resolve('r1','o1','trash','reason')
    job.state['expires_monotonic'] = 150
    job.stop()
    with pytest.raises(ValueError): job.resolve('r1','o1','trash','reason')
    assert not job.started


def test_seed_requires_same_id_and_exposure():
    target = dict(label='bottle', x=1., y=0.)
    mapped = [dict(id='a', label='bottle', x=1., y=0., stamp=123.)]
    camera = [dict(id='b', stamp=123., uv=dict(u=.3,v=.4)), dict(id='a',stamp=122.,uv=dict(u=.6,v=.7))]
    with pytest.raises(ValueError): target_seed(target, mapped, camera)
    camera[1]['stamp'] = 123.
    assert target_seed(target, mapped, camera) == [.6,.7]
    camera.append(camera[1])
    with pytest.raises(ValueError): target_seed(target, mapped, camera)


def test_seed_handles_detector_without_tracking_id_but_rejects_ambiguous_neighbors():
    target=dict(label='object',x=1.,y=0.)
    mapped=[dict(id='',uid='123.000000000:0',label='object',x=1.,y=0.,stamp=123.)]
    camera=[dict(id='',uid='123.000000000:0',stamp=123.,uv=dict(u=.3,v=.4))]
    assert target_seed(target,mapped,camera)==[.3,.4]
    mapped.append(dict(mapped[0],x=1.01,uid='123.000000000:1'))
    with pytest.raises(ValueError,match='인접'): target_seed(target,mapped,camera)


class FakeCollection:
    def __init__(self):
        self.data = dict(status='preparing', busy=True, request_id='r', target={}, expires_monotonic=200.)
        self.stopped = False; self.begun = []
    def begin(self, target): self.begun.append(target)
    def snapshot(self): return dict(self.data)
    def stop(self): self.stopped = True
    def busy(self): return self.data['busy']


@pytest.fixture
def mission():
    nav = SimpleNamespace(snapshot=lambda: {'pose': dict(x=0.,y=0.,yaw=0.)}, cancel=lambda:None)
    collection = FakeCollection()
    m = ObjectMission(nav, lambda: {'fresh':True,'moving':False}, lambda:None,
                      camera=lambda _:None, camera_state=lambda:'look_down', clock=lambda:100., collection=collection)
    m.state.update(active=True, original_goal=dict(x=5.,y=0.,yaw=0.))
    m.target=(1.,0.); m.target_label='unseen object'; m.target_tid='track1'
    m.finished=[]; m.finish_target=lambda done,why=None:m.finished.append(done)
    return m, collection


def advance(m):
    m.step_phase(m.state['phase'], 100., None, {}, {}, {})


def test_arrival_waits_for_brain_without_starting_grasp(mission):
    m,c=mission
    m.handoff(100.,.5,0.)
    assert m.state['phase']=='preparing_review' and not m.grasp_running
    assert c.begun[0]['id']=='track1' and not m.snapshot()['resume_available']
    c.data['status']='awaiting_decision'
    advance(m)
    assert m.state['phase']=='awaiting_decision'
    with pytest.raises(ValueError): m.resume()
    for _ in range(10): advance(m)
    assert not m.finished


@pytest.mark.parametrize('status,expected', [('skipped',False), ('completed',True)])
def test_mission_finishes_only_on_explicit_outcome(mission, status, expected):
    m,c=mission; m.handoff(100.,.5,0.)
    c.data.update(status=status, busy=False)
    advance(m)
    assert m.finished==[expected]


def test_preview_and_failure_are_not_collection_success(mission):
    m,c=mission; m.handoff(100.,.5,0.)
    c.data.update(status='preview',busy=False)
    advance(m)
    assert m.state['phase']=='collection_preview' and not m.finished
    c.data.update(status='failed',message='plan failed')   # plan mode, nothing moved: skip the object
    advance(m)
    assert m.finished==[False]


def test_physical_carry_failure_still_blocks(mission):
    m,c=mission; m.handoff(100.,.5,0.)
    c.data.update(status='failed',busy=False,mode='execute',decision=dict(category='trash'),message='drop did not confirm')
    advance(m)
    assert m.state['phase']=='blocked' and not m.state['active'] and not m.finished


@pytest.mark.parametrize('mode,decision', [('execute',None), ('execute',dict(category='unknown')), ('plan',dict(category='trash'))])
def test_failure_without_carry_skips(mission, mode, decision):
    m,c=mission; m.handoff(100.,.5,0.)
    c.data.update(status='failed',busy=False,mode=mode,decision=decision,message='SAM3 failed')
    advance(m)
    assert m.finished==[False] and m.state['phase']!='blocked'


def test_begin_error_skips_object(mission):
    m,c=mission
    def refuse(target): raise ValueError('camera busy')
    c.begin=refuse; skipped=[]; m.give_up=lambda why:skipped.append(why)
    m.handoff(100.,.5,0.)
    assert skipped and 'camera busy' in skipped[0] and m.state['phase']!='blocked'


def test_cancel_and_expiry_invalidate_pending_decision(mission):
    m,c=mission; m.handoff(100.,.5,0.)
    c.data.update(status='awaiting_decision',expires_monotonic=99.)
    advance(m)
    assert c.stopped and m.finished==[False]   # brain timeout: skip this object, keep the mission


def test_motion_feedback_loss_stops_review(mission):
    m,c=mission; m.handoff(100.,.5,0.)
    m.is_stopped=lambda:False
    advance(m)
    assert c.stopped and m.state['phase']=='blocked'


def test_real_collection_requires_confirmed_drop(job):
    job._worker=lambda _:None
    job.state.update(status='collecting', mode='execute')
    (job.folder/'result.json').write_text(json.dumps(dict(status='completed',drop=dict(target_reached=True,gripper_opened=False))))
    with pytest.raises(ValueError): job._collect()
    (job.folder/'result.json').write_text(json.dumps(dict(status='completed',drop=dict(target_reached=True,gripper_opened=True))))
    job._collect()
    assert job.state['status']=='completed' and not job.busy()


def test_failed_physical_carry_uses_existing_stop_lock(job):
    calls=[]
    job.view.stop_all=lambda:calls.append('stop')
    job.state.update(status='collecting',mode='execute')
    def fail(): raise ValueError('carry interrupted')
    job._guard(fail)
    assert calls==['stop'] and job.state['status']=='failed'


def hub_without_services():
    # Load the real Hub class without importing credentials or starting its
    # service threads. All tested queue/dispatch code is the production method.
    tree=ast.parse((NAV/'brain/hub.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Hub')
    ns=dict(collections=collections,secrets=secrets,time=time,pending_review=pending_review,review_prompt=review_prompt,
            http=http)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'hub.py','exec'),ns)
    h=ns['Hub'].__new__(ns['Hub'])
    h.cv=threading.Condition();h.brain_q=collections.deque();h.brain_job=None
    h.pending_review_id=h.dispatched_review_id=None
    h.online=lambda cap:['fake-agent'];h.turn=lambda *a,**k:None;h.event=lambda *a,**k:None
    return h


def test_hub_wakes_once_only_when_idle_and_discards_stale_requests():
    h=hub_without_services()
    m=dict(active=True,phase='awaiting_decision',review=dict(request_id='r1',status='awaiting_decision'))
    h.brain_job={'id':'user-turn'};h.queue_review(m)
    assert not h.brain_q
    h.brain_job=None;h.queue_review(m);h.queue_review(m)
    assert len(h.brain_q)==1 and h.brain_q[0]['source']=='object-review'
    h.queue_review(dict(active=False))
    assert not h.brain_q


def test_hub_prioritizes_human_and_never_dispatches_after_stop():
    h=hub_without_services()
    m=dict(active=True,phase='awaiting_decision',review=dict(request_id='r1',status='awaiting_decision'))
    h.brain_q.append(dict(id='human',source='web'));h.queue_review(m)
    assert len(h.brain_q)==1 and h.brain_q[0]['id']=='human'
    h.brain_q.clear();h.queue_review(m,stopped=True)
    assert not h.brain_q
    assert REVIEW_PHASES==WAIT_PHASES


@pytest.mark.parametrize('controller_available', [True, False])
def test_new_chat_resets_mission_retry_before_dispatch(controller_available):
    hub = hub_without_services()
    hub.settings = {'model': 'test-model'}
    hub.reset_session = True
    hub.brain_q.append(dict(id='new-chat', text='437로 가', source='chat'))
    calls = []

    def forget_retry():
        calls.append('forget_retry')
        if not controller_available:
            raise OSError('controller unavailable')

    def dispatch(item, capability):
        calls.append((item['reset_session'], capability))
        raise StopIteration

    def event(kind, *args, **kwargs):
        if kind == 'error':
            calls.append('error')
            raise StopIteration

    hub.cc = SimpleNamespace(forget_mission_retry=forget_retry)
    hub.push, hub.event = dispatch, event
    with pytest.raises(StopIteration):
        hub.dispatcher()

    assert calls == ['forget_retry', (True, 'brain') if controller_available else 'error']
    assert hub.reset_session is not controller_available


def test_relocalization_waits_instead_of_ending():
    nav = SimpleNamespace(snapshot=lambda: {'pose': None}, cancel=lambda: None)
    t = [100.]
    m = ObjectMission(nav, lambda: {'fresh':True,'moving':False}, lambda: None, camera=lambda _: None,
                      camera_state=lambda: 'drive', clock=lambda: t[0])
    m.state.update(active=True, original_goal=dict(x=5.,y=0.,yaw=0.)); m.raise_why='대상 처리 완료'
    m.transition('relocalizing', 'x')
    t[0] = 140.; m.step_phase('relocalizing', t[0], None, {}, {}, {})
    assert m.state['phase'] == 'waiting_localization' and m.state['active']
    t[0] = 1000.; m.step_phase('waiting_localization', t[0], None, {}, {}, {})
    assert m.state['phase'] == 'waiting_localization' and m.state['active']
    picked = []; m.select_next = lambda p, why: picked.append((p, why))
    m.step_phase('waiting_localization', t[0], dict(x=1.,y=2.,yaw=0.), {}, {}, {})
    assert picked and picked[0][1] == '대상 처리 완료'


@pytest.fixture
def depth_mission():
    now = [100.]
    nav = SimpleNamespace()
    status = dict(pose=dict(x=0., y=0., yaw=0.), ready=True, drive_ready=True, preview={}, execution={})
    nav.snapshot = lambda: status
    calls = []
    nav.plan = lambda goal, **kwargs: calls.append(('plan', goal))
    nav.execute = lambda goal: calls.append(('execute', goal))
    nav.retarget = lambda goal: calls.append(('retarget', goal))
    nav.cancel = lambda: calls.append(('cancel', None))
    base = dict(fresh=True, moving=False)
    collection = FakeCollection()
    m = ObjectMission(nav, lambda: base, lambda: None, config={'depth_stop': True},
                      camera=lambda pose: calls.append(('camera', pose)), clock=lambda: now[0], collection=collection)
    m.observe([], (100, 0), 0., validated_floor=True)
    m.start(dict(x=5., y=0., yaw=0.))
    status['preview'] = dict(state='ready', plan_id='route')
    m.step()
    status['execution'] = dict(state='running')
    return m, status, base, now, calls, collection


def feed_object(m, now, x, *, depth):
    for _ in range(5):
        now[0] += .25
        m.observe([dict(label='Depth 물체' if depth else 'bottle', score=1., x=x, y=0., z=.06)],
                  (int(now[0]), int((now[0] % 1) * 1e9)), 0., validated_floor=depth)


def test_depth_gap_stops_and_replans_after_two_new_observations(depth_mission):
    m, status, base, now, calls, _ = depth_mission
    m.depth_input_reason = lambda: 'Depth 촬영 시각의 지도 좌표 변환 대기'
    now[0] += 3.1
    m.step()
    assert m.state['phase'] == 'waiting_depth_input' and m.state['active']
    assert calls[-1][0] == 'cancel' and '지도 좌표 변환 대기' in m.state['message']

    status['execution'] = {'state': 'canceled'}
    base['moving'] = True
    now[0] += .1
    m.observe([], (103, 200000000), 0., validated_floor=True)
    m.step()
    base['moving'] = False
    m.step()
    now[0] += 1.1
    m.observe([], (104, 300000000), 0., validated_floor=True)
    m.step()
    assert calls[-1][0] == 'cancel'

    now[0] += .25
    m.observe([], (104, 550000000), 0., validated_floor=True)
    m.step()
    assert calls[-1] == ('plan', {'x': 5., 'y': 0., 'yaw': 0.})
    assert m.state['phase'] == 'planning_point'


def test_depth_gap_expires_while_stopped_and_reports_reason(depth_mission):
    m, status, _, now, calls, _ = depth_mission
    m.depth_input_reason = lambda: 'Depth 바닥 평면 검증 실패'
    now[0] += 3.1
    m.step()
    status['execution'] = {'state': 'canceled'}
    now[0] += 10.1
    m.step()
    assert m.state['phase'] == 'blocked' and not m.state['active']
    assert '바닥 평면 검증 실패' in m.state['message']
    assert [call[0] for call in calls].count('plan') == 1


def test_depth_observation_expires_while_waiting_for_mission_lock(depth_mission):
    m, _, _, now, _, _ = depth_mission
    now[0] += .6
    seen = m.observation_seen
    assert m.observe([], (100, 1), .2, validated_floor=True, queued_at=100.) is False
    assert m.observation_seen == seen


def test_idle_depth_input_does_not_engage_mission(depth_mission):
    mission, status, _, now, calls, collection = depth_mission
    motion_commands = list(calls)
    mission.state.update(active=False, phase='idle')
    status['execution'] = {'state': 'idle'}
    status['pose'] = None
    feed_object(mission, now, 1.8, depth=True)
    assert mission.observation_count == 1
    assert mission.target is None and not mission.tracker.tracks
    assert calls == motion_commands and not collection.begun


def test_depth_target_takes_over_navigation_and_stops_without_handoff(depth_mission):
    m, status, base, now, calls, collection = depth_mission
    feed_object(m, now, 1.8, depth=False)
    assert m.state['phase'] == 'point_navigation' and m.state['target'] is None
    feed_object(m, now, 1.8, depth=True)
    assert m.state['phase'] == 'planning_approach'
    assert calls[-1][0] == 'plan' and calls[-1][1]['x'] == pytest.approx(1.05)
    status['preview'] = dict(state='ready', plan_id='approach')
    m.step()
    assert m.state['phase'] == 'object_approach' and calls[-1][0] == 'retarget'
    status['pose']['x'] = .78
    m.step()
    assert m.state['phase'] == 'settling_object' and calls[-1][0] == 'cancel'
    status['execution'] = dict(state='canceled')
    base['moving'] = True
    m.step()
    assert m.state['active']
    base['moving'] = False
    m.step()
    now[0] += 1.01
    m.step()
    assert m.state['phase'] == 'depth_stopped' and not m.state['active']
    assert '1.02m' in m.state['message'] and not m.snapshot()['resume_available']
    assert not collection.begun and not any(call[0] == 'camera' for call in calls)


def test_depth_target_already_close_stops_in_place(depth_mission):
    m, status, _, now, calls, collection = depth_mission
    feed_object(m, now, 1.2, depth=True)
    assert m.state['phase'] == 'stopping_for_object' and calls[-1][0] == 'cancel'
    status['execution'] = dict(state='canceled')
    m.step()
    now[0] += 1.01
    m.step()
    assert m.state['phase'] == 'depth_stopped' and not collection.begun
    assert [call[0] for call in calls] == ['plan', 'execute', 'cancel']


def test_depth_target_loss_stops_and_never_resumes_the_destination(depth_mission):
    m, status, _, now, calls, collection = depth_mission
    feed_object(m, now, 1.8, depth=True)
    m.step()
    assert m.state['phase'] == 'object_approach'
    now[0] += 1.6
    m.step()
    assert m.state['phase'] == 'settling_object' and calls[-1][0] == 'cancel'
    status['execution'] = dict(state='canceled')
    m.step()
    now[0] += 1.01
    m.step()
    assert m.state['phase'] == 'depth_stop_failed' and not m.state['active']
    assert not m.snapshot()['resume_available'] and not collection.begun


@pytest.fixture
def depth_fine_mission(depth_mission):
    m, status, base, now, calls, collection = depth_mission
    m.depth_fine_stop = True
    camera = ['drive']
    m.camera_state = lambda: camera[0]

    def behavior(kind, value, speed=.08):
        calls.append((kind, value, speed)); status['behavior'] = dict(state='requesting')

    m.nav.behavior = behavior
    feed_object(m, now, 1.20, depth=True)
    status['execution'] = dict(state='canceled')
    m.step(); now[0] += 1.01; m.step()
    assert m.state['phase'] == 'lowering_camera' and calls[-1] == ('camera', 'look_down')
    camera[0] = 'look_down'
    m.step()
    assert m.state['phase'] == 'fine_detect' and m.snapshot()['stop_distance_m'] == .5
    return m, status, base, now, calls, collection


def recheck(m, now, points, count=3):
    for _ in range(count):
        now[0] += .25
        rows = [dict(label='Depth 물체', x=x, y=y, z=.06, score=1.) for x, y in points]
        m.observe(rows, (int(now[0]), int((now[0] % 1) * 1e9)), 0., validated_floor=True)


def test_depth_rechecks_same_object_between_short_steps_and_stops_without_grasp(depth_fine_mission):
    m, status, _, now, calls, collection = depth_fine_mission
    for _ in range(4):
        now[0] += .80
        recheck(m, now, [(1.2, 0.), (1.45, .10)], count=2)
        m.step()
        assert m.state['phase'] == 'fine_detect'
        recheck(m, now, [(1.2, 0.)], count=1)
        m.step()
        assert m.state['phase'] == 'fine_drive'
        kind, distance, speed = calls[-1]
        assert kind == 'drive' and 0 < distance <= .18 and speed == .08
        status['pose']['x'] += distance
        status['behavior'] = dict(state='succeeded')
        m.step(); now[0] += 1.01; m.step()
        assert m.state['phase'] == 'fine_detect' and not m.fine_rows
    now[0] += .80
    recheck(m, now, [(1.2, 0.)])
    m.step()
    recheck(m, now, [(1.2, 0.)], count=5)
    m.step()
    assert m.state['phase'] == 'depth_stopped' and not m.state['active']
    assert m.state['fine']['base_x'] == pytest.approx(.515) and not collection.begun


def test_ambiguous_depth_targets_never_start_near_motion(depth_fine_mission):
    m, _, _, now, calls, collection = depth_fine_mission
    now[0] += .80
    recheck(m, now, [(1.2, -.04), (1.2, .04)])
    now[0] += 6.0
    m.step()
    assert m.state['phase'] == 'settling_object' and calls[-1][0] == 'cancel'
    m.step(); now[0] += 1.01; m.step()
    assert m.state['phase'] == 'depth_stop_failed' and '구분할 수' in m.state['message']
    assert not any(call[0] in ('drive', 'spin') for call in calls) and not collection.begun


def test_lost_depth_target_cancels_active_near_drive(depth_fine_mission):
    m, status, _, now, calls, collection = depth_fine_mission
    now[0] += .80; recheck(m, now, [(1.2, 0.)]); m.step()
    assert m.state['phase'] == 'fine_drive'
    status['behavior'] = dict(state='running')
    recheck(m, now, [], count=4); m.step()
    assert m.state['phase'] == 'settling_object' and calls[-1][0] == 'cancel'
    status['behavior'] = dict(state='canceled')
    m.step(); now[0] += 1.01; m.step()
    assert m.state['phase'] == 'depth_stop_failed' and not collection.begun
    assert not m.snapshot()['resume_available']


def test_cancel_dispatches_to_active_camera_worker(depth_fine_mission):
    m, _, _, now, calls, collection = depth_fine_mission
    m.camera_state = lambda: 'moving'
    m.stop_camera = lambda: calls.append(('camera_cancel', None))
    m.cancel()
    assert calls[-2:] == [('camera_cancel', None), ('cancel', None)]
    m.step(); now[0] += 1.01; m.step()
    assert m.state['phase'] == 'canceling' and not collection.begun
    m.camera_state = lambda: 'drive'; m.step()
    assert m.state['phase'] == 'stopped'

@pytest.fixture
def depth_direct_mission(depth_mission):
    m, status, base, now, calls, _ = depth_mission
    m.depth_direct_approach = True
    status.update(map_odom=[0., 0., 0.], odom_pose=status['pose'].copy())
    m.nav.odom_pose = lambda: status['odom_pose']
    camera = ['drive']
    m.camera_state = lambda: camera[0]
    result = dict(busy=True)
    m.sort = SimpleNamespace(
        request=lambda data, **kw: calls.append(('sort', data, kw)),
        snapshot=lambda: result,
        stop=lambda: calls.append(('sort_stop', None)),
    )
    m.sort_mode = lambda: 'execute'

    def behavior(kind, value, speed=.08, *, allow_unlocalized=False):
        calls.append((kind, value, speed, allow_unlocalized))
        status['behavior'] = {'state': 'requesting'}

    m.nav.behavior = behavior
    feed_object(m, now, 1.8, depth=True)
    assert m.state['phase'] == 'direct_stop' and m.depth_detection_paused()
    return m, status, base, now, calls, camera, result


def reach_direct_checkpoint(mission, now):
    mission.step()
    now[0] += 1.01
    mission.step()
    assert mission.state['phase'] == 'direct_recheck'


@pytest.mark.parametrize(('camera_pose', 'status', 'objects', 'expected'), [
    ('drive', 'limit_reached', [{'status': 'completed', 'category': 'trash'}], 'depth_sorted'),
    ('look_down', 'limit_reached', [{'status': 'completed', 'category': 'trash'}], 'depth_sort_failed'),
    ('drive', 'incomplete', [{'status': 'unknown'}], 'depth_skipped'),
    ('drive', 'incomplete', [{'status': 'unreachable'}], 'depth_sort_failed'),
])
def test_collection_patrol_requires_a_safe_result_before_resuming(depth_direct_mission, camera_pose, status, objects, expected):
    mission, _, _, _, _, camera, result = depth_direct_mission
    mission.state['collection_patrol'] = True
    camera[0] = camera_pose
    picked = sum(row['status'] == 'completed' for row in objects)
    result.update(busy=False, status=status, message='sort report', result={'picked_count': picked, 'objects': objects})
    mission.step_direct_approach('direct_sorting', None, {})
    assert mission.state['phase'] == expected
    assert mission.state['picked_categories'] == {'trash': picked, 'lost_property': 0}


def feed_direct_depth(mission, now, report, *, count=2, age=0.):
    target = mission.depth_preview_target()
    for _ in range(count):
        now[0] += .25
        mission.observe_direct_depth(target, report, int(now[0] * 1e9), age, now[0])
    mission.step()


def test_direct_depth_rechecks_after_each_motion_and_sorts_at_goal(depth_direct_mission):
    m, status, base, now, calls, camera, result = depth_direct_mission
    target = m.target
    feed_object(m, now, 2.4, depth=True)
    assert m.target == target
    status['execution'] = {'state': 'canceled'}
    reach_direct_checkpoint(m, now)
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [1.8, .16]})
    assert m.state['phase'] == 'direct_face'
    assert calls[-1] == ('spin', pytest.approx(.0886559), .08, True)

    status['behavior'] = {'state': 'succeeded'}
    reach_direct_checkpoint(m, now)
    before = list(calls)
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [1.8, 0.]}, age=.60)
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [1.8, 0.]}, count=1)
    assert calls == before  # Old exposures and one fresh result cannot start motion.
    feed_direct_depth(m, now, {'status': 'missing'}, count=1)
    assert calls == before  # A missed frame cannot be the newest observation when driving.
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [1.8, 0.]}, count=1)
    assert calls[-1] == ('drive', pytest.approx(.40), .08, True)

    status['behavior'] = {'state': 'succeeded'}
    base['moving'] = True
    m.step()
    assert m.state['phase'] == 'direct_drive'
    base['moving'] = False
    reach_direct_checkpoint(m, now)
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [1.4, -.15]})
    assert calls[-1] == ('spin', pytest.approx(-.1067357), .08, True)

    status['behavior'] = {'state': 'succeeded'}
    reach_direct_checkpoint(m, now)
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [1.4, 0.]})
    assert calls[-1] == ('drive', pytest.approx(.40), .08, True)

    status['behavior'] = {'state': 'succeeded'}
    m.step(); now[0] += 1.01; m.step()
    assert m.state['phase'] == 'direct_lowering'
    assert calls[-1] == ('camera', 'look_down')
    camera[0] = 'moving'
    m.step()
    assert calls[-1] == ('camera', 'look_down')
    camera[0] = 'look_down'
    status['pose'] = None
    reach_direct_checkpoint(m, now)
    for distance, step in [(1., .18), (.82, .18), (.64, .16)]:
        feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [distance, 0.]})
        assert calls[-1] == ('drive', pytest.approx(step), .08, True)
        status['behavior'] = {'state': 'succeeded'}
        reach_direct_checkpoint(m, now)
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [.5, 0.]})
    assert m.state['phase'] == 'direct_sorting'
    sort_call = ('sort', {'mode': 'execute', 'confirmed': True},
                        {'source': 'mission:depth', 'mission_owned': True})
    assert calls[-1] == sort_call
    result['result'] = {'picked_count': 1}
    m.step()
    assert m.state['phase'] == 'direct_sorting' and calls[-1] == sort_call

    result.update(busy=False, status='completed', message='완료', result={'picked_count': 2, 'objects': [
        {'status': 'completed', 'category': 'trash'},
        {'status': 'completed', 'category': 'lost_property'},
    ]})
    camera[0] = 'drive'
    m.step()
    assert m.state['phase'] == 'depth_sorted' and m.state['picked_count'] == 2
    assert m.state['picked_categories'] == {'trash': 1, 'lost_property': 1}
    assert calls[-1] == sort_call
    assert not m.state['active']


def test_collection_preserves_pick_count_but_stops_if_drive_pose_failed(depth_direct_mission):
    mission, _, _, _, _, camera, result = depth_direct_mission
    camera[0] = 'failed'
    result.update(busy=False, status='completed', message='1개 수거 · 주행 자세 복귀 실패',
                  result={'picked_count': 1, 'objects': [{'status': 'completed', 'category': 'trash'}]})
    mission.step_direct_approach('direct_sorting', None, {})
    assert mission.state['phase'] == 'depth_sort_failed'
    assert mission.state['picked_count'] == 1
    assert mission.state['picked_categories'] == {'trash': 1, 'lost_property': 0}
    assert not mission.state['active']


def test_camera_up_uses_saved_intermediate_pose_before_look_down(depth_direct_mission):
    m, status, _, now, calls, camera, _ = depth_direct_mission
    m.intermediate_camera = lambda: True
    status['execution'] = {'state': 'canceled'}
    reach_direct_checkpoint(m, now)
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [1.86, 0.]})
    assert calls[-1] == ('camera', 'approach')
    camera[0] = 'approach'
    reach_direct_checkpoint(m, now)
    before = list(calls)
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [1.86, 0.]}, count=1)
    assert calls == before
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [1.86, 0.]}, count=1)
    assert calls[-1] == ('drive', pytest.approx(.4), .08, True)
    status['behavior'] = {'state': 'succeeded'}
    reach_direct_checkpoint(m, now)
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [1.03, 0.]})
    assert calls[-1] == ('camera', 'look_down')


@pytest.mark.parametrize('visibility', ['missing', 'gripper_overlap'])
def test_camera_up_changes_view_while_stopped_then_requires_new_target(depth_direct_mission, visibility):
    m, status, _, now, calls, camera, _ = depth_direct_mission
    m.intermediate_camera = lambda: True
    status['execution'] = {'state': 'canceled'}
    reach_direct_checkpoint(m, now)
    report = {'status': visibility, 'distance_m': 1.76, 'expected_forward_m': 1.75}
    before = list(calls)
    feed_direct_depth(m, now, report, count=1)
    assert calls == before
    feed_direct_depth(m, now, report, count=1)
    assert calls[len(before):] == [('camera', 'approach')]
    camera[0] = 'approach'
    reach_direct_checkpoint(m, now)
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [1.76, 0.]}, count=1)
    assert calls[-1] == ('camera', 'approach')
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [1.76, 0.]}, count=1)
    assert calls[-1] == ('drive', pytest.approx(.4), .08, True)


@pytest.mark.parametrize('report', [
    {'status': 'missing'},
    {'status': 'ambiguous'},
    {'status': 'outside_image', 'expected_forward_m': 1.4, 'distance_m': 1.4},
])
def test_direct_depth_holds_position_if_target_cannot_be_matched(depth_direct_mission, report):
    m, status, _, now, calls, _, _ = depth_direct_mission
    status['execution'] = {'state': 'canceled'}
    reach_direct_checkpoint(m, now)
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [1.8, 0.]})
    status['behavior'] = {'state': 'succeeded'}
    reach_direct_checkpoint(m, now)
    actions = len(calls)
    now[0] += 2.75
    feed_direct_depth(m, now, report)
    assert m.state['phase'] == 'settling_object'
    assert all(call[0] == 'cancel' for call in calls[actions:])
    m.step(); now[0] += 1.01; m.step()
    assert m.state['phase'] == 'depth_stop_failed'


@pytest.mark.parametrize(('report', 'resumes'), [
    ({'status': 'missing', 'floor_visible': True}, True),
    ({'status': 'missing', 'floor_visible': False}, False),
    ({'status': 'outside_search', 'floor_visible': True}, False),
])
def test_direct_depth_skips_only_a_distant_candidate_with_repeat_floor_evidence(depth_direct_mission, report, resumes):
    m, status, _, now, calls, _, _ = depth_direct_mission
    m.target = m.direct_target_odom = (2.5, .6)
    status['execution'] = {'state': 'canceled'}
    reach_direct_checkpoint(m, now)
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [2.5, .6]})
    assert calls[-1][0] == 'spin'
    status['behavior'] = {'state': 'succeeded'}
    reach_direct_checkpoint(m, now)

    original_goal = m.state['original_goal']
    before = len(calls)
    evidence = {**report, 'distance_m': 2.55, 'expected_forward_m': 2.55}
    feed_direct_depth(m, now, evidence, count=1)
    assert len(calls) == before
    feed_direct_depth(m, now, evidence, count=1)
    if resumes:
        assert calls[before:] == [('plan', original_goal)]
        assert m.state['phase'] == 'planning_point'
        assert m.excluded(2.5, .6, 'Depth 물체')
        assert not m.excluded(2.5, .95, 'Depth 물체')
    else:
        assert len(calls) == before and m.state['phase'] == 'direct_recheck'


@pytest.mark.parametrize(('visibility', 'distance', 'lowers'), [
    ('missing', 1.05, True),
    ('gripper_overlap', 1.05, True),
    ('missing', 1.12, False),
    ('missing', 1.4, False),
    ('ambiguous', 1.05, False),
])
def test_intermediate_camera_recovers_a_lost_nearby_target_in_place(depth_direct_mission, visibility, distance, lowers):
    m, status, _, now, calls, camera, _ = depth_direct_mission
    status['execution'] = {'state': 'canceled'}
    camera[0] = 'approach'
    reach_direct_checkpoint(m, now)
    report = {'status': visibility, 'distance_m': distance, 'expected_forward_m': distance}
    before = len(calls)
    feed_direct_depth(m, now, report, count=1)
    assert len(calls) == before
    feed_direct_depth(m, now, report, count=1)
    assert calls[before:] == ([('camera', 'look_down')] if lowers else [])
    assert m.state['phase'] == ('direct_lowering' if lowers else 'direct_recheck')


@pytest.mark.parametrize('recovers', [True, False])
def test_direct_depth_waits_stopped_for_target_transform(depth_direct_mission, recovers):
    m, status, _, now, calls, camera, _ = depth_direct_mission
    status['execution'] = {'state': 'canceled'}
    camera[0] = 'approach'
    reach_direct_checkpoint(m, now)
    actions = len(calls)
    now[0] += 3.
    feed_direct_depth(m, now, {'status': 'waiting_pose'}, count=1)
    assert m.state['phase'] == 'direct_waiting_pose' and len(calls) == actions

    if recovers:
        feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [1.02, 0.]}, count=1)
        assert len(calls) == actions
        feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [1.02, 0.]}, count=1)
        assert m.state['phase'] == 'direct_lowering'
        assert calls[actions:] == [('camera', 'look_down')]
    else:
        now[0] += 10.1
        m.step()
        assert m.state['phase'] == 'settling_object'
        assert calls[actions:] == [('cancel', None)]


@pytest.mark.parametrize(('distance', 'expected'), [(.56, 'drive'), (.51, 'drive'), (.50, 'sort')])
def test_direct_depth_uses_fifty_centimeters_as_a_hard_limit(depth_direct_mission, distance, expected):
    m, status, _, now, calls, camera, _ = depth_direct_mission
    status['execution'] = {'state': 'canceled'}
    camera[0] = 'look_down'
    reach_direct_checkpoint(m, now)

    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [distance, 0.]})

    assert calls[-1][0] == expected
    if expected == 'drive':
        assert calls[-1][1] == pytest.approx(distance - .48)


@pytest.mark.parametrize('behavior_state', ['succeeded', 'failed', 'canceled'])
def test_intermediate_camera_handoff_requires_completed_drive_and_stopped_base(depth_direct_mission, behavior_state):
    m, status, base, now, calls, camera, _ = depth_direct_mission
    status['execution'] = {'state': 'canceled'}
    camera[0] = 'approach'
    reach_direct_checkpoint(m, now)
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [1.45, 0.]})
    assert calls[-1] == ('drive', pytest.approx(.40), .08, True)
    base['moving'] = True
    status['behavior'] = {'state': behavior_state, 'error': '전진 미완료'}
    m.step()
    assert not any(call[0] in ('camera', 'sort') for call in calls)
    base['moving'] = False
    m.step(); now[0] += .5; m.step()
    assert not any(call[0] in ('camera', 'sort') for call in calls)
    now[0] += .51; m.step()
    if behavior_state != 'succeeded':
        assert m.state['phase'] == 'depth_stop_failed'
        assert not any(call[0] in ('camera', 'sort') for call in calls)
        return
    assert m.state['phase'] == 'direct_lowering'
    assert calls[-1] == ('camera', 'look_down')
    camera[0] = 'look_down'
    reach_direct_checkpoint(m, now)
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [1., 0.]}, count=1)
    assert calls[-1] == ('camera', 'look_down')
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [1., 0.]}, count=1)
    assert calls[-1] == ('drive', pytest.approx(.18), .08, True)


def test_direct_depth_does_not_lower_camera_after_failed_drive(depth_direct_mission):
    m, status, _, now, calls, _, _ = depth_direct_mission
    status['execution'] = {'state': 'canceled'}
    reach_direct_checkpoint(m, now)
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [1.8, 0.]})
    status['behavior'] = {'state': 'failed', 'error': '장애물 감지'}
    m.step(); m.step(); now[0] += 1.01; m.step()
    assert m.state['phase'] == 'depth_stop_failed'
    assert m.state['message'] == '장애물 감지'
    assert not any(call[0] in ('camera', 'sort') for call in calls)


def test_retrying_same_destination_preserves_target_and_checks_in_place(depth_direct_mission):
    m, status, _, now, calls, camera, _ = depth_direct_mission
    status['execution'] = {'state': 'canceled'}
    goal = m.state['original_goal']
    target = m.direct_target_odom
    m.transition('depth_stop_failed', '가려져서 정지했습니다.', 'object', False)
    assert m.snapshot()['depth_retry_available']
    camera[0] = 'approach'
    status.update(ready=False, drive_ready=False, pose=None)
    before = list(calls)
    assert m.start(goal)['phase'] == 'direct_stop'
    reach_direct_checkpoint(m, now)
    assert m.direct_target_odom == target
    assert calls == before
    assert not m.snapshot()['depth_retry_available']


def test_fresh_start_for_same_destination_discards_previous_target(depth_direct_mission):
    m, status, _, now, calls, _, _ = depth_direct_mission
    status['execution'] = {'state': 'canceled'}
    goal = m.state['original_goal']
    m.transition('depth_stop_failed', '재확인에 실패했습니다.', 'object', False)
    assert m.snapshot()['depth_retry_available']
    m.observe([], (int(now[0]) + 1, 0), 0., validated_floor=True)

    result = m.start({**goal, 'fresh_start': True, 'speed_multiplier': 1.})

    assert result['phase'] == 'planning_point'
    assert result['auto_switch'] and result['speed_multiplier'] == 1.
    assert result['target'] is None and m.direct_target_odom is None
    assert calls[-1] == ('plan', goal)


@pytest.mark.parametrize('mission_active', [True, False])
def test_new_chat_prevents_retry_of_previous_mission(depth_direct_mission, mission_active):
    m, status, _, now, calls, _, _ = depth_direct_mission
    goal = m.state['original_goal']
    target = m.direct_target_odom
    if not mission_active:
        m.transition('depth_stop_failed', '재확인에 실패했습니다.', 'object', False)
        assert m.depth_retry_available()

    previous_actions = list(calls)
    m.suppress_depth_retry()

    assert m.state['active'] is mission_active
    assert m.direct_target_odom == target and calls == previous_actions
    if mission_active:
        m.transition('depth_stop_failed', '재확인에 실패했습니다.', 'object', False)
    assert not m.depth_retry_available()
    status['execution'] = {'state': 'canceled'}
    m.observe([], (int(now[0]) + 1, 0), 0., validated_floor=True)

    result = m.start(goal)

    assert result['phase'] == 'planning_point' and result['target'] is None
    assert not result['depth_retry_suppressed']
    assert calls[-1] == ('plan', goal)


def test_close_depth_report_cancels_in_progress_drive(depth_direct_mission):
    m, status, base, now, calls, camera, _ = depth_direct_mission
    status['execution'] = {'state': 'canceled'}
    reach_direct_checkpoint(m, now)
    camera[0] = 'look_down'
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [.69, 0.], 'expected_forward_m': .62})
    assert calls[-1] == ('drive', pytest.approx(.14), .08, True)
    base['moving'] = True
    target = m.depth_preview_target()
    report = {'status': 'nearby', 'candidate_xy': [.49, 0.], 'expected_forward_m': .48}
    now[0] += .4
    stamp = int(now[0] * 1e9)
    m.observe_direct_depth(target, report, stamp, .5, now[0])
    assert m.state['phase'] == 'direct_drive'
    m.observe_direct_depth(target, report, stamp, .1, now[0])
    assert calls[-1] == ('cancel', None)
    assert m.state['phase'] == 'direct_stop'
    m.step()
    assert calls[-1] == ('cancel', None)


@pytest.mark.parametrize('has_odom_target', [True, False])
def test_direct_depth_turn_with_vpr_pose_missing_uses_odom_target(depth_direct_mission, has_odom_target):
    m, status, _, now, calls, _, _ = depth_direct_mission
    status.update(execution={'state': 'canceled'}, pose=None, raw_pose=None, map_odom=None)
    if not has_odom_target:
        m.direct_target_odom = None
    reach_direct_checkpoint(m, now)
    feed_direct_depth(m, now, {'status': 'nearby', 'candidate_xy': [1.8, .24]})
    if has_odom_target:
        assert m.state['phase'] == 'direct_face'
        assert calls[-1] == ('spin', pytest.approx(.13255153), .08, True)
    else:
        assert m.state['phase'] == 'settling_object'
        assert not any(call[0] == 'spin' for call in calls)


@pytest.mark.parametrize('pose,distance,degrees,command_degrees', [
    ('look_down', .47, 4.7, 4.7),
    ('look_down', .58, 4.7, 4.7),
    ('look_down', .47, 11., 10.),
    ('drive', .47, 4.7, 4.7),
])
def test_only_look_down_alignment_gets_target_collision_region(depth_direct_mission, pose, distance, degrees, command_degrees):
    mission, status, _, now, calls, camera, _ = depth_direct_mission
    status['execution'] = {'state': 'canceled'}
    mission.nav.fine_spinner = object()
    mission.nav.behavior = lambda kind, yaw, **options: calls.append((kind, yaw, options))
    camera[0] = pose
    reach_direct_checkpoint(mission, now)
    yaw = math.radians(degrees)
    bx, by = distance * math.cos(yaw), distance * math.sin(yaw)
    feed_direct_depth(mission, now, {'status': 'nearby',
                                     'candidate_xy': [bx, by]})
    assert mission.state['phase'] == 'direct_face'
    kind, angle, options = calls[-1]
    assert kind == 'spin'
    assert angle == pytest.approx(math.radians(command_degrees))
    assert options.get('fine', False) is (pose == 'look_down')
    if pose == 'look_down':
        assert options['fine_region'] == pytest.approx((bx, by, .30))
    else:
        assert 'fine_region' not in options


def test_final_depth_drive_uses_configured_region_in_odom(depth_direct_mission):
    mission, status, _, now, calls, camera, _ = depth_direct_mission
    status.update(execution={'state': 'canceled'}, odom_pose={'x': 2., 'y': 3., 'yaw': math.pi / 2})
    mission.nav.fine_driver = object()
    mission.nav.behavior = lambda kind, distance, speed, **options: calls.append((kind, distance, speed, options))
    mission.fine_collision_radius = .37
    camera[0] = 'look_down'
    reach_direct_checkpoint(mission, now)
    feed_direct_depth(mission, now, {'status': 'nearby', 'candidate_xy': [.62, 0.]})
    assert mission.state['phase'] == 'direct_drive'
    kind, distance, speed, options = calls[-1]
    assert kind == 'drive'
    assert distance == pytest.approx(.14)
    assert speed == .08
    assert options['fine_region'] == pytest.approx((2., 3.62, .37))
