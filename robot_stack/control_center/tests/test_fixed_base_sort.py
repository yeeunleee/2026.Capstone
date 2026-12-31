"""Stationary sorting: no Scout, ROS, cameras, GPUs, API or motors in tests."""
import importlib.util
import json
from pathlib import Path
import sys
import copy
import threading
from types import SimpleNamespace
import pytest

NAV=Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def isolate_original_core_imports():
    # Other control-center tests deliberately use the historical grasp copy.
    before={k:v for k,v in sys.modules.items() if k=='capstone_curobo' or k.startswith('capstone_curobo.')}
    for k in before:sys.modules.pop(k,None)
    yield
    for k in list(sys.modules):
        if k=='capstone_curobo' or k.startswith('capstone_curobo.'):sys.modules.pop(k,None)
    sys.modules.update(before)


@pytest.fixture
def runner(tmp_path,monkeypatch):
    monkeypatch.setattr(sys,'path',sys.path.copy())
    monkeypatch.syspath_prepend(str(NAV/'grasp_skill'))
    monkeypatch.syspath_prepend(str(NAV.parent/'grasp_pipeline/src'))
    spec=importlib.util.spec_from_file_location('fixed_sort_test',NAV/'grasp_skill/fixed_base_sort.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    from capstone_curobo import physical,dropping,returning,prompt_objects,picking,lookahead,frozen_target
    root=tmp_path/'core';root.mkdir();(root/'config').mkdir()
    (root/'config/robot_profiles.json').write_text('{}')
    p={k:root/k for k in ('setup_path','handeye_path','robot','mobile_config')}
    for path in p.values():path.write_text('')
    p['memory_dir'] = tmp_path / 'object_memory'
    monkeypatch.setattr(physical,'model_context',lambda _:dict(T_graspbase_tool=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]))
    monkeypatch.setattr(dropping,'prepare_drop_target',lambda *a,**kw:dict(pose=dict()))
    monkeypatch.setattr(returning,'prepare_park_target',lambda *a,**kw:dict(joints_rad=[0.]*6,tray_yaw_deg=0.))
    monkeypatch.setattr(prompt_objects,'basket_exclusion',lambda *a:[])
    out=tmp_path/'run';out.mkdir();calls=[]
    for index in range(5):(out/f'round-{index:03}').mkdir()
    monkeypatch.setattr(frozen_target,'bind_reviewed_target',lambda scene,index,target_id,category:
        dict(scene=scene,scene_index=index,target_id=target_id,category=category,drop_bin=module.SIDES[category]))
    def collected(*a,**kw):
        raise frozen_target.ReviewedTargetChanged('target no longer at the original position')
    monkeypatch.setattr(frozen_target,'resolve_reviewed_target',collected)
    class Ahead:
        def __init__(self,*a,retain_runtime=False):
            assert retain_runtime
            self.candidate=None
        def start(self,scene,excluded,**kw):
            calls.append(('lookahead_start',copy.deepcopy(kw['target_binding'])))
            self.candidate=dict(scene=scene,scene_index=kw['scene_index'],target_binding=copy.deepcopy(kw['target_binding']),pipeline='cached')
            return dict(started=True,target_binding=kw['target_binding'])
        def take(self, *, wait=True):
            calls.append(('lookahead_take',))
            c=self.candidate;self.candidate=None
            return c
        def close(self,**kw):self.candidate=None
    monkeypatch.setattr(lookahead,'LookaheadPlanner',Ahead)
    def pick(*a,**kw):
        calls.append(('pick',kw))
        callback=kw.get('_on_plan_ready')
        ahead_result=callback({}) if callback else None
        calls.append(('execute',kw['reviewed_target']['target_id']))
        return dict(status='completed' if kw['move'] else 'preview',
                    execution_check=dict(ready=True),drop=dict(gripper_opened=True,target_reached=True),
                    lookahead_next=ahead_result,lookahead=dict(reused='_prepared_candidate' in kw),
                    **{'return':dict(target_reached=True,gripper_opened=True)})
    monkeypatch.setattr(picking,'pick_rgbd',pick)
    def classification(scene,targets,**kw):
        calls.append(('classify',[t['target_id'] for t in targets]))
        categories=['trash','lost_property','unknown']
        return {t['target_id']:dict(category=categories[t['target_id']],reason='visual evidence',
                                    drop_bin=module.SIDES[categories[t['target_id']]]) for t in targets}
    def target(i):
        crop = out / f'crop-{i}.jpg'
        if not crop.exists():
            crop.write_bytes(f'original crop {i}'.encode())
        return dict(target_id=i,centroid_m=[.2+i*.1,0.,0.],mask=str(out/f'{i}.npz'),snapshot=str(out/'snapshot.npz'),
                    crop=str(crop),scene=str(out/'scene.json'),scene_index=i)
    frame=SimpleNamespace(meta=dict(q_capture=[0.]*6,source_file=str(out/'snapshot.npz'),
                                    captured_utc='2026-12-04T06:00:00+00:00'))
    monkeypatch.setattr(module,'capture_frame',lambda *a,**kw:(frame,out/'fresh-snapshot.npz'))
    return module,root,out,p,calls,classification,target,frame


def test_preview_classifies_all_before_planning_both_sides(runner,monkeypatch):
    m,root,out,p,calls,classify,target,frame=runner
    monkeypatch.setattr(m,'observe',lambda *a,**kw:(frame,[target(i) for i in range(3)]))
    def classify_after_saving(scene, targets, **kwargs):
        records = [json.loads(f.read_text()) for f in p['memory_dir'].glob('*.json')]
        assert len(records) == len(targets)
        for record in records:
            source = Path(targets[record['first_target_id']]['crop'])
            assert (p['memory_dir'] / record['image']).read_bytes() == source.read_bytes()
            assert record['status'] == 'observed' and record['decision'] is None
        return classify(scene, targets, **kwargs)

    result=m.run(root,out,**p,use_runtime=False,classifier=classify_after_saving)
    assert result['base_motion_requested'] is False and result['status']=='preview'
    assert calls[0]==('classify',[0,1,2])
    picks=[c[1] for c in calls if c[0]=='pick']
    assert [p['drop_bin'] for p in picks]==['left','right']
    assert all(not p['move'] and p['return_to_park'] and p['stop_after']=='grasp' for p in picks)
    assert picks[0]['reviewed_target']['target_id']==0 and picks[1]['reviewed_target']['target_id']==1
    assert result['picked_count']==0
    records = [json.loads(f.read_text()) for f in p['memory_dir'].glob('*.json')]
    assert {r['decision']['category'] for r in records} == {'trash', 'lost_property', 'unknown'}
    assert all(r['run_mode'] == 'preview' and r['collected_bin'] is None for r in records)


def test_object_memory_accumulates_even_when_classification_fails(runner, monkeypatch):
    m, root, out, params, _, _, target, frame = runner
    observations = [target(0), target(1)]
    monkeypatch.setattr(m, 'observe', lambda *a, **kw: (frame, observations))

    def failed_classifier(*args, **kwargs):
        raise ValueError('classifier unavailable')

    memory_dir = params['memory_dir']
    for name in ('failed-first', 'failed-second'):
        run_dir = out / name
        run_dir.mkdir()
        with pytest.raises(ValueError, match='classifier unavailable'):
            m.run(root, run_dir, **params, use_runtime=False, classifier=failed_classifier)
        report = json.loads((run_dir / 'sort.json').read_text())
        assert report['status'] == 'failed'

    records = [json.loads(f.read_text()) for f in memory_dir.glob('*.json')]
    assert len(records) == 4
    assert len(list(memory_dir.glob('*.jpg'))) == 4
    assert {Path(r['run_directory']).name for r in records} == {'failed-first', 'failed-second'}
    assert all(r['status'] == 'observed' and r['decision'] is None for r in records)
    assert all(r['captured_at'] == frame.meta['captured_utc'] for r in records)


def test_execution_reuses_one_classification_and_checks_each_pick_with_fresh_depth(runner,monkeypatch):
    m,root,out,p,calls,classify,target,frame=runner
    second_target = target(1)
    second_target['centroid_m'] = [.574, 0., 0.]
    scenes=iter([[target(0),second_target]])
    observations=[]
    def observe(*a,**kw):observations.append(1);return frame,next(scenes)
    def capture(root, folder, profile):
        calls.append(('capture',folder.name))
        return frame, out/'fresh-snapshot.npz'
    monkeypatch.setattr(m,'observe',observe)
    monkeypatch.setattr(m,'capture_frame',capture)
    result=m.run(root,out,**p,move=True,use_runtime=False,classifier=classify)
    assert result['picked_count']==2 and result['status']=='completed' and len(observations)==1
    records = [json.loads(f.read_text()) for f in p['memory_dir'].glob('*.json')]
    assert {r['collected_bin'] for r in records} == {'left', 'right'}
    assert all(r['status'] == 'completed' and r['run_mode'] == 'execute' for r in records)
    assert [c[1]['drop_bin'] for c in calls if c[0]=='pick']==['left','right']
    assert all(c[1]['move'] for c in calls if c[0]=='pick')
    assert all(c[1]['_allow_partial_reviewed_target'] for c in calls if c[0]=='pick')
    assert all('max_target_range_m' not in c[1] for c in calls if c[0]=='pick')
    assert [c for c in calls if c[0]=='classify']==[('classify',[0,1])]
    second=[c[1] for c in calls if c[0]=='pick'][1]
    assert second['_prepared_candidate']['target_binding']==second['reviewed_target']
    assert calls.index(('lookahead_start',second['reviewed_target'])) < calls.index(('execute',0))
    second_capture = calls.index(('capture','fresh-001'))
    assert calls[second_capture-1] == ('execute',0)
    assert calls[second_capture+1] == ('lookahead_take',)


def test_default_sort_executes_all_three_classified_targets(runner, monkeypatch):
    m, root, out, params, calls, _, target, frame = runner
    monkeypatch.setattr(m, 'observe', lambda *a, **kw: (frame, [target(i) for i in range(3)]))

    def classify(scene, targets, **kwargs):
        return {row['target_id']: dict(category='trash', reason='일회용품', drop_bin='left') for row in targets}

    result = m.run(root, out, **params, move=True, use_runtime=False, classifier=classify)

    assert result['status'] == 'completed' and result['picked_count'] == 3
    assert [call for call in calls if call[0] == 'execute'] == [('execute', 0), ('execute', 1), ('execute', 2)]
    assert result['classification_calls'] == 1


@pytest.mark.parametrize('still_present,plan_ready', [(False, True), (True, True), (False, False)])
def test_post_drop_retries_take_priority_over_the_next_plan(runner, monkeypatch, still_present, plan_ready):
    m, root, out, p, calls, classify, target, frame = runner
    from capstone_curobo import frozen_target, lookahead

    original_take = lookahead.LookaheadPlanner.take
    original_close = lookahead.LookaheadPlanner.close

    def take(ahead, *, wait=True):
        return original_take(ahead, wait=wait) if wait or plan_ready else None

    def close(ahead, *, cancel=False):
        if ahead.candidate is not None:
            calls.append(('lookahead_cancel', cancel))
        original_close(ahead, cancel=cancel)

    monkeypatch.setattr(lookahead.LookaheadPlanner, 'take', take)
    monkeypatch.setattr(lookahead.LookaheadPlanner, 'close', close)

    scenes = iter([[target(0), target(1)], *([[target(0)]] if still_present else [[], []])])
    monkeypatch.setattr(m, 'observe', lambda *a, **kw: (frame, next(scenes)))

    def resolve(binding, *a, **kw):
        if binding['target_id'] == 0 and (still_present or calls.count(('execute', 0)) < 3):
            return {}, {}
        raise frozen_target.ReviewedTargetChanged('target no longer at the original position')

    monkeypatch.setattr(frozen_target, 'resolve_reviewed_target', resolve)
    result = m.run(root, out, **p, move=True, use_runtime=False, classifier=classify)
    picks = [call[1] for call in calls if call[0] == 'pick']
    assert [pick['reviewed_target']['target_id'] for pick in picks] == [0, 0, 0, 1]
    assert [c for c in calls if c[0] == 'classify'] == [('classify', [0, 1])]
    assert all('_prepared_candidate' not in pick for pick in picks[:3])
    assert all('_on_plan_ready' not in pick for pick in picks[1:3])
    if plan_ready:
        assert picks[3]['_prepared_candidate']['target_binding'] == picks[3]['reviewed_target']
    else:
        assert '_prepared_candidate' not in picks[3]
        assert calls.count(('lookahead_cancel', True)) == 1
    assert result['inventory'][0]['post_drop_retries'] == 2
    assert result['status'] == ('incomplete' if still_present else 'completed')
    assert result['picked_count'] == (1 if still_present else 2)
    if still_present:
        assert [e['status'] for e in result['remaining_objects']] == ['still_present']


def test_no_retry_or_next_pick_without_confirmed_park_return(runner, monkeypatch):
    m, root, out, p, calls, classify, target, frame = runner
    from capstone_curobo import picking
    original = picking.pick_rgbd
    monkeypatch.setattr(m, 'observe', lambda *a, **kw: (frame, [target(0), target(1)]))

    def pick(*a, **kw):
        result = original(*a, **kw)
        result['return']['target_reached'] = False
        return result

    monkeypatch.setattr(picking, 'pick_rgbd', pick)
    with pytest.raises(ValueError, match='관측 자세 복귀'):
        m.run(root, out, **p, move=True, use_runtime=False, classifier=classify)
    assert [c for c in calls if c[0] == 'execute'] == [('execute', 0)]
    assert json.loads((out/'sort.json').read_text())['picked_count'] == 0


def test_missing_known_object_does_not_mean_all_collected(runner,monkeypatch):
    m,root,out,p,calls,classify,target,frame=runner
    from capstone_curobo import picking
    original=picking.pick_rgbd
    def disappear(*a,**kw):
        from capstone_curobo.frozen_target import ReviewedTargetChanged
        if kw['reviewed_target']['target_id']==1:raise ReviewedTargetChanged('target disappeared')
        return original(*a,**kw)
    monkeypatch.setattr(picking,'pick_rgbd',disappear)
    scenes=iter([[target(0),target(1)],[],[]])
    monkeypatch.setattr(m,'observe',lambda *a,**kw:(frame,next(scenes)))
    result=m.run(root,out,**p,move=True,use_runtime=False,classifier=classify)
    assert result['status']=='incomplete' and result['picked_count']==1
    assert len(result['remaining_objects'])==1


def test_stored_snapshot_cannot_execute(runner):
    m,root,out,p,*_=runner
    with pytest.raises(ValueError,match='새 촬영'):m.run(root,out,**p,move=True,snapshot=out/'old.npz')


def test_wrong_observation_pose_never_picks(runner,monkeypatch):
    m,root,out,p,calls,classify,target,frame=runner
    frame.meta['q_capture']=[1.]*6
    monkeypatch.setattr(m,'observe',lambda *a,**kw:(frame,[target(0)]))
    with pytest.raises(ValueError,match='park'):m.run(root,out,**p,move=True,use_runtime=False,classifier=classify)
    assert not calls


def test_classifier_has_no_tools_and_binds_complete_ids(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(NAV/'grasp_skill'))
    import fixed_base_sort as m
    image=tmp_path/'image.jpg';image.write_bytes(b'test image')
    monkeypatch.setattr(m.shutil,'which',lambda _: '/fake/claude')
    def invoke(command,**kw):
        assert command[command.index('--tools')+1]=='' and '--strict-mcp-config' in command
        payload=json.loads(kw['input'])
        assert sum(p['type']=='image' for p in payload['message']['content'])==2
        text=payload['message']['content'][0]['text']
        assert 'NEVER evidence' in text and 'hand cream' in text and 'keyring plush' in text
        return SimpleNamespace(returncode=0,stdout=json.dumps(dict(type='result',structured_output=dict(objects=[
            dict(target_id=0,category='trash',reason='discarded packaging')]))),stderr='')
    monkeypatch.setattr(m.subprocess,'run',invoke)
    result=m.classify_scene(image,[dict(target_id=0,crop=str(image))],intent='sort')
    assert result[0]['drop_bin']=='left'


def test_classifier_rejects_missing_or_extra_targets(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(NAV/'grasp_skill'))
    import fixed_base_sort as m
    image=tmp_path/'image.jpg';image.write_bytes(b'test image')
    monkeypatch.setattr(m.shutil,'which',lambda _: '/fake/claude')
    monkeypatch.setattr(m.subprocess,'run',lambda *a,**kw:SimpleNamespace(returncode=0,stderr='',stdout=json.dumps(
        dict(type='result',structured_output=dict(objects=[dict(target_id=99,category='trash',reason='wrong image')])))))
    with pytest.raises(ValueError,match='ID'):m.classify_scene(image,[dict(target_id=0,crop=str(image))],intent='sort')


def test_speed_default_reads_original_configuration_and_explicit_override(runner,monkeypatch):
    m,*_=runner
    from capstone_curobo import motion_settings
    monkeypatch.setattr(motion_settings,'default_pick_speed_scale',lambda:3.)
    assert m.arguments([]).speed_scale==3. and m.arguments([]).lookahead is True
    args=m.arguments(['--speed-scale','1.5','--no-lookahead'])
    assert args.speed_scale==1.5 and args.lookahead is False


def test_unknown_is_excluded_from_background_planning(runner,monkeypatch):
    m,root,out,p,calls,_,target,frame=runner
    scenes=iter([[target(0),target(1),target(2)],[target(1)]])
    monkeypatch.setattr(m,'observe',lambda *a,**kw:(frame,next(scenes)))
    def classify(scene,targets,**kw):
        calls.append(('classify',[t['target_id'] for t in targets]))
        cats={0:'trash',1:'unknown',2:'lost_property'}
        return {t['target_id']:dict(category=cats[t['target_id']],drop_bin=m.SIDES[cats[t['target_id']]],reason='type') for t in targets}
    result=m.run(root,out,**p,move=True,use_runtime=False,classifier=classify)
    starts=[c[1] for c in calls if c[0]=='lookahead_start']
    assert [b['target_id'] for b in starts]==[2]
    assert starts[0]['drop_bin']=='right' and result['picked_count']==2
    assert result['status']=='incomplete'


def test_next_plan_runs_while_current_execution_is_active(runner,monkeypatch):
    m,root,out,p,calls,classify,target,frame=runner
    from capstone_curobo import lookahead,picking
    executing=threading.Event(); planned=threading.Event(); released=threading.Event()
    scenes=iter([[target(0),target(1)],[],[]])
    monkeypatch.setattr(m,'observe',lambda *a,**kw:(frame,next(scenes)))
    class ConcurrentAhead:
        def __init__(self,*a,retain_runtime=False):
            assert retain_runtime
            self.candidate=None;self.thread=None
        def start(self,scene,excluded,**kw):
            binding=copy.deepcopy(kw['target_binding'])
            def work():
                assert executing.wait(2)
                assert not released.is_set()
                self.candidate=dict(scene=scene,scene_index=kw['scene_index'],target_binding=binding,pipeline='cached')
                planned.set()
            self.thread=threading.Thread(target=work);self.thread.start()
            return dict(started=True)
        def take(self):
            if self.thread:self.thread.join(2)
            c=self.candidate;self.candidate=None;return c
        def close(self,**kw):
            if self.thread:self.thread.join(2)
    monkeypatch.setattr(lookahead,'LookaheadPlanner',ConcurrentAhead)
    original=picking.pick_rgbd
    def pick(*a,**kw):
        if kw['reviewed_target']['target_id']!=0:return original(*a,**kw)
        callback=kw.pop('_on_plan_ready');callback({})
        executing.set()
        assert planned.wait(2), 'next plan must finish before current pick/drop finishes'
        released.set()
        return original(*a,**kw)
    monkeypatch.setattr(picking,'pick_rgbd',pick)
    result=m.run(root,out,**p,move=True,use_runtime=False,classifier=classify)
    assert result['status']=='completed' and planned.is_set()
    assert len([c for c in calls if c[0]=='classify'])==1


def test_changed_surface_is_reclassified_before_using_new_basket(runner,monkeypatch):
    m,root,out,p,calls,_,target,frame=runner
    from capstone_curobo import picking
    from capstone_curobo.frozen_target import ReviewedTargetChanged
    changed=target(1);changed.update(target_id=0,scene='changed-scene',scene_index=0)
    scenes=iter([[target(0),target(1)],[changed]])
    snapshots = []
    def observe(*args, snapshot, **kwargs):
        snapshots.append(snapshot)
        return frame, next(scenes)
    monkeypatch.setattr(m,'observe',observe)
    classifications=[]
    def classify(scene,targets,**kw):
        classifications.append([t['target_id'] for t in targets])
        return {t['target_id']:dict(category='trash' if t['target_id']==0 else 'lost_property',
            drop_bin='left' if t['target_id']==0 else 'right',reason='new image') for t in targets}
    original=picking.pick_rgbd; failed=[False]
    def pick(*a,**kw):
        if kw['reviewed_target']['target_id']==1 and not failed[0]:
            failed[0]=True;raise ReviewedTargetChanged('surface changed')
        return original(*a,**kw)
    monkeypatch.setattr(picking,'pick_rgbd',pick)
    result=m.run(root,out,**p,move=True,use_runtime=False,classifier=classify)
    picks=[c[1] for c in calls if c[0]=='pick']
    assert snapshots == [None, out/'fresh-snapshot.npz']
    assert picks[-1]['snapshot'] == snapshots[-1]
    assert classifications==[[0,1],[0]]
    assert picks[-1]['reviewed_target']['target_id']==1 and picks[-1]['drop_bin']=='left'
    assert '_prepared_candidate' not in picks[-1]
    assert result['picked_count']==2 and len(result['rescans'])==1
    records = [json.loads(f.read_text()) for f in p['memory_dir'].glob('*.json')]
    old, new = sorted((r for r in records if r['inventory_id'] == 1), key=lambda r: r['first_target_id'], reverse=True)
    assert (old['status'], old['decision']['category']) == ('identity_unconfirmed', 'lost_property')
    assert (new['status'], new['collected_bin']) == ('completed', 'left')
    assert old['image'] != new['image']


@pytest.fixture
def capture_runner(tmp_path,monkeypatch):
    monkeypatch.setattr(sys,'path',sys.path.copy())
    monkeypatch.syspath_prepend(str(NAV/'grasp_skill'))
    monkeypatch.syspath_prepend(str(NAV.parent/'grasp_pipeline/src'))
    spec=importlib.util.spec_from_file_location('sort_capture_test',NAV/'grasp_skill/fixed_base_sort.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    from capstone_curobo import capture,calibration
    from capstone_curobo.stationary import require_stationary
    setup=tmp_path/'setup.json';setup.write_text('{}')
    profile=dict(setup=setup,handeye_file=tmp_path/'handeye.json',mobile_config=tmp_path/'mobile.toml')
    calls=[];imports=[];sleeps=[];saved=[]
    state=dict(failures=1,error=None)
    def acquire(root,out,**kw):
        calls.append(out)
        assert kw['with_robot'] is True
        if state['error'] is not None:raise state['error']
        require_stationary(dict(robot_stationary=len(calls)>state['failures'],stationary_feedback=dict(
            reason='joint variation exceeds 0.003 rad',duration_s=.508,max_joint_delta_rad=.003787)))
        return out/'snapshot.npz'
    frame=SimpleNamespace(save=saved.append)
    monkeypatch.setattr(capture,'capture_snapshot',acquire)
    monkeypatch.setattr(calibration,'load_handeye',lambda _: {})
    monkeypatch.setattr(calibration,'import_in_base',lambda snapshot,*a:(imports.append(snapshot) or frame))
    monkeypatch.setattr(m.time,'sleep',sleeps.append)
    return m,tmp_path,profile,state,calls,imports,sleeps,saved


@pytest.mark.parametrize('failures',[1,2])
def test_unstable_capture_uses_new_observation_only_after_stationary_passes(capture_runner,failures):
    m,root,profile,state,calls,imports,sleeps,saved=capture_runner
    state['failures']=failures
    folder=root/'fresh'
    _,snapshot=m.capture_frame(root,folder,profile)
    assert len(calls)==failures+1 and len(set(calls))==len(calls)
    assert imports==[snapshot]==[calls[-1]/'snapshot.npz']
    assert sleeps==[.5]*failures and saved==[folder/'frame.npz']
    record=json.loads((folder/'capture-check.json').read_text())
    assert record['status']=='stationary'
    assert [a['status'] for a in record['attempts']]==['not_stationary']*failures+['stationary']


def test_persistently_unstable_capture_stops_without_importing_or_planning(capture_runner):
    m,root,profile,state,calls,imports,sleeps,saved=capture_runner
    from capstone_curobo.stationary import CaptureNotStationary
    state['failures']=3
    folder=root/'fresh'
    with pytest.raises(CaptureNotStationary,match='0.003787 rad'):
        m.capture_frame(root,folder,profile)
    assert len(calls)==3 and sleeps==[.5,.5] and not imports and not saved
    assert json.loads((folder/'capture-check.json').read_text())['status']=='failed'


@pytest.mark.parametrize('error',[ValueError('capture-time stationary feedback missing'),
                                 ValueError('Robot feedback unavailable: motor fault'),
                                 RuntimeError('Resident camera exited')])
def test_capture_faults_are_not_retried(capture_runner,error):
    m,root,profile,state,calls,imports,sleeps,saved=capture_runner
    state['error']=error
    with pytest.raises(type(error),match=str(error)):
        m.capture_frame(root,root/'fresh',profile)
    assert len(calls)==1 and not sleeps and not imports and not saved
