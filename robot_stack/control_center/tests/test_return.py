import sys,math,time
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from arm_feedback import ArmMonitor
from return_default import ReturnDefault,validate_points,NAMES

class Arm:
    def __init__(self):
        a=ArmMonitor();self.model=a.model
        self.data={'capture_ready':True,'reference':{'joints_deg':[0,20,-30,0,0,0],'model_sha256':self.model.hash},
            'joints_deg':[0,10,-30,0,0,0],'limits_deg':[j['limits_deg'] for j in self.model.joints],
            'status':{'control_mode':1}}
    def snapshot(self):return self.data.copy()

def test_unverified_preview_is_not_executable():
    arm=Arm();r=ReturnDefault(arm,lambda:True)
    p=r.preview('owner')
    assert p['checked'] is False and p['blockers']
    assert np.allclose(p['preview'][0],arm.model.fk(arm.data['joints_deg'])['points_m'])
    assert np.allclose(p['preview'][-1],arm.model.fk(arm.data['reference']['joints_deg'])['points_m'])
    with pytest.raises(ValueError):r.execute('owner',p['id'])
    assert not r.snapshot()['executing']

def test_missing_or_changed_start_rejects_before_action():
    arm=Arm();r=ReturnDefault(arm,lambda:False)
    display=r.preview('a')
    assert not display['checked']
    assert any('차체 정지' in b for b in display['blockers'])
    r=ReturnDefault(arm,lambda:True);p=r.preview('a')
    with pytest.raises(ValueError):r.execute('other',p['id'])
    # Simulate a verified planner result but mutate start state afterwards.
    r.validation_blockers=lambda:[];r.state='ready';r.plan['checked']=True
    arm.data['joints_deg'][0]=2
    with pytest.raises(ValueError,match='시작 자세'):r.execute('a',p['id'])

def test_trajectory_validation_rejects_bad_limits_speed_and_endpoint():
    limits=[[-1,1]]*6;start=np.zeros(6);goal=np.ones(6)*.1
    pts=[{'positions':start.tolist(),'time':0.},{'positions':goal.tolist(),'time':2.}]
    validate_points(pts,limits,start,goal)
    for bad in [float('nan'),2.]:
        broken=[dict(x) for x in pts];broken[-1]['positions']=[bad]*6
        with pytest.raises(ValueError):validate_points(broken,limits,start,goal)
    fast=[dict(x) for x in pts];fast[-1]['time']=.1
    with pytest.raises(ValueError,match='속도'):validate_points(fast,limits,start,goal)

def test_default_change_and_plan_age_cannot_execute():
    arm=Arm();r=ReturnDefault(arm,lambda:True);p=r.preview('a')
    r.validation_blockers=lambda:[];r.state='ready';r.plan['checked']=True
    arm.data['reference']['joints_deg'][1]=21
    with pytest.raises(ValueError,match='default가 변경'):r.execute('a',p['id'])
    r.plan['created']=time.monotonic()-31
    with pytest.raises(ValueError,match='만료'):r.execute('a',p['id'])


def test_real_planner_preview_remains_blocked_without_installation_validation():
    arm=Arm();r=ReturnDefault(arm,lambda:True);r.planner_ready=True
    called=[]
    def planner(start,goal):
        called.append(True)
        return object(),[{'positions':start.tolist(),'time':0.},{'positions':goal.tolist(),'time':10.}]
    r.moveit_plan=planner
    p=r.preview('owner')
    assert called and p['kind'].startswith('MoveIt') and not p['checked']
    with pytest.raises(ValueError):r.execute('owner',p['id'])


def test_fixed_stand_is_independent_of_scout_but_keeps_geometry_gates():
    arm=Arm();r=ReturnDefault(arm,lambda:False,mounting_mode='fixed')
    p=r.preview('fixed-owner')
    assert r.base_check() and r.snapshot()['mounting_mode']=='fixed'
    assert not any('차체 정지' in b for b in p['blockers'])
    assert any('스탠드' in b for b in p['blockers'])
    assert not p['checked']
    with pytest.raises(ValueError):r.execute('fixed-owner',p['id'])

def test_unknown_mount_type_cannot_silently_disable_base_interlock():
    with pytest.raises(ValueError):ReturnDefault(Arm(),lambda:False,mounting_mode='typo')
