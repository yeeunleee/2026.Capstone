import importlib.util
import struct,sys,json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from arm_feedback import ArmMonitor,Model,ROOT

def test_feedback_signed_units_and_no_transmit_api():
    m=ArmMonitor(clock=lambda:100)
    m.decode(0x2a5,struct.pack('>ii',90000,-45000))
    assert m.joints[:2]==[90,-45]
    m.decode(0x2a2,struct.pack('>ii',123000,-20000))
    assert m.pose[:2]==[.123,-.02]
    m.decode(0x2a3,struct.pack('>ii',300000,180000))
    assert m.pose[2:4]==[.3,180]
    m.decode(0x2a1,bytes([2,0,0,2,0,0,0,4]))
    assert m.status['error_code']==4
    assert not hasattr(m,'send')

def test_fk_rigid_rotations_and_base_yaw():
    model=Model(ROOT/'models/piper.urdf')
    a=model.fk([0,40,-60,0,10,0]);b=model.fk([90,40,-60,0,10,0])
    R=np.array(a['flange_rotation'])
    assert np.allclose(R.T@R,np.eye(3)) and np.isclose(np.linalg.det(R),1)
    p=np.array(a['flange_xyz_m']);q=np.array(b['flange_xyz_m'])
    assert np.allclose(q,[-p[1],p[0],p[2]],atol=1e-7)
    assert np.allclose(np.linalg.norm(np.diff(np.array(a['points_m']),axis=0),axis=1),[.123,0,.28503,np.hypot(.02198,.25075),0,np.hypot(.000088259,.091)])

def test_stale_blocks_capture_and_capture_is_data_only(tmp_path):
    now=[100.];m=ArmMonitor(clock=lambda:now[0]);m.set_connection(True);m.reference_path=tmp_path/'default.json';m.reference=None
    with pytest.raises(ValueError):m.capture()
    for i in range(40):
        now[0]+=.05
        for cid in range(0x2a5,0x2a8):m.decode(cid,struct.pack('>ii',0,0))
        m.decode(0x2a1,bytes(8))
    assert m.snapshot()['capture_ready']
    r=m.capture();assert r['motion_executed'] is False
    assert json.loads(m.reference_path.read_text())['joints_deg']==[0]*6
    now[0]+=1
    assert not m.snapshot()['connected']
    with pytest.raises(ValueError):m.capture()


def test_high_rate_feedback_keeps_full_stationary_window():
    now=[100.];m=ArmMonitor(clock=lambda:now[0]);m.set_connection(True)
    for i in range(2000):
        now[0]+=.001
        for cid in range(0x2a5,0x2a8):m.decode(cid,struct.pack('>ii',1000,2000))
        m.decode(0x2a1,bytes(8))
    assert m.snapshot()['stationary']
    assert m.snapshot()['capture_ready']
    # A real movement within the observation interval still prevents capture.
    m.decode(0x2a5,struct.pack('>ii',2000,2000))
    report=m.snapshot()
    assert not report['capture_ready']
    assert report['capture_diagnostics']['failed_checks']==['joint_motion']
    assert report['capture_diagnostics']['joint_span_deg']==[1.,0.,0.,0.,0.,0.]
    assert '1번 관절' in report['capture_reason'] and '1.000°' in report['capture_reason']


def test_snapshot_ages_feedback_received_while_waiting_for_lock():
    now = [100.]
    monitor = ArmMonitor(clock=lambda: now[0])
    monitor.set_connection(True)
    for _ in range(40):
        now[0] += .05
        for can_id in range(0x2a5, 0x2a8):
            monitor.decode(can_id, bytes(8))
        monitor.decode(0x2a1, bytes(8))

    original_lock = monitor.lock

    class FeedbackBeforeSnapshot:
        def __enter__(self):
            monitor.lock = original_lock
            with original_lock:
                now[0] += .001
                for can_id in range(0x2a5, 0x2a8):
                    monitor.decode(can_id, bytes(8))
                monitor.decode(0x2a1, bytes(8))
            original_lock.acquire()

        def __exit__(self, *args):
            original_lock.release()

    monitor.lock = FeedbackBeforeSnapshot()
    report = monitor.snapshot()
    assert report['capture_ready']
    assert report['age'] == 0.
    assert report['capture_diagnostics']['arm_status_age_s'] == 0.


def test_arm_plan_error_reports_stale_status_separately(tmp_path):
    from preview_jobs import ArmPlanFeedbackError, PreviewJobs

    now=[100.]; m=ArmMonitor(clock=lambda:now[0]); m.set_connection(True)
    m.decode(0x2a1,bytes(8))
    for _ in range(40):
        now[0]+=.05
        for cid in range(0x2a5,0x2a8): m.decode(cid,struct.pack('>ii',0,0))
    report=m.snapshot()
    assert report['connected'] and report['stationary']

    with pytest.raises(ArmPlanFeedbackError,match='팔 상태 피드백이 2.000초') as error:
        PreviewJobs(tmp_path).start(report)

    assert error.value.diagnostics['failed_checks']==['arm_status_feedback']
    assert error.value.diagnostics['joint_feedback_age_s']=={'J1–J2':0.,'J3–J4':0.,'J5–J6':0.}
    assert error.value.diagnostics['arm_status_age_s']==2.


@pytest.fixture
def arm_camera_module(monkeypatch):
    pytest.importorskip('navigation_arm_interfaces.action')
    monkeypatch.setitem(sys.modules,'default_profiles',SimpleNamespace(park_joints_deg=lambda: [0.]*6,
                                                                      active=lambda:'base'))
    spec=importlib.util.spec_from_file_location('arm_camera_log_test',ROOT/'arm_camera.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('joint,tolerance', enumerate((2., 2., 2., 2., 3., 2.)))
def test_camera_drive_pose_uses_joint_tolerance(arm_camera_module, joint, tolerance):
    target = [10.] * 6
    joints = target.copy()
    view = SimpleNamespace(arm=SimpleNamespace(snapshot=lambda: {
        'connected': True, 'joints_deg': joints, 'reference': {'joints_deg': target},
    }))
    camera = arm_camera_module.ArmCamera(view)

    joints[joint] += tolerance
    assert camera.state() == 'drive'
    joints[joint] -= 2 * tolerance
    assert camera.state() == 'drive'
    joints[joint] -= .01
    assert camera.state() == 'other'


def test_camera_drive_tolerance_does_not_accept_failed_return(arm_camera_module):
    camera = arm_camera_module.ArmCamera(SimpleNamespace())
    camera.error = 'Scout 정지 피드백 수신 지연'
    assert camera.state() == 'failed'


def test_camera_logs_the_actual_plan_snapshot_and_short_reason(arm_camera_module):
    from preview_jobs import ArmPlanFeedbackError

    view=SimpleNamespace(node=Mock(),ensure_arm_drivers=Mock())
    camera=arm_camera_module.ArmCamera(view)
    camera.wait_for_stopped_base=Mock()
    camera.cancel_requested=Mock()
    camera.cancel_requested.is_set.return_value=False
    diagnostics={'failed_checks':['joint_motion'],'joint_span_deg':[0.,.312,0.,0.,0.,0.]}
    reason='최근 1초 동안 2번 관절이 0.312° 변했습니다.'
    camera.execute_pose=Mock(side_effect=ArmPlanFeedbackError(reason,diagnostics))

    camera.run('look_down')

    assert camera.error==reason
    line=view.node.get_logger().error.call_args.args[0]
    assert json.loads(line.split('ARM_PLAN_FEEDBACK ',1)[1])==diagnostics


def test_camera_executes_requested_pose_after_feedback_recovers(arm_camera_module, monkeypatch):
    from preview_jobs import ArmPlanFeedbackError

    stale, fresh = {'capture_ready': False}, {'capture_ready': True}
    result = SimpleNamespace(success=True)
    handle = Mock(accepted=True)
    client = Mock()
    jobs = Mock()
    jobs.start.side_effect = [ArmPlanFeedbackError('stale', {
        'link_enabled': True, 'failed_checks': ['joint_feedback'],
    }), {'id': 'fresh-plan'}]
    jobs.snapshot.return_value = {'id': 'fresh-plan', 'state': 'completed'}
    view = SimpleNamespace(arm=Mock(), physical=SimpleNamespace(jobs=jobs), return_client=client)
    view.arm.snapshot.side_effect = [stale, fresh]
    camera = arm_camera_module.ArmCamera(view)
    camera.cancel_requested = Mock()
    camera.cancel_requested.is_set.return_value = False
    monkeypatch.setattr(arm_camera_module, 'wait', Mock(side_effect=[handle, SimpleNamespace(result=result)]))
    target = [0.] * 6

    assert camera.execute_pose(target) is result
    assert [call.args[0] for call in jobs.start.call_args_list] == [stale, fresh]
    client.send_goal_async.assert_called_once()
    assert client.send_goal_async.call_args.args[0].plan_id == 'fresh-plan'


@pytest.mark.parametrize('code,confirmed,retry', [
    ('BASE_FEEDBACK_LOST', True, True),
    ('BASE_FEEDBACK_LOST', False, False),
    ('BASE_MOVING', True, False),
    ('BASE_OTHER_CONTROL', True, False),
])
def test_drive_pose_replans_only_after_confirmed_feedback_stop(arm_camera_module, code, confirmed, retry):
    view = SimpleNamespace(node=Mock(), ensure_arm_drivers=Mock())
    camera = arm_camera_module.ArmCamera(view)
    camera.wait_for_stopped_base = Mock()
    camera.cancel_requested = Mock()
    camera.cancel_requested.is_set.return_value = False
    stopped = SimpleNamespace(success=False, code=code, stop_confirmed=confirmed,
                              motion_commands_sent=True, message='정지')
    camera.execute_pose = Mock(side_effect=[stopped, SimpleNamespace(success=True)])

    camera.run('drive')

    assert camera.execute_pose.call_count == (2 if retry else 1)
    if retry:
        camera.wait_for_stopped_base.assert_any_call(arm_camera_module.BASE_RECOVERY_STABLE_S)
        assert camera.error is None
    else:
        assert camera.error == '정지'


def test_operator_arm_stop_prevents_replan_after_feedback_recovers(arm_camera_module):
    return_action = SimpleNamespace(stop_requested=Mock())
    return_action.stop_requested.is_set.return_value = True
    view = SimpleNamespace(node=Mock(), ensure_arm_drivers=Mock(), returning=return_action)
    camera = arm_camera_module.ArmCamera(view)
    camera.wait_for_stopped_base = Mock()
    camera.execute_pose = Mock(return_value=SimpleNamespace(success=False, code='BASE_FEEDBACK_LOST',
                                                             stop_confirmed=True, motion_commands_sent=True))

    camera.run('drive')

    camera.execute_pose.assert_called_once()


@pytest.mark.parametrize('mode', ['timeout', 'fault', 'cancel'])
def test_camera_wait_ends_without_an_execution_request(arm_camera_module, monkeypatch, mode):
    from preview_jobs import ArmPlanFeedbackError

    now = [100.]
    monkeypatch.setattr(arm_camera_module, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    failed_check = 'arm_status_fault' if mode == 'fault' else 'stationary_samples'
    error = ArmPlanFeedbackError('feedback check failed', {'link_enabled': True, 'failed_checks': [failed_check]})
    jobs = Mock()
    jobs.start.side_effect = error
    view = SimpleNamespace(arm=Mock(), physical=SimpleNamespace(jobs=jobs), return_client=Mock())
    camera = arm_camera_module.ArmCamera(view)
    camera.cancel_requested = Mock()
    camera.cancel_requested.is_set.side_effect = lambda: mode == 'cancel' and now[0] > 100.

    def advance(seconds):
        now[0] += seconds

    camera.cancel_requested.wait.side_effect = advance
    with pytest.raises(InterruptedError if mode == 'cancel' else ArmPlanFeedbackError):
        camera.execute_pose([0.] * 6)

    expected_wait = {'timeout': arm_camera_module.ARM_PLAN_FEEDBACK_WAIT_S, 'fault': 0., 'cancel': .1}
    assert now[0] - 100. == pytest.approx(expected_wait[mode])
    view.return_client.send_goal_async.assert_not_called()


def test_feedback_ignored_until_operator_connects():
    # The arm link is opened only from the operator page (set_connection); until then nothing counts as connected.
    now=[100.];m=ArmMonitor(clock=lambda:now[0])
    for i in range(40):
        now[0]+=.05
        for cid in range(0x2a5,0x2a8):m.decode(cid,struct.pack('>ii',0,0))
        m.decode(0x2a1,bytes(8))
    s=m.snapshot();assert not s['connected'] and not s['capture_ready']
    with pytest.raises(ValueError):m.capture()
    m.set_connection(False);assert m.error


def test_zero_filled_gripper_frame_is_not_valid_closure():
    m=ArmMonitor(clock=lambda:100)
    m.decode(0x2a8,bytes(8))
    assert m.gripper['value']==0
    assert not m.gripper['position_valid']
    assert m.gripper['raw_hex']=='0000000000000000'
    assert not m.gripper['driver_enabled'] and not m.gripper['homed']

def test_gripper_position_valid_without_faults_homing_reported_only():
    m=ArmMonitor(clock=lambda:100)
    for status,valid in [(0,True),(0x80,True),(0xc0,True),(0x90,False),(0x10,False)]:
        m.decode(0x2a8,struct.pack('>ihBB',25000,0,status,0))
        assert m.gripper['value']==pytest.approx(.025)
        assert m.gripper['position_valid'] is valid
        assert m.gripper['homed'] is bool(status&0x80)
    m.decode(0x2a8,struct.pack('>ihBB',0,0,0x80,0))
    assert m.gripper['position_valid']  # genuine zero with homing differs from all-zero payload
