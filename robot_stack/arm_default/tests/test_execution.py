"""Offline tests only: all worker hardware entry points are replaced by fakes."""
import contextlib,copy,hashlib,json,math,tempfile,time,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from execution_profile import segment_duration,sample_at,validate_execution_plan,MAX_SPEED,MAX_ACCELERATION,MAX_JERK,RECOVERY_LIMITS
from physical_return import PhysicalReturn
import execute_return as worker

def plan(end_deg=1.,recovery_deg=None):
    """Joint-0 move start -> end_deg with the current execution profile. recovery_deg: first segment (0 -> recovery_deg)
    is an initial-overlap escape timed with RECOVERY_LIMITS, like live_preview.py builds escape candidates."""
    start=[0,10,-20,0,0,0];points=[0.]+([recovery_deg] if recovery_deg else [])+[end_deg]
    segments=[];times=[0.];cursor=0.;recovery_end=None
    for i,(a0,a1) in enumerate(zip(points[:-1],points[1:])):
        a=list(start);a[0]=a0;b=list(start);b[0]=a1
        limits=RECOVERY_LIMITS if recovery_deg and i==0 else (MAX_SPEED,MAX_ACCELERATION,MAX_JERK)
        span=segment_duration(np.radians(np.subtract(b,a)),*limits)
        segments.append({'start_s':cursor,'duration_s':span,'start_deg':a,'end_deg':b})
        n=int(math.ceil(abs(a1-a0)/.01))+1          # 0.01 deg mean spacing keeps the quintic peak step under 0.05 deg
        times+=np.linspace(cursor,cursor+span,n)[1:].tolist();cursor+=span
        if recovery_deg and i==0:recovery_end=len(times)-1
    p={'status':'clear','escape_rule':{'accepted_for_preview':True},'sample_checks':[{'violations':[]} for _ in times],
       'max_velocity_rad_s':MAX_SPEED,'max_acceleration_rad_s2':MAX_ACCELERATION,'max_jerk_rad_s3':MAX_JERK,'motion_segments':segments,
       'duration_s':cursor,'time_s':times,'positions_deg':[np.degrees(sample_at(segments,t)).tolist() for t in times],
       'start_deg':start,'goal_deg':[end_deg]+start[1:],'captured_at':time.time(),'source_hashes':{},'goal_reference':{'id':'saved'},
       'gripper_aperture_m':.03668,
       'recovery_segment_count':1 if recovery_deg else 0}
    if recovery_deg:p['recovery_end_sample']=recovery_end
    return p

class TimingTests(unittest.TestCase):
    def test_valid_timing_preserves_path_and_acceleration(self):
        p=plan();validate_execution_plan(p)
        for amplitude in (.001,.1,1,3):
            span=segment_duration([amplitude])
            self.assertLessEqual(1.875*amplitude/span,MAX_SPEED+1e-10)
            self.assertLessEqual(5.774*amplitude/span**2,MAX_ACCELERATION+1e-10)
            self.assertLessEqual(60*amplitude/span**3,MAX_JERK+1e-10)
    def test_naive_divide_time_by_15_rejected(self):
        p=plan();p['motion_segments'][0]['duration_s']/=15
        with self.assertRaisesRegex(ValueError,'한계'):validate_execution_plan(p)
    def test_collision_and_tampered_samples_rejected(self):
        for change in ('collision','sample','escape'):
            p=plan()
            if change=='collision':p['sample_checks'][50]['violations']=[{'kind':'self'}]
            elif change=='sample':p['positions_deg'][50][0]+=.01
            else:p['status']='escape_candidate'
            with self.assertRaises(ValueError):validate_execution_plan(p)

class ConsentTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.now=100.;self.p=plan()
        self.arm={'interface':'can-test','connected':True,'capture_ready':True,'joints_deg':self.p['start_deg'],'reference':self.p['goal_reference'],'status':{'control_mode':1,'teach_status':0},'drivers_ready':True}
        self.base={'observed':False,'fresh':False,'moving':False,'other_control':False}
        self.job={'state':'completed','id':'test-plan','result':self.p}
        self.m=PhysicalReturn(self.temp.name,SimpleNamespace(snapshot=lambda:self.arm),SimpleNamespace(snapshot=lambda:self.job),lambda:self.base,clock=lambda:self.now)
        self.m.link_ok=lambda:True
    def test_default_off_and_start_requires_consent(self):
        self.assertFalse(self.m.snapshot('owner')['enabled'])
        with patch('physical_return.subprocess.Popen',side_effect=AssertionError('hardware worker forbidden')):
            with self.assertRaises(ValueError):self.m.start('owner','test-plan')
            with self.assertRaises(ValueError):self.m.arm_permission('owner',True,False)
    def test_permission_sends_no_commands_and_expires(self):
        with patch('physical_return.subprocess.Popen',side_effect=AssertionError('hardware worker forbidden')):
            self.assertTrue(self.m.arm_permission('owner',True,True)['enabled'])
            with self.assertRaises(ValueError):self.m.heartbeat('other')
            with self.assertRaises(ValueError):self.m.start('owner','changed')
            self.now+=1.1
            with self.assertRaises(ValueError):self.m.heartbeat('owner')
            with self.assertRaises(ValueError):self.m.start('owner','test-plan')
    def test_teaching_disabled_stale_start_and_chassis_block(self):
        for key,value in [('status',{'control_mode':2,'teach_status':2}),('drivers_ready',False),('joints_deg',[1,10,-20,0,0,0])]:
            old=self.arm[key];self.arm[key]=value
            with self.assertRaises(ValueError):self.m.arm_permission('owner',True,True)
            self.arm[key]=old
        self.base.update(observed=True,fresh=False)
        with self.assertRaises(ValueError):self.m.arm_permission('owner',True,True)
        self.base.update(fresh=True,moving=True)
        with self.assertRaises(ValueError):self.m.arm_permission('owner',True,True)

class WorkerTests(unittest.TestCase):
    def exercise(self,mode):
        # These patches replace every hardware-opening function before run().
        import sys
        sys.path.insert(0,str(worker.ROOT/'execution_vendor'))
        from capstone_mobile import canbus
        recovery=mode in ('recover','recover_bad')
        # expired: the move must outlast the 1 s lease so expiry happens mid-motion (a 1 deg move takes 0.64 s now)
        p=plan(10. if mode=='expired' else 1.,.5 if recovery else None);now=[100.];q=[np.radians(p['start_deg'])];events=[];locked=[False]
        if mode == 'changed_start':q[0][-1] += np.radians(.30)
        elif mode == 'small_start_error':q[0][-1] += np.radians(.172)
        if mode in ('forced', 'forced_gripper_off'):
            p.update(status='forced', force_requested=True, keep_gripper_open=True)
        if recovery:
            p['status']='escape_candidate';p['escape_rule'].update(initially_in_violation=True,final_clear=True,new_violation=False,worsened=False)
            for row,angles in zip(p['sample_checks'],p['positions_deg']):
                gap=-.002+.4*np.radians(angles[0])
                row['violations']=[{'kind':'environment','link':'link2','other':'basket','clearance_m':gap+.01,'required_m':.01}] if gap<0 else []
        @contextlib.contextmanager
        def fake_lock(_):
            locked[0]=True;events.append('lock')
            try:yield
            finally:locked[0]=False;events.append('unlock')
        class Fake:
            def __init__(self,*args):
                self.driver=SimpleNamespace(set_speed_percent=lambda n:events.append(('speed',n)))
                self.limit_records=[{'max_velocity_rad_s':3.,'max_acceleration_rad_s2':5.}]*6
            def connect(self):events.append('connect')
            def preflight(self):return self.pose()
            def validate_pose(self,*args):pass
            def pose(self,**kwargs):
                if mode=='stale' and now[0]>100.2:raise RuntimeError('stale feedback')
                if mode=='following' and now[0]>100.2:q[0]=np.radians(p['start_deg'])+0.03
                ctrl=2 if mode=='teaching' or mode=='mode_loss' and now[0]>100.2 else 1
                width = .04 if mode == 'changed_width' or mode == 'width_loss' and now[0] > 100.2 else .03668
                return SimpleNamespace(joints=q[0],enabled=(True,)*6,ctrl_mode=ctrl,gripper_m=width,
                                       gripper_enabled=mode != 'forced_gripper_off' or now[0] <= 100.2)
            def command(self,joints,grip,force,**kwargs):
                assert locked[0] and kwargs['move_gripper'] is False
                events.append(('command',now[0]))
                if mode!='following':q[0]=np.asarray(joints)
            def disconnect(self):assert locked[0];events.append('disconnect')
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'plan.json').write_text(json.dumps(p))
            (folder/'request.json').write_text(json.dumps({'execute':True,'operator_confirmed':True,'allow_initial_overlap':recovery,'token':'test','plan_sha256':hashlib.sha256((folder/'plan.json').read_bytes()).hexdigest()}))
            def lease():worker.atomic(folder/'lease.json',{'token':'test','allow':True,'deadline':now[0]+1,'base_safe':True})
            lease()
            def sleep(dt):
                now[0]+=max(dt,.001)
                if mode!='expired':lease()
                if mode=='stop' and now[0]>100.2:(folder/'stop').touch()
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(canbus,'adapter_lock',fake_lock))
                stack.enter_context(patch.object(canbus,'find_adapter',return_value='fake-no-device'))
                stack.enter_context(patch.object(canbus,'require_link',return_value=None))
                gap = (lambda a: np.array([-.003 if mode == 'recover_bad' and now[0] > 100.2 else -.002+.4*a[0]])) if recovery else (lambda _: np.ones(3))
                geom = SimpleNamespace(distances=gap, path_distances=lambda poses: (np.asarray([gap(q) for q in poses]), None))
                geometry = stack.enter_context(patch('recovery_planner.return_geometry',return_value=geom))
                stack.enter_context(patch('default_pose.configuration',return_value=(None,None,np.zeros(6),None,None)))
                stack.enter_context(patch.object(worker.signal,'signal'))
                result=worker.run(folder,session_factory=Fake,clock=lambda:now[0],sleep=sleep)
                if p['status'] == 'forced':geometry.assert_not_called()
        self.assertEqual(events[-2:],['disconnect','unlock'])
        if mode in ('complete','recover','forced','small_start_error'):self.assertEqual(result['state'],'completed')
        elif mode in ('teaching', 'changed_width', 'changed_start'):
            self.assertEqual(result['state'], 'blocked')
            self.assertFalse(any(isinstance(e,tuple) for e in events))
        elif mode in ('stale','mode_loss'):self.assertEqual(result['state'],'stop_unconfirmed');self.assertFalse(result.get('hold_command_sent',False))
        else:self.assertEqual(result['state'],'stopped');self.assertTrue(result['hold_command_sent'])
        if mode == 'changed_start':self.assertEqual(result['code'],'START_POSE_CHANGED')
        if mode == 'forced_gripper_off':self.assertIn('그리퍼 개방 토크',result['stop_cause'])
    def test_mocked_recovery_completes(self):self.exercise('recover')
    def test_mocked_recovery_worsening_stops(self):self.exercise('recover_bad')
    def test_mocked_complete(self):self.exercise('complete')
    def test_forced_path_runs_without_cad_gate(self):self.exercise('forced')
    def test_forced_path_still_checks_gripper_enable(self):self.exercise('forced_gripper_off')
    def test_mocked_stop(self):self.exercise('stop')
    def test_small_start_pose_difference_is_accepted(self):self.exercise('small_start_error')
    def test_start_pose_change_before_motion_is_retryable(self):self.exercise('changed_start')
    def test_gripper_width_change_before_motion_blocks_run(self):self.exercise('changed_width')
    def test_gripper_width_change_during_motion_stops_run(self):self.exercise('width_loss')
    def test_mocked_expired_browser(self):self.exercise('expired')
    def test_mocked_teaching_blocks_all_motion(self):self.exercise('teaching')
    def test_mocked_feedback_loss_no_blind_hold(self):self.exercise('stale')
    def test_mocked_mode_loss_no_takeover(self):self.exercise('mode_loss')
    def test_mocked_following_error(self):
        self.exercise('following')

if __name__=='__main__':unittest.main()
