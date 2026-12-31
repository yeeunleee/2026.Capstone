import unittest
from types import SimpleNamespace
import numpy as np
from unittest.mock import patch
from physical_return import PhysicalReturn
from hold_position import activate

LIMITS=[(-2.6,2.6),(0.,3.14),(-2.967,0.),(-1.74,1.74),(-1.22,1.22),(-2.09,2.09)]
def validate(joints,grip):
    for i,(v,(lo,hi)) in enumerate(zip(joints,LIMITS),1):
        if not lo-1e-8<=v<=hi+1e-8:raise RuntimeError(f'Joint {i} is outside validated software limits')

class HoldTests(unittest.TestCase):
    def exercise(self,case):
        now=[100.];enabled=[False];events=[];q=np.array([.1,.2,-.3,.1,.2,.1]);mode=[2 if case=='teaching' else 0]
        def pose(**kw):
            current=q.copy()
            if case=='drift' and enabled[0]:current[0]+=.02
            return SimpleNamespace(joints=current,enabled=(enabled[0],)*6,ctrl_mode=mode[0])
        def command(target,*args,**kw):
            np.testing.assert_array_equal(target,q);assert kw['move_gripper'] is False;events.append('seed')
        def enable():events.append('enable');enabled[0]=case!='timeout'
        def set_mode(_):events.append('mode');mode[0]=1
        def guard():
            if case=='cancel' and 'seed' in events:raise RuntimeError('cancelled')
        session=SimpleNamespace(preflight=pose,pose=pose,observe_pose=pose,validate_metadata=lambda:None,limits=LIMITS,validate_pose=validate,command=command,
            driver=SimpleNamespace(set_speed_percent=lambda _:events.append('speed'),set_motion_mode=set_mode,enable=enable,OPTIONS=SimpleNamespace(MOTION_MODE=SimpleNamespace(J='j'))))
        report={'motion_commands_sent':False,'torque_commands_sent':False};saved=[]
        call=lambda:activate(session,guard,report,lambda r:saved.append(dict(r)),clock=lambda:now[0],sleep=lambda dt:now.__setitem__(0,now[0]+dt))
        if case=='ok':
            call();self.assertEqual(events,['speed','mode','seed','enable']);self.assertTrue(report['hold_verified']);self.assertEqual(report['state'],'completed')
        else:
            with self.assertRaises((ValueError,RuntimeError)):call()
            self.assertFalse(report.get('hold_verified',False))
            if case=='teaching':self.assertEqual(events,[])
            if case=='cancel':self.assertNotIn('enable',events)
    def test_current_pose_only_before_enable(self):self.exercise('ok')
    def test_teaching_no_commands(self):self.exercise('teaching')
    def test_cancel_before_enable(self):self.exercise('cancel')
    def test_activation_drift_rejected(self):self.exercise('drift')
    def test_missing_enable_feedback_rejected(self):self.exercise('timeout')

class HoldConsentTests(unittest.TestCase):
    def test_no_worker_without_explicit_confirmation_and_matching_lease(self):
        now=[100.];a={'capture_ready':True,'status':{'control_mode':0,'teach_status':0},'drivers':{i:{'enabled':False,'fault_bits':0} for i in range(6)}}
        manager=PhysicalReturn('.',SimpleNamespace(snapshot=lambda:a),SimpleNamespace(snapshot=lambda:{'state':'idle'}),lambda:{},clock=lambda:now[0]);manager.link_ok=lambda:True
        with patch('physical_return.subprocess.Popen',side_effect=AssertionError('No worker should launch')):
            with self.assertRaises(ValueError):manager.start_hold('owner')
            with self.assertRaises(ValueError):manager.hold_permission('owner',False)
            manager.hold_permission('owner',True)
            with self.assertRaises(ValueError):manager.start_hold('other')
            with self.assertRaises(ValueError):manager.start('owner','any-return-plan')
            now[0]+=1.1
            with self.assertRaises(ValueError):manager.start_hold('owner')
    def test_teaching_and_partial_enable_block_permission(self):
        a={'capture_ready':True,'status':{'control_mode':2,'teach_status':2},'drivers':{i:{'enabled':False,'fault_bits':0} for i in range(6)}}
        manager=PhysicalReturn('.',SimpleNamespace(snapshot=lambda:a),SimpleNamespace(snapshot=lambda:{}),lambda:{});manager.link_ok=lambda:True
        with self.assertRaises(ValueError):manager.hold_permission('owner',True)
        a['status']={'control_mode':0,'teach_status':0};a['drivers'][0]['enabled']=True
        with self.assertRaises(ValueError):manager.hold_permission('owner',True)

class J3RestTests(unittest.TestCase):
    """Torque-off folded arm with J3 sagging just above 0 deg (attached S-V1.5-8 arm, 2026-11-25)."""
    def run_case(self,j3,j2=.05):
        now=[100.];enabled=[False];sent=[];mode=[0];q=np.array([.08,j2,j3,-.09,.52,.27])
        def pose(**kw):
            if enabled[0] and sent: q[:]=q+np.clip(np.asarray(sent[-1])-q,-.002,.002)   # joints move toward the target
            return SimpleNamespace(joints=q.copy(),enabled=(enabled[0],)*6,ctrl_mode=mode[0])
        def command(target,*a,**k): validate(target,0.);sent.append(list(target))
        session=SimpleNamespace(pose=pose,observe_pose=pose,validate_metadata=lambda:None,limits=LIMITS,validate_pose=validate,command=command,
            driver=SimpleNamespace(set_speed_percent=lambda _:None,set_motion_mode=lambda _:mode.__setitem__(0,1),enable=lambda:enabled.__setitem__(0,True),OPTIONS=SimpleNamespace(MOTION_MODE=SimpleNamespace(J='j'))))
        report={'motion_commands_sent':False,'torque_commands_sent':False}
        activate(session,lambda:None,report,lambda r:None,clock=lambda:now[0],sleep=lambda dt:now.__setitem__(0,now[0]+dt))
        return report,sent,q
    def test_small_j3_excess_enters_one_degree_inside(self):
        report,sent,q=self.run_case(np.radians(1.2))
        self.assertTrue(report['hold_verified']);self.assertAlmostEqual(sent[0][2],-np.radians(1.),places=6)
        self.assertLessEqual(q[2],0.);self.assertEqual(sent[0][0],.08)   # other joints keep their measured angles
    def test_large_j3_excess_still_refused(self):
        with self.assertRaises(RuntimeError):self.run_case(np.radians(5.))
    def test_other_joint_outside_still_refused(self):
        with self.assertRaises(RuntimeError):self.run_case(-.3,j2=-.05)

if __name__=='__main__':unittest.main()
