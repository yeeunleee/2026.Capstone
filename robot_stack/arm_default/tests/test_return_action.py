import threading,time,unittest
from types import SimpleNamespace as S
from unittest.mock import patch
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import json
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"control_center"))  # return_action.py moved there
try:from return_action import ReturnAction,GoalResponse
except ImportError as e:  # arm_default/run.bash test replaces PYTHONPATH (no ROS); run it with ROS + arm_action_ws sourced
    raise unittest.SkipTest(f"needs rclpy + navigation_arm_interfaces: {e}")
class Handle:
 def __init__(self,execute=False,confirmed=False,plan_id='',cancel=False):self.request=S(execute=execute,operator_confirmed=confirmed,plan_id=plan_id);self.is_cancel_requested=cancel;self.outcome=None;self.feedback=[]
 def publish_feedback(self,f):self.feedback.append(f)
 def succeed(self):self.outcome='success'
 def abort(self):self.outcome='abort'
 def canceled(self):self.outcome='cancel'
class Tests(unittest.TestCase):
 def make(self,status='clear'):
  job={'state':'completed','id':'plan1','result':{'status':status,'duration_s':1}}
  jobs=S(snapshot=lambda:job,start=lambda _:None)
  p=S(lock=threading.RLock(),owner=None,deadline=0,clock=time.monotonic,busy=lambda:False,allow_initial_overlap=False,plan_id=None)
  self.starts=[];p.stop=lambda **k:None
  def permit(owner,*a,**k):p.owner=owner;p.permission=(a,k)
  p.arm_permission=permit;p.start=lambda *a:self.starts.append(a)
  p.snapshot=lambda *_:{'state':'completed','hold_command_sent':True,'motion_commands_sent':True,'message':'done'}
  with patch('return_action.ActionServer'):
   server=ReturnAction(None,S(snapshot=lambda:{}),jobs,p)
  return server,p,job
 def test_preview_no_motion(self):
  s,p,j=self.make();h=Handle();self.assertEqual(s.goal(h.request),GoalResponse.ACCEPT);r=s.execute(h)
  self.assertTrue(r.success);self.assertEqual(r.code,'PLANNED');self.assertFalse(r.motion_commands_sent);self.assertEqual(self.starts,[])
 def test_actual_requires_explicit_confirmation(self):
  s,p,j=self.make();self.assertEqual(s.goal(Handle(True).request),GoalResponse.REJECT)
 def test_recovery_defaults_to_both_overlap_permissions(self):
  s,p,j=self.make('escape_candidate');h=Handle(True,True)
  self.assertEqual(s.goal(h.request),GoalResponse.ACCEPT);r=s.execute(h)
  self.assertTrue(r.success);self.assertEqual(len(self.starts),1)
  self.assertTrue(p.permission[0][2]);self.assertTrue(p.permission[1]['allow_initial_worsening'])
 def test_approved_overlap_reuses_shared_worker(self):
  s,p,j=self.make('escape_candidate');p.owner='web';p.deadline=time.monotonic()+1;p.allow_initial_overlap=True;p.plan_id='plan1'
  h=Handle(True,True,'plan1');self.assertEqual(s.goal(h.request),GoalResponse.ACCEPT);r=s.execute(h)
  self.assertTrue(r.success);self.assertEqual(len(self.starts),1)
 def test_clear_return_does_not_request_overlap_permissions(self):
  s,p,j=self.make();h=Handle(True,True,'plan1')
  self.assertEqual(s.goal(h.request),GoalResponse.ACCEPT);r=s.execute(h)
  self.assertTrue(r.success);self.assertEqual(len(self.starts),1)
  self.assertFalse(p.permission[0][2]);self.assertFalse(p.permission[1]['allow_initial_worsening'])
 def test_worker_start_pose_change_is_reported_as_retryable_without_motion(self):
  s,p,j=self.make();h=Handle(True,True,'plan1')
  p.snapshot=lambda *_:{'state':'blocked','code':'START_POSE_CHANGED','motion_commands_sent':False,'message':'pose changed'}
  self.assertEqual(s.goal(h.request),GoalResponse.ACCEPT);r=s.execute(h)
  self.assertEqual(h.outcome,'abort');self.assertEqual(r.code,'START_POSE_CHANGED');self.assertFalse(r.motion_commands_sent)
 def test_feedback_loss_after_hold_is_reported_for_recovery(self):
  server,p,_=self.make()
  handle=Handle(True,True,'plan1')
  p.snapshot=lambda *_:{'state':'stopped','hold_command_sent':True,'motion_commands_sent':True,
                        'base_stop':{'code':'BASE_FEEDBACK_LOST'},'message':'feedback lost'}
  self.assertEqual(server.goal(handle.request),GoalResponse.ACCEPT)
  result=server.execute(handle)
  self.assertEqual(result.code,'BASE_FEEDBACK_LOST')
  self.assertTrue(result.stop_confirmed)
 def test_watch_records_feedback_that_stopped_the_arm(self):
  from physical_return import PhysicalReturn
  feedback={'observed':True,'fresh':False,'moving':False,'other_control':False,
            'feedback_issue':'stale_can_feedback','can_frame_age_s':{'0x221':.31}}
  with TemporaryDirectory() as folder:
   path=Path(folder)
   physical=PhysicalReturn(path,None,None,lambda:feedback,clock=lambda:1.)
   physical.folder=path;physical.owner='test';physical.deadline=2.
   p=S(poll=iter((None,0)).__next__)
   physical.record_recent=lambda *_:None
   physical.watch(path,p)
   stop=json.loads((path/'base_stop.json').read_text())
   self.assertEqual(stop['code'],'BASE_FEEDBACK_LOST')
   self.assertEqual(stop['feedback'],feedback)
   self.assertEqual((path/'stop').read_text(),stop['reason'])
   self.assertFalse(json.loads((path/'lease.json').read_text())['base_safe'])
 def test_second_goal_and_web_commands_blocked(self):
  s,p,j=self.make();s.goal(Handle().request)
  self.assertEqual(s.goal(Handle().request),GoalResponse.REJECT)
  with self.assertRaises(ValueError):s.guard_web('/api/physical-return/start')
  s.guard_web('/api/stop');self.assertTrue(s.stop_requested.is_set())
 def test_cancel_before_execution_sends_nothing(self):
  s,p,j=self.make();h=Handle(cancel=True);s.goal(h.request);r=s.execute(h)
  self.assertEqual(h.outcome,'cancel');self.assertFalse(r.motion_commands_sent);self.assertEqual(self.starts,[])
 def test_web_stop_aborts_instead_of_invalid_cancel_transition(self):
  s,p,j=self.make();h=Handle();s.goal(h.request);s.stop_requested.set();s.execute(h);self.assertEqual(h.outcome,'abort')
 def test_stale_id_rejected(self):
  s,p,j=self.make();h=Handle(True,True,'old');s.goal(h.request);r=s.execute(h);self.assertFalse(r.success);self.assertEqual(self.starts,[])
if __name__=='__main__':unittest.main()
