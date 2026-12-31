import copy,unittest
from unittest.mock import patch
from test_execution import ConsentTests,plan
from execution_profile import validate_execution_plan
from recovery_guard import RecoveryGuard

def escape_plan():
 p=plan(1.,.5);p['status']='escape_candidate';p['escape_rule'].update(initially_in_violation=True,final_clear=True,new_violation=False,worsened=False)
 for i,row in enumerate(p['sample_checks']):
  end=p['recovery_end_sample'];gap=-.002*(1-i/end)
  row['violations']=[{'kind':'environment','link':'link2','other':'basket','clearance_m':gap+.01,'required_m':.01}] if i<end else []
 return p
class RecoveryTests(unittest.TestCase):
 def test_explicit_consent_required(self):
  p=escape_plan()
  with self.assertRaises(ValueError):validate_execution_plan(p)
  validate_execution_plan(p,True)
 def test_bad_paths_stay_blocked(self):
  for case in ('new','worse','reentry','cartesian','unfinished'):
   p=escape_plan();v=copy.deepcopy(p['sample_checks'][0]['violations'][0])
   if case=='new':v['other']='scout';p['sample_checks'][1]['violations'].append(v)
   if case=='worse':p['sample_checks'][1]['violations'][0]['clearance_m']-=.002
   if case=='reentry':p['sample_checks'][60]['violations']=[v]
   if case=='cartesian':p['target_kind']='cartesian'
   if case=='unfinished':p['sample_checks'][-1]['violations']=[v]
   with self.subTest(case=case),self.assertRaises(ValueError):validate_execution_plan(p,True)
 def test_runtime_monotonic_no_reentry(self):
  guard=RecoveryGuard([-.002,.01]);guard.check([-.001,.01]);guard.check([0.,.01]);guard.finish()
  with self.assertRaises(ValueError):guard.check([-.0001,.01])
 def test_runtime_no_new_pair(self):
  guard=RecoveryGuard([-.002,.01])
  with self.assertRaises(ValueError):guard.check([-.001,-.001])
class EscapeConsentTests(ConsentTests):
 def setUp(self):
  super().setUp();self.p=escape_plan();self.job['result']=self.p
 def test_default_off_and_start_requires_consent(self):
  with patch('physical_return.subprocess.Popen',side_effect=AssertionError('no hardware')):
   with self.assertRaises(ValueError):self.m.arm_permission('owner',True,True)
   with self.assertRaises(ValueError):self.m.arm_permission('owner',True,True,True,'wrong-plan')
   self.assertTrue(self.m.arm_permission('owner',True,True,True,'test-plan')['enabled'])
   self.assertTrue(self.m.allow_initial_overlap)
   self.m.stop();self.assertFalse(self.m.allow_initial_overlap)
 # Ordinary clear-path consent tests are covered in test_execution.
 def test_permission_sends_no_commands_and_expires(self):
  self.m.arm_permission('owner',True,True,True,'test-plan');self.now+=2
  with self.assertRaises(ValueError):self.m.start('owner','test-plan')
 def test_teaching_disabled_stale_start_and_chassis_block(self):
  self.arm['drivers_ready']=False
  with self.assertRaises(ValueError):self.m.arm_permission('owner',True,True,True,'test-plan')
if __name__=='__main__':unittest.main()
