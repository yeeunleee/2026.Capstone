import unittest
from recovery_guard import RecoveryGuard,MEASURED_RECOVERY_TOLERANCE_M
class FeedbackTests(unittest.TestCase):
 def test_feedback_tick_does_not_stop_but_planned_worsening_does(self):
  live=RecoveryGuard([-.01,.01],MEASURED_RECOVERY_TOLERANCE_M);live.check([-.0100047,.01])
  with self.assertRaises(ValueError):RecoveryGuard([-.01,.01]).check([-.0100047,.01])
 def test_non_cumulative_budget(self):
  g=RecoveryGuard([-.01],MEASURED_RECOVERY_TOLERANCE_M)
  for n in (1,2,3):g.check([-.01-n*.000005])
  with self.assertRaises(ValueError) as raised:g.check([-.010025])
  self.assertAlmostEqual(raised.exception.details['worsening_m'],.000025)
 def test_new_pair_still_blocked(self):
  with self.assertRaises(ValueError):RecoveryGuard([-.01,.01],MEASURED_RECOVERY_TOLERANCE_M).check([-.009,-.000001])
 def test_reentry_after_confident_clearance_blocked(self):
  g=RecoveryGuard([-.01],MEASURED_RECOVERY_TOLERANCE_M);g.check([.00003])
  with self.assertRaises(ValueError):g.check([-.000001])
 def test_no_infinite_tolerance(self):
  with self.assertRaises(ValueError):RecoveryGuard([-.01],.001)
 # "초기 간섭 완전 허용": initial overlaps unlimited, pairs clear at start still blocked
 def test_full_allow_initial_pair_unlimited(self):
  g=RecoveryGuard([-.01,.01],MEASURED_RECOVERY_TOLERANCE_M,worsening_budget_m=float('inf'))
  g.check([-.05,.01]);g.check([.001,.01]);g.check([-.03,.01])   # worsens 40mm, clears, re-touches: allowed
  g.check([.001,.01]);g.finish()
 def test_full_allow_new_pair_blocked(self):
  g=RecoveryGuard([-.01,.01],MEASURED_RECOVERY_TOLERANCE_M,worsening_budget_m=float('inf'))
  with self.assertRaises(ValueError) as raised:g.check([-.01,-.000001])
  self.assertEqual(raised.exception.details['pair'],1);self.assertIsNone(raised.exception.details['worsening_budget_m'])
 def test_full_allow_must_still_clear_at_goal(self):
  g=RecoveryGuard([-.01],MEASURED_RECOVERY_TOLERANCE_M,worsening_budget_m=float('inf'));g.check([-.02])
  with self.assertRaises(ValueError):g.finish()
 def test_finite_budget_above_2mm_rejected(self):
  with self.assertRaises(ValueError):RecoveryGuard([-.01],MEASURED_RECOVERY_TOLERANCE_M,worsening_budget_m=.003)
if __name__=='__main__':unittest.main()
