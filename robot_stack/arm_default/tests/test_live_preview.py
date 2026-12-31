import unittest
import numpy as np
from live_preview import EscapeCheck

class EscapeRuleTests(unittest.TestCase):
    def check(self,sequence):
        tracker=EscapeCheck(sequence[0])
        for gaps in sequence:tracker.step(gaps)
        return tracker.result()
    def test_clear_path(self):
        self.assertTrue(self.check([[.1,.2],[.05,.01]])['accepted_for_preview'])
    def test_monotonic_escape(self):
        result=self.check([[-.02,.1],[-.01,.05],[.001,.01]])
        self.assertTrue(result['accepted_for_preview']);self.assertFalse(result['execution_authorized'])
    def test_better_end_does_not_excuse_deeper_overlap(self):
        self.assertFalse(self.check([[-.02,.1],[-.03,.1],[.1,.1]])['accepted_for_preview'])
    def test_new_contact_rejected(self):
        self.assertFalse(self.check([[-.02,.1],[-.01,-.001],[.1,.1]])['accepted_for_preview'])
    def test_clear_then_reenter_rejected(self):
        self.assertFalse(self.check([[-.02],[.01],[-.001],[.01]])['accepted_for_preview'])
    def test_incomplete_escape_rejected(self):
        self.assertFalse(self.check([[-.02],[-.01]])['accepted_for_preview'])
    def test_nan_rejected(self):
        with self.assertRaises(ValueError):self.check([[.1],[float('nan')]])

if __name__=='__main__':unittest.main()
