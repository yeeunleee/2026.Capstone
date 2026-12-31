import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mount import Mount

class MountTests(unittest.TestCase):
    def setUp(self):
        self.m=Mount();self.s={'connected':True,'age':0.,'stationary':True,'joints_deg':list(self.m.reference['joints_deg'])}
    def test_reference_and_transform(self):
        self.assertTrue(self.m.gate(self.s)[0]);t=self.m.optical(self.s['joints_deg'])
        self.assertTrue(np.isfinite(t).all());np.testing.assert_allclose(t[3],[0,0,0,1]);np.testing.assert_allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-6)
    def test_stale_and_invalid_feedback_rejected(self):
        for key,value in [('connected',False),('age',.7),('joints_deg',[float('nan')]*6)]:
            with self.subTest(key=key):self.assertFalse(self.m.gate(dict(self.s,**{key:value}))[0])
    def test_motion_and_pose_do_not_block_images(self):
        self.s['stationary']=False;self.s['joints_deg'][0]+=.51
        self.assertTrue(self.m.gate(self.s)[0])

if __name__=='__main__':unittest.main()
