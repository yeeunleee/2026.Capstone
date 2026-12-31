import copy,json,tempfile,time,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
import default_pose as d
import cartesian_preview as cp
from clearance import ClearanceGate
from execution_profile import validate_execution_plan,MAX_SPEED
from physical_return import PhysicalReturn

class CartesianTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Replay the original captured fixture in its original MDH geometry.
        selected=patch.object(d,'MODEL',d.ROOT/'models/piper_physical.yml')
        selected.start();cls.addClassCleanup(selected.stop)
        cls.ref,_,cls.offsets,_,cls.limits=d.configuration();cls.gate=ClearanceGate(d.MODEL);cls.start=np.radians(cls.ref['joints_deg'])
        cls.T=cls.gate.transforms(cls.start+cls.offsets)['grasp_tcp']
    def test_ik_small_translation_preserves_orientation(self):
        target=self.T[:3,3]+[.002,0,0]
        q,info=cp.solve_target(self.gate,self.start,self.offsets,self.limits,target)
        solved=self.gate.transforms(q+self.offsets)['grasp_tcp']
        self.assertLess(np.linalg.norm(solved[:3,3]-target),.001)
        self.assertLess(np.linalg.norm(Rotation.from_matrix(self.T[:3,:3].T@solved[:3,:3]).as_rotvec()),np.radians(.5))
        self.assertLess(np.max(np.abs(q-self.start)),np.radians(10))
    def test_nonfinite_far_and_empty_targets_rejected(self):
        for target in ([float('nan'),0,0],[0,0],self.T[:3,3]+[.051,0,0],self.T[:3,3]):
            with self.assertRaises(ValueError):cp.solve_target(self.gate,self.start,self.offsets,self.limits,target)
    def test_drag_plan_checks_collision_and_uses_slow_profile(self):
        source={'captured_at':time.time(),'arm':{'capture_ready':True,'connected':True,'age':.001,'joints_deg':self.ref['joints_deg'],'reference':copy.deepcopy(self.ref)},'target_tcp_m':(self.T[:3,3]+[.002,0,0]).tolist()}
        original=copy.deepcopy(source)
        sha=d.sha256
        with patch.object(d,'sha256',side_effect=lambda p:sha(Path(cp.__file__)) if str(p).endswith('cartesian_preview.py') else sha(p)):
            result=cp.build(source)
        self.assertEqual(source,original);self.assertEqual(result['goal_reference'],self.ref)
        self.assertEqual(result['target_kind'],'cartesian');self.assertEqual(result['max_velocity_rad_s'],.03)
        self.assertEqual(result['status'],'clear');validate_execution_plan(result)
        q=np.radians(result['positions_deg']);dt=np.diff(result['time_s'])
        self.assertLessEqual(np.max(np.abs(np.diff(q,axis=0)/dt[:,None])),.03+1e-8)
        self.assertFalse(result['motion_commands_sent'])
    def test_recent_result_persists_without_secrets(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);folder=root/'runs/physical-return/example';folder.mkdir(parents=True)
            m=PhysicalReturn(root,None,None,lambda:{});m.token='never-export-me';m.started_at=10
            m.record_recent(folder,{'state':'stopped','message':'사용자 정지','motion_commands_sent':True,'token':m.token})
            fresh=PhysicalReturn(root,None,None,lambda:{})
            self.assertEqual(fresh.recent()[0]['state'],'stopped');self.assertNotIn(m.token,json.dumps(fresh.recent()))

if __name__=='__main__':unittest.main()
