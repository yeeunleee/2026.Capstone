import unittest
from unittest.mock import patch
import numpy as np
import default_pose as d
from clearance import ClearanceGate
from recovery_planner import PairGeometry,connect_clear,edge_clear
from live_preview import build,PathGeometry

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        # Historical captured poses were validated using the frozen MDH model.
        selected = patch.object(d, 'MODEL', d.ROOT/'models/piper_physical.yml')
        selected.start(); self.addCleanup(selected.stop)
    def test_batched_clearances_and_tcp_match_individual_fk(self):
        g=PairGeometry(ClearanceGate(d.MODEL))
        qs=np.radians([[-1,6,-6,0,38,-3],[-4,9,-47,-5,42,-2],[3,15,-30,2,30,-3]])
        values,tcp=g.batch(qs)
        for i,q in enumerate(qs):
            np.testing.assert_allclose(values[i],g.distances(q),atol=1e-12)
            np.testing.assert_allclose(tcp[i],g.gate.transforms(q)['grasp_tcp'][:3,3],atol=1e-12)

    def test_broadphase_preserves_all_exact_collision_pairs(self):
        gate=ClearanceGate(d.MODEL);g=PairGeometry(gate);exact=PathGeometry(gate)
        qs=np.radians([[-1,6,-6,0,38,-3],[-4,137,-97,-7,27,58],[-4,9,-47,-5,42,-2]])
        gaps,_=g.batch(qs)
        for i,q in enumerate(qs):
            _,report,_=exact.evaluate(q)
            expected={(v['kind'],v['link'],v['other']) for v in report['violations']}
            actual={g.keys[k][:3] for k in np.flatnonzero(gaps[i]<0)}
            self.assertEqual(expected,actual)

    def test_actual_captured_start_recovers_and_reaches_default(self):
        ref,_,_,_,_=d.configuration()
        source={'captured_at':0,'arm':{'capture_ready':True,'connected':True,'age':.001,
            'joints_deg':[-1.138,5.967,-6.281,0,38.108,-3.149],'reference':ref}}
        result=build(source)
        self.assertEqual(result['status'],'escape_candidate')
        self.assertTrue(result['escape_rule']['accepted_for_preview'])
        self.assertFalse(result['escape_rule']['new_violation']);self.assertFalse(result['escape_rule']['worsened'])
        self.assertFalse(result['execution_authorized']);self.assertFalse(result['motion_commands_sent'])
        self.assertEqual(result['sample_checks'][-1]['violations'],[])
        np.testing.assert_allclose(result['positions_deg'][0],source['arm']['joints_deg'],atol=1e-10)
        np.testing.assert_allclose(result['positions_deg'][-1],ref['joints_deg'],atol=1e-10)
        self.assertLessEqual(result['max_joint_step_deg'],.05+1e-8)
        q=np.radians(result['positions_deg']);dt=np.diff(result['time_s'])
        self.assertTrue(np.all(dt>0));v=np.max(np.abs(np.diff(q,axis=0)/dt[:,None]),axis=1)
        # escape part under RECOVERY_LIMITS, the rest of the return under the joint profile (execution_profile.py)
        from execution_profile import RECOVERY_LIMITS,MAX_SPEED,validate_execution_plan
        end=result['recovery_end_sample'];self.assertGreater(end,0)
        self.assertLessEqual(np.max(v[:end]),RECOVERY_LIMITS[0]+1e-8);self.assertLessEqual(np.max(v),MAX_SPEED+1e-8)
        validate_execution_plan(result,True)

    def test_rrt_routes_around_blocked_direct_connection(self):
        class Obstacle:
            def distances(self,q):return np.asarray([np.linalg.norm(q[:2]-[.5,0])-.2])
            def path_distances(self,qs):return np.asarray([self.distances(q) for q in qs]),np.zeros((len(qs),3))
        g=Obstacle();start=np.zeros(6);goal=np.zeros(6);goal[0]=1
        limits=np.array([[0,1],[-1,1],[-.01,.01],[-.01,.01],[-.01,.01],[-.01,.01]])
        self.assertFalse(edge_clear(g,start,goal))
        path,report=connect_clear(g,start,goal,limits,timeout=3)
        self.assertEqual(report['method'],'bidirectional RRT-Connect')
        np.testing.assert_allclose(path[0],start);np.testing.assert_allclose(path[-1],goal)
        for a,b in zip(path[:-1],path[1:]):self.assertTrue(edge_clear(g,a,b,step_deg=.05))

    def test_nearest_contact_switch_recovers_without_cumulative_deepening(self):
        ref,_,_,_,_=d.configuration()
        source={'captured_at':0,'arm':{'capture_ready':True,'connected':True,'age':.001,
            'joints_deg':[.99,13.589,-11.32,2.505,49.95,-16.451],'reference':ref}}
        result=build(source)
        self.assertEqual(result['status'],'escape_candidate')
        self.assertTrue(result['escape_rule']['accepted_for_preview'])
        self.assertEqual(result['sample_checks'][-1]['violations'],[])

    def test_tiny_regressions_cannot_accumulate(self):
        from live_preview import EscapeCheck
        tracker=EscapeCheck([-.01])
        for gap in [-.0100005,-.010001,-.0100015]:tracker.step([gap])
        self.assertTrue(tracker.result()['worsened'])

if __name__=='__main__':unittest.main()
