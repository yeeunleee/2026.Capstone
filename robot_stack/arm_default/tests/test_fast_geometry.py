import unittest
import numpy as np
import default_pose as d
from clearance import ClearanceGate
from live_preview import PathGeometry
from recovery_planner import PairGeometry

class FastGeometryTests(unittest.TestCase):
    def test_selected_contact_derivatives_match_full_collision_differences(self):
        gate=ClearanceGate(d.MODEL);fast=PairGeometry(gate);full=PathGeometry(gate)
        _,_,off,_,_=d.configuration()
        q=np.radians([.99,13.589,-11.32,2.62,49.95,-16.451])+off
        gaps=fast.distances(q);floors=np.minimum(gaps,0);J,rhs,objective=fast.recovery_constraints(q,gaps,floors)
        values=full.evaluate(q)[0];lengths=[len(fast.radii[k]) for k in gate.environment_collision_links for _ in gate.boxes]
        lengths += [len(fast.radii[a])*len(fast.radii[b]) for a,b,_ in fast.pairs]
        ids=[];targets=[];cursor=0
        for i,(gap,length) in enumerate(zip(gaps,lengths)):
            if gap<.004:
                bound=max(min(gap,0),floors[i]);local=np.flatnonzero(values[cursor:cursor+length]<bound+.003)
                ids.extend((cursor+local).tolist());targets.extend([bound]*len(local))
            cursor+=length
        finite=np.column_stack([(full.evaluate(q+np.eye(6)[i]*1e-5)[0][ids]-values[ids])/1e-5 for i in range(6)])
        np.testing.assert_allclose(J,finite,atol=1e-8,rtol=0)
        np.testing.assert_allclose(rhs,np.array(targets)-values[ids],atol=1e-12,rtol=0)
        pair_finite=np.column_stack([(fast.distances(q+np.eye(6)[i]*1e-5)-gaps)/1e-5 for i in range(6)])
        np.testing.assert_allclose(objective[gaps<0],pair_finite[gaps<0],atol=1e-8,rtol=0)

    def test_vectorized_environment_matches_scalar_gate(self):
        gate=ClearanceGate(d.MODEL);fast=PairGeometry(gate)
        _,_,off,_,_=d.configuration()
        qs=np.radians([[-1,6,-6,0,38,-3],[-4,137,-97,-7,27,58],[-4,9,-47,-5,42,-2]])+off
        values,_=fast.batch(qs)
        for i,q in enumerate(qs):
            expected={(v['link'],v['obstacle']):v for v in gate.assess(q)['violations']}
            actual={}
            for k,(kind,a,b,margin) in enumerate(fast.keys):
                if kind=='environment' and values[i,k]<0:actual[a,b]=values[i,k]+margin
            self.assertEqual(set(actual),set(expected))
            for pair,distance in actual.items():self.assertAlmostEqual(distance,expected[pair]['clearance_m'],places=12)

if __name__=='__main__':unittest.main()
