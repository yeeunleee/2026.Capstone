import unittest
from unittest.mock import patch
import numpy as np
import default_pose as d
from clearance import ClearanceGate, box_clearance, inflated_dims, obstacle_margin


class ClearanceTests(unittest.TestCase):
    def test_signed_sphere_box_distance(self):
        result=box_clearance(np.array([[.16,0,0],[.14,0,0],[0,0,0]]),
                             np.array([.01,.01,.01]), [0,0,0],[.2,.2,.2])
        np.testing.assert_allclose(result,[.05,.03,-.11],atol=1e-12)

    def test_explicit_base_and_link1_environment_exclusions(self):
        _,_,offsets,goal,_=d.configuration()
        gate=ClearanceGate(d.MODEL)
        report=gate.assess(goal+offsets)
        self.assertFalse(report['execution_authorized'])
        self.assertEqual(report['contact_exclusions'],['base_link','link1'])
        self.assertFalse(any(v['link'] in ('base_link','link1') for v in report['violations']))
        self.assertIn('base_link',gate.kin['collision_link_names'])
        self.assertIn('link1',gate.kin['collision_link_names'])
        self.assertIn('link2',gate.environment_collision_links)
        # An obstacle enclosing the arm must still reject moving upper links.
        gate.boxes=[{'name':'basket_test','center':[0,0,0],'dims':[10,10,10],'margin_m':.01}]
        blocked=gate.assess(goal+offsets)
        self.assertFalse(blocked['passed'])
        self.assertTrue(any(v['link']=='link2' for v in blocked['violations']))
        self.assertFalse(any(v['link'] in ('base_link','link1') for v in blocked['violations']))

    def test_placement_matches_display_and_floor_5mm(self):
        gate=ClearanceGate(d.MODEL)
        floor=next(b for b in gate.boxes if b['name']=='basket_floor')
        base=d.read_json(d.ROOT/'assembly/scene.json')['display_mount_adjustment']['translation_m']
        np.testing.assert_allclose(floor['center'],[-.085-base[0],-base[1],-.0025],atol=1e-12)
        np.testing.assert_allclose(floor['dims'],[.30,.41,.005],atol=1e-12)

    def test_failed_clearance_prevents_backend_and_socket_use(self):
        _,_,_,goal,_=d.configuration()
        gate=ClearanceGate(d.MODEL)
        gate.boxes=[{'name':'basket_test','center':[0,0,0],'dims':[10,10,10],'margin_m':.01}]
        with patch('socket.socket',side_effect=AssertionError('Hardware forbidden')), patch.object(d,'DefaultPlanner') as backend, patch.object(d,'ClearanceGate',return_value=gate):
            with self.assertRaisesRegex(ValueError,'Clearance blocked'):
                d.make_plan(goal,{'synthetic':True},planner_factory=backend)
            backend.assert_not_called()

    def test_speed_cap_cannot_be_overridden(self):
        _,_,_,goal,_=d.configuration()
        for speed in [.011,.05,.1,float('nan')]:
            with self.assertRaisesRegex(ValueError,'Planning speed'):
                d.make_plan(goal,{},max_velocity=speed)

    def test_nonfinite_joint_rejected(self):
        with self.assertRaises(ValueError):
            ClearanceGate(d.MODEL).assess([float('nan')]*6)

    def test_per_obstacle_margins_and_inflation(self):
        gate=ClearanceGate(d.MODEL)
        for b in gate.boxes:
            expected=.01 if b['name'].startswith('basket_') else .03 if b['name']=='scout_cad_envelope' else .05
            self.assertEqual(b['margin_m'],expected)
            np.testing.assert_allclose(np.asarray(inflated_dims(b))-b['dims'],2*expected)
        with self.assertRaises(ValueError):
            obstacle_margin('unknown')

    def test_violations_report_actual_required_margin(self):
        _,_,offsets,goal,_=d.configuration()
        report=ClearanceGate(d.MODEL).assess(goal+offsets)
        self.assertEqual(report['required_clearance_by_category_m'],{'basket':.01,'scout':.03,'ground':.05})
        for violation in report['violations']:
            self.assertEqual(violation['required_clearance_m'],obstacle_margin(violation['obstacle']))
            self.assertLess(violation['clearance_m'],violation['required_clearance_m'])
