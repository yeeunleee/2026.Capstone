"""Verify CAD refinements prove clearance without weakening collision margins."""
import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np

from capstone_mobile.park_mesh import CadClearanceRefiner, separation_lower_bound


def cube(center, half=.05):
    return np.asarray(list(itertools.product((-half, half), repeat=3)))+np.asarray(center)


class SeparationProofTests(unittest.TestCase):
    def test_separated_boxes_prove_clearance(self):
        bound = separation_lower_bound(cube([0., 0., 0.]), cube([.12, 0., 0.]), .006)
        self.assertGreaterEqual(bound, .006)
        self.assertLessEqual(bound, .02)

    def test_intersection_and_insufficient_gap_are_not_certified(self):
        first = cube([0., 0., 0.])
        for position in (.02, .10, .105):
            with self.subTest(position=position):
                self.assertLess(separation_lower_bound(first, cube([position, 0., 0.]), .006), .006)

    def test_projection_bound_never_exceeds_analytic_box_distance(self):
        first = cube([0., 0., 0.])
        for center in np.random.default_rng(17).uniform(-.25, .25, (100, 3)):
            exact = np.linalg.norm(np.maximum(np.abs(center)-.1, 0.))
            bound = separation_lower_bound(first, cube(center), .006)
            self.assertLessEqual(bound, exact+1e-12)

    def test_incomplete_iteration_cannot_approve_clearance(self):
        self.assertEqual(separation_lower_bound(cube([0., 0., 0.]), cube([1., 0., 0.]), .006,
                                               iterations=0), 0.)

    def test_invalid_geometry_is_rejected(self):
        for first in ([], [[0., 0.]], [[float('nan'), 0., 0.]]):
            with self.subTest(first=first), self.assertRaises(ValueError):
                separation_lower_bound(first, cube([0., 0., 0.]), .006)


class CadRefinementTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.urdf = Path(self.temp.name)/'robot.urdf'
        self.urdf.write_text('<robot>'+''.join(
            f'<link name="{name}"><collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision></link>'
            for name in ('link1', 'flange_link', 'd435_body'))+'</robot>')
        self.kin = {'urdf_path': str(self.urdf)}

    def frames(self, name, center):
        t = np.eye(4)
        t[:3, 3] = center
        return {name: t[None]}

    def self_gap(self, distance, *, other='flange_link'):
        refiner = CadClearanceRefiner(self.kin)
        gaps = np.array([[-.0105]])
        frames = {**self.frames('link1', [0., 0., 0.]), **self.frames(other, [.1+distance, 0., 0.])}
        refiner.refine(gaps, [('self', 'link1', other, 0.)], frames, {}, np.eye(3), .006)
        return gaps[0, 0], refiner

    def test_false_sphere_intersection_is_refined_by_CAD_separation(self):
        gap, refiner = self.self_gap(.012)
        self.assertGreaterEqual(gap, .006)
        self.assertEqual(refiner.proven_clear_pairs, 1)

    def test_real_contact_keeps_the_original_rejection(self):
        gap, refiner = self.self_gap(-.01)
        self.assertEqual(gap, -.0105)
        self.assertEqual(refiner.proven_clear_pairs, 0)

    def test_camera_padding_is_preserved(self):
        gap, refiner = self.self_gap(.008, other='d435_body')
        self.assertEqual(gap, -.0105)
        self.assertEqual(refiner.proven_clear_pairs, 0)

    def test_configured_self_collision_buffers_are_preserved(self):
        self.kin['self_collision_buffer'] = {'link1': .004, 'flange_link': .003}
        gap, refiner = self.self_gap(.010)
        self.assertEqual(gap, -.0105)
        self.assertEqual(refiner.proven_clear_pairs, 0)

    def test_basket_yaw_and_margin_are_applied(self):
        refiner = CadClearanceRefiner(self.kin)
        boxes = {'basket_back': dict(center=[.1, 0., 0.], dims=[.1, .5, .5], margin_m=.01)}
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        gaps = np.array([[-.01]])
        refiner.refine(gaps, [('environment', 'link1', 'basket_back', .01)],
                       self.frames('link1', [0., .25, 0.]), boxes, rotation, .006)
        self.assertGreaterEqual(gaps[0, 0], .006)
        boxes['basket_back']['margin_m'] = .045
        gaps[:] = -.01
        refiner.refine(gaps, [('environment', 'link1', 'basket_back', .045)],
                       self.frames('link1', [0., .25, 0.]), boxes, rotation, .006)
        self.assertEqual(gaps[0, 0], -.01)

    def test_missing_or_unsupported_geometry_cannot_approve(self):
        self.urdf.write_text('<robot><link name="link1"><collision><geometry>'
                             '<cylinder radius="0.05" length="0.1"/></geometry></collision></link></robot>')
        gap, refiner = self.self_gap(.1)
        self.assertEqual(gap, -.0105)
        self.assertEqual(refiner.proven_clear_pairs, 0)


if __name__ == '__main__':
    unittest.main()
