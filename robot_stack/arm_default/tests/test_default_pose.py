import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import default_pose as d


def trajectory(start, goal):
    q = np.linspace(start, goal, 101)
    return {'joint_names': d.NAMES, 'position': q.tolist(), 'dt_s': .1,
            'time_s': (np.arange(len(q))*.1).tolist()}


class FakePlanner:
    created = []
    def __init__(self, model, **kwargs):
        self.closed = False
        self.created.append(self)
    def plan_default(self, start, goal):
        self.start, self.goal = start.copy(), goal.copy()
        return trajectory(start, goal)
    def close(self):
        self.closed = True


class DefaultTests(unittest.TestCase):
    def setUp(self):
        self.gate_patch = patch.object(d, "ClearanceGate")
        self.fake_gate = self.gate_patch.start().return_value
        self.fake_gate.boxes = []
        self.fake_gate.require_path.return_value = {"execution_authorized": False}
        self.addCleanup(self.gate_patch.stop)
        _, self.context, self.offsets, self.goal, self.limits = d.configuration()
        self.start = self.goal.copy(); self.start[0] += .05

    def test_copied_sources_unchanged(self):
        lock = d.read_json(d.ROOT/'sources.lock.json')
        for item in lock['copied_sources']:
            # Original source evolves independently; validate the frozen copy.
            path = d.ROOT/item['destination']
            self.assertEqual(d.sha256(path), lock['bundle_sha256'][item['destination']], str(path))

    def test_offsets_are_applied_once_and_removed_for_encoder_output(self):
        # Offline code must not open any network or CAN socket, even on a successful plan.
        with patch('socket.socket', side_effect=AssertionError('Hardware/network forbidden')):
            report = d.make_plan(self.start, {'synthetic': True}, planner_factory=FakePlanner)
        fake = FakePlanner.created[-1]
        np.testing.assert_allclose(fake.start, self.start+self.offsets)
        np.testing.assert_allclose(fake.goal, self.goal+self.offsets)
        np.testing.assert_allclose(report['encoder_trajectory']['position_rad'][-1], self.goal)
        self.assertTrue(fake.closed)
        self.assertFalse(report['execution_authorized'])
        self.assertFalse(report['motion_commands_sent'])
        self.assertEqual(list(report['phases']), ['return_default'])
        self.assertTrue(report['execution_blockers'])

    def test_failure_releases_planner(self):
        class Failed(FakePlanner):
            def plan_default(self, start, goal):
                raise ValueError('No path')
        with self.assertRaisesRegex(ValueError, 'No path'):
            d.make_plan(self.start, {'synthetic': True}, planner_factory=Failed)
        self.assertTrue(Failed.created[-1].closed)

    def test_wrong_shape_nan_and_joint_limits_rejected_before_backend(self):
        for bad in ([0]*5, [float('nan')]*6, [10]*6):
            with self.subTest(bad=bad), patch.object(d, 'DefaultPlanner') as backend:
                with self.assertRaises(ValueError):
                    d.make_plan(bad, {}, planner_factory=backend)
                backend.assert_not_called()

    def test_trajectory_corruption_rejected(self):
        start, goal = self.start+self.offsets, self.goal+self.offsets
        valid = trajectory(start, goal)
        d.validate_trajectory(valid, start, goal, self.limits)
        variants = []
        bad = copy.deepcopy(valid); bad['joint_names'] = list(reversed(d.NAMES)); variants.append(bad)
        bad = copy.deepcopy(valid); bad['position'][-1][0] += .1; variants.append(bad)
        bad = copy.deepcopy(valid); bad['position'][5][0] = float('nan'); variants.append(bad)
        bad = copy.deepcopy(valid); bad['time_s'][5] = -1; variants.append(bad)
        bad = copy.deepcopy(valid); bad['position'][50][0] += .1; variants.append(bad)
        bad = copy.deepcopy(valid); bad['dt_s'] = .0001; bad['time_s'] = (np.arange(101)*.0001).tolist(); variants.append(bad)
        for bad in variants:
            with self.subTest(bad=bad.keys()), self.assertRaises(ValueError):
                d.validate_trajectory(bad, start, goal, self.limits)

    def test_input_requires_encoder_space_and_stationary_start(self):
        with tempfile.TemporaryDirectory(dir=d.ROOT/'.cache/tmp') as tmp:
            path = Path(tmp)/'start.json'
            value = {'joint_names': d.NAMES, 'joint_space': 'encoder', 'stationary': True,
                     'synthetic': False, 'joints_deg': np.degrees(self.start).tolist()}
            path.write_text(json.dumps(value))
            np.testing.assert_allclose(d.input_start(path)[0], self.start)
            for field, val in [('joint_space', 'model'), ('stationary', False), ('synthetic', 1)]:
                bad = dict(value); bad[field] = val; path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    d.input_start(path)

    def test_output_cannot_escape_navigation_or_overwrite(self):
        with self.assertRaises(ValueError):
            d.save_new(d.ROOT.parent.parent/'forbidden.json', {})
        with tempfile.TemporaryDirectory(dir=d.ROOT/'.cache/tmp') as tmp:
            path = Path(tmp)/'plan.json'
            d.save_new(path, {})
            with self.assertRaises(FileExistsError):
                d.save_new(path, {})


if __name__ == '__main__':
    unittest.main()
