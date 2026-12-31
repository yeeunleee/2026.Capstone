import copy
import http.client
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from unittest.mock import patch

import numpy as np
import default_pose as d
import web
from test_default_pose import FakePlanner, trajectory


class WebTests(unittest.TestCase):
    def setUp(self):
        self.gate_patch = patch.object(d, "ClearanceGate")
        self.fake_gate = self.gate_patch.start().return_value
        self.fake_gate.boxes = []
        self.fake_gate.require_path.return_value = {"execution_authorized": False}
        self.addCleanup(self.gate_patch.stop)
        self.tmp = tempfile.TemporaryDirectory(dir=d.ROOT/'.cache/tmp')
        self.app = web.App(Path(self.tmp.name), code='unit-test-only')
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), web.handler_for(self.app))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.cookie = ''

    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join()
        self.tmp.cleanup()

    def request(self, path, data=None, origin=None):
        connection = http.client.HTTPConnection('127.0.0.1', self.server.server_port, timeout=5)
        headers = {'Cookie': self.cookie}
        body = None
        if data is not None:
            body = json.dumps(data); headers['Content-Type'] = 'application/json'
        if origin:
            headers['Origin'] = origin
        connection.request('POST' if data is not None else 'GET', path, body, headers)
        response = connection.getresponse()
        result = response.status, dict(response.getheaders()), response.read()
        connection.close()
        return result

    def login(self):
        status, headers, _ = self.request('/api/login', {'code': 'unit-test-only'})
        self.assertEqual(status, 200)
        self.cookie = headers['Set-Cookie'].split(';')[0]

    def payload(self):
        return {'goal_encoder_deg': list(self.app.baseline),
                'start_encoder_deg': [self.app.baseline[0]+5, *self.app.baseline[1:]],
                'max_velocity_rad_s': .01}

    def test_authentication_csrf_and_no_motion_endpoint(self):
        self.assertEqual(self.request('/api/state')[0], 401)
        self.assertEqual(self.request('/api/login', {'code': 'bad'})[0], 403)
        self.login()
        self.assertEqual(self.request('/api/state')[0], 200)
        self.assertEqual(self.request('/api/settings', self.payload(), 'http://other-site')[0], 403)
        for path in ('/api/execute', '/api/return/execute', '/api/drive'):
            self.assertEqual(self.request(path, {})[0], 404)
        self.assertFalse(self.app.settings_path.exists())

    def test_saved_settings_persist_without_changing_source_pose(self):
        before = d.sha256(d.ROOT/'config/default_pose.json')
        self.login()
        value = self.payload(); value['goal_encoder_deg'][0] += 1
        self.assertEqual(self.request('/api/settings', value)[0], 200)
        restarted = web.App(Path(self.tmp.name), code='unit-test-only')
        self.assertEqual(restarted.settings['goal_encoder_deg'], value['goal_encoder_deg'])
        self.assertEqual(d.sha256(d.ROOT/'config/default_pose.json'), before)

    def test_invalid_settings_rejected_before_saving_or_spawning(self):
        self.login()
        for field, value in [('goal_encoder_deg', [0]*5), ('goal_encoder_deg', [999]*6),
                             ('goal_encoder_deg', [True]*6), ('max_velocity_rad_s', .2),
                             ('max_velocity_rad_s', float('nan'))]:
            data = self.payload(); data[field] = value
            self.assertEqual(self.request('/api/settings', data)[0], 400)
            self.assertFalse(self.app.settings_path.exists())
        self.app.job = {'id': 'busy', 'status': 'running'}
        self.assertEqual(self.request('/api/plan', self.payload())[0], 400)

    def test_job_calls_only_offline_planner_and_exports_preview(self):
        calls = []
        class Process:
            def wait(self, timeout):
                return 0
        def spawn(command, **kwargs):
            calls.append(command)
            out = Path(command[-1])
            data = d.read_json(d.ROOT/'runs/default-demo.json')
            out.write_text(json.dumps(data))
            return Process()
        self.app.spawn = spawn
        self.login()
        self.assertEqual(self.request('/api/plan', self.payload())[0], 202)
        deadline = time.monotonic()+5
        while self.app.job['status'] in ('queued', 'running') and time.monotonic()<deadline:
            time.sleep(.02)
        self.assertEqual(self.app.job['status'], 'completed', self.app.job)
        self.assertEqual(calls[0][:3], ['bash', str(d.ROOT/'run.bash'), 'plan'])
        self.assertIn('--settings', calls[0])
        self.assertNotIn('--move', calls[0])
        self.assertFalse(self.app.job['result']['motion_commands_sent'])
        self.assertEqual(self.request('/api/plan/download')[0], 200)
        self.assertGreater(len(self.app.job['result']['preview']), 1)

    def test_web_goal_and_speed_reach_planner(self):
        _, _, offsets, goal, _ = d.configuration()
        configured = goal.copy(); configured[0] += .02
        start = configured.copy(); start[0] += .05
        class Fast(FakePlanner):
            def plan_default(self, a, b):
                self.start, self.goal = a, b
                record = trajectory(a, b)
                record['dt_s'] = .001
                record['time_s'] = (np.arange(101)*.001).tolist()
                return record
        with patch('socket.socket', side_effect=AssertionError('Hardware forbidden')):
            report = d.make_plan(start, {'synthetic': True}, goal_encoder=configured,
                                 max_velocity=.01, planner_factory=Fast)
        np.testing.assert_allclose(Fast.created[-1].goal, configured+offsets)
        np.testing.assert_allclose(report['encoder_trajectory']['position_rad'][-1], configured)
        self.assertLessEqual(report['peak_sample_speed_rad_s'], .010001)
        self.assertFalse(report['execution_authorized'])


if __name__ == '__main__':
    unittest.main()
