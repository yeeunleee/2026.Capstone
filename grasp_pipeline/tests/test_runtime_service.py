import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from capstone_curobo.runtime_client import rpc, require_gpu_clock_limit, ensure_worker
from capstone_curobo.runtime_service import serve


class RuntimeServiceTests(unittest.TestCase):
    def test_socket_serializes_work_and_drains_before_releasing_lifetime(self):
        class Engine:
            initialized = True
            active = maximum = 0
            closed = False
            entered = threading.Event()

            def handle(self, command):
                self.active += 1
                self.maximum = max(self.maximum, self.active)
                self.entered.set()
                time.sleep(.08)
                self.active -= 1
                return dict(value=command['value'])

            def close(self):
                self.closed = True

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'private/service.sock'
            engine = Engine()
            thread = threading.Thread(target=serve, args=('grasp',),
                kwargs=dict(engine=engine, path=path, idle_timeout=0), daemon=True)
            thread.start()
            deadline = time.monotonic()+3
            while not path.exists():
                if time.monotonic() > deadline:
                    self.fail('Service startup timed out')
                time.sleep(.01)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            with self.assertRaisesRegex(RuntimeError, 'already owns'):
                serve('grasp', engine=Engine(), path=path)
            answers = []
            calls = [threading.Thread(target=lambda i=i: answers.append(
                rpc(dict(action='work', value=i), path=path))) for i in range(2)]
            try:
                for call in calls:
                    call.start()
                self.assertTrue(engine.entered.wait(2))
                self.assertTrue(rpc(dict(action='status'), path=path)['busy'])
                for call in calls:
                    call.join(3)
                self.assertEqual(sorted(x['value'] for x in answers), [0, 1])
                self.assertEqual(engine.maximum, 1)
                self.assertTrue(rpc(dict(action='drain', cancel=True), path=path)['drained'])
                self.assertFalse(engine.closed)
                self.assertEqual(rpc(dict(action='work', value=2), path=path)['value'], 2)
            finally:
                rpc(dict(action='stop'), path=path)
                thread.join(3)
            self.assertTrue(engine.closed)
            self.assertFalse(path.exists())

    def test_unresponsive_worker_never_triggers_duplicate_start(self):
        with tempfile.TemporaryDirectory() as temporary, \
             patch('capstone_curobo.runtime_client.worker_dir', return_value=Path(temporary)), \
             patch('capstone_curobo.runtime_client.status', side_effect=TimeoutError('busy socket')), \
             patch('capstone_curobo.runtime_client.subprocess.Popen') as spawn:
            with self.assertRaises(TimeoutError):
                ensure_worker('grasp')
            spawn.assert_not_called()

    def test_gpu_work_requires_verified_693mhz_or_lower(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'max_freq'
            with patch.dict('os.environ', CAPSTONE_GPU_MAX_FREQ_PATH=str(path)):
                path.write_text('1386000000')
                with self.assertRaisesRegex(RuntimeError, 'apply the existing limit'):
                    require_gpu_clock_limit()
                path.write_text('693000000')
                self.assertEqual(require_gpu_clock_limit(), 693000000)
                path.write_text('630000000')
                self.assertEqual(require_gpu_clock_limit(), 630000000)

    def test_runtime_cli_status_does_not_initialize_models(self):
        from capstone_curobo.app import main
        with patch('capstone_curobo.runtime_service.runtime_status', return_value={}), \
             patch('capstone_curobo.runtime_service.start_runtime') as start:
            self.assertEqual(main(['runtime-service', 'status']), 0)
            start.assert_not_called()
