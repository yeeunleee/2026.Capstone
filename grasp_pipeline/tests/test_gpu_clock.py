import json
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from capstone_curobo.gpu_clock import GpuClockLimit, _write_frequency, drain_gpu_requests, wait_for_gpu_idle


class GpuClockTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.device = self.root/'devfreq'
        self.device.mkdir()
        for name, value in dict(min_freq=314000000, max_freq=1386000000,
                                available_frequencies='54000000 630000000 693000000 1386000000').items():
            (self.device/name).write_text(str(value))
        self.idle = MagicMock()

    def guard(self, ratio=.5, **kwargs):
        return GpuClockLimit(ratio, report_path=self.root/'gpu-clock.json', devfreq=self.device,
                             lock_path=self.root/'clock.lock', wait_idle=self.idle, **kwargs)

    def frequency(self, name='max_freq'):
        return int((self.device/name).read_text())

    def report(self):
        return json.loads((self.root/'gpu-clock.json').read_text())

    def test_halves_ceiling_not_idle_frequency_and_drains_before_restore(self):
        (self.device/'cur_freq').write_text('315000000')
        self.idle.side_effect = lambda **_: self.assertEqual(self.frequency(), 693000000)
        with self.guard():
            self.assertEqual(self.frequency(), 693000000)
            self.assertEqual(self.frequency('min_freq'), 314000000)
            self.assertEqual(self.report()['status'], 'applied')
        self.idle.assert_called_once_with(cancel=False)
        self.assertEqual(self.frequency(), 1386000000)
        self.assertEqual(self.report()['status'], 'restored')

    def test_rounds_down_to_supported_frequency(self):
        with self.guard(.49):
            self.assertEqual(self.frequency(), 630000000)

    def test_resident_mode_preserves_verified_existing_cap_and_still_drains(self):
        (self.device/'max_freq').write_text('693000000')
        with patch('capstone_curobo.gpu_clock._write_frequency') as write:
            with self.guard(preserve_ceiling_hz=693000000):
                self.assertEqual(self.frequency(), 693000000)
            write.assert_not_called()
        self.idle.assert_called_once_with(cancel=False)

    def test_temporarily_lowers_locked_minimum_and_restores_both(self):
        (self.device/'min_freq').write_text('1386000000')
        with self.guard():
            self.assertEqual(self.frequency('min_freq'), 693000000)
            self.assertEqual(self.frequency(), 693000000)
        self.assertEqual(self.frequency('min_freq'), 1386000000)
        self.assertEqual(self.frequency(), 1386000000)

    def test_ratio_one_never_requests_a_privileged_write(self):
        with patch('capstone_curobo.gpu_clock._write_frequency') as write:
            with self.guard(1):
                self.assertEqual(self.frequency(), 1386000000)
            write.assert_not_called()
        self.idle.assert_not_called()

    def test_invalid_ratios_do_not_change_clocks(self):
        for ratio in (0, -.1, 1.01, float('nan'), float('inf')):
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                with self.guard(ratio):
                    self.fail('Invalid ratio entered its GPU work scope')
        with self.assertRaisesRegex(ValueError, 'lowest supported'):
            with self.guard(.001):
                self.fail('Unsupported frequency entered its GPU work scope')
        self.assertEqual(self.frequency(), 1386000000)

    def test_exception_and_keyboard_interrupt_restore_original_bounds(self):
        for error in (ValueError('failed pick'), KeyboardInterrupt()):
            with self.subTest(error=type(error)), self.assertRaises(type(error)):
                with self.guard():
                    raise error
            self.assertEqual(self.frequency(), 1386000000)
        self.assertEqual(self.idle.call_args.kwargs, dict(cancel=True))

    def test_sigterm_uses_cleanup_and_restores_previous_handler(self):
        previous = signal.getsignal(signal.SIGTERM)
        with self.assertRaises(SystemExit) as caught:
            with self.guard():
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        self.assertEqual(caught.exception.code, 143)
        self.assertEqual(self.frequency(), 1386000000)
        self.assertEqual(signal.getsignal(signal.SIGTERM), previous)

    def test_failed_application_rolls_back_partial_changes_before_work(self):
        (self.device/'min_freq').write_text('1386000000')
        def write(path, value):
            if path.name == 'max_freq' and value == 693000000:
                raise RuntimeError('write denied')
            path.write_text(str(value))
        with patch('capstone_curobo.gpu_clock._write_frequency', side_effect=write):
            with self.assertRaisesRegex(RuntimeError, 'write denied'):
                with self.guard():
                    self.fail('GPU work started despite clock setup failure')
        self.assertEqual(self.frequency('min_freq'), 1386000000)
        self.assertEqual(self.frequency(), 1386000000)
        self.assertEqual(self.report()['status'], 'failed')
        self.idle.assert_not_called()

    def test_unconfirmed_worker_retains_low_ceiling_and_reports_failure(self):
        self.idle.side_effect = TimeoutError('worker still busy')
        with self.assertRaisesRegex(RuntimeError, 'restoration failed'):
            with self.guard():
                pass
        self.assertEqual(self.frequency(), 693000000)
        self.assertEqual(self.report()['status'], 'restore-failed')

    def test_cleanup_failure_preserves_original_pick_error(self):
        self.idle.side_effect = RuntimeError('cannot determine worker status')
        with self.assertWarnsRegex(UserWarning, 'lower ceiling may remain'), \
             self.assertRaisesRegex(ValueError, 'original pick error'):
            with self.guard():
                raise ValueError('original pick error')
        self.assertEqual(self.frequency(), 693000000)

    def test_overlapping_pick_cannot_rehalve_or_restore_another_picks_limit(self):
        with self.guard():
            with self.assertRaisesRegex(RuntimeError, 'Another pick-rgbd'):
                with self.guard():
                    self.fail('Concurrent pick acquired the clock')
            self.assertEqual(self.frequency(), 693000000)
        self.assertEqual(self.frequency(), 1386000000)
        with self.guard():
            self.assertEqual(self.frequency(), 693000000)

    def test_write_readback_mismatch_is_rejected(self):
        with patch.object(Path, 'write_text'), self.assertRaisesRegex(RuntimeError, 'verification failed'):
            _write_frequency(self.device/'max_freq', 693000000)

    def test_privilege_is_limited_to_noninteractive_tee(self):
        def tee(args, **kwargs):
            self.assertEqual(args, ['sudo', '-n', '/usr/bin/tee', '--', str(self.device/'max_freq')])
            self.assertEqual(kwargs['input'], '693000000\n')
            return subprocess.CompletedProcess(args, 0)
        with patch.object(Path, 'write_text', side_effect=PermissionError), \
             patch.object(Path, 'read_text', return_value='693000000'), \
             patch('capstone_curobo.gpu_clock.subprocess.run', side_effect=tee) as run:
            _write_frequency(self.device/'max_freq', 693000000)
        run.assert_called_once()

    def test_missing_sudo_permission_has_actionable_error_and_no_work(self):
        with patch.object(Path, 'write_text', side_effect=PermissionError), \
             patch('capstone_curobo.gpu_clock.subprocess.run', side_effect=subprocess.CalledProcessError(1, 'sudo')):
            with self.assertRaisesRegex(RuntimeError, 'sudo -v'):
                _write_frequency(self.device/'max_freq', 693000000)


class GpuIdleTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        patch('capstone_curobo.runtime_client.worker_dir', return_value=Path(temporary.name)/'absent').start()
        self.rpc = patch('capstone_curobo.planner_service.rpc').start()
        self.addCleanup(patch.stopall)
        self.unlocked = patch('capstone_curobo.gpu_clock._worker_unlocked', return_value=True).start()
        self.torch = SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: True, synchronize=MagicMock()))
        patch.dict(sys.modules, torch=self.torch).start()
        patch('capstone_curobo.gpu_clock.time.sleep').start()

    def test_no_worker_does_not_create_or_launch_a_worker(self):
        self.rpc.side_effect = FileNotFoundError
        wait_for_gpu_idle()
        self.unlocked.assert_called_once()
        self.torch.cuda.synchronize.assert_called_once()

    def test_normal_finish_waits_for_running_plan_and_preserves_service(self):
        self.rpc.side_effect = [dict(busy=True), dict(busy=False)]
        wait_for_gpu_idle()
        self.assertEqual([call.args[0] for call in self.rpc.call_args_list], [dict(action='status')]*2)

    def test_interrupt_stops_worker_then_waits_for_cuda_lifetime_lock(self):
        self.rpc.side_effect = [dict(busy=True), dict(stopping=True), FileNotFoundError, FileNotFoundError]
        self.unlocked.side_effect = [False, True]
        wait_for_gpu_idle(cancel=True)
        self.assertEqual(self.rpc.call_args_list[1].args[0], dict(action='stop'))
        self.assertEqual(self.unlocked.call_count, 2)
        self.torch.cuda.synchronize.assert_called_once()

    def test_unresponsive_worker_is_not_mistaken_for_an_absent_worker(self):
        self.rpc.side_effect = TimeoutError('RPC timeout')
        with self.assertRaises(TimeoutError):
            wait_for_gpu_idle()
        self.unlocked.assert_not_called()
        self.torch.cuda.synchronize.assert_not_called()

    def test_fixed_sort_drains_all_resident_workers_without_stopping_them(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ('planner', 'grasp', 'sam3'):
                (root/name).mkdir()
            self.rpc.return_value = dict(drained=True)
            with patch('capstone_curobo.planner_service.CACHE', root/'planner'), \
                 patch('capstone_curobo.runtime_client.worker_dir', side_effect=lambda kind: root/kind), \
                 patch('capstone_curobo.runtime_client.rpc', return_value=dict(drained=True)) as runtime:
                drain_gpu_requests(cancel=True)
        self.rpc.assert_called_once()
        self.assertEqual(self.rpc.call_args.args[0], dict(action='drain', cancel=True))
        self.assertEqual([call.kwargs['path'].parent.name for call in runtime.call_args_list], ['grasp', 'sam3'])
        self.assertTrue(all(call.args[0] == dict(action='drain', cancel=True) for call in runtime.call_args_list))
        self.torch.cuda.synchronize.assert_called_once()


class GpuClockCliTests(unittest.TestCase):
    def test_default_and_custom_ratios_wrap_all_runtime_work(self):
        from capstone_curobo.app import main
        with tempfile.TemporaryDirectory() as temporary:
            for index, arguments in enumerate(([], ['--gpu-clock-ratio', '.75'])):
                events = []
                with patch('capstone_curobo.app.GpuClockLimit') as clock, \
                     patch('capstone_curobo.app.prepare_runtime', side_effect=lambda: events.append('runtime')), \
                     patch('capstone_curobo.diagnostics.start_viewer', side_effect=lambda *a, **k: (
                         events.append('viewer') or dict(pid=1, log='mock.log'))), \
                     patch('capstone_curobo.picking.pick_rgbd', side_effect=lambda *a, **k: (
                         events.append('pick') or {})):
                    clock.return_value.__enter__.side_effect = lambda: events.append('limit')
                    clock.return_value.__exit__.side_effect = lambda *a: events.append('restore')
                    self.assertEqual(main(['pick-rgbd', '--out', str(Path(temporary)/str(index)), *arguments]), 0)
                    self.assertEqual(clock.call_args.args, (.5 if index == 0 else .75,))
                self.assertEqual(events, ['limit', 'viewer', 'runtime', 'pick', 'restore'])

    def test_clock_setup_failure_stops_before_viewer_runtime_and_pick(self):
        from capstone_curobo.app import main
        with tempfile.TemporaryDirectory() as temporary, \
             patch('capstone_curobo.app.GpuClockLimit') as clock, \
             patch('capstone_curobo.app.prepare_runtime') as runtime, \
             patch('capstone_curobo.diagnostics.start_viewer') as viewer, \
             patch('capstone_curobo.picking.pick_rgbd') as pick:
            clock.return_value.__enter__.side_effect = RuntimeError('clock permission missing')
            with self.assertRaises(SystemExit):
                main(['pick-rgbd', '--out', str(Path(temporary)/'run')])
            runtime.assert_not_called()
            viewer.assert_not_called()
            pick.assert_not_called()


class PlannerClockIntegrationTests(unittest.TestCase):
    def test_interrupted_pick_keeps_ceiling_until_separate_worker_finishes(self):
        self.check_interrupted_pick(retain_runtime=False)

    def test_interrupted_fixed_sort_drains_and_reuses_the_same_planner(self):
        self.check_interrupted_pick(retain_runtime=True)

    def check_interrupted_pick(self, *, retain_runtime):
        from capstone_curobo.planner_service import rpc, serve, status

        class Engine:
            planner = None
            started = threading.Event()
            release = threading.Event()
            closed = threading.Event()
            plans = []

            def plan(self, request):
                self.plans.append(request.get('target', 'current'))
                self.started.set()
                if not self.release.wait(5):
                    raise TimeoutError('Test worker was not released')
                return {}

            def close(self):
                self.closed.set()

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = root/'planner'
            path = cache/'service.sock'
            device = root/'devfreq'
            device.mkdir()
            for name, value in dict(min_freq=314000000, max_freq=1386000000,
                                    available_frequencies='693000000 1386000000').items():
                (device/name).write_text(str(value))
            engine = Engine()
            worker = threading.Thread(target=lambda: serve(path=path, engine=engine, idle_timeout=5), daemon=True)
            worker.start()
            deadline = time.monotonic()+5
            while not status(path=path)['running']:
                if time.monotonic() > deadline:
                    self.fail('Test worker did not start')
                time.sleep(.01)
            cleanup = threading.Event()
            cleanup_action = 'drain' if retain_runtime else 'stop'
            def local_rpc(request, **kwargs):
                kwargs.setdefault('path', path)
                is_cleanup = request['action'] == cleanup_action
                if is_cleanup and retain_runtime:
                    cleanup.set()
                response = rpc(request, **kwargs)
                if is_cleanup and not retain_runtime:
                    cleanup.set()
                return response
            observations = []
            def finish_plan():
                if cleanup.wait(5):
                    observations.append(int((device/'max_freq').read_text()))
                engine.release.set()
            plan_thread = threading.Thread(target=lambda: rpc(dict(action='plan'), path=path), daemon=True)
            release_thread = threading.Thread(target=finish_plan, daemon=True)
            try:
                with patch('capstone_curobo.planner_service.CACHE', cache), \
                     patch('capstone_curobo.runtime_client.worker_dir', return_value=root/'absent'), \
                     patch('capstone_curobo.planner_service.rpc', side_effect=local_rpc), \
                     patch.dict(sys.modules, torch=SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False))):
                    with self.assertRaises(KeyboardInterrupt):
                        with GpuClockLimit(report_path=root/'report.json', devfreq=device, lock_path=root/'clock.lock',
                                wait_idle=drain_gpu_requests if retain_runtime else None):
                            plan_thread.start()
                            self.assertTrue(engine.started.wait(2))
                            if retain_runtime:
                                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as abandoned:
                                    abandoned.connect(str(path))
                                    abandoned.sendall(b'{"action":"plan","target":"abandoned"}\n')
                            release_thread.start()
                            raise KeyboardInterrupt()
                self.assertEqual(observations, [693000000])
                self.assertEqual(int((device/'max_freq').read_text()), 1386000000)
                if retain_runtime:
                    self.assertFalse(engine.closed.is_set())
                    rpc(dict(action='plan', target='next'), path=path)
                    self.assertEqual(engine.plans, ['current', 'next'])
                else:
                    self.assertTrue(engine.closed.is_set())
            finally:
                engine.release.set()
                if worker.is_alive() and (retain_runtime or not cleanup.is_set()):
                    rpc(dict(action='stop'), path=path)
                worker.join(5)
                if plan_thread.ident is not None:
                    plan_thread.join(5)
                if release_thread.ident is not None:
                    release_thread.join(5)


if __name__ == '__main__':
    unittest.main()
