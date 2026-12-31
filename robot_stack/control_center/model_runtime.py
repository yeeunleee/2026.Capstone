"""Prepare the existing cuRobo runtime without opening robot devices."""
import json
import os
from pathlib import Path
import subprocess
import threading
import time

from gpu_cap import RUNTIME_CEILING_HZ


ROOT = Path(__file__).resolve().parent
CORE = ROOT.parents[1] / 'grasp_pipeline'
SOCKETS = ('.cache/runtime/grasp/service.sock', '.cache/runtime/sam3/service.sock', '.cache/planner/service.sock')
COMMAND = 'source ./activate.sh && exec ./.venv/bin/curobo-grasp runtime-service "$1"'


class ModelRuntime:
    def __init__(self, gpu_cap, core=CORE, log=ROOT / 'logs/model-runtime.log', run=subprocess.run):
        self.gpu_cap, self.core, self.log, self.run = gpu_cap, Path(core), Path(log), run
        self.lock = threading.Lock()
        self.starting = self.checking = self.ready = False
        self.error = ''
        self.next_check = 0.
        self.start_count = 0

    def busy(self):
        with self.lock:
            return self.starting

    def request(self, by):
        with self.lock:
            if self.starting:
                return {'ok': True, 'status': 'starting'}
            if not (self.core / '.venv/bin/curobo-grasp').is_file():
                raise ValueError('cuRobo 가상환경에 curobo-grasp 명령이 없습니다.')
            self.starting = True
            self.start_count += 1
            self.ready = False
            self.error = ''
            threading.Thread(target=self._start, args=(by,), daemon=True).start()
            return {'ok': True, 'status': 'starting'}

    def snapshot(self):
        with self.lock:
            if self.starting:
                return {'status': 'starting', 'message': 'GraspGenX · SAM3 · cuRobo 준비 중'}
            if not all((self.core / name).is_socket() for name in SOCKETS):
                self.ready = False
            elif not self.checking and time.monotonic() >= self.next_check:
                self.checking = True
                threading.Thread(target=self._check, args=(self.start_count,), daemon=True).start()
            if self.ready:
                try:
                    if 0 < self.gpu_cap.max_hz() <= RUNTIME_CEILING_HZ:
                        return {'status': 'ready', 'message': '준비 완료 · 분류·수거에서 재사용'}
                except (OSError, ValueError):
                    pass
                return {'status': 'idle', 'message': 'GPU 상한을 693 MHz 이하로 적용해야 합니다.'}
            if self.error:
                return {'status': 'failed', 'message': self.error}
            return {'status': 'idle', 'message': 'GraspGenX · SAM3 · cuRobo'}

    def _run(self, action, **kwargs):
        env = dict(os.environ, CAPSTONE_MOBILE_ROOT=str(self.core.parent / 'piper_realsense'),
                   PYTHONDONTWRITEBYTECODE='1')
        for name in ('PYTHONPATH', 'CAPSTONE_MOBILE_CONFIG', 'CAPSTONE_SAM3_PYTHON', 'CAPSTONE_SAM3_CHECKPOINT'):
            env.pop(name, None)  # Match brain/fixed_base_sort.bash so it can reuse these workers.
        return self.run(['bash', '-c', COMMAND, 'runtime-service', action], cwd=self.core,
                        env=env, stdin=subprocess.DEVNULL, **kwargs)

    def _check(self, start_count):
        ready = False
        try:
            result = self._run('status', text=True, capture_output=True, timeout=15, check=True)
            workers = json.loads(result.stdout)
            ready = all(worker['running'] and worker['initialized'] and not worker.get('stopping')
                        for worker in (workers[name] for name in ('grasp', 'sam3', 'planner')))
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            pass
        finally:
            with self.lock:
                if start_count == self.start_count:
                    self.ready = ready
                self.checking = False
                self.next_check = time.monotonic() + 15.

    def _start(self, by):
        error = ''
        try:
            self.gpu_cap.prepare_runtime_ceiling(by)
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with self.log.open('wb') as log:
                result = self._run('start', stdout=log, stderr=subprocess.STDOUT, timeout=1200)
            if result.returncode:
                with self.log.open('rb') as log:
                    log.seek(max(0, self.log.stat().st_size - 4096))
                    detail = log.read().decode(errors='replace').strip().splitlines()
                error = detail[-1] if detail else f'종료 코드 {result.returncode}'
        except subprocess.TimeoutExpired:
            error = '모델 준비 시간 초과'
        except (OSError, ValueError) as exc:
            error = str(exc)
        finally:
            with self.lock:
                self.starting = False
                self.ready = not error
                self.error = error[:400]
                self.next_check = 0.
