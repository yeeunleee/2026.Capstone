"""Scoped Thor GPU clock ceiling; importing this module never initializes CUDA."""
from __future__ import annotations

import fcntl
import math
from pathlib import Path
import select
import signal
import subprocess
import sys
import time
import warnings

from .diagnostics import atomic_json


DEVFREQ = Path('/sys/class/devfreq/gpu-gpc-0')
ROOT = Path(__file__).resolve().parents[2]


def clock_ratio(value):
    ratio = float(value)
    if not math.isfinite(ratio) or not 0 < ratio <= 1:
        raise ValueError('GPU clock ratio must be within (0, 1]')
    return ratio


def _write_frequency(path: Path, value: int) -> None:
    try:
        path.write_text(f'{value}\n')
    except PermissionError:
        # Elevate only the write, never the camera/robot application. Do not
        # prompt for a password in a running pick or modify sudoers/sysfs modes.
        try:
            subprocess.run(['sudo', '-n', '/usr/bin/tee', '--', str(path)],
                           input=f'{value}\n', text=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE, check=True, timeout=10)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError('GPU clock write needs administrator permission. '
                               'Run sudo -v in the same terminal, then retry the command. '
                               f'Could not write {path}') from exc
    actual = int(path.read_text())
    if actual != value:
        raise RuntimeError(f'GPU clock verification failed for {path}: requested {value}, read {actual}')


def _worker_unlocked(path: Path) -> bool:
    try:
        with path.open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            return True
    except FileNotFoundError:
        return True


def require_request_client(connection):
    """Skip work whose client disconnected while waiting for the GPU lock."""
    poller = select.poll()
    disconnected = select.POLLRDHUP | select.POLLHUP | select.POLLERR | select.POLLNVAL
    poller.register(connection, disconnected)
    if any(events & disconnected for _, events in poller.poll(0)):
        raise ConnectionAbortedError('GPU request client disconnected')


def synchronize_local_cuda():
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.synchronize()


def drain_gpu_requests(*, cancel=False, timeout=300.):
    """Wait behind active GPU requests after the run's clients have stopped submitting work."""
    from .planner_service import CACHE, rpc as planner_rpc
    from .runtime_client import rpc as runtime_rpc, worker_dir

    deadline = time.monotonic()+timeout
    workers = [('Planner', CACHE, planner_rpc)]
    for kind in ('grasp', 'sam3'):
        workers.append((kind, worker_dir(kind), runtime_rpc))
    for name, directory, rpc in workers:
        if not directory.exists():
            continue
        while True:
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f'{name} did not finish; retaining the GPU clock limit')
            try:
                result = rpc(dict(action='drain', cancel=cancel), path=directory/'service.sock', timeout=remaining)
            except (FileNotFoundError, ConnectionRefusedError):
                if _worker_unlocked(directory/'worker.lock'):
                    break
                time.sleep(.1)
            else:
                if result.get('drained') is not True:
                    raise RuntimeError(f'{name} did not acknowledge GPU drain')
                break
    synchronize_local_cuda()


def wait_for_gpu_idle(*, cancel=False, timeout=300.) -> None:
    """Drain our CUDA work and the existing worker without launching either."""
    from .planner_service import CACHE, rpc
    deadline = time.monotonic()+timeout
    stopped = False
    while True:
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Planner did not finish; retaining the GPU clock limit')
        try:
            state = rpc(dict(action='status'), timeout=min(2., remaining))
        except (FileNotFoundError, ConnectionRefusedError):
            # A missing socket alone does not prove CUDA teardown has ended.
            if _worker_unlocked(CACHE/'worker.lock'):
                break
        else:
            if cancel:
                # Prevent a request queued when Ctrl+C arrived from starting
                # after a status reply. The worker drains its plan lock and
                # closes CUDA before releasing its lifetime lock.
                if not stopped:
                    rpc(dict(action='stop'), timeout=min(2., remaining))
                    stopped = True
            elif not state['busy']:
                break
        time.sleep(.1)
    from .runtime_client import worker_dir, status as runtime_status, stop_worker
    for kind in ('grasp', 'sam3'):
        if not worker_dir(kind).exists():
            continue
        if cancel:
            stop_worker(kind)
        else:
            while runtime_status(kind).get('busy', False):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'{kind} did not finish; retaining the GPU clock limit')
                time.sleep(.1)
    synchronize_local_cuda()


class GpuClockLimit:
    """Serialize picks, apply a verified ceiling, then restore the saved bounds."""

    def __init__(self, ratio=.5, *, report_path: Path, devfreq=DEVFREQ,
                 lock_path=ROOT/'.cache/gpu-clock.lock', wait_idle=None, preserve_ceiling_hz=None):
        self.ratio = clock_ratio(ratio)
        self.devfreq = Path(devfreq)
        self.report_path = Path(report_path)
        self.lock_path = Path(lock_path)
        self.wait_idle = wait_for_gpu_idle if wait_idle is None else wait_idle
        self.preserve_ceiling_hz = preserve_ceiling_hz
        self.lock = None
        self.changed = False
        self.previous_signal = None
        self.report = dict(ratio=self.ratio, devfreq=str(self.devfreq), status='preflight')

    def _record(self, status, **details):
        self.report.update(status=status, **details)
        atomic_json(self.report_path, self.report)

    def _restore(self):
        # Raise max before restoring a formerly locked high minimum.
        for name, value in (('max_freq', self.original_max), ('min_freq', self.original_min)):
            path = self.devfreq/name
            if int(path.read_text()) != value:
                _write_frequency(path, value)
        self.changed = False

    def _release(self):
        if self.previous_signal is not None:
            signal.signal(signal.SIGTERM, self.previous_signal)
            self.previous_signal = None
        if self.lock is not None:
            self.lock.close()
            self.lock = None

    def __enter__(self):
        try:
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            self.lock = self.lock_path.open('a')
            try:
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('Another pick-rgbd/sam3-live owns the GPU clock limit; wait for it to finish') from exc
            self.original_min = int((self.devfreq/'min_freq').read_text())
            self.original_max = int((self.devfreq/'max_freq').read_text())
            frequencies = [int(x) for x in (self.devfreq/'available_frequencies').read_text().split()]
            allowed = [x for x in frequencies if 0 < x <= self.original_max*self.ratio]
            if not allowed:
                raise ValueError('GPU clock ratio is below the lowest supported frequency')
            # Ratio 1 preserves even a ceiling not exactly on the frequency grid.
            target = self.original_max if self.ratio == 1 else max(allowed)
            # A manually verified safe ceiling must not be halved again on
            # every resident-service invocation. Never raise a lower ceiling.
            if self.preserve_ceiling_hz is not None and self.original_max <= self.preserve_ceiling_hz:
                target = self.original_max
            self.report.update(original_min_hz=self.original_min, original_max_hz=self.original_max,
                               target_max_hz=target, scope='system-wide GPU GPC')
            self._record('applying')
            # The CLI runs in the main thread. SIGINT already raises
            # KeyboardInterrupt; give SIGTERM the same cleanup path.
            self.previous_signal = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, lambda number, frame: sys.exit(128+number))
            if target < self.original_max:
                # Set this BEFORE each write: an interrupted write may already
                # have reached the driver even if Python did not return.
                self.changed = True
                if self.original_min > target:
                    _write_frequency(self.devfreq/'min_freq', target)
                _write_frequency(self.devfreq/'max_freq', target)
            self._record('applied' if self.changed else 'unchanged')
            print(f'GPU clock ceiling: {self.original_max/1e6:g} -> {target/1e6:g} MHz '
                  f'(ratio {self.ratio:g}; system-wide)', flush=True)
            return self
        except BaseException as exc:
            try:
                if self.changed:
                    self._restore()
                self._record('failed', error=f'{type(exc).__name__}: {exc}')
            finally:
                self._release()
            raise

    def __exit__(self, exc_type, exc, traceback):
        # A second Ctrl+C/SIGTERM must not interrupt a write or worker drain.
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
        try:
            if self.changed or self.preserve_ceiling_hz is not None:
                try:
                    self.wait_idle(cancel=exc_type is not None)
                    self._restore()
                except Exception as cleanup_error:
                    self._record('restore-failed', error=f'{type(cleanup_error).__name__}: {cleanup_error}')
                    message = (f'GPU clock restoration failed; the lower ceiling may remain active. '
                               f'See {self.report_path}: {cleanup_error}')
                    if exc_type is None:
                        raise RuntimeError(message) from cleanup_error
                    warnings.warn(message)
                else:
                    self._record('restored')
                    print(f'GPU clock ceiling restored: {self.original_max/1e6:g} MHz', flush=True)
        finally:
            self._release()
            signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        return False
