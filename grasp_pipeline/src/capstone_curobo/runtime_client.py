"""Small local RPC clients; importing this module never initializes CUDA."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import tomllib
import uuid

import numpy as np

from .sam3_runtime import DEFAULT_OBJECT_CONFIDENCE

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'config/runtime.toml'
MAX_MESSAGE = 64*1024*1024


def settings():
    config = dict(enabled=True, idle_timeout_s=0., startup_timeout_s=180.,
                  request_timeout_s=300., image_height=480, image_width=640, max_gpu_clock_hz=693000000)
    if CONFIG.is_file():
        config.update(tomllib.loads(CONFIG.read_text()))
    for key in ('idle_timeout_s', 'startup_timeout_s', 'request_timeout_s'):
        value = config[key]
        if isinstance(value, bool) or not np.isfinite(value) or value < 0 or (key != 'idle_timeout_s' and value == 0):
            raise ValueError(f'Invalid runtime {key}')
    for key in ('image_height', 'image_width'):
        if type(config[key]) is not int or not 1 <= config[key] <= 4096:
            raise ValueError(f'Invalid runtime {key}')
    return config


def require_gpu_clock_limit():
    """GPU workers refuse uncapped inference, including direct socket requests."""
    path = Path(os.environ.get('CAPSTONE_GPU_MAX_FREQ_PATH', '/sys/class/devfreq/gpu-gpc-0/max_freq'))
    actual = int(path.read_text())
    ceiling = settings()['max_gpu_clock_hz']
    if type(ceiling) is not int or ceiling <= 0 or actual <= 0 or actual > ceiling:
        raise RuntimeError(f'GPU clock ceiling is {actual} Hz; apply the existing limit of '
                           f'{ceiling} Hz or lower before loading or running GPU models')
    return actual


def worker_dir(kind):
    if kind not in ('grasp', 'sam3'):
        raise ValueError('Unknown runtime worker')
    return ROOT/'.cache/runtime'/kind


def worker_signature(kind):
    digest = hashlib.sha256()
    names = ('runtime_client', 'runtime_service', 'gpu_clock', kind+'_service',
             'grasping' if kind == 'grasp' else 'sam3_runtime',
             'candidate_selection' if kind == 'grasp' else 'sam3_worker')
    if kind == 'sam3':
        names += ('sam3_runtime',)
    for path in [Path(__file__).with_name(n+'.py') for n in names]+[CONFIG]:
        digest.update(str(path).encode())
        if path.is_file():
            digest.update(path.read_bytes())
    # Runtime library/artifact/checkpoint overrides belong to the worker lifetime.
    keys = ('GRASPGENX_CPP_RUNTIME_LIBRARY', 'GRASPGENX_CPP_RUNTIME_ARTIFACTS') if kind == 'grasp' else (
        'CAPSTONE_SAM3_PYTHON', 'CAPSTONE_SAM3_CHECKPOINT')
    digest.update(json.dumps({k: os.environ.get(k) for k in keys}, sort_keys=True).encode())
    return digest.hexdigest()


def asset_signature(paths):
    return tuple((str(Path(p).resolve()), Path(p).stat().st_size, Path(p).stat().st_mtime_ns) for p in paths)


def rpc(request, *, path, timeout=None):
    timeout = settings()['request_timeout_s'] if timeout is None else timeout
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout)
        connection.connect(str(path))
        message = (json.dumps(request, allow_nan=False)+'\n').encode()
        if len(message) > MAX_MESSAGE:
            raise ValueError('Runtime request is too large')
        connection.sendall(message)
        with connection.makefile('rb') as reader:
            raw = reader.readline(MAX_MESSAGE+1)
    if len(raw) > MAX_MESSAGE or not raw.endswith(b'\n'):
        raise RuntimeError('Incomplete runtime response')
    response = json.loads(raw)
    if not response['ok']:
        raise ValueError('Runtime service: '+response['error'])
    return response['result']


def status(kind):
    try:
        return rpc(dict(action='status'), path=worker_dir(kind)/'service.sock', timeout=2.)
    except (FileNotFoundError, ConnectionRefusedError):
        return dict(running=False, kind=kind)


def wait_stopped(kind, *, timeout=300.):
    directory = worker_dir(kind)
    deadline = time.monotonic()+timeout
    while True:
        try:
            running = status(kind)['running']
        except (ConnectionResetError, RuntimeError):
            # Closing the listening socket may reset a queued status request.
            # The lifetime lock still proves whether CUDA teardown is done.
            running = False
        if not running:
            with (directory/'worker.lock').open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return
                except BlockingIOError:
                    pass
        if time.monotonic() >= deadline:
            raise TimeoutError(f'{kind} worker is still draining CUDA work')
        time.sleep(.1)


def stop_worker(kind, *, wait=True):
    directory = worker_dir(kind)
    if not directory.exists():
        return dict(running=False, kind=kind)
    state = status(kind)
    if state['running']:
        rpc(dict(action='stop'), path=directory/'service.sock', timeout=3.)
    if wait:
        wait_stopped(kind)
    return dict(running=False, kind=kind)


def ensure_worker(kind):
    directory = worker_dir(kind)
    directory.mkdir(parents=True, exist_ok=True)
    directory.chmod(0o700)
    with (directory/'startup.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        signature = worker_signature(kind)
        state = status(kind)
        if state.get('version') == signature and not state.get('stopping'):
            return state
        if os.environ.get('CAPSTONE_RUNTIME_EXTERNAL') == '1':
            raise RuntimeError(f'{kind} container is absent or out of date; restart the runtime containers')
        if state['running']:
            if state.get('busy') or state.get('session_active'):
                raise RuntimeError(f'{kind} configuration changed while a request is active')
            stop_worker(kind)
        else:
            wait_stopped(kind)
        env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
        env['PYTHONPATH'] = str(ROOT/'src')+os.pathsep+env.get('PYTHONPATH', '')
        python = os.environ.get('CAPSTONE_RUNTIME_PYTHON', str(ROOT/'.venv/bin/python'))
        with (directory/'service.log').open('a') as log:
            process = subprocess.Popen([python, '-m', 'capstone_curobo.runtime_service', '--worker', kind],
                env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic()+settings()['startup_timeout_s']
        while time.monotonic() < deadline:
            state = status(kind)
            if state.get('version') == signature:
                return state
            if process.poll() is not None:
                raise RuntimeError(f'{kind} startup failed; see {directory/"service.log"}')
            time.sleep(.1)
        raise TimeoutError(f'{kind} worker startup timed out')


def request(kind, action, **kwargs):
    return rpc(dict(action=action, **kwargs), path=worker_dir(kind)/'service.sock')


class GraspServiceClient:
    def __init__(self, assets, *, fast=False):
        self.assets, self.fast = str(Path(assets).resolve()), fast
        ensure_worker('grasp')
        self.stats = request('grasp', 'prepare', assets=self.assets, fast=fast)
        self.selected_source_ids = None

    def generate(self, points, *, threshold=-1., trace_path=None, top_k=None):
        if trace_path is None:
            raise ValueError('Resident inference requires an explicit trace output path')
        trace_path = Path(trace_path).resolve()
        source = trace_path.with_name('grasp-input.npy')
        np.save(source, points, allow_pickle=False)
        result = trace_path.with_name('grasp-result.npz')
        self.stats = request('grasp', 'generate', assets=self.assets, fast=self.fast,
            points=str(source), output=str(result), trace=str(trace_path), threshold=threshold, top_k=top_k)
        with np.load(result, allow_pickle=False) as data:
            self.selected_source_ids = data['source_ids'].copy()
            return data['poses'].copy(), data['scores'].copy()


class Sam3ServiceSession:
    """An image-scoped lease. Closing it releases the image, never the model."""
    def __init__(self, rgb, out):
        self.out = Path(out).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.token = uuid.uuid4().hex
        self.sequence = 0
        self.closed = True
        image = self.out/'sam3-input.npy'
        np.save(image, rgb, allow_pickle=False)
        ensure_worker('sam3')
        self.info = request('sam3', 'begin', token=self.token, image=str(image), out=str(self.out))
        self.closed = False
        (self.out/'sam3-runtime.json').write_text(json.dumps(self.info, indent=2)+'\n')

    def _predict(self, action, **kwargs):
        if self.closed:
            raise ValueError('SAM3 image session is closed')
        self.sequence += 1
        output = self.out/f'sam3-{action}-{self.sequence:03}.npz'
        result = request('sam3', action, token=self.token, output=str(output), **kwargs)
        return output, result

    def predict(self, x, y):
        output, result = self._predict('mask', x=x, y=y)
        with np.load(output, allow_pickle=False) as data:
            return data['mask'].copy(), result

    def predict_text(self, prompt, *, confidence=DEFAULT_OBJECT_CONFIDENCE, diagnostic_confidence=None):
        output, result = self._predict('objects', prompt=prompt, confidence=confidence,
                                      diagnostic_confidence=diagnostic_confidence)
        with np.load(output, allow_pickle=False) as data:
            return data['masks'].copy(), data['scores'].copy(), result

    def close(self):
        if not self.closed:
            try:
                request('sam3', 'release', token=self.token)
            finally:
                self.closed = True


class RemoteMapper:
    """Deferred mapping using a frame file and request-specific exclusion mask."""
    def __init__(self, frame, *, frame_path, **options):
        self.frame = frame
        self.frame_path = str(Path(frame_path).resolve())
        self.options = options
        self.excluded = None
        self.integrated = False
        self.stats = {}

    def integrate(self, frame, excluded=None):
        if self.integrated:
            raise ValueError('Reset the resident map before a new observation')
        if frame is not self.frame:
            raise ValueError('Resident map frame differs from the saved observation')
        self.excluded = excluded
        self.integrated = True

    def reset(self):
        self.excluded = None
        self.integrated = False

    def save(self, out, *, save_tsdf=True, robot_masked_pixels=None):
        if not self.integrated:
            raise ValueError('Integrate a fresh observation before saving the map')
        from .planner_service import ensure_service, rpc as planner_rpc
        ensure_service()
        out = Path(out).resolve()
        out.mkdir(parents=True, exist_ok=True)
        excluded = None
        if self.excluded is not None:
            excluded = out/'excluded.npy'
            np.save(excluded, self.excluded, allow_pickle=False)
        result = planner_rpc(dict(action='map', frame=self.frame_path, options=self.options,
            excluded=None if excluded is None else str(excluded), out=str(out), save_tsdf=save_tsdf,
            robot_masked_pixels=robot_masked_pixels))
        self.stats = result['service']
        return result['map']
