"""Lifecycle and private sockets for resident GPU inference. No robot commands."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import signal
import socketserver
import stat
import threading
import time

from .runtime_client import (ROOT, MAX_MESSAGE, ensure_worker, request, settings,
                             status, stop_worker, worker_dir, worker_signature)


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def __init__(self, path, kind, engine):
        self.kind, self.engine = kind, engine
        self.version = worker_signature(kind)
        self.lock = threading.Lock()
        self.busy = self.stopping = False
        self.last_activity = time.monotonic()
        super().__init__(str(path), _Handler)
        self.timeout = .2


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        from .gpu_clock import require_request_client, synchronize_local_cuda

        self.connection.settimeout(settings()['request_timeout_s'])
        try:
            raw = self.rfile.readline(MAX_MESSAGE+1)
            if len(raw) > MAX_MESSAGE or not raw.endswith(b'\n'):
                raise ValueError('Invalid runtime message')
            command = json.loads(raw)
            server = self.server
            if command['action'] == 'status':
                result = dict(running=True, kind=server.kind, pid=os.getpid(), version=server.version,
                    busy=server.busy, stopping=server.stopping,
                    initialized=server.engine.initialized,
                    session_active=getattr(server.engine, 'session_active', False),
                    loads=getattr(server.engine, 'loads', 0))
            elif command['action'] == 'stop':
                server.stopping = True
                result = dict(stopping=True)
            else:
                with server.lock:
                    if server.stopping:
                        raise RuntimeError('Runtime worker is stopping')
                    require_request_client(self.connection)
                    server.busy = True
                    try:
                        if command['action'] == 'drain':
                            if server.kind == 'sam3':
                                server.engine.drain(cancel=command['cancel'])
                            synchronize_local_cuda()
                            result = dict(drained=True)
                        else:
                            result = server.engine.handle(command)
                    finally:
                        server.busy = False
                        server.last_activity = time.monotonic()
            response = dict(ok=True, result=result)
        except Exception as error:
            response = dict(ok=False, error=f'{type(error).__name__}: {error}')
        try:
            self.wfile.write((json.dumps(response, allow_nan=False)+'\n').encode())
        except (BrokenPipeError, ConnectionResetError):
            pass


def serve(kind, *, engine=None, path=None, idle_timeout=None):
    path = worker_dir(kind)/'service.sock' if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.chmod(0o700)
    with (path.parent/'worker.lock').open('a') as lifetime:
        try:
            fcntl.flock(lifetime, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'{kind} worker already owns this endpoint') from error
        if path.exists():
            info = path.lstat()
            if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid():
                raise ValueError('Refusing to replace a non-owned runtime socket')
            path.unlink()
        if engine is None:
            if kind == 'grasp':
                from .grasp_service import GraspEngine
                engine = GraspEngine()
            else:
                from .sam3_service import Sam3Engine
                engine = Sam3Engine()
        server = _Server(path, kind, engine)
        path.chmod(0o600)
        timeout = settings()['idle_timeout_s'] if idle_timeout is None else idle_timeout
        previous = {}
        if threading.current_thread() is threading.main_thread():
            for number in (signal.SIGTERM, signal.SIGINT):
                previous[number] = signal.signal(number, lambda *_: setattr(server, 'stopping', True))
        try:
            while not server.stopping:
                server.handle_request()
                if timeout > 0 and not server.busy and not getattr(engine, 'session_active', False) and time.monotonic()-server.last_activity > timeout:
                    break
        finally:
            server.stopping = True
            server.server_close()
            with server.lock:
                engine.close()
            path.unlink(missing_ok=True)
            for number, handler in previous.items():
                signal.signal(number, handler)


def runtime_status():
    from .planner_service import status as planner_status
    return dict(grasp=status('grasp'), sam3=status('sam3'), planner=planner_status())


def start_runtime(robot, *, fast=True, sam3=True):
    """Warm synthetic inputs before capture; synthetic data never reaches execution."""
    from .runtime_client import require_gpu_clock_limit
    require_gpu_clock_limit()
    from .app import prepare_runtime
    from .planner_service import ensure_service, rpc
    prepare_runtime()
    directory = ROOT/'.cache/runtime'
    directory.mkdir(parents=True, exist_ok=True)
    directory.chmod(0o700)
    with (directory/'start.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        started = time.perf_counter()
        config = settings()
        shape = [config['image_height'], config['image_width']]
        ensure_worker('grasp')
        prepared = request('grasp', 'prepare', assets=str(ROOT/'assets'), fast=fast)
        if not prepared['reused']:
            print('Warming resident GraspGenX...', flush=True)
            request('grasp', 'warmup', assets=str(ROOT/'assets'), fast=fast)
        if sam3:
            ensure_worker('sam3')
            sam_state = request('sam3', 'prepare', image_shape=shape)
            if not sam_state['reused']:
                print('Warming resident SAM3...', flush=True)
                request('sam3', 'warmup', image_shape=shape)
        ensure_service()
        print('Checking resident cuRobo readiness...', flush=True)
        planner = rpc(dict(action='warmup', robot=str(Path(robot).resolve()), image_shape=shape))
        return dict(ready=True, startup_s=time.perf_counter()-started,
                    workers=runtime_status(), planner=planner)


def stop_runtime():
    from .planner_service import CACHE, status as planner_status, stop
    for kind in ('sam3', 'grasp'):
        stop_worker(kind)
    state = planner_status()
    if state['running']:
        stop()
        deadline = time.monotonic()+settings()['request_timeout_s']
        while True:
            with (CACHE/'worker.lock').open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    pass
            if time.monotonic() >= deadline:
                raise TimeoutError('Planner is still draining CUDA work')
            time.sleep(.1)
    return runtime_status()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', required=True, choices=['grasp', 'sam3'])
    args = parser.parse_args()
    from .app import prepare_runtime
    prepare_runtime()
    serve(args.worker)
