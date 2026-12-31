"""Private local cuRobo worker. This process never imports robot-control code."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import socketserver
import signal
import stat
import subprocess
import sys
import threading
import time

from .motion_settings import CONFIG_PATH, load_motion_settings
from .gpu_clock import require_request_client, synchronize_local_cuda


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT/'.cache/planner'
SOCKET_PATH = CACHE/'service.sock'
MAX_MESSAGE = 64*1024*1024


def source_signature():
    digest = hashlib.sha256()
    package = Path(__file__).resolve().parent
    # Executor/UI edits do not change the GPU planning task. Changes to the
    # backend, geometry, frame transforms or motion policy do invalidate it.
    names = ('planner_service', 'planning', 'motion_settings', 'physical', 'review_geometry',
             'frames', 'gripper_collision', 'object_cloud', 'candidate_selection', 'diagnostics', 'app',
             'mapping', 'runtime_client', 'firmware_timing', 'gpu_clock')
    for path in [package/(name+'.py') for name in names]+[CONFIG_PATH, ROOT/'config/runtime.toml']:
        digest.update(str(path).encode()); digest.update(path.read_bytes())
    digest.update(json.dumps(load_motion_settings().record(), sort_keys=True).encode())
    return digest.hexdigest()


def robot_signature(robot):
    import yaml
    robot = Path(robot).resolve()
    kin = yaml.safe_load(robot.read_text())['robot_cfg']['kinematics']
    paths = [robot, Path(kin['urdf_path']), robot.with_name('physical_model.json'), CONFIG_PATH]
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path).encode())
        if path.is_file(): digest.update(path.read_bytes())
    digest.update(json.dumps(load_motion_settings().record(), sort_keys=True).encode())
    return digest.hexdigest()


class PlannerPool:
    """One compatible planner; a new observation always replaces its world."""
    def __init__(self, factory=None):
        self.factory = factory
        self.planner = None
        self.key = None
        self.mapper = None
        self.mapper_key = None
        self.warm_key = None

    def map_frame(self, request):
        from .runtime_client import require_gpu_clock_limit
        require_gpu_clock_limit()
        import numpy as np
        from .app import prepare_runtime
        from .frames import DepthFrame
        from .mapping import SceneMapper
        prepare_runtime()
        frame = DepthFrame.load(request['frame'])
        options = request.get('options', {})
        key = (frame.depth_m.shape, frame.meta['world_frame'], json.dumps(options, sort_keys=True))
        reused = self.mapper is not None and self.mapper_key == key
        started = time.perf_counter()
        if reused:
            self.mapper.reset()
        else:
            self.mapper = None
            self.mapper = SceneMapper(frame, **options)
            self.mapper_key = key
        excluded = None if request.get('excluded') is None else np.load(request['excluded'], allow_pickle=False)
        self.mapper.integrate(frame, excluded=excluded)
        report = self.mapper.save(Path(request['out']), save_tsdf=request.get('save_tsdf', True),
                                  robot_masked_pixels=request.get('robot_masked_pixels'))
        return dict(map=report, service=dict(reused=reused, mapping_s=time.perf_counter()-started, pid=os.getpid()))

    def warmup(self, request):
        import numpy as np
        from .frames import DepthFrame
        key = (robot_signature(request['robot']), tuple(request['image_shape']))
        if self.planner is not None and self.warm_key == key:
            return dict(reused=True, initialization_s=0., pid=os.getpid())
        height, width = request['image_shape']
        frame = DepthFrame(np.full((height, width), .5, np.float32),
            np.array([[width, 0, width/2], [0, width, height/2], [0, 0, 1]], np.float32),
            np.eye(4), dict(world_frame='base_link', synthetic=True)).validate()
        directory = CACHE/'warmup'
        directory.mkdir(parents=True, exist_ok=True)
        frame.save(directory/'frame.npz')
        self.map_frame(dict(frame=str(directory/'frame.npz'), out=str(directory/'map'), save_tsdf=False))
        _, stats = self.acquire(request['robot'], self.mapper.esdf())
        self.warm_key = key
        return dict(stats, pid=os.getpid())

    def acquire(self, robot, grid):
        features = getattr(grid, 'feature_tensor', None)
        dims = getattr(grid, 'dims', None)
        layout = (tuple(dims) if dims is not None else None, getattr(grid, 'voxel_size', None),
                  tuple(features.shape) if features is not None else None,
                  str(features.dtype) if features is not None else None)
        key = (robot_signature(robot), layout)
        reused = self.planner is not None and self.key == key
        started = time.perf_counter()
        if reused:
            self.planner.update_grid(grid)
        else:
            # Mapping keeps a separate reusable GPU allocation.
            if self.planner is not None:
                self.planner.close()
            self.planner = None
            self.warm_key = None
            if self.factory is None:
                from .planning import MotionPlanner
                factory = MotionPlanner
            else:
                factory = self.factory
            self.planner = factory(str(Path(robot).resolve()), grid=grid)
            self.key = key
        return self.planner, dict(reused=reused, initialization_s=0. if reused else time.perf_counter()-started,
                                  world_update_s=time.perf_counter()-started if reused else 0.)

    def plan(self, request):
        from .runtime_client import require_gpu_clock_limit
        require_gpu_clock_limit()
        import numpy as np
        from .app import prepare_runtime
        prepare_runtime()
        from .frames import DepthFrame
        from .planning import load_esdf
        from .gripper_collision import GripperCollisionChecker
        frame = DepthFrame.load(request['frame'])
        grid, world = load_esdf(request['map'])
        if world != frame.meta['world_frame']:
            raise ValueError('Planner map and observation coordinate systems differ')
        with np.load(request['object'], allow_pickle=False) as data:
            points = data['points']
        with np.load(request['grasps'], allow_pickle=False) as data:
            poses, scores = data['poses'], data['scores']
        selection = json.loads(Path(request['selection']).read_text())
        planner, stats = self.acquire(request['robot'], grid)
        checker = GripperCollisionChecker(request['robot'], frame, points, request['transform'])
        check_time = 0.
        def check(plan):
            nonlocal check_time
            checked_at = time.perf_counter()
            result = checker.check_plan(plan)
            check_time += time.perf_counter()-checked_at
            return result
        started = time.perf_counter()
        plan = planner.preview_grasps(np.asarray(request['q']), [f'joint{i}' for i in range(1, 7)],
            poses, np.asarray(request['transform']), scores, stop_after=request['stop_after'],
            candidate_order=selection['planning_order'], candidate_metadata=selection['candidates'],
            diagnostics_path=Path(request['diagnostics']), gripper_check=check,
            **(dict(firmware_limits=frame.meta['firmware_limits']) if frame.meta.get('firmware_limits') is not None else {}))
        stats.update(planning_s=time.perf_counter()-started, gripper_check_s=check_time, pid=os.getpid())
        plan['observation'] = frame.meta
        return dict(plan=plan, service=stats)

    def validate(self, request):
        from .runtime_client import require_gpu_clock_limit
        require_gpu_clock_limit()
        import numpy as np
        from .app import prepare_runtime
        from .frames import DepthFrame
        from .planning import load_esdf
        from .gripper_collision import GripperCollisionChecker
        prepare_runtime()
        frame = DepthFrame.load(request['frame'])
        grid, world = load_esdf(request['map'])
        if world != frame.meta['world_frame']:
            raise ValueError('Cached validation map and observation frames differ')
        plan = json.loads(Path(request['plan']).read_text())
        with np.load(request['object'], allow_pickle=False) as data:
            points = data['points']
            current_points = data['current_points']
        planner, stats = self.acquire(request['robot'], grid)
        started = time.perf_counter()
        trajectory = planner.validate_saved_plan(plan)
        gripper = GripperCollisionChecker(request['robot'], frame, points, request['transform']).check_plan(plan)
        current_gripper = GripperCollisionChecker(request['robot'], frame, current_points, request['transform']).check_plan(plan)
        stats['validation_s'] = time.perf_counter()-started
        return dict(ok=trajectory['ok'] is True and gripper['ok'] is True and current_gripper['ok'] is True,
                    trajectory=trajectory, gripper=gripper, current_gripper=current_gripper, service=stats)

    def close(self):
        if self.planner is not None:
            self.planner.close()
        self.planner = self.key = None
        self.mapper = self.mapper_key = self.warm_key = None


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, path, engine, idle_timeout):
        self.engine = engine
        self.plan_lock = threading.Lock()
        self.version = source_signature()
        self.last_activity = time.monotonic()
        self.idle_timeout = idle_timeout
        self.busy = self.stopping = False
        super().__init__(str(path), _Handler)
        self.timeout = .5


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(300.)
        try:
            raw = self.rfile.readline(MAX_MESSAGE+1)
            if len(raw) > MAX_MESSAGE or not raw.endswith(b'\n'):
                raise ValueError('Invalid planner request length')
            request = json.loads(raw)
            action = request['action']
            if action == 'status':
                result = dict(running=True, pid=os.getpid(), version=self.server.version,
                              busy=self.server.busy, initialized=self.server.engine.planner is not None,
                              stopping=self.server.stopping)
            elif action == 'stop':
                self.server.stopping = True
                result = dict(running=True, stopping=True)
            elif action in ('plan', 'map', 'warmup', 'validate', 'drain'):
                with self.server.plan_lock:
                    if self.server.stopping:
                        raise RuntimeError('Planner service is stopping')
                    require_request_client(self.connection)
                    self.server.busy = True
                    try:
                        if action == 'drain':
                            synchronize_local_cuda()
                            result = dict(drained=True)
                        else:
                            operation = {'plan': 'plan', 'map': 'map_frame', 'warmup': 'warmup', 'validate': 'validate'}[action]
                            result = getattr(self.server.engine, operation)(request)
                    finally:
                        self.server.busy = False
                        self.server.last_activity = time.monotonic()
            else:
                raise ValueError('Unknown planner action')
            response = dict(ok=True, result=result)
        except Exception as exc:
            response = dict(ok=False, error=str(exc), error_type=type(exc).__name__, diagnostics=getattr(exc, 'diagnostics', None))
        try:
            self.wfile.write((json.dumps(response, allow_nan=False)+'\n').encode())
        except (BrokenPipeError, ConnectionResetError):
            pass


def rpc(request, *, path=SOCKET_PATH, timeout=300.):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout)
        connection.connect(str(path))
        connection.sendall((json.dumps(request, allow_nan=False)+'\n').encode())
        with connection.makefile('rb') as reader:
            raw = reader.readline(MAX_MESSAGE+1)
        if not raw.endswith(b'\n') or len(raw) > MAX_MESSAGE:
            raise RuntimeError('Incomplete planner response')
    response = json.loads(raw)
    if not response['ok']:
        if response.get('diagnostics') is not None:
            from .planning import GraspPlanningError
            raise GraspPlanningError(response['error'], response['diagnostics'])
        raise ValueError('Planner service: '+response['error'])
    return response['result']


def status(*, path=SOCKET_PATH):
    try:
        return rpc(dict(action='status'), path=path, timeout=2.)
    except (OSError, RuntimeError, ValueError):
        return dict(running=False)


def stop(*, path=SOCKET_PATH):
    if not status(path=path)['running']:
        return dict(running=False)
    return rpc(dict(action='stop'), path=path, timeout=3.)


def ensure_service():
    CACHE.mkdir(parents=True, exist_ok=True)
    CACHE.chmod(0o700)
    with (CACHE/'startup.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = status()
        signature = source_signature()
        if existing.get('version') == signature:
            return existing
        if os.environ.get('CAPSTONE_RUNTIME_EXTERNAL') == '1':
            raise RuntimeError('Planner container is absent or out of date; restart the runtime containers')
        if existing['running']:
            if existing.get('busy'):
                raise RuntimeError('Planner source/settings changed while a request is running; retry when it finishes')
            stop()
            deadline = time.monotonic()+10
            while status()['running']:
                if time.monotonic() > deadline: raise TimeoutError('Old planner service did not stop')
                time.sleep(.1)
        # Socket closure can precede CUDA teardown. Wait for the worker's
        # lifetime lock too, so source/config reloads never race its cleanup.
        with (CACHE/'worker.lock').open('a') as worker_lock:
            deadline = time.monotonic()+30
            while True:
                try:
                    fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() > deadline:
                        raise TimeoutError('Previous planner worker is still shutting down or busy')
                    time.sleep(.1)
            fcntl.flock(worker_lock, fcntl.LOCK_UN)
        env = dict(os.environ)
        env['PYTHONPATH'] = str(ROOT/'src')+os.pathsep+env.get('PYTHONPATH', '')
        with (CACHE/'service.log').open('a') as output:
            process = subprocess.Popen([str(ROOT/'.venv/bin/python'), '-m', 'capstone_curobo.planner_service', '--serve'],
                env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic()+30
        while time.monotonic() < deadline:
            result = status()
            if result.get('version') == signature: return result
            if process.poll() is not None: raise RuntimeError(f'Planner service startup failed; see {CACHE/"service.log"}')
            time.sleep(.1)
        raise TimeoutError('Planner service startup timed out')


def plan_scene(robot, frame, candidate_out, q, transform, stop_after):
    ensure_service()
    candidate_out = Path(candidate_out).resolve()
    result = rpc(dict(action='plan', robot=str(Path(robot).resolve()), frame=str(Path(frame).resolve()),
        object=str(candidate_out/'object.npz'), grasps=str(candidate_out/'grasps.npz'),
        map=str(candidate_out/'planning-map/map.npz'), selection=str(candidate_out/'candidate-selection.json'),
        diagnostics=str(candidate_out/'planning-diagnostics.json'), q=list(map(float, q)),
        transform=transform.tolist() if hasattr(transform, 'tolist') else transform, stop_after=stop_after))
    return result['plan'], result['service']


def serve(*, path=SOCKET_PATH, engine=None, idle_timeout=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.chmod(0o700)
    # A slow status reply must never let a second process unlink a live
    # worker's socket or create another CUDA planner for the same endpoint.
    with (path.parent/'worker.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Planner worker already owns this endpoint') from exc
        _serve_owned(path, engine, idle_timeout)


def _serve_owned(path, engine, idle_timeout):
    if path.exists():
        if not stat.S_ISSOCK(path.lstat().st_mode) or path.lstat().st_uid != os.getuid():
            raise ValueError('Refusing to replace a non-owned planner socket')
        if status(path=path)['running']: raise RuntimeError('Planner service already running')
        path.unlink()
    pool = engine if engine is not None else PlannerPool()
    if idle_timeout is None:
        from .runtime_client import settings
        timeout = settings()['idle_timeout_s']
    else:
        timeout = idle_timeout
    server = _Server(path, pool, timeout)
    path.chmod(0o600)
    previous = {}
    if threading.current_thread() is threading.main_thread():
        for number in (signal.SIGTERM, signal.SIGINT):
            previous[number] = signal.signal(number, lambda *_: setattr(server, 'stopping', True))
    try:
        while not server.stopping:
            server.handle_request()
            if timeout > 0 and not server.busy and time.monotonic()-server.last_activity > timeout:
                break
    finally:
        server.server_close()
        with server.plan_lock: pool.close()
        path.unlink(missing_ok=True)
        for number, handler in previous.items():
            signal.signal(number, handler)


if __name__ == '__main__':
    if sys.argv[1:] != ['--serve']:
        raise SystemExit('Use curobo-grasp planner-service status/stop')
    serve()
