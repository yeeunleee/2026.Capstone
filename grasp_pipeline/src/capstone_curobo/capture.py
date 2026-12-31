"""Feedback-only RGB-D capture using the existing hardware environment."""
from __future__ import annotations
import json
import os
from pathlib import Path
import selectors
import subprocess
import threading
import time
import uuid
import numpy as np
from .frames import import_snapshot
from .review import render_depth
from .stationary import require_stationary


class ResidentCapture:
    """Lazy camera process owned by one pick command, shared by its cycles."""
    def __init__(self, root, out, mobile_config):
        self.root, self.out = Path(root), Path(out)
        self.config = Path(mobile_config).resolve()
        self.process = self.log = None
        self.last_sequence = 0
        self.last_frame_numbers = None

    def _receive(self, timeout):
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            if not selector.select(timeout):
                raise TimeoutError(f'Camera worker timed out; see {self.out / "camera-worker.log"}')
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f'Camera worker exited; see {self.out / "camera-worker.log"}')
        return json.loads(line)

    def _start(self):
        if self.process is not None:
            if self.process.poll() is not None:
                raise RuntimeError('Resident camera exited; refusing to reuse its last frame')
            return
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = (self.out/'camera-worker.log').open('a')
        mobile = self.root.parent/'piper_realsense'
        env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
        env.pop('PYTHONPATH', None)
        try:
            self.process = subprocess.Popen([str(mobile/'.venv/bin/python'), '-u',
                str(Path(__file__).with_name('capture_worker.py')),
                '--mobile-root', str(mobile.resolve()), '--mobile-config', str(self.config),
                '--fixed-root', str((self.root.parent/'rgbd_capture').resolve())],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, env=env)
            if self._receive(30.).get('event') != 'ready':
                raise RuntimeError('Resident camera did not finish initialization')
        except BaseException:
            self.close()
            raise

    def capture(self, out, *, with_robot, mobile_config):
        if Path(mobile_config).resolve() != self.config:
            raise ValueError('A running camera cannot switch device profiles')
        started = time.monotonic()
        reused = self.process is not None
        self._start()
        request_id = uuid.uuid4().hex
        raw = Path(out).resolve()/'raw'
        self.process.stdin.write(json.dumps(dict(action='capture', id=request_id,
                                                out=str(raw), with_robot=with_robot))+'\n')
        self.process.stdin.flush()
        reply = self._receive(60.)
        if not reply.get('ok'):
            raise ValueError('Camera capture failed: '+reply.get('error', 'unknown error'))
        if reply.get('id') != request_id or reply['result'].get('can_released') is not True:
            raise ValueError('Capture acknowledgement or CAN release is missing')
        status = reply['result']
        with np.load(raw/'native.npz', allow_pickle=False) as data:
            meta = json.loads(str(data['meta']))
        sequence = meta.get('camera_sequence', 0)
        if meta.get('capture_request_id') != request_id or sequence <= self.last_sequence:
            raise ValueError('Capture returned an observation from a different request')
        numbers = (meta.get('color_frame_number'), meta.get('depth_frame_number'))
        if any(not isinstance(value, int) for value in numbers) or (
                self.last_frame_numbers is not None and any(
                    now <= previous for now, previous in zip(numbers, self.last_frame_numbers))):
            raise ValueError('Capture returned repeated sensor frame numbers')
        self.last_sequence = sequence
        self.last_frame_numbers = numbers
        if status.get('robot_error') or (with_robot and not status.get('robot_feedback_available')):
            raise ValueError(f"Robot feedback unavailable: {status.get('robot_error')}")
        if with_robot:
            require_stationary(meta)
        status.update(reused=reused, host_capture_s=time.monotonic()-started)
        from .diagnostics import atomic_json
        atomic_json(raw/'worker_status.json', status)
        return raw/'snapshot.npz'

    def close(self):
        process, self.process = self.process, None
        forced = False
        interrupted = None
        try:
            if process is not None:
                if process.poll() is None:
                    try:
                        process.stdin.write('{"action":"stop"}\n')
                        process.stdin.flush()
                    except (BrokenPipeError, OSError):
                        pass
                    try:
                        process.wait(timeout=8.)
                    except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
                        forced = True
                        if isinstance(error, KeyboardInterrupt):
                            interrupted = error
                        process.terminate()
                        try:
                            process.wait(timeout=5.)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=5.)
                for pipe in (process.stdin, process.stdout):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except OSError:
                            pass
                from .diagnostics import atomic_json
                atomic_json(self.out/'camera-session.json', dict(
                    status='terminated' if forced else 'closed' if process.returncode == 0 else 'failed',
                    worker_exit_code=process.returncode, last_camera_sequence=self.last_sequence))
        finally:
            if self.log is not None:
                self.log.close()
                self.log = None
        if interrupted is not None:
            raise interrupted


def remember_native(raw: Path) -> None:
    """Retain one atomically published depth frame; never accesses a device."""
    source = raw/'native.npz'
    if not source.exists():
        return
    with np.load(source, allow_pickle=False) as data:
        meta = json.loads(str(data['meta']))
        depth = data['depth_raw'].copy()
    history = raw/'history'
    history.mkdir(exist_ok=True)
    name = f"{int(meta['depth_frame_number']):09d}.npz"
    target = history/name
    if not target.exists():
        temporary = target.with_suffix('.tmp.npz')
        np.savez_compressed(temporary, depth_raw=depth, meta=json.dumps(meta))
        temporary.replace(target)


def capture_snapshot(root: Path, out: Path, *, with_robot=False,
                     mobile_config: Path | None = None, save_history=False) -> Path:
    from .run_resources import current_run, defer_review
    resources = current_run()
    if resources is not None and not save_history:
        config = mobile_config or root.parent/'piper_realsense/config/mobile.toml'
        snapshot = resources.camera.capture(out, with_robot=with_robot, mobile_config=config)
        frame = import_snapshot(snapshot)
        frame.save(out/'frame.npz')
        if not defer_review('depth', frame=str((out/'frame.npz').resolve()),
                            output=str((out/'depth.png').resolve())):
            render_depth(out/'depth.png', frame)
        return snapshot
    old = root.parent/'rgbd_capture'
    mobile = root.parent/'piper_realsense'
    raw = out.resolve()/'raw'
    config = (mobile_config or mobile/'config/mobile.toml').resolve()
    command = [str(mobile/'.venv/bin/python'), str(old/'src/capstone_grasp/hardware_worker.py'),
               '--mobile-root', str(mobile), '--mobile-config', str(config),
               '--out', str(raw), '--frames', '5', '--hz', '2']
    if with_robot:
        command.append('--robot-feedback')
    stop = threading.Event()

    def retain_frames():
        while not stop.is_set():
            try:
                remember_native(raw)
            except (OSError, ValueError, KeyError):
                pass  # Missing evidence never permits the noise exception.
            stop.wait(.05)

    thread = threading.Thread(target=retain_frames, daemon=True) if save_history else None
    if thread:
        thread.start()
    try:
        subprocess.run(command, check=True, timeout=60)
    finally:
        stop.set()
        if thread:
            thread.join()
    if save_history:
        remember_native(raw)
    status = json.loads((raw/'worker_status.json').read_text())
    if status.get('robot_error') or (with_robot and not status.get('robot_feedback_available')):
        raise ValueError(f"Robot feedback unavailable: {status.get('robot_error')}")
    if with_robot:
        # Reading only the small metadata member avoids decompressing images.
        # Reject before conversion, SAM3, inference or GPU planning can start.
        with np.load(raw/'native.npz', allow_pickle=False) as data:
            require_stationary(json.loads(str(data['meta'])))
    convert = ('import sys; from pathlib import Path; from capstone_grasp.perception import load_native_snapshot; '
               'load_native_snapshot(Path(sys.argv[1])).save(Path(sys.argv[2]))')
    snapshot = raw/'snapshot.npz'
    subprocess.run([str(old/'.venv/bin/python'), '-c', convert, str(raw/'native.npz'), str(snapshot)],
                   cwd=old, env=dict(os.environ, PYTHONPATH=str(old/'src')), check=True, timeout=60)
    frame = import_snapshot(snapshot)
    frame.save(out/'frame.npz')
    render_depth(out/'depth.png', frame)
    return snapshot
