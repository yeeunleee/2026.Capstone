"""Local RealSense / SAM3 prompt laboratory. No robot control imports or calls."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import threading
import time
import tomllib
from urllib.parse import parse_qs, urlparse
import webbrowser
import zipfile

import cv2
import numpy as np

from .diagnostics import atomic_json, load_json
from .gpu_clock import GpuClockLimit, clock_ratio
from .rgb_exclusion import RgbExclusion
from .sam3_runtime import ROOT, Sam3Session


COLORS = [(78, 218, 185), (255, 178, 86), (110, 166, 255), (238, 129, 196),
          (198, 216, 104), (165, 144, 255), (91, 209, 236), (255, 130, 123)]


def encode_image(image, extension='.jpg'):
    ok, encoded = cv2.imencode(extension, image)
    if not ok:
        raise ValueError('Could not encode image')
    return encoded.tobytes()


@dataclass(frozen=True)
class Frame:
    number: int
    captured_at: float
    rgb: np.ndarray
    depth: np.ndarray
    depth_scale: float


def depth_preview(frame):
    image = cv2.applyColorMap(cv2.convertScaleAbs(frame.depth,
                              alpha=frame.depth_scale*255/1.5), cv2.COLORMAP_TURBO)
    image[frame.depth == 0] = 0
    return image


def camera_worker(out, serial, mobile_config):
    """Own the camera in the existing hardware venv; atomically publish one frame."""
    import pyrealsense2 as rs
    sys.path.insert(0, str(ROOT.parent/'piper_realsense/src'))
    from capstone_mobile.canbus import adapter_lock
    settings = tomllib.loads(mobile_config.read_text())['camera']
    pipeline = rs.pipeline(rs.context({'inherit': False}))
    config = rs.config()
    config.enable_device(serial)
    width, height, fps = (int(settings.get(k, v)) for k, v in
                          [('width', 640), ('height', 480), ('fps', 30)])
    config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    status = out/'camera.json'
    atomic_json(status, dict(status='starting', serial=serial))
    try:
        with adapter_lock('camera-'+serial):
            profile = pipeline.start(config)
            try:
                scale = profile.get_device().first_depth_sensor().get_depth_scale()
                next_publish = time.monotonic()+float(settings.get('warmup_s', 2))
                while True:
                    frames = pipeline.wait_for_frames(5000)
                    color, depth = frames.get_color_frame(), frames.get_depth_frame()
                    if not color or not depth or time.monotonic() < next_publish:
                        continue
                    next_publish = time.monotonic()+.1
                    temporary = out/'camera.tmp.npz'
                    np.savez(temporary, rgb=np.asanyarray(color.get_data()),
                             depth=np.asanyarray(depth.get_data()), depth_scale=scale,
                             number=int(color.get_frame_number()), captured_at=time.time())
                    temporary.replace(out/'camera.npz')
                    atomic_json(status, dict(status='ready', serial=serial, updated_at=time.time()))
            finally:
                pipeline.stop()
    except KeyboardInterrupt:
        atomic_json(status, dict(status='stopped', serial=serial))
    except Exception as exc:
        atomic_json(status, dict(status='failed', serial=serial, error=f'{type(exc).__name__}: {exc}'))
        raise


class LiveCamera:
    def __init__(self, out, serial, mobile_config):
        self.out, self.process, self.log = Path(out), None, None
        self.serial, self.mobile_config = serial, mobile_config
        self.last_number = None

    def start(self):
        python = Path(os.environ.get('CAPSTONE_CAMERA_PYTHON',
                                     ROOT.parent/'piper_realsense/.venv/bin/python'))
        if not python.is_file():
            raise ValueError(f'Camera Python not found: {python}')
        self.log = (self.out/'camera-worker.log').open('w')
        env = dict(os.environ, PYTHONPATH=str(ROOT/'src'), PYTHONUNBUFFERED='1')
        self.process = subprocess.Popen([str(python), '-m', 'capstone_curobo.sam3_live',
            '--camera-worker', '--out', str(self.out), '--serial', self.serial,
            '--mobile-config', str(self.mobile_config)], env=env, stdin=subprocess.DEVNULL,
            stdout=self.log, stderr=self.log)

    def read(self):
        state = load_json(self.out/'camera.json')
        if state.get('status') == 'failed':
            raise RuntimeError(state['error'])
        if self.process.poll() is not None:
            raise RuntimeError(f'Camera worker stopped. See {self.out / "camera-worker.log"}')
        path = self.out/'camera.npz'
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as data:
            number = int(data['number'])
            if self.last_number == number:
                return None
            frame = Frame(number, float(data['captured_at']), data['rgb'].copy(),
                          data['depth'].copy(), float(data['depth_scale']))
        self.last_number = number
        return frame

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=7)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.log:
            self.log.close()


def mask_rows(masks, scores):
    """Lossless row-major foreground runs plus contours for a browser canvas."""
    rows = []
    for index, (mask, score) in enumerate(zip(masks, scores)):
        flat = mask.reshape(-1).astype(np.int8)
        edges = np.flatnonzero(np.diff(np.pad(flat, (1, 1))))
        runs = np.column_stack((edges[::2], edges[1::2]-edges[::2])).reshape(-1)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        rows.append(dict(id=index+1, score=float(score), pixels=int(mask.sum()),
                         color=COLORS[index % len(COLORS)], runs=runs.tolist(),
                         contours=[contour.reshape(-1, 2).tolist() for contour in contours]))
    return rows


def validate_options(value):
    prompt = value.get('prompt', 'object')
    if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 240:
        raise ValueError('프롬프트는 1~240자로 입력하세요.')
    floor, interval = value.get('floor', .01), value.get('interval', 2.)
    for name, number, low, high in [('floor', floor, .001, .5), ('interval', interval, .5, 30)]:
        if type(number) not in (int, float) or not math.isfinite(number) or not low <= number <= high:
            raise ValueError(f'{name}: {low}~{high} 범위의 숫자가 필요합니다.')
    automatic = value.get('automatic', False)
    if type(automatic) is not bool:
        raise ValueError('automatic must be boolean')
    return dict(prompt=prompt.strip(), floor=float(floor), interval=float(interval), automatic=automatic)


class Laboratory:
    def __init__(self, camera, out, *, session_factory=Sam3Session, options=None):
        self.camera, self.out, self.session_factory = camera, Path(out), session_factory
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.latest = self.frozen = None
        self.rgb_jpeg = self.depth_jpeg = None
        self.camera_error = self.error = None
        self.busy = self.pending = False
        self.stage = '대기'
        self.options = validate_options(options or {})
        self.results = deque(maxlen=3)
        self.threads = []
        self.gpu_clock = None

    def start(self):
        self.camera.start()
        for target in (self._capture, self._infer):
            thread = threading.Thread(target=target, daemon=True)
            self.threads.append(thread)
            thread.start()

    def _capture(self):
        while not self.stop.is_set():
            try:
                frame = self.camera.read()
                if frame is not None:
                    rgb = encode_image(frame.rgb[:, :, ::-1])
                    depth = encode_image(depth_preview(frame))
                    with self.condition:
                        self.latest, self.rgb_jpeg, self.depth_jpeg = frame, rgb, depth
                        self.camera_error = None
                        self.condition.notify_all()
            except Exception as exc:
                with self.condition:
                    self.camera_error = str(exc)
            self.stop.wait(.08)

    def _fresh(self):
        return self.latest is not None and not self.camera_error and time.time()-self.latest.captured_at < 3

    def freeze(self, enabled):
        with self.condition:
            if enabled and not self._fresh():
                raise ValueError('새 카메라 프레임을 기다려 주세요.')
            self.frozen = self.latest if enabled else None
            if enabled:
                self.options['automatic'] = False
            self.condition.notify_all()

    def request(self, value, *, infer=True):
        options = validate_options(value)
        with self.condition:
            if infer and (self.busy or self.pending):
                raise BlockingIOError('이미 추론 중입니다. 완료 후 다시 실행하세요.')
            if infer and self.frozen is None and not self._fresh():
                raise ValueError('카메라가 준비되지 않았거나 영상이 오래됐습니다.')
            if options['automatic'] and self.frozen is not None:
                raise ValueError('연속 추론을 켜려면 프레임 고정을 해제하세요.')
            self.options = options
            if infer:
                self.pending = True
            self.condition.notify_all()

    def _infer(self):
        session, image_number, next_at, sequence = None, None, 0., 0
        try:
            while not self.stop.is_set():
                with self.condition:
                    automatic = self.options['automatic'] and self.frozen is None and self._fresh()
                    if not self.pending and not (automatic and time.monotonic() >= next_at):
                        self.condition.wait(.2)
                        continue
                    frame = self.frozen or self.latest
                    if frame is None:
                        self.condition.wait(.2)
                        continue
                    options = dict(self.options)
                    self.pending, self.busy, self.error = False, True, None
                    self.stage = 'SAM3 모델 로딩 중' if session is None else 'SAM3 추론 중'
                started = time.perf_counter()
                try:
                    exclusion = RgbExclusion.for_camera(frame.rgb.shape[:2], getattr(self.camera, 'serial', None))
                    rgb_input = exclusion.input_rgb(frame.rgb)
                    image_key = (frame.number, exclusion.report['sha256'])
                    if session is None:
                        session = self.session_factory(rgb_input, self.out/'sam3', retain_outputs=False)
                        image_number = image_key
                    elif image_number != image_key:
                        session.set_image(rgb_input)
                        image_number = image_key
                    masks, scores, runtime = session.predict_text(options['prompt'], confidence=options['floor'],
                                                                  diagnostic_confidence=options['floor'])
                    # Use all returned diagnostic candidates, including dtype boundary cases.
                    if runtime.get('mask_file'):
                        with np.load(runtime['mask_file'], allow_pickle=False) as data:
                            masks, scores = data['diagnostic_masks'].copy(), data['diagnostic_scores'].copy()
                    masks, scores = np.asarray(masks, bool), np.asarray(scores, float).reshape(-1)
                    if masks.shape != (len(scores), *frame.rgb.shape[:2]) or not np.isfinite(scores).all():
                        raise ValueError('SAM3 masks and scores do not match the captured RGB')
                    masks, fixed = exclusion.filter_masks(masks)
                    keep = ~fixed['rejected'] & masks.any(axis=(1, 2))
                    masks, scores = masks[keep], scores[keep]
                    sequence += 1
                    metadata = dict(id=sequence, frame_number=frame.number, captured_at=frame.captured_at,
                        prompt=options['prompt'], floor=options['floor'], width=frame.rgb.shape[1],
                        height=frame.rgb.shape[0], duration_s=time.perf_counter()-started,
                        inference_s=runtime.get('inference_s'), rows=mask_rows(masks, scores),
                        rgb_exclusion=dict(exclusion.report, rejected_candidates=int(fixed['rejected'].sum())))
                    display = exclusion.overlay(frame.rgb)
                    result = dict(metadata=metadata, frame=frame, masks=masks, scores=scores,
                                  display_rgb=display, fixed_rgb_excluded=exclusion.mask,
                                  jpeg=encode_image(display[:, :, ::-1]))
                    with self.condition:
                        self.results.append(result)
                        self.stage = '추론 완료'
                except Exception as exc:
                    with self.condition:
                        self.error, self.stage = str(exc), '추론 실패'
                        self.options['automatic'] = False
                    # A timeout can leave an unread reply; create a clean session next time.
                    if session:
                        session.close()
                        session, image_number = None, None
                finally:
                    with self.condition:
                        self.busy = False
                        next_at = time.monotonic()+options['interval']
        finally:
            if session:
                session.close()

    def state(self):
        with self.condition:
            return dict(camera_ready=self._fresh(), camera_error=self.camera_error,
                frame_number=self.latest.number if self.latest else None,
                frame_age_s=time.time()-self.latest.captured_at if self.latest else None,
                frozen=self.frozen is not None, frozen_frame=self.frozen.number if self.frozen else None,
                busy=self.busy or self.pending, stage=self.stage, error=self.error,
                result_id=self.results[-1]['metadata']['id'] if self.results else None,
                gpu_clock=None if self.gpu_clock is None else dict(
                    ratio=self.gpu_clock['ratio'], status=self.gpu_clock['status'],
                    original_max_mhz=self.gpu_clock['original_max_hz']/1e6,
                    max_mhz=self.gpu_clock['target_max_hz']/1e6),
                options=dict(self.options))

    def result(self, result_id=None):
        with self.condition:
            for result in reversed(self.results):
                if result_id is None or result['metadata']['id'] == result_id:
                    return result
        raise LookupError('결과가 없거나 만료됐습니다. 최신 결과를 확인하세요.')

    def close(self):
        self.stop.set()
        with self.condition:
            self.condition.notify_all()
        self.camera.close()
        for thread in self.threads:
            thread.join(timeout=190)

    def require_stopped(self, *, cancel=False):
        """Never raise the clock while our model is still initializing or running."""
        if any(thread.is_alive() for thread in self.threads):
            raise RuntimeError('SAM3 shutdown is not confirmed; retaining the GPU clock limit')


def export_result(result, threshold):
    from .prompt_review import _overlay
    metadata, frame = result['metadata'], result['frame']
    report = {key: value for key, value in metadata.items() if key != 'rows'}
    report.update(threshold=threshold, comparison='score > threshold (float32 display scores)',
                  depth_scale_m=frame.depth_scale, depth_aligned_to_rgb=False,
                  rows=[{k: v for k, v in row.items() if k not in ('runs', 'contours')}
                        for row in metadata['rows']])
    annotations = [(i, f'M{i+1} {score:.3f}', COLORS[i % len(COLORS)])
                   for i, score in enumerate(result['scores']) if score > threshold]
    arrays, archive = io.BytesIO(), io.BytesIO()
    np.savez_compressed(arrays, rgb=frame.rgb, depth_raw=frame.depth, depth_scale=frame.depth_scale,
                        masks=result['masks'], scores=result['scores'],
                        fixed_rgb_excluded=result['fixed_rgb_excluded'])
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as output:
        output.writestr('metadata.json', json.dumps(report, ensure_ascii=False, indent=2))
        output.writestr('rgb.png', encode_image(frame.rgb[:, :, ::-1], '.png'))
        output.writestr('overlay.png', encode_image(_overlay(result['display_rgb'], result['masks'], annotations)[:, :, ::-1], '.png'))
        output.writestr('masks-and-rgbd.npz', arrays.getvalue())
    return archive.getvalue()


class LabServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, laboratory, *, port=8097, token=None):
        self.lab, self.token = laboratory, token or secrets.token_urlsafe(24)
        super().__init__(('127.0.0.1', port), Handler)

    @property
    def url(self):
        return f'http://127.0.0.1:{self.server_port}/?token={self.token}'


class Handler(BaseHTTPRequestHandler):
    def send(self, value, status=200, kind='application/json; charset=utf-8', filename=None):
        body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode() if isinstance(value, dict) else value
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        if filename:
            self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def route(self):
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if query.get('token') != [self.server.token]:
            self.send(dict(error='Invalid lab session'), 403)
            return None, None
        return parsed.path, query

    def do_GET(self):
        path, query = self.route()
        if path is None:
            return
        lab = self.server.lab
        try:
            if path == '/':
                page = Path(__file__).with_name('sam3_live.html').read_text()
                self.send(page.replace('__TOKEN__', json.dumps(self.server.token)).encode(), kind='text/html; charset=utf-8')
            elif path == '/api/state':
                self.send(lab.state())
            elif path in ('/rgb.jpg', '/depth.jpg', '/frozen.jpg'):
                with lab.condition:
                    body = lab.rgb_jpeg if path == '/rgb.jpg' else lab.depth_jpeg
                    if path == '/frozen.jpg':
                        body = encode_image(lab.frozen.rgb[:, :, ::-1]) if lab.frozen else None
                if body is None:
                    raise LookupError('카메라 프레임 대기 중')
                self.send(body, kind='image/jpeg')
            elif path in ('/api/result', '/result.jpg', '/api/export'):
                result = lab.result(int(query['id'][0]) if 'id' in query else None)
                if path == '/api/result':
                    self.send(result['metadata'])
                elif path == '/result.jpg':
                    self.send(result['jpeg'], kind='image/jpeg')
                else:
                    threshold = float(query.get('threshold', ['.3'])[0])
                    if not math.isfinite(threshold) or not result['metadata']['floor'] <= threshold <= 1:
                        raise ValueError('Threshold must be within [candidate floor, 1]')
                    self.send(export_result(result, threshold), kind='application/zip',
                              filename=f'sam3-frame-{result["metadata"]["frame_number"]}-result-{result["metadata"]["id"]}.zip')
            else:
                self.send(dict(error='Not found'), 404)
        except LookupError as exc:
            self.send(dict(error=str(exc)), 404)
        except (ValueError, OSError) as exc:
            self.send(dict(error=str(exc)), 400)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        path, _ = self.route()
        if path is None:
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 4096:
                raise ValueError('Invalid body size')
            value = json.loads(self.rfile.read(length))
            if not isinstance(value, dict):
                raise ValueError('Expected an object')
            if path in ('/api/infer', '/api/configure'):
                self.server.lab.request(value, infer=path == '/api/infer')
            elif path == '/api/freeze':
                if type(value.get('enabled')) is not bool:
                    raise ValueError('enabled must be boolean')
                self.server.lab.freeze(value['enabled'])
            else:
                self.send(dict(error='Not found'), 404)
                return
            self.send(self.server.lab.state(), 202)
        except BlockingIOError as exc:
            self.send(dict(error=str(exc)), 409)
        except (ValueError, OSError) as exc:
            self.send(dict(error=str(exc)), 400)

    def log_message(self, *_args):
        pass


def run_laboratory(lab, server, *, ratio=.5, open_browser=True, serial=None):
    """Apply and verify the ceiling before starting the camera or any SAM3 work."""
    record = dict(url=server.url, pid=os.getpid(), serial=serial, out=str(lab.out), status='running')
    try:
        with GpuClockLimit(ratio, report_path=lab.out/'gpu-clock.json',
                           wait_idle=lab.require_stopped) as clock:
            lab.gpu_clock = clock.report
            try:
                lab.start()
                atomic_json(lab.out/'viewer.json', record)
                print(f'RealSense + SAM3 lab: {server.url}\nSession: {lab.out}\nStop: Ctrl+C', flush=True)
                if open_browser:
                    webbrowser.open(server.url)
                server.serve_forever(poll_interval=.2)
            except KeyboardInterrupt:
                pass
            finally:
                # The GPU guard restores only after the SAM3 subprocess has exited.
                lab.close()
    finally:
        server.server_close()
        atomic_json(lab.out/'viewer.json', dict(record, status='stopped'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8097)
    parser.add_argument('--serial')
    parser.add_argument('--mobile-config', type=Path, default=ROOT.parent/'piper_realsense/config/mobile.toml')
    parser.add_argument('--prompt', default='object')
    parser.add_argument('--candidate-floor', type=float, default=.01)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--token-file', type=Path, help='Reuse a private local session token across restarts')
    parser.add_argument('--gpu-clock-ratio', type=clock_ratio, default=.5,
                        help='System-wide GPU max clock / current ceiling, (0, 1]; default: 0.5')
    parser.add_argument('--camera-worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    serial = args.serial or str(tomllib.loads(args.mobile_config.read_text())['camera']['serial'])
    if args.camera_worker:
        camera_worker(args.out, serial, args.mobile_config)
        return 0
    options = validate_options(dict(prompt=args.prompt, floor=args.candidate_floor))
    out = (args.out or ROOT/'runs'/('sam3-live-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ'))).resolve()
    out.mkdir(parents=True, exist_ok=False)
    lab = Laboratory(LiveCamera(out, serial, args.mobile_config.resolve()), out, options=options)
    token = None
    if args.token_file:
        args.token_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(args.token_file, 'x', opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
                stream.write(secrets.token_urlsafe(24)+'\n')
        except FileExistsError:
            pass
        token = args.token_file.read_text().strip()
        if len(token) < 24 or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in token):
            raise ValueError('Invalid local session token file')
    server = LabServer(lab, port=args.port, token=token)
    run_laboratory(lab, server, ratio=args.gpu_clock_ratio,
                   open_browser=not args.no_browser, serial=serial)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
