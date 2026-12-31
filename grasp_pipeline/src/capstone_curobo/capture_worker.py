"""Run-scoped RealSense stream; CAN is leased only for a snapshot.

Executed by piper_realsense's native-driver Python. Keep this module NumPy
only: importing the grasp/planning environment would mix incompatible binaries.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack, redirect_stdout
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import sys
import threading
import time

import numpy as np


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, allow_nan=False, indent=2)+'\n')
    temporary.replace(path)


def atomic_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def snapshot_arrays(native):
    """Same color-cloud/z-buffer contract as load_native_snapshot, without SciPy."""
    meta = json.loads(str(native['meta']))
    rgb = native['rgb']
    height, width = rgb.shape[:2]
    vertices = np.asarray(native['vertices'], float).reshape(-1, 3)
    texture = np.asarray(native['texture'], float).reshape(-1, 2)
    if len(vertices) != len(texture):
        raise ValueError('Depth vertices/texture coordinates length mismatch')
    valid = (vertices[:, 2] > 0) & np.isfinite(vertices).all(1) & np.isfinite(texture).all(1)
    transform = np.asarray(meta['T_color_depth'], float)
    xyz = vertices[valid] @ transform[:3, :3].T+transform[:3, 3]
    uv = np.rint(texture[valid]*[width, height]).astype(np.int32)
    inside = ((uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0)
              & (uv[:, 1] < height) & (xyz[:, 2] > 0))
    xyz, uv = xyz[inside], uv[inside]
    indices = uv[:, 1]*width+uv[:, 0]
    zbuffer = np.full(height*width, np.inf)
    np.minimum.at(zbuffer, indices, xyz[:, 2])
    visible = xyz[:, 2] <= zbuffer[indices]+.003
    return dict(rgb=rgb, xyz=xyz[visible], uv=uv[visible], depth_raw=native['depth_raw'],
                meta=native['meta'], masks=np.empty((0, height, width), bool), detections='[]')


class CameraStream:
    """Continuously drain frames, retaining only the latest synchronized pair."""
    def __init__(self, settings, rs, adapter_lock, *, clock=time.monotonic, select_device=None):
        self.settings, self.rs, self.clock = settings, rs, clock
        self.stack = ExitStack()
        self.pipeline = None
        self.started = False
        self.thread = None
        self.stop = threading.Event()
        self.condition = threading.Condition()
        self.latest = None
        self.error = None
        self.sequence = 0
        self.last_frame_numbers = None
        try:
            self.stack.enter_context(adapter_lock('camera-'+settings.serial))
            if select_device is None:
                from capstone_mobile.camera import _selected_device as select_device
            context = rs.context({'inherit': False})
            select_device(rs, context, settings)
            self.pipeline = rs.pipeline(context)
            config = rs.config()
            config.enable_device(settings.serial)
            config.enable_stream(rs.stream.color, settings.width, settings.height, rs.format.rgb8, settings.fps)
            config.enable_stream(rs.stream.depth, settings.width, settings.height, rs.format.z16, settings.fps)
            profile = self.pipeline.start(config)
            self.started = True
            self.scale = profile.get_device().first_depth_sensor().get_depth_scale()
            if not np.isfinite(self.scale) or self.scale <= 0:
                raise ValueError('Invalid depth scale')
            self.warmed_at = self.clock()+settings.warmup_s
            self.pointcloud = rs.pointcloud()
            self.thread = threading.Thread(target=self._read, name='realsense-drain', daemon=True)
            self.thread.start()
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            while not self.stop.is_set():
                frames = self.pipeline.wait_for_frames(3000)
                received = self.clock()
                color, depth = frames.get_color_frame(), frames.get_depth_frame()
                if not color or not depth:
                    raise ValueError('Missing RGB/Depth')
                if str(color.get_frame_timestamp_domain()) != str(depth.get_frame_timestamp_domain()):
                    raise ValueError('RGB/Depth timestamp domains differ')
                if abs(color.get_timestamp()-depth.get_timestamp()) > 1000/self.settings.fps:
                    continue
                if received < self.warmed_at:
                    continue
                numbers = (color.get_frame_number(), depth.get_frame_number())
                if self.last_frame_numbers is not None:
                    if any(now < previous for now, previous in zip(numbers, self.last_frame_numbers)):
                        raise ValueError('Camera frame counters reset during the run')
                    if any(now == previous for now, previous in zip(numbers, self.last_frame_numbers)):
                        continue
                self.last_frame_numbers = numbers
                with self.condition:
                    self.sequence += 1
                    self.latest = (self.sequence, received, color, depth)
                    self.condition.notify_all()
        except Exception as error:
            with self.condition:
                self.error = error
                self.condition.notify_all()

    def frame_after(self, after, *, timeout=10.):
        deadline = self.clock()+timeout
        with self.condition:
            while True:
                if self.error is not None:
                    raise RuntimeError(f'Camera stream failed: {self.error}') from self.error
                if self.stop.is_set():
                    raise RuntimeError('Camera stream stopped')
                if self.latest is not None and self.latest[1] > after:
                    if self.clock()-self.latest[1] > .25:
                        raise ValueError('Camera frame is stale')
                    return self.latest
                remaining = deadline-self.clock()
                if remaining <= 0:
                    raise TimeoutError('No fresh synchronized RGB-D frame')
                self.condition.wait(min(.1, remaining))

    def encode(self, packet, sampled, request_id):
        sequence, received, color, depth = packet
        self.pointcloud.map_to(color)
        points = self.pointcloud.calculate(depth)
        extrinsics = depth.profile.get_extrinsics_to(color.profile)
        transform = np.eye(4)
        transform[:3, :3] = np.array(extrinsics.rotation).reshape(3, 3, order='F')
        transform[:3, 3] = extrinsics.translation

        def intrinsics(stream):
            value = stream.profile.as_video_stream_profile().get_intrinsics()
            return dict(width=value.width, height=value.height, fx=value.fx, fy=value.fy,
                        ppx=value.ppx, ppy=value.ppy, coeffs=list(value.coeffs), model=str(value.model))

        meta = dict(units='m_rad', camera_frame='color_optical', camera_serial=self.settings.serial,
            camera_model=self.settings.model, synthetic=False,
            captured_utc=datetime.now(timezone.utc).isoformat(), host_monotonic_s=received,
            color_intrinsics=intrinsics(color), depth_intrinsics=intrinsics(depth), depth_scale_m=self.scale,
            T_color_depth=transform.tolist(), color_frame_number=color.get_frame_number(),
            depth_frame_number=depth.get_frame_number(), color_timestamp_ms=color.get_timestamp(),
            depth_timestamp_ms=depth.get_timestamp(), timestamp_domain=str(color.get_frame_timestamp_domain()),
            capture_request_id=request_id, camera_sequence=sequence, camera_resident=True,
            q_capture=sampled.get('q_capture'), gripper_m_capture=sampled.get('gripper_m_capture'),
            robot_stationary=sampled.get('robot_stationary', False),
            stationary_feedback=sampled.get('stationary_feedback'),
            feedback_host_monotonic_s=sampled.get('host_monotonic_s'))
        return dict(rgb=np.asanyarray(color.get_data()).copy(),
            depth_raw=np.asanyarray(depth.get_data()).copy(),
            vertices=np.asanyarray(points.get_vertices()).view(np.float32).reshape(-1, 3).copy(),
            texture=np.asanyarray(points.get_texture_coordinates()).view(np.float32).reshape(-1, 2).copy(),
            meta=json.dumps(meta, allow_nan=False))

    def close(self):
        self.stop.set()
        try:
            if self.pipeline is not None and self.started:
                self.pipeline.stop()
                self.started = False
        finally:
            if self.thread is not None:
                self.thread.join(timeout=4.)
            self.stack.close()


@contextmanager
def feedback_lease(config, with_robot, feedback_class):
    """No enable/mode/motion calls. Release this entire lease before replying."""
    if not with_robot:
        yield None, {}
        return
    from capstone_mobile.canbus import adapter_lock, find_adapter, require_link
    from capstone_mobile.piper import PiperSession
    with ExitStack() as stack:
        arm = config['piper']
        stack.enter_context(adapter_lock(arm['adapter_serial']))
        interface = find_adapter(arm['adapter_serial'])
        require_link(interface, arm['bitrate'])
        session = PiperSession(interface, config)
        stack.callback(session.disconnect)
        session.connect()
        sampler = feedback_class(session.monitor)
        stop = threading.Event()
        thread = threading.Thread(target=sampler.run, args=(stop,), daemon=True)
        thread.start()
        stack.callback(thread.join)
        stack.callback(stop.set)
        info = dict(firmware=session.firmware, robot_interface=interface,
                    firmware_limits=[dict(record) for record in session.limit_records])
        if session.limit_readback_retries:
            info['firmware_limit_retries'] = session.limit_readback_retries
        yield sampler, info


class CaptureEngine:
    def __init__(self, camera, feedback, *, clock=time.monotonic):
        self.camera, self.feedback, self.clock = camera, feedback, clock
        self.last_sequence = 0
        self.captures = 0

    def capture(self, request):
        started = self.clock()
        raw = Path(request['out']).resolve()
        raw.mkdir(parents=True, exist_ok=True)
        if (raw/'native.npz').exists() or (raw/'snapshot.npz').exists():
            raise ValueError('Capture output already contains an observation')
        status = dict(state='capturing', motion_commands_sent=False, torque_commands_sent=False,
                      camera_resident=True, capture_request_id=request['id'])
        atomic_json(raw/'worker_status.json', status)
        try:
            with self.feedback(request.get('with_robot', False)) as (sampler, info):
                after = started
                if sampler is not None:
                    initial = sampler.sample()
                    after = initial['host_monotonic_s']+sampler.window_s
                packet = self.camera.frame_after(after)
                if packet[0] <= self.last_sequence or packet[1] <= after:
                    raise ValueError('Camera returned a reused or pre-request frame')
                sampled = sampler.sample() if sampler is not None else {}
                if sampler is not None and not 0 <= sampled['host_monotonic_s']-packet[1] <= .25:
                    raise ValueError('RGB-D and joint feedback timestamps are not synchronized')
                captured_at = self.clock()
                native = self.camera.encode(packet, sampled, request['id'])
                metadata = json.loads(str(native['meta']))
                metadata.update(firmware=info.get('firmware'), firmware_limits=info.get('firmware_limits'))
                native['meta'] = json.dumps(metadata, allow_nan=False)
                status.update(info, robot_feedback_available=sampled.get('q_capture') is not None,
                    robot_error=sampled.get('robot_error'), robot_stationary=sampled.get('robot_stationary', False),
                    stationary_feedback=sampled.get('stationary_feedback'))
            # No CAN ownership remains during compression/conversion, or on reply.
            status['can_released'] = True
            atomic_npz(raw/'native.npz', **native)
            self.last_sequence = packet[0]
            self.captures += 1
            valid = not request.get('with_robot') or (
                status['robot_feedback_available'] and status['robot_stationary'] and not status['robot_error'])
            conversion_started = self.clock()
            if valid:
                atomic_npz(raw/'snapshot.npz', **snapshot_arrays(native))
            status.update(state='captured', captures=self.captures, frames=1,
                          timings_s=dict(wait_and_feedback=captured_at-started,
                              encode_and_save=self.clock()-captured_at,
                              snapshot_conversion=self.clock()-conversion_started,
                              total=self.clock()-started))
            atomic_json(raw/'worker_status.json', status)
            return status
        except BaseException as error:
            status.update(state='error', error=f'{type(error).__name__}: {error}')
            atomic_json(raw/'worker_status.json', status)
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mobile-root', type=Path, required=True)
    parser.add_argument('--mobile-config', type=Path, required=True)
    parser.add_argument('--fixed-root', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.mobile_root/'src'))
    sys.path.insert(0, str(args.fixed_root/'src'))
    with redirect_stdout(sys.stderr):
        from capstone_mobile.config import load_config
        from capstone_mobile.camera import CameraSettings
        from capstone_mobile.canbus import adapter_lock
        from capstone_grasp.hardware_worker import CaptureFeedback
        import pyrealsense2 as rs
        config = load_config(args.mobile_config)

    def terminate(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, terminate)
    camera = None
    try:
        with redirect_stdout(sys.stderr):
            camera = CameraStream(CameraSettings.from_dict(config['camera']), rs, adapter_lock)
        engine = CaptureEngine(camera, lambda with_robot: feedback_lease(config, with_robot, CaptureFeedback))
        print(json.dumps(dict(event='ready', camera_resident=True)), flush=True)
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if request.get('action') == 'stop':
                    break
                if request.get('action') != 'capture':
                    raise ValueError('Unknown capture action')
                with redirect_stdout(sys.stderr):
                    result = engine.capture(request)
                response = dict(ok=True, id=request['id'], result=result)
            except Exception as error:
                response = dict(ok=False, error=f'{type(error).__name__}: {error}')
            print(json.dumps(response, allow_nan=False), flush=True)
    finally:
        if camera is not None:
            with redirect_stdout(sys.stderr):
                camera.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
