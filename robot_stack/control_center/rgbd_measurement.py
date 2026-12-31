"""Read-only RGB-D measurement alongside the operator console."""

import argparse
import base64
from collections import deque
from functools import lru_cache
from html import escape
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import signal
import sys
from threading import Lock, Thread
import time
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen

import cv2
from cv_bridge import CvBridge, CvBridgeError
from message_filters import ApproximateTimeSynchronizer, Subscriber
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener

from depth_mission_input import find_depth_candidates, transform_matrix
from default_profiles import park_joints_deg

ROOT = Path(__file__).resolve().parent
NAV = ROOT.parent
sys.path.insert(0, str(NAV / 'brain'))
from arm_preview import check, ik
sys.path.insert(0, str(NAV / 'slam_stack'))
from mount import Mount

MAX_FRAME_AGE_S = 1.0


def measure_point(depth, intrinsics, base_from_camera, bumper_x, u, v):
    height, width = depth.shape
    if not (0 <= u < width and 0 <= v < height):
        return None
    center = int(depth[v, u])
    if not center:
        return None
    patch = depth[max(0, v - 2):v + 3, max(0, u - 2):u + 3].astype(float)
    values = patch[(patch > 0) & (abs(patch - center) <= max(25, center * .03))]
    z = float(np.median(values)) * .001
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    ray = np.array([(u - intrinsics[0, 2]) / fx, (v - intrinsics[1, 2]) / fy, 1.])
    result = dict(depth_m=z, camera_distance_m=z * float(np.linalg.norm(ray)), pixels=int(values.size))
    if base_from_camera is not None:
        point = base_from_camera[:3, :3] @ (z * ray) + base_from_camera[:3, 3]
        x, y, _ = point
        result.update(base_xyz_m=point.tolist(), horizontal_m=math.hypot(x, y), bumper_forward_m=float(x - bumper_x))
    return result


class ReachEstimate:
    def __init__(self):
        mount = Mount()
        scout = json.loads((NAV / 'arm_default/assembly/scout-mini/scout-model.json').read_text())
        self.assembly = mount.scene
        self.placement = scout['placement']
        self.piper_from_base = np.linalg.inv(mount.base_piper)
        self.bumper_x = float(scout['body_bounds_m'][1][0])
        joints = {joint.get('name'): joint for joint in mount.kin.joints}
        self.limits = [[math.degrees(float(joints[f'joint{i}'].find('limit').get(name)))
                        for name in ('lower', 'upper')] for i in range(1, 7)]
        self.lock = Lock()

    def estimate(self, point):
        if not self.lock.acquire(blocking=False):
            return {'error': '도달 계산 중입니다. 완료 후 다시 시도하세요.'}
        try:
            x, y, z = self.piper_from_base[:3, :3] @ point + self.piper_from_base[:3, 3]
            floor = self.placement['floor_z_in_piper_frame_m']
            q, error = ik(self.assembly, self.placement, [x, y, z - floor], park_joints_deg(), self.limits, iters=180)
            pose = check(self.assembly, self.placement, q, self.limits)
            return dict(residual_m=error, reached=error <= .01, clearance_ok=pose['ok'], problems=pose['problems'])
        finally:
            self.lock.release()


class MeasurementFeed(Node):
    def __init__(self, bumper_x):
        super().__init__('rgbd_distance_measurement')
        self.bumper_x = bumper_x
        self.bridge = CvBridge()
        self.transforms = Buffer()
        self.listener = TransformListener(self.transforms, self)
        color = '/camera/camera/color/image_raw'
        depth = '/camera/camera/aligned_depth_to_color'
        self.inputs = [Subscriber(self, kind, topic, qos_profile=qos_profile_sensor_data)
                       for kind, topic in ((Image, color), (Image, depth + '/image_raw'),
                                           (CameraInfo, depth + '/camera_info'))]
        self.sync = ApproximateTimeSynchronizer(self.inputs, 8, .025)
        self.sync.registerCallback(self.receive)
        self.pending = deque(maxlen=10)
        self.frames = deque(maxlen=12)
        self.lock = Lock()
        self.last_stamp = 0
        self.sequence = 0
        self.create_timer(.2, self.process)

    def receive(self, rgb, depth, info):
        if (depth.encoding == '16UC1' and rgb.header.frame_id == depth.header.frame_id == info.header.frame_id
                and (rgb.width, rgb.height) == (depth.width, depth.height) == (info.width, info.height)):
            self.pending.append((rgb, depth, info))

    def resolve(self):
        fallback = None
        for rgb, depth, info in reversed(self.pending):
            stamp = Time.from_msg(depth.header.stamp)
            age = (self.get_clock().now() - stamp).nanoseconds * 1e-9
            if stamp.nanoseconds <= self.last_stamp or not .06 <= age <= .75:
                continue
            if fallback is None:
                fallback = (rgb, depth, info, stamp, None)
            try:
                transform = self.transforms.lookup_transform('base_link', depth.header.frame_id, stamp)
            except TransformException:
                continue
            return rgb, depth, info, stamp, transform_matrix(transform.transform)
        return fallback

    def process(self):
        pair = self.resolve()
        if pair is None:
            return
        rgb, depth, info, stamp, transform = pair
        self.last_stamp = stamp.nanoseconds
        try:
            color = self.bridge.imgmsg_to_cv2(rgb, 'bgr8')
            raw = self.bridge.imgmsg_to_cv2(depth, 'passthrough').copy()
            intrinsics = np.asarray(info.k).reshape(3, 3)
            if not np.isfinite(intrinsics).all() or min(intrinsics[0, 0], intrinsics[1, 1]) <= 0:
                raise ValueError('Invalid depth intrinsics')
            heat = cv2.applyColorMap(255 - np.clip(raw.astype(float) * (255 / 5000), 0, 255).astype('uint8'),
                                     cv2.COLORMAP_TURBO)
            heat[raw == 0] = 0
            images = {}
            for key, image in (('rgb', color), ('depth', heat)):
                ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not ok:
                    return
                images[key] = base64.b64encode(jpeg).decode('ascii')
            candidates = None if transform is None else find_depth_candidates(raw.astype('float32') * .001,
                                                                              intrinsics, transform)
        except (ValueError, CvBridgeError, cv2.error) as exc:
            self.get_logger().warning(str(exc), throttle_duration_sec=5.)
            return
        rows = []
        for candidate in candidates or []:
            x, y, z = candidate['center_base_m']
            camera_point = transform[:3, :3].T @ (np.array([x, y, z]) - transform[:3, 3])
            rows.append(dict(box=candidate['box'], base_xyz_m=[x, y, z], horizontal_m=math.hypot(x, y),
                             bumper_forward_m=x - self.bumper_x, depth_m=float(camera_point[2]),
                             camera_distance_m=float(np.linalg.norm(camera_point))))
        self.sequence += 1
        data = dict(sequence=self.sequence, stamp=f'{stamp.nanoseconds / 1e9:.3f}', width=depth.width, height=depth.height,
                    images=images, candidates=rows, valid_percent=round(100 * np.count_nonzero(raw) / raw.size, 1),
                    coordinates=transform is not None, floor=candidates is not None)
        captured_at = time.monotonic() - (self.get_clock().now() - stamp).nanoseconds * 1e-9
        with self.lock:
            self.frames.append((captured_at, data, raw, intrinsics, transform))

    def frame(self, sequence=None):
        with self.lock:
            for frame in reversed(self.frames):
                if sequence is None or sequence == frame[1]['sequence']:
                    return frame
        return None


@lru_cache(maxsize=64)
def valid_dashboard_session(session, second):
    request = Request('http://127.0.0.1:8080/api/operator/path-state', headers={'Cookie': f'session={session}'})
    try:
        with urlopen(request, timeout=1.5) as reply:
            return reply.status == 200
    except URLError:
        return False


def handler_for(feed, reach, dashboard):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, data, content_type='application/json; charset=utf-8'):
            body = data if isinstance(data, bytes) else json.dumps(data, allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_):
            pass

        def authorized(self):
            cookie = SimpleCookie()
            try:
                cookie.load(self.headers.get('Cookie', ''))
            except CookieError:
                return False
            token = cookie.get('session')
            if token is None or not token.value.isascii() or not all(c.isalnum() or c in '-_' for c in token.value):
                return False
            return valid_dashboard_session(token.value, int(time.monotonic()))

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == '/':
                page = (ROOT / 'static/operator/rgbd-measurement.html').read_bytes()
                self.reply(200, page.replace(b'{{DASHBOARD}}', escape(dashboard).encode()), 'text/html; charset=utf-8')
                return
            if url.path not in ('/api/measurement', '/api/reach'):
                self.reply(404, {'error': '경로 없음'})
                return
            if not self.authorized():
                self.reply(401, {'error': '같은 브라우저에서 관제웹에 먼저 로그인하세요.'})
                return
            query = parse_qs(url.query)
            try:
                self.measure(url.path, query)
            except (ValueError, KeyError):
                self.reply(400, {'error': '측정 좌표 또는 요청값을 확인하세요.'})

        def measure(self, path, query):
            sequence = int(query['sequence'][0]) if 'sequence' in query else None
            frame = feed.frame(sequence)
            if frame is None or time.monotonic() - frame[0] > MAX_FRAME_AGE_S:
                self.reply(503, {'error': '최신 RGB-D 동기 영상 대기 중'})
                return
            _, data, depth, intrinsics, transform = frame
            point = None
            if 'candidate' in query:
                index = int(query['candidate'][0])
                if not 0 <= index < len(data['candidates']):
                    raise ValueError('Unknown candidate')
                point = data['candidates'][index]
            elif 'u' in query and 'v' in query:
                point = measure_point(depth, intrinsics, transform, feed.bumper_x, int(query['u'][0]), int(query['v'][0]))
            if path == '/api/reach':
                if point is None or 'base_xyz_m' not in point:
                    self.reply(409, {'error': '도달 계산에 필요한 차체 기준 좌표가 없습니다.'})
                else:
                    self.reply(200, reach.estimate(np.asarray(point['base_xyz_m'])))
                return
            result = dict(data, point=point)
            if sequence is not None:
                result.pop('images')
            self.reply(200, result)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8086)
    args = parser.parse_args()
    reach = ReachEstimate()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    feed = MeasurementFeed(reach.bumper_x)
    worker = Thread(target=rclpy.spin, args=(feed,), daemon=True)
    worker.start()
    dashboard = f'http://{args.host}:8080/operator/'
    try:
        with ThreadingHTTPServer((args.host, args.port), handler_for(feed, reach, dashboard)) as server:
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()
        worker.join(timeout=2)
        feed.destroy_node()


if __name__ == '__main__':
    main()
