"""Save the depth frames behind each Depth stop, so a wrong target can be inspected afterwards.

Each stop writes runs/depth-stops/<time>/ with the last few processed depth frames (uint16 mm PNG,
color-aligned), the nearest color image, the annotated preview and metadata.json (intrinsics,
base_from_camera, map_from_base, candidates and their map coordinates, the selected candidate).
"""
import base64
from collections import deque
import json
from pathlib import Path
import shutil
import threading
import time

import cv2
import numpy as np

KEEP_FRAMES = 6      # frames before the stop: the tracker confirms within ~1 s
KEEP_STOPS = 100     # oldest folders are removed beyond this
# [2026-12-09 불꽃-2] RGB-depth 시각 맞추기 (사용자: "응 그렇게 해." - 기록기 RGB를 depth와 같은 시각으로 짝짓기).
# 이전 파일: robot_stack/backups/recorder-rgb-sync-20261209/orig/depth_stop_recorder.py
# Only 8 color frames were kept, so by the time a stop was written the color frame of the same instant was often gone
# and rgb.jpg came from up to 0.4 s earlier (robot still rolling -> overlays off by 5-7 cm). Keep ~2 s of color and
# save one RGB per depth frame (aligned depth carries the color frame's stamp, so the match is normally exact).
KEEP_COLOR = 60     # ~2 s at 30 fps; raw 640x480 frames, ~55 MB
ROOT = Path(__file__).resolve().parent / 'runs' / 'depth-stops'


class DepthStopRecorder:
    def __init__(self, node, color_topic='/camera/camera/color/image_raw', root=ROOT):
        self.node, self.root = node, Path(root)
        self.frames = deque(maxlen=KEEP_FRAMES)
        self.color = deque(maxlen=KEEP_COLOR)   # [2026-12-09 불꽃-2] was maxlen=8
        self.lock = threading.Lock()
        try:
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import Image
            self.subscription = node.create_subscription(Image, color_topic, self.receive_color, qos_profile_sensor_data)
        except Exception as exc:   # recording is diagnostic only: never break the mission input
            self.subscription = None
            self.warn(f'Depth 정지 기록: 컬러 영상 구독 실패 ({exc})')

    def warn(self, text):
        try:
            self.node.get_logger().warning(text, throttle_duration_sec=10.0)
        except Exception:
            pass

    def receive_color(self, msg):
        with self.lock:
            self.color.append(msg)   # converted only when a stop is written

    def add(self, raw_mm, stamp_ns, intrinsics, base_from_camera, map_from_base, candidates, rows):
        frame = dict(raw=np.array(raw_mm, dtype=np.uint16, copy=True), stamp_ns=int(stamp_ns),
                     K=np.asarray(intrinsics, dtype=float).tolist(),
                     base_from_camera=np.asarray(base_from_camera, dtype=float).tolist(),
                     map_from_base=None if map_from_base is None else np.asarray(map_from_base, dtype=float).tolist(),
                     candidates=[dict(box=c['box'], distance_m=c['distance_m'],
                                      center_base_m=[float(v) for v in c['center_base_m']]) for c in candidates or []],
                     rows=[dict(x=r['x'], y=r['y'], z=r['z']) for r in rows or []])
        with self.lock:
            self.frames.append(frame)

    def stop(self, selected, preview=None, mission=None):
        """Write the buffered frames on a background thread; selected is the candidate index in the last frame."""
        with self.lock:
            frames = list(self.frames)
            color = list(self.color)
        if not frames:
            return
        threading.Thread(target=self.write, args=(frames, color, selected, preview, mission),
                         name='depth-stop-record', daemon=True).start()

    def write(self, frames, color, selected, preview, mission):
        try:
            last = frames[-1]
            folder = self.root / time.strftime('%Y%m%d-%H%M%S', time.localtime(last['stamp_ns'] * 1e-9))
            folder = folder.with_name(f'{folder.name}-{last["stamp_ns"] % 10**9:09d}')
            folder.mkdir(parents=True, exist_ok=True)
            for index, frame in enumerate(frames):
                cv2.imwrite(str(folder / f'depth_{index:02d}.png'), frame.pop('raw'))
                frame['file'] = f'depth_{index:02d}.png'
            # [2026-12-09 불꽃-2] one RGB per depth frame, same stamp when available (rgb_XX.jpg, rgb_stamp_ns per frame)
            for index, frame in enumerate(frames):
                pair = self.nearest_color(color, frame['stamp_ns'])
                if pair is not None:
                    cv2.imwrite(str(folder / f'rgb_{index:02d}.jpg'), pair[0], [cv2.IMWRITE_JPEG_QUALITY, 90])
                    frame['rgb_file'], frame['rgb_stamp_ns'] = f'rgb_{index:02d}.jpg', int(pair[1])
            rgb = self.nearest_color(color, last['stamp_ns'])
            if rgb is not None:
                cv2.imwrite(str(folder / 'rgb.jpg'), rgb[0], [cv2.IMWRITE_JPEG_QUALITY, 90])
            if preview:
                (folder / 'preview.jpg').write_bytes(base64.b64decode(preview))
            meta = dict(selected=selected, frames=frames, mission=mission,
                        rgb_stamp_ns=None if rgb is None else rgb[1], depth_unit='mm, aligned to color')
            (folder / 'metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
            self.prune()
        except Exception as exc:
            self.warn(f'Depth 정지 기록 저장 실패: {exc}')

    def nearest_color(self, color, stamp_ns):
        best = None
        for msg in color:
            t = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            if best is None or abs(t - stamp_ns) < abs(best[1] - stamp_ns):
                best = (msg, t)
        if best is None or abs(best[1] - stamp_ns) > 5 * 10**8:
            return None
        msg = best[0]
        channels = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4}.get(msg.encoding)
        if channels is None:
            return None
        image = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)[:, :msg.width * channels]
        image = image.reshape(msg.height, msg.width, channels)
        convert = {'rgb8': cv2.COLOR_RGB2BGR, 'rgba8': cv2.COLOR_RGBA2BGR, 'bgra8': cv2.COLOR_BGRA2BGR}.get(msg.encoding)
        return (cv2.cvtColor(image, convert) if convert else image.copy()), best[1]

    def prune(self):
        folders = sorted(p for p in self.root.iterdir() if p.is_dir())
        for old in folders[:-KEEP_STOPS]:
            shutil.rmtree(old, ignore_errors=True)
