"""RealSense RGB + native-depth live preview at http://127.0.0.1:8097."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sys
import tomllib

import cv2
import numpy as np
import pyrealsense2 as rs

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE/'piper_realsense/src'))
from capstone_mobile.canbus import adapter_lock


def preview_frame(pipeline, depth_scale):
    frames = pipeline.wait_for_frames(5000)
    color, depth = frames.get_color_frame(), frames.get_depth_frame()
    if not color or not depth:
        raise RuntimeError('Missing color or depth frame')
    rgb = np.asanyarray(color.get_data()).copy()
    depth_raw = np.asanyarray(depth.get_data())
    # Native depth deliberately keeps its wider field of view; no RGB alignment.
    depth_color = cv2.applyColorMap(
        cv2.convertScaleAbs(depth_raw, alpha=depth_scale*255/1.5), cv2.COLORMAP_TURBO)
    depth_color[depth_raw == 0] = 0
    for image, text in ((rgb, 'RGB'), (depth_color, 'Native depth (0 - 1.5 m)')):
        cv2.putText(image, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
    return np.hstack((rgb, depth_color))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial', help='Default: camera serial in mobile.toml')
    parser.add_argument('--port', type=int, default=8097)
    args = parser.parse_args()
    config_path = WORKSPACE/'piper_realsense/config/mobile.toml'
    camera = tomllib.loads(config_path.read_text())['camera']
    serial = args.serial or str(camera['serial'])
    pipeline = rs.pipeline(rs.context({'inherit': False}))
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != '/stream':
                page = b'''<!doctype html><meta charset="utf-8"><title>RealSense Live</title>
                <style>body{background:#171b22;color:white;font:16px sans-serif;margin:24px}
                img{width:100%;max-width:1280px}p{color:#aeb9c9}</style>
                <h2>RealSense Live</h2><p>Left: RGB | Right: native depth | Stop: Ctrl+C in terminal</p>
                <img src="/stream" alt="Live RGB and native depth">'''
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(page)))
                self.end_headers()
                self.wfile.write(page)
                return
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            try:
                while True:
                    ok, jpeg = cv2.imencode('.jpg', preview_frame(pipeline, depth_scale),
                                             [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if not ok:
                        raise RuntimeError('JPEG encoding failed')
                    payload = jpeg.tobytes()
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                     + str(len(payload)).encode()+b'\r\n\r\n'+payload+b'\r\n')
                    self.wfile.flush()
            except (ConnectionError, OSError):
                pass

        def log_message(self, *_args):
            pass

    with HTTPServer(('127.0.0.1', args.port), Handler) as server:
        with adapter_lock('camera-'+serial):
            profile = pipeline.start(config)
            try:
                depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
                image = preview_frame(pipeline, depth_scale)
                print(f'Camera ready: RGB + depth, preview {image.shape[1]}x{image.shape[0]}', flush=True)
                print(f'Open http://127.0.0.1:{server.server_port} | Stop: Ctrl+C', flush=True)
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                pipeline.stop()


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError) as exc:
        raise SystemExit(f'RealSense preview: {exc}')
