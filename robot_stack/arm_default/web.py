"""Authenticated, planning-only web UI. Does not import ROS or hardware drivers."""
from __future__ import annotations
import argparse
import hashlib
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import secrets
import signal
import subprocess
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
import default_pose as planner

ROOT = Path(__file__).resolve().parent


def rotate(axis, angle):
    a = np.asarray(axis, dtype=float); a /= np.linalg.norm(a)
    x, y, z = a
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle)*skew + (1-math.cos(angle))*(skew@skew)


def polyline(q):
    """Joint-centre preview in the copied physical model's arm base frame."""
    import yaml
    kin = yaml.safe_load(planner.MODEL.read_text())['robot_cfg']['kinematics']
    tree = ET.parse(kin['urdf_path']).getroot()
    transform = np.eye(4); points = [[0., 0., 0.]]
    for i, angle in enumerate(q, 1):
        joint = tree.find(f"joint[@name='joint{i}']")
        origin = joint.find('origin')
        xyz = list(map(float, origin.get('xyz', '0 0 0').split()))
        r, p, y = map(float, origin.get('rpy', '0 0 0').split())
        fixed = np.eye(4)
        fixed[:3, :3] = rotate([0,0,1], y)@rotate([0,1,0], p)@rotate([1,0,0], r)
        fixed[:3, 3] = xyz
        transform = transform@fixed
        points.append(transform[:3, 3].tolist())
        moving = np.eye(4)
        moving[:3, :3] = rotate(list(map(float, joint.find('axis').get('xyz').split())), angle)
        transform = transform@moving
    return points


def public_result(path):
    data = planner.read_json(path)
    if data.get('execution_authorized') is not False or data.get('motion_commands_sent') is not False:
        raise ValueError('Unexpected execution flags in offline result')
    phase = data['phases']['return_default']
    ids = np.unique(np.linspace(0, len(phase['position'])-1, min(200, len(phase['position'])), dtype=int))
    return {
        'duration_s': data['duration_s'], 'samples': len(phase['position']),
        'max_error_deg': max(abs(x) for x in data['goal_error_deg']),
        'peak_speed_rad_s': data['peak_sample_speed_rad_s'],
        'goal_encoder_deg': data['goal']['joints_deg'],
        'start_encoder_deg': data['input']['joints_deg'],
        'execution_authorized': False, 'motion_commands_sent': False,
        'preview': [{'time_s': phase['time_s'][int(i)],
                     'joints_deg': np.degrees(data['encoder_trajectory']['position_rad'][int(i)]).tolist(),
                     'points': polyline(phase['position'][int(i)])} for i in ids],
    }


class App:
    def __init__(self, root=ROOT, *, code=None, spawn=subprocess.Popen, timeout=600):
        self.root = Path(root)
        self.spawn, self.timeout = spawn, timeout
        self.code = code if code is not None else (ROOT.parent/'control_center/.access-code').read_text().strip()
        if not self.code:
            raise ValueError('Existing dashboard access code is missing')
        ref, context, offsets, goal, limits = planner.configuration()
        self.baseline = ref['joints_deg']
        self.bounds = np.degrees(limits - offsets[:, None] + np.array([.03, -.03])).tolist()
        self.context = context
        self.offsets = offsets
        self.lock = threading.RLock()
        self.sessions = {}
        self.failures = {}
        self.job = None
        self.process = None
        self.settings_path = self.root/'config/web_settings.json'
        self.settings = {'goal_encoder_deg': self.baseline, 'max_velocity_rad_s': .01}
        if self.settings_path.exists():
            self.settings = self.validate_settings(planner.read_json(self.settings_path))

    def angles(self, values):
        if not isinstance(values, list) or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in values):
            raise ValueError('관절각은 여섯 개의 숫자로 입력하세요.')
        array = planner.six(values, '관절각')
        for i, (value, (lo, hi)) in enumerate(zip(array, self.bounds), 1):
            if not lo <= value <= hi:
                raise ValueError(f'J{i} 허용 범위: {lo:.2f}° ~ {hi:.2f}°')
        return array.tolist()

    def validate_settings(self, value):
        speed = value.get('max_velocity_rad_s')
        if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not math.isfinite(speed) or not .001 <= speed <= .01:
            raise ValueError('계획 속도는 0.001~0.01 rad/s 범위로 입력하세요.')
        return {'goal_encoder_deg': self.angles(value.get('goal_encoder_deg')),
                'max_velocity_rad_s': speed}

    def save(self, value):
        settings = self.validate_settings(value)
        with self.lock:
            if self.job and self.job['status'] in ('queued', 'running'):
                raise ValueError('계산이 끝난 뒤 설정을 저장하세요.')
            self.settings_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.settings_path.with_suffix('.tmp')
            tmp.write_text(json.dumps(settings, indent=2, allow_nan=False)+'\n')
            tmp.replace(self.settings_path)
            self.settings = settings
        return settings

    def snapshot(self):
        with self.lock:
            return {'settings': self.settings, 'baseline_encoder_deg': self.baseline,
                    'limits_encoder_deg': self.bounds,
                    'job': self.job, 'hardware_connected': False, 'motion_commands_sent': False,
                    'safety_policy': {'clearance_by_category_m': {'basket': .01, 'scout': .03, 'ground': .05}, 'max_velocity_rad_s': .01, 'execution_authorized': False},
                    'source': '파지 팀 cuRobo 모델 복사본 · 저장된 default: 2026-11-10'}

    def start(self, value):
        start = self.angles(value.get('start_encoder_deg'))
        settings = self.validate_settings(value)
        with self.lock:
            if self.job and self.job['status'] in ('queued', 'running'):
                raise ValueError('이미 경로를 계산 중입니다.')
            identifier = secrets.token_hex(12)
            directory = self.root/'runs/web'/identifier
            directory.mkdir(parents=True)
            source = {'joint_names': planner.NAMES, 'joint_space': 'encoder',
                      'joints_deg': start, 'stationary': True, 'synthetic': True,
                      'source': 'Web manual input; not live robot feedback'}
            (directory/'start.json').write_text(json.dumps(source))
            (directory/'settings.json').write_text(json.dumps(settings))
            self.job = {'id': identifier, 'status': 'queued', 'started_at': time.time(),
                        'message': 'GPU 계획 준비 중', 'settings': settings, 'start_encoder_deg': start}
            threading.Thread(target=self._run, args=(identifier, directory), daemon=True).start()
            return dict(self.job)

    def _run(self, identifier, directory):
        try:
            with self.lock:
                self.job.update(status='running', message='cuRobo 경로 계산 중 · 첫 실행은 수분 걸릴 수 있습니다.')
            with (directory/'planner.log').open('w') as log:
                proc = self.spawn(['bash', str(ROOT/'run.bash'), 'plan',
                                   '--start', str(directory/'start.json'),
                                   '--settings', str(directory/'settings.json'),
                                   '--out', str(directory/'plan.json')],
                                  cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
                with self.lock:
                    self.process = proc
                try:
                    code = proc.wait(timeout=self.timeout)
                except subprocess.TimeoutExpired:
                    # Only this planning-only child process group is stopped.
                    import os
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL); proc.wait()
                    raise ValueError('계산 시간이 10분을 초과했습니다. 로그를 확인하세요.')
            if code:
                lines = (directory/'planner.log').read_text(errors='replace').splitlines()
                detail = next((s for s in reversed(lines) if s.startswith('ERROR:')), 'GPU 계획 실패 · 로그를 확인하세요.')
                raise ValueError(detail[:600])
            result = public_result(directory/'plan.json')
            with self.lock:
                self.job.update(status='completed', message='경로 계산 완료 · 실제 로봇은 움직이지 않았습니다.', result=result)
        except Exception as exc:
            with self.lock:
                if self.job and self.job['id'] == identifier:
                    self.job.update(status='failed', message=str(exc)[:600])
        finally:
            with self.lock:
                self.process = None

    def login(self, code, address):
        now = time.monotonic()
        with self.lock:
            self.failures = {k: v for k, v in self.failures.items() if now-v[1] < 60}
            count, last = self.failures.get(address, (0, 0))
            if count >= 10:
                raise ValueError('잠시 후 다시 로그인하세요.')
            if not secrets.compare_digest(str(code).encode(), self.code.encode()):
                self.failures[address] = (count+1, now)
                return None
            self.failures.pop(address, None)
            self.sessions = {k: v for k, v in self.sessions.items() if v > now}
            token = secrets.token_urlsafe(32)
            self.sessions[token] = now+43200
            return token


def dashboard_get(handler, app, path):
    """Mount inside the dashboard using its existing session and HTTP server."""
    assets = {'/default/': ('index.html', 'text/html; charset=utf-8'),
              '/default/app.js': ('app.js', 'text/javascript'),
              '/default/style.css': ('style.css', 'text/css')}
    if path == '/default':
        handler.reply(302, b'', 'text/plain', {'Location': '/default/'}); return
    if path in assets:
        name, kind = assets[path]
        content = (ROOT/'web_static'/name).read_bytes()
        if name == 'index.html':
            content = content.replace(b'href="/style.css"', b'href="/default/style.css"')
            content = content.replace(b'src="/app.js"', b'src="/default/app.js"')
            content = content.replace(b'href="/api/plan/', b'href="/default/api/plan/')
        handler.reply(200, content, kind); return
    if not handler.session():
        handler.reply(401, {'error': '기존 관제실에 로그인하세요.'}); return
    if path == '/default/api/state':
        handler.reply(200, app.snapshot()); return
    if path in ('/default/api/plan/download', '/default/api/plan/log'):
        with app.lock:
            if not app.job:
                handler.reply(404, {'error': '계산 기록이 없습니다.'}); return
            name = 'plan.json' if path.endswith('download') else 'planner.log'
            file = app.root/'runs/web'/app.job['id']/name
            if not file.exists():
                handler.reply(404, {'error': '아직 결과 파일이 없습니다.'}); return
            content = file.read_bytes() if name.endswith('.json') else file.read_bytes()[-65536:]
        handler.reply(200, content, 'application/octet-stream', {'Content-Disposition': f'attachment; filename="{name}"'}); return
    handler.reply(404, {'error': 'Not found'})


def dashboard_post(handler, app, path, data):
    # Called only after the dashboard's same-origin / JSON / session checks.
    if path == '/default/api/settings':
        handler.reply(200, app.save(data)); return
    if path == '/default/api/plan':
        handler.reply(202, app.start(data)); return
    handler.reply(404, {'error': 'Not found'})


def handler_for(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, code, value, ctype='application/json; charset=utf-8', headers=None):
            data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode() if ctype.startswith('application/json') else value
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            for key, val in (headers or {}).items():
                self.send_header(key, val)
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def authenticated(self):
            try:
                token = SimpleCookie(self.headers.get('Cookie', ''))['arm_default_session'].value
                with app.lock:
                    return app.sessions.get(token, 0) > time.monotonic()
            except (KeyError, ValueError):
                return False

        def do_GET(self):
            path = self.path.split('?')[0]
            files = {'/': ('index.html', 'text/html; charset=utf-8'),
                     '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
                     '/style.css': ('style.css', 'text/css; charset=utf-8')}
            if path in files:
                name, kind = files[path]
                self.reply(200, (ROOT/'web_static'/name).read_bytes(), kind); return
            if not self.authenticated():
                self.reply(401, {'error': '관제실 접속 코드로 로그인하세요.'}); return
            if path == '/api/state':
                self.reply(200, app.snapshot()); return
            if path in ('/api/plan/download', '/api/plan/log'):
                with app.lock:
                    job = app.job
                    if not job:
                        self.reply(404, {'error': '계산 기록이 없습니다.'}); return
                    name = 'plan.json' if path.endswith('download') else 'planner.log'
                    file = app.root/'runs/web'/job['id']/name
                    if not file.exists():
                        self.reply(404, {'error': '아직 결과 파일이 없습니다.'}); return
                    data = file.read_bytes() if name.endswith('.json') else file.read_bytes()[-65536:]
                self.reply(200, data, 'application/octet-stream', {'Content-Disposition': f'attachment; filename="{name}"'}); return
            self.reply(404, {'error': 'Not found'})

        def do_POST(self):
            if self.headers.get('Origin') and self.headers['Origin'] != 'http://'+self.headers.get('Host', ''):
                self.reply(403, {'error': 'Origin mismatch'}); return
            if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                self.reply(415, {'error': 'JSON required'}); return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 4096:
                    raise ValueError('Invalid request size')
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError('Invalid payload')
                if self.path == '/api/login':
                    token = app.login(data.get('code', ''), self.client_address[0])
                    if not token:
                        self.reply(403, {'error': '접속 코드가 다릅니다.'}); return
                    self.reply(200, {'ok': True}, headers={'Set-Cookie': f'arm_default_session={token}; HttpOnly; SameSite=Strict; Path=/; Max-Age=43200'}); return
                if not self.authenticated():
                    self.reply(401, {'error': '로그인이 필요합니다.'}); return
                if self.path == '/api/settings':
                    self.reply(200, app.save(data)); return
                if self.path == '/api/plan':
                    self.reply(202, app.start(data)); return
                self.reply(404, {'error': 'Not found'})
            except (ValueError, TypeError, KeyError, OSError) as exc:
                self.reply(400, {'error': str(exc)[:600]})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8081)
    args = parser.parse_args()
    app = App()
    server = ThreadingHTTPServer((args.host, args.port), handler_for(app))
    print(f'Default pose planner listening on {args.host}:{args.port}; no hardware transport', flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
