"""Taught arm poses and the local operator CLI for the delivery motion."""
import argparse
import http.cookiejar
import json
import math
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPCookieProcessor, Request, build_opener


ROOT = Path(__file__).resolve().parent
POSE_DIR = ROOT.parents[1] / 'piper_realsense' / 'config'
API = '/api/operator/'


def read_pose(name, directory=POSE_DIR):
    path = directory / f'delivery_{name}.json'
    try:
        pose = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f'교시 자세를 읽을 수 없습니다: {path}') from exc
    if not isinstance(pose, dict):
        raise ValueError(f'교시 자세 형식 오류: {path}')
    joints = pose.get('joints_rad')
    arm = pose.get('arm')
    if (pose.get('version') != 1 or pose.get('kind') != 'drop_pose'
            or pose.get('joint_space') != 'encoder'
            or pose.get('joint_names') != [f'joint{i}' for i in range(1, 7)]
            or not isinstance(arm, dict) or not arm.get('adapter_serial')
            or not isinstance(joints, list) or len(joints) != 6
            or any(type(value) not in (int, float) or not math.isfinite(value)
                   for value in joints)):
        raise ValueError(f'교시 자세 형식 오류: {path}')
    return arm, [math.degrees(value) for value in joints]


class OperatorClient:
    def __init__(self):
        self.opener = build_opener(HTTPCookieProcessor(http.cookiejar.CookieJar()))
        self.request('/api/login', {'code': (ROOT / '.access-code').read_text().strip()})

    def request(self, path, data=None):
        body = None if data is None else json.dumps(data).encode()
        request = Request(f'http://127.0.0.1:8080{path}', data=body,
                          headers={'Content-Type': 'application/json'})
        try:
            with self.opener.open(request, timeout=8) as response:
                return json.load(response)
        except HTTPError as exc:
            raise ValueError(json.load(exc).get('error', str(exc))) from exc
        except URLError as exc:
            raise ValueError(f'로봇 작업실 연결 실패: {exc.reason}') from exc

    def prepare_receivers(self):
        state = self.request(API + 'state')
        if state['stopped']:
            raise ValueError('전체 정지 잠금을 로봇 작업실에서 확인하세요.')
        devices = state['connections']
        for role in ('scout', 'piper'):
            if not devices['selected'][role]:
                if not devices['can'].get(role, {}).get('ready'):
                    raise ValueError(f'{role} CAN 수신 연결을 확인하세요.')
                self.request(API + 'device', {'device': role, 'enabled': True})
        deadline = time.monotonic() + 5.
        while not (state['base_stopped'] and state['arm_connected']):
            if time.monotonic() >= deadline:
                raise ValueError('Scout 정지 또는 PiPER 수신 피드백을 확인할 수 없습니다.')
            time.sleep(.2)
            state = self.request(API + 'state')


def main():
    parser = argparse.ArgumentParser(description='배달 팔 동작: 카메라 +10° → 내려놓기 → 후퇴 → 카메라 +10°')
    parser.add_argument('--execute', action='store_true', required=True, help='실제 PiPER 이동을 요청합니다.')
    parser.add_argument('--taught-path', action='store_true',
                        help='두 교시 자세로 이동할 때 CAD 충돌 결과로 실행을 차단하지 않습니다.')
    args = parser.parse_args()
    try:
        client = OperatorClient()
        client.prepare_receivers()
        job = client.request(API + 'delivery-motion', {'taught_path': args.taught_path})['id']
        print(f'배달 팔 동작 {job} 시작', flush=True)
        previous = None
        try:
            while True:
                state = client.request(API + 'delivery-motion')
                if state.get('id') != job:
                    raise ValueError('배달 팔 작업이 변경됐습니다. 로봇 작업실에서 상태를 확인하세요.')
                message = state.get('message')
                if message != previous:
                    print(message, flush=True)
                    previous = message
                if not state['busy']:
                    return 0 if state.get('success') else 1
                time.sleep(.25)
        except (KeyboardInterrupt, ValueError, TimeoutError):
            try:
                client.request(API + 'delivery-motion-cancel', {'id': job})
            except (OSError, ValueError) as exc:
                print(f'정지 요청 확인 실패: {exc}', flush=True)
            raise
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
