"""Frozen observation -> brain decision -> original pick/drop pipeline.

The control center owns the job. The model receives opaque request IDs, never
file paths or arbitrary joint targets. No model/API call runs in the ROS timer.
"""
import copy
import json
import math
import os
from pathlib import Path
import secrets
import signal
import subprocess
import threading
import time

from thor_uploader import ThorUploader

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / 'runs/collection'
CORE = ROOT.parent.parent / 'grasp_pipeline'
SIDES = {'trash': 'left', 'lost_property': 'right', 'unknown': None}
WAIT_PHASES = ('preparing_review', 'awaiting_decision', 'collecting', 'collection_preview')


def target_seed(target, mapped, camera, max_distance=.18):
    """Join map/camera detections by tracking ID and exposure; refuse ambiguity."""
    near = [r for r in mapped if r.get('label') == target['label']
            and math.hypot(r['x'] - target['x'], r['y'] - target['y']) <= max_distance]
    if not near:
        raise ValueError('접근한 대상의 최신 3D 관측이 없습니다.')
    near.sort(key=lambda r: math.hypot(r['x'] - target['x'], r['y'] - target['y']))
    if len(near) > 1:
        distance = lambda r: math.hypot(r['x'] - target['x'], r['y'] - target['y'])
        if distance(near[1]) - distance(near[0]) < .03:
            raise ValueError('같은 종류의 인접 물체를 구별할 수 없어 재관측이 필요합니다.')
    row = near[0]
    matches = [r for r in camera if ((r.get('uid') and r['uid'] == row.get('uid'))
               or (r.get('id') and r['id'] == row.get('id')))
               and abs(r.get('stamp', -10) - row.get('stamp', 10)) < .001]
    if len(matches) != 1 or not matches[0].get('uv'):
        raise ValueError('동일 대상·촬영 시각의 RGB 위치를 확인하지 못했습니다.')
    uv = [matches[0]['uv']['u'], matches[0]['uv']['v']]
    if len(uv) != 2 or not all(math.isfinite(v) and 0 <= v < 1 for v in uv):
        raise ValueError('대상의 RGB 위치가 영상 밖입니다.')
    return list(uv)


class CollectionJobs:
    def __init__(self, view, root=RUNS, clock=time.monotonic, uploader=None):
        self.view, self.root, self.clock = view, Path(root), clock
        self.lock = threading.RLock()
        self.cancelled = threading.Event()
        self.thread = self.process = None
        self.state = {'busy': False, 'status': 'idle'}
        if uploader is None:
            self.uploader = ThorUploader()
            self.uploader.start_retry_worker(interval=15.0)
        else:
            self.uploader = uploader

    def snapshot(self):
        with self.lock:
            return copy.deepcopy(self.state)

    def busy(self):
        return self.snapshot()['busy']

    def owns_thread(self):
        return self.thread is threading.current_thread()

    def begin(self, target, seed, mode='plan'):
        if mode not in ('plan', 'execute'):
            raise ValueError('수거 모드는 plan/execute입니다.')
        with self.lock:
            if self.state['busy']:
                raise ValueError('이미 판단·수거 작업이 진행 중입니다.')
            rid = secrets.token_hex(12)
            self.folder = self.root / rid
            self.folder.mkdir(parents=True)
            self.cancelled.clear()
            self.state = dict(busy=True, status='preparing', request_id=rid,
                              target=copy.deepcopy(target), seed=seed, mode=mode,
                              decision=None, message='RGB-D 촬영·SAM3 대상 분리 중')
            self._start(self._prepare)
            return self.snapshot()

    def _start(self, fn):
        self.thread = threading.Thread(target=self._guard, args=(fn,), daemon=True)
        self.thread.start()

    def _guard(self, fn):
        try:
            fn()
        except Exception as exc:
            physical_collection = self.state.get('mode') == 'execute' and self.state.get('status') == 'collecting'
            if physical_collection and not self.view.stopped:
                # A failed/cancelled carry may still hold an object. Reuse the
                # existing persistent stop lock before letting any next leg run.
                self.view.stop_all()
            with self.lock:
                self.state.update(busy=False, status='cancelled' if self.cancelled.is_set() else 'failed', message=str(exc))
        finally:
            self.process = None

    def _worker(self, command):
        if self.cancelled.is_set():
            raise ValueError('수거 취소')
        script = ROOT.parent / 'grasp_skill/collection_worker.bash'
        with open(self.folder / f'{command}.log', 'ab') as log:
            p = subprocess.Popen(['bash', str(script), command, str(self.folder)],
                                 stdout=log, stderr=log, start_new_session=True)
            self.process = p
            deadline = time.monotonic() + 600
            while p.poll() is None:
                if self.cancelled.wait(.1) or time.monotonic() >= deadline:
                    os.killpg(p.pid, signal.SIGINT)
                    try: p.wait(15)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid, signal.SIGTERM); p.wait(10)
                    raise ValueError('수거 취소 또는 계산 시간 초과 · 현재 자세 유지')
            if p.returncode:
                error = self.folder / f'{command}-error.json'
                msg = json.loads(error.read_text())['error'] if error.is_file() else f'{command} 실패 · {command}.log 확인'
                raise ValueError(msg)
        if self.cancelled.is_set():
            raise ValueError('수거 취소')

    def _prepare(self):
        v = self.view
        if self.state['mode'] == 'execute':
            g = v.gripper
            if g is None: raise ValueError('그리퍼 제어 기능이 없습니다.')
            g.request({'command': 'width', 'width_mm': 65., 'force_n': 1.})
            deadline = time.monotonic() + 10
            while g.snapshot()['busy']:
                if self.cancelled.wait(.05) or time.monotonic() > deadline:
                    g.stop(); raise ValueError('수거 촬영 전 그리퍼 개방 취소 또는 시간 초과')
            if g.snapshot()['result'] != 'reached': raise ValueError('수거 촬영 전 그리퍼 개방 실패')
        if self.cancelled.is_set():
            raise ValueError('수거 취소')
        v.grasp_jobs._capture(self.folder)
        (self.folder / 'request.json').write_text(json.dumps(self.snapshot(), ensure_ascii=False, indent=2))
        self._worker('prepare')
        observation = json.loads((self.folder / 'observation.json').read_text())
        with self.lock:
            self.state.update(status='awaiting_decision', observation_id=observation['observation_id'],
                              captured_monotonic=observation['captured_monotonic'],
                              expires_monotonic=observation['captured_monotonic'] + 120.,
                              message='brain이 쓰레기·분실물 여부를 판단하는 중')

    def inspect(self, request_id):
        with self.lock:
            self._check(request_id)
            if self.state['status'] != 'awaiting_decision':
                raise ValueError('판단 가능한 관측이 아닙니다.')
            return self.snapshot(), [(self.folder / name).read_bytes() for name in ('scene.jpg', 'target.jpg')]

    def _check(self, request_id, observation_id=None):
        if request_id != self.state.get('request_id'):
            raise ValueError('취소되었거나 다른 물체의 판단 요청입니다.')
        if observation_id is not None and observation_id != self.state.get('observation_id'):
            raise ValueError('다른 촬영 데이터에 대한 판단입니다.')
        if self.state['status'] in ('failed', 'cancelled') or self.cancelled.is_set():
            raise ValueError('종료된 판단 요청입니다.')
        if self.clock() > self.state.get('expires_monotonic', float('inf')):
            raise ValueError('촬영 유효시간이 지나 재관측이 필요합니다.')

    def resolve(self, request_id, observation_id, category, reason):
        if not isinstance(category, str) or category not in SIDES or not isinstance(reason, str) or not reason.strip() or len(reason) > 1000:
            raise ValueError('trash/lost_property/unknown 및 1–1000자의 판단 근거가 필요합니다.')
        with self.lock:
            self._check(request_id, observation_id)
            decision = dict(category=category, reason=reason.strip(), drop_bin=SIDES[category])
            if self.state.get('decision'):
                if self.state['decision'] != decision:
                    raise ValueError('이미 확정된 판단을 변경할 수 없습니다.')
                return self.snapshot()   # HTTP retries cannot execute twice
            if self.state['status'] != 'awaiting_decision':
                raise ValueError('현재 판단 결과를 받을 수 없습니다.')
            self.state.update(decision=decision)
            (self.folder / 'decision.json').write_text(json.dumps(decision, ensure_ascii=False, indent=2))
            if category == 'unknown':
                self.state.update(status='skipped', busy=False, message='판단 불가 · 대상 건너뜀')
            else:
                self.state.update(status='collecting', message=f"분류 확정 · {SIDES[category]} 바구니 파지·투하 중")
                self._start(self._collect)
            return self.snapshot()

    def _collect(self):
        self._worker('collect')
        result = json.loads((self.folder / 'result.json').read_text())
        mode = self.state['mode']
        drop = result.get('drop') or {}
        if mode == 'execute' and (result.get('status') != 'completed'
                or drop.get('target_reached') is not True or drop.get('gripper_opened') is not True):
            raise ValueError(result.get('error') or '바구니 도착·그리퍼 개방을 확인하지 못했습니다.')
        if mode == 'plan' and result.get('status') != 'preview':
            raise ValueError(result.get('error') or '파지·투하 계획 실패')
        if mode == 'execute' and (self.state.get('decision') or {}).get('category') == 'lost_property':
            image_path = str(self.folder / 'target.jpg')
            threading.Thread(
                target=self.uploader.upload_file,
                kwargs={'image_path': image_path, 'location': '4층 복도'},
                daemon=True,
            ).start()
        with self.lock:
            self.state.update(busy=False, status=result['status'], result=result,
                              message='바구니 투하 완료' if mode == 'execute' else '파지·바구니 목표 검사 완료 · 실제 구동 없음')

    def stop(self):
        self.cancelled.set()
        with self.lock:
            if not self.thread or not self.thread.is_alive():
                self.state.update(status='cancelled', busy=False, message='판단·수거 취소')
