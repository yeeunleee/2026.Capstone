"""Grasp of the object in front of the wrist camera (operator page, object mission, brain).

1. (execute only) open the gripper (gripper_control) so the capture records the opening used for the plan.
2. Snapshot from the server's synchronized color + aligned depth (capture_tap, like the calibration page) plus
   arm joints / gripper width, written in the snapshot.npz format of yelee's grasp_pipeline.
3. grasp_skill/nav_grasp.bash pick: yelee's pick_rgbd (automatic object selection, GraspGenX, cuRobo in the
   depth ESDF + our Scout/basket CAD boxes, execution checks) and, for execute, the copied PiPER executor.
   'override' skips only the unverified-calibration / unchecked-sweep checks; freshness, stationary capture and
   joint-offset agreement always apply.
Plans never move the arm. Execution moves it only through the copied executor (which holds the adapter lock).

Planning runs in a warm process (grasp_skill/rgbd_grasp_worker.py) that keeps the cuRobo planner, mapper and GraspGenX
loaded: ~45 s of GPU set-up once, then ~1-10 s per object instead of 55-85 s. It starts on the first grasp or when a
mission starts (prewarm) and exits after IDLE_EXIT_S without requests, so the shared GPU is released.
"""
import json, os, queue, signal, subprocess, threading, time
from pathlib import Path
import numpy as np
import capture_tap

ROOT = Path(__file__).resolve().parent
NAV = ROOT.parent
SKILL = NAV / 'grasp_skill'
RUNS = SKILL / 'runs/nav'
CAMERA_SERIAL = os.environ.get('RS_SERIAL', '')
OPEN_FOR_GRASP_MM = 65.
MAX_AGE_S = 240.      # capture -> execution; the executor still requires the arm at the capture joints (0.003 rad)
IDLE_EXIT_S = 20 * 60
STAGES = ['preflight', 'snapshot', 'import', 'pipeline', 'execution-check', 'execute']
IMAGES = {'scene': 'pick/pipeline/review/scene.png', 'trajectory': 'pick/pipeline/review/trajectory.png',
          'depth': 'pick/pipeline/selected_depth.png', 'input': 'pick/depth.png'}


def build_snapshot(path, color_bgr, depth_mm, K, D, joints_deg, gripper_m, stationary, now_monotonic):
    """snapshot.npz as written by rgbd_capture's hardware worker, from the aligned ROS stream.

    Depth is aligned to color, so the depth intrinsics are the color intrinsics and T_color_depth is identity."""
    if np.any(np.abs(np.asarray(D, float)) > 1e-8): raise ValueError('색 카메라 왜곡 계수가 0이 아니어서 정렬 depth를 그대로 쓸 수 없습니다.')
    h, w = depth_mm.shape
    intr = {'width': int(w), 'height': int(h), 'fx': float(K[0][0]), 'fy': float(K[1][1]), 'ppx': float(K[0][2]), 'ppy': float(K[1][2]),
            'coeffs': [0.] * 5, 'model': 'aligned_to_color'}
    meta = {'units': 'm_rad', 'camera_frame': 'color_optical', 'camera_serial': CAMERA_SERIAL, 'camera_model': 'Intel RealSense D435',
            'synthetic': False, 'q_capture': [float(np.radians(q)) for q in joints_deg], 'gripper_m_capture': gripper_m,
            'robot_stationary': bool(stationary), 'captured_utc': time.strftime('%Y-%m-%dT%H:%M:%S+00:00', time.gmtime()),
            'host_monotonic_s': float(now_monotonic), 'color_intrinsics': intr, 'depth_intrinsics': intr, 'depth_scale_m': .001,
            'T_color_depth': np.eye(4).tolist(), 'source': 'navigation control_center ROS aligned depth (capture_tap)'}
    rgb = np.ascontiguousarray(color_bgr[..., ::-1])
    np.savez_compressed(path, rgb=rgb, depth_raw=depth_mm.astype(np.uint16), xyz=np.zeros((0, 3)), uv=np.zeros((0, 2), np.int32),
                        masks=np.zeros((0, h, w), bool), detections='[]', meta=json.dumps(meta))
    return meta


class GraspJobs:
    def __init__(self, view):
        self.view = view; self.lock = threading.Lock(); self.process = None; self.stop_event = threading.Event()
        self.server = None; self.server_lines = None; self.server_io = threading.Lock(); self.server_state = 'off'; self.last_use = time.time()
        threading.Thread(target=self._idle_watch, daemon=True).start()
        self.state = {'busy': False, 'run': None, 'mode': None, 'override': False, 'stage': None, 'message': '대기',
                      'status': None, 'error': None, 'started': None, 'finished': None, 'images': [], 'source': None}
        RUNS.mkdir(parents=True, exist_ok=True)

    # ---- public
    def busy(self):
        with self.lock: return self.state['busy']

    def snapshot(self):
        with self.lock: return dict(self.state, server=self.server_state)

    def request(self, data, source='operator'):
        mode = data.get('mode', 'plan')
        if mode not in ('plan', 'execute'): raise ValueError('파지 모드는 plan 또는 execute입니다.')
        override = data.get('override') is True
        stop_after = data.get('stop_after', 'grasp')
        if stop_after not in ('approach', 'grasp', 'lift'): raise ValueError('stop_after는 approach/grasp/lift 중 하나입니다.')
        v = self.view
        if v.stopped: raise ValueError('전체 정지 상태입니다. 정지 잠금을 해제한 뒤 다시 시도하세요.')
        if not v.connections.selected.get('camera'): raise ValueError('카메라 연결 버튼을 먼저 누르세요.')
        if not v.connections.selected.get('piper'): raise ValueError('PiPER 연결 버튼을 먼저 누르세요.')
        if v.task['busy'] or v.returning.active or v.physical.busy(): raise ValueError('팔 작업이 진행 중입니다. 끝난 뒤 다시 시도하세요.')
        if v.gripper and v.gripper.snapshot()['busy']: raise ValueError('그리퍼가 움직이는 중입니다.')
        with self.lock:
            if self.state['busy']: raise ValueError('이미 파지 작업이 진행 중입니다.')
            run = time.strftime('%Y%m%d-%H%M%S'); self.stop_event.clear()
            self.state.update(busy=True, run=run, mode=mode, override=override, stage='preflight', status='running', error=None,
                              message='파지 준비 중', started=time.time(), finished=None, images=[], source=source, stop_after=stop_after)
        threading.Thread(target=self._run, args=(run, mode, override, stop_after), daemon=True).start()
        return {'ok': True, 'run': run}

    def stop(self):
        self.stop_event.set()
        if self.busy():
            p = self.server
            if p and p.poll() is None:
                try: os.killpg(p.pid, signal.SIGINT)   # aborts planning; an executor child holds the current pose on SIGINT
                except OSError: pass

    def prewarm(self):
        """Start the warm planning process in the background (e.g. when a mission starts)."""
        self.last_use = time.time()
        threading.Thread(target=self._warm, daemon=True).start()

    # ---- warm planning process
    def _start_server(self):
        if self.server and self.server.poll() is None: return self.server
        log = open(SKILL / 'runs/nav/server.log', 'a')
        self.server = subprocess.Popen(['bash', str(SKILL / 'nav_grasp.bash'), 'serve'], cwd=SKILL, stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1, start_new_session=True)
        lines = self.server_lines = queue.Queue()
        def pump(stream):
            for line in stream: lines.put(line)
            lines.put(None)
        threading.Thread(target=pump, args=(self.server.stdout,), daemon=True).start()
        self.server_state = 'starting'
        return self.server

    def _ask(self, request, on_wait=None):
        """One request to the warm process; returns its RESULT dict. Caller holds server_io."""
        p = self._start_server()
        p.stdin.write(json.dumps(request) + '\n'); p.stdin.flush()
        while True:
            try: line = self.server_lines.get(timeout=.5)
            except queue.Empty:
                if on_wait: on_wait()
                continue
            if line is None:
                self.server_state = 'off'; raise RuntimeError('파지 계산 프로세스가 종료됐습니다 (' + self._server_tail() + ')')
            if line.startswith('RESULT '): return json.loads(line[7:])

    def _warm(self):
        with self.server_io:
            if self.server_state == 'warm' and self.server and self.server.poll() is None: return
            try:
                r = self._ask({'cmd': 'warmup'})
                self.server_state = 'warm' if r.get('ok') else 'failed'
            except Exception:
                self.server_state = 'failed'

    def _idle_watch(self):
        while True:
            time.sleep(30)
            p = self.server
            if p and p.poll() is None and not self.busy() and time.time() - self.last_use > IDLE_EXIT_S and self.server_io.acquire(blocking=False):
                try:
                    p.stdin.write(json.dumps({'cmd': 'exit'}) + '\n'); p.stdin.flush(); p.wait(20)
                except Exception:
                    try: os.killpg(p.pid, signal.SIGTERM)
                    except OSError: pass
                finally:
                    self.server_state = 'off'; self.server_io.release()

    @staticmethod
    def _server_tail():
        try: return ((SKILL / 'runs/nav/server.log').read_text(errors='replace').strip().splitlines() or ['로그 없음'])[-1][:200]
        except OSError: return '로그 없음'

    def image(self, run, name):
        if name not in IMAGES or not run or not run.replace('-', '').isdigit(): raise ValueError('이미지 이름 오류')
        return (RUNS / run / IMAGES[name]).read_bytes()

    # ---- internals
    def _set(self, **kw):
        with self.lock: self.state.update(kw)

    def _open_gripper(self):
        g = self.view.gripper
        if g is None: raise RuntimeError('그리퍼 제어 기능이 없어 실행할 수 없습니다.')
        g.request({'command': 'width', 'width_mm': OPEN_FOR_GRASP_MM, 'force_n': 1.})
        while g.snapshot()['busy']:
            if self.stop_event.is_set(): g.stop()
            time.sleep(.05)
        s = g.snapshot()
        if s['result'] != 'reached': raise RuntimeError('그리퍼 열기 실패: ' + str(s['message']))
        time.sleep(.3)

    def _capture(self, folder):
        v = self.view
        info = getattr(v, 'camera_info', None)
        if info is None: raise RuntimeError('카메라 내부 파라미터(camera_info)를 아직 받지 못했습니다.')
        a0 = v.arm.snapshot()
        if not a0.get('connected') or not a0.get('capture_ready'):
            raise RuntimeError('팔이 1초 이상 멈춘 상태여야 촬영합니다 (' + str(a0.get('capture_reason', '피드백 확인 중')) + ').')
        g = a0.get('gripper') or {}
        if not g.get('position_valid'): raise RuntimeError('그리퍼 폭 피드백이 유효하지 않습니다: ' + str(g.get('position_reason')))
        got, done = {}, threading.Event()
        def sink(color_bgr, depth, header):
            if done.is_set(): return
            got.update(color=color_bgr.copy(), depth=depth.copy()); done.set()
        if getattr(v, 'calibration', None) is not None and v.calibration.capturing: raise RuntimeError('캘리브레이션 촬영 중입니다.')
        capture_tap.listener = sink
        try:
            if not done.wait(3.): raise RuntimeError('3초 안에 카메라 프레임이 들어오지 않았습니다.')
        finally:
            capture_tap.listener = None
        stamp = time.monotonic()
        a1 = v.arm.snapshot()
        q0, q1 = np.asarray(a0['joints_deg'], float), np.asarray(a1.get('joints_deg') or a0['joints_deg'], float)
        if np.max(np.abs(q1 - q0)) > .05: raise RuntimeError('촬영 중에 팔이 움직였습니다.')
        base = v.base_state()
        if base.get('moving'): raise RuntimeError('차체가 움직이는 중에는 촬영하지 않습니다.')
        h, w = got['depth'].shape
        if (info.width, info.height) != (w, h): raise RuntimeError('카메라 내부 파라미터와 영상 크기가 다릅니다.')
        K = np.asarray(info.k, float).reshape(3, 3)
        return build_snapshot(folder / 'snapshot.npz', got['color'], got['depth'], K, info.d, (q0 + q1) / 2, float(g['value']), True, stamp)

    def _run(self, run, mode, override, stop_after):
        folder = RUNS / run; folder.mkdir(parents=True)
        try:
            if mode == 'execute':
                self._set(stage='preflight', message=f'그리퍼를 {OPEN_FOR_GRASP_MM:.0f} mm로 여는 중'); self._open_gripper()
            if self.stop_event.is_set(): raise RuntimeError('정지 요청')
            self._set(stage='snapshot', message='RGB-D 촬영 중'); self._capture(folder)
            request = {'cmd': 'pick', 'snapshot': str(folder / 'snapshot.npz'), 'out': str(folder / 'pick'), 'max_age': MAX_AGE_S,
                       'stop_after': stop_after, 'move': mode == 'execute', 'override_checks': override}
            (folder / 'request.json').write_text(json.dumps(dict(request, mode=mode, source=self.state.get('source')), ensure_ascii=False, indent=1))
            warm = self.server_state == 'warm' and self.server and self.server.poll() is None
            self._set(stage='pipeline', message='물체 분리 · 파지 후보 · 경로 계산 중' + ('' if warm else ' (계산기 첫 준비 포함 약 1분)'))
            started = time.time()
            with self.server_io:
                if not warm:
                    r = self._ask({'cmd': 'warmup'}); self.server_state = 'warm' if r.get('ok') else 'failed'
                    if not r.get('ok'): raise RuntimeError('파지 계산기 준비 실패: ' + str(r.get('error')))
                if self.stop_event.is_set(): raise RuntimeError('정지 요청')
                result = self._ask(request, on_wait=lambda: self._progress(folder))
            self.last_use = time.time()
            report = self._report(folder)
            status = report.get('status') or ('failed' if not result.get('ok') else 'unknown')
            ok = status in ('preview', 'completed')
            took = f' · {time.time() - started:.0f}초'
            message = {'preview': '계획 완료 · 팔은 움직이지 않았습니다' + (' (실행 검사: ' + ('통과' if (report.get('execution_check') or {}).get('ready_with_override') else '막힘') + ')'),
                       'completed': f'파지 실행 완료 ({stop_after})'}.get(status, '') + took if status in ('preview', 'completed') else (report.get('error') or result.get('error') or '실패')
            self._set(status=status, message=message, error=None if ok else message, stage=report.get('failed_stage') or 'done',
                      images=[n for n, rel in IMAGES.items() if (folder / rel).exists()], check=report.get('execution_check'))
        except Exception as exc:
            self._set(status='failed', error=str(exc), message=str(exc))
        finally:
            self.last_use = time.time()
            self._set(busy=False, finished=time.time())

    def _progress(self, folder):
        r = self._report(folder)
        done = r.get('completed_stages') or []
        if 'execution-check' in done and self.state.get('mode') == 'execute': self._set(stage='execute', message='파지 실행 중 (접근 → 하강 → 닫기)')
        elif 'pipeline' in done: self._set(stage='execution-check', message='실행 검사 중')

    @staticmethod
    def _report(folder):
        try: return json.loads((folder / 'pick/pick.json').read_text())
        except (OSError, ValueError): return {}

