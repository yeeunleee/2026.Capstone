"""Arm-camera calibration from the operator web (page /operator/calibration/).

Captures color + aligned depth + camera intrinsics + arm joint angles at the poses the operator moves the arm to,
and runs the offline analysis (arm_default/calibration_fit.py) on them. This module never moves the arm (moves go
through the operator's joint-move, with its collision check, speed and stop handling) and never writes any
configuration file: results are reports in control_center/runs/calibration/<run>/.

Frames come from the server's existing synchronized color/depth callback through capture_tap (one frame, only while
a capture waits for it), so no second camera subscription is opened.
"""
import json, os, re, subprocess, threading, time
from pathlib import Path
import cv2
import numpy as np
import capture_tap

ROOT = Path(__file__).resolve().parent
NAV = ROOT.parent
RUNS = ROOT / 'runs/calibration'
RUN_ID = re.compile(r'^\d{8}-\d{6}$')
CAP_FILE = re.compile(r'^cap-\d{3}$')


class Calibration:
    def __init__(self, view):
        self.view = view
        self.lock = threading.Lock()
        self.capturing = False
        self.analysis = {}          # run id -> subprocess state
        RUNS.mkdir(parents=True, exist_ok=True)

    # ---- runs
    def folder(self, run):
        if not isinstance(run, str) or not RUN_ID.match(run): raise ValueError('캘리브레이션 실행 이름 형식 오류')
        f = RUNS / run
        if not (f / 'run.json').exists(): raise ValueError('없는 캘리브레이션 실행입니다.')
        return f

    def read(self, run):
        return json.loads((self.folder(run) / 'run.json').read_text())

    def write(self, run, data):
        f = self.folder(run) / 'run.json'; tmp = f.with_suffix('.tmp'); tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1)); tmp.replace(f)

    def new_run(self, data):
        name = str(data.get('name') or '').strip()[:40] or time.strftime('캘리브레이션 %m/%d %H:%M')
        run = time.strftime('%Y%m%d-%H%M%S')
        (RUNS / run).mkdir(parents=True, exist_ok=False)
        record = dict(id=run, name=name, created=time.strftime('%Y-%m-%dT%H:%M:%S'), poses=[], captures=[])
        tmp = RUNS / run / 'run.tmp'; tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1)); tmp.replace(RUNS / run / 'run.json')
        return {'ok': True, 'run': run}

    def set_poses(self, data):
        run = data.get('run'); poses = data.get('poses')
        if not isinstance(poses, list) or len(poses) > 30: raise ValueError('자세 목록 형식 오류 (최대 30개)')
        clean = []
        for i, p in enumerate(poses):
            q = p.get('joints_deg') if isinstance(p, dict) else None
            if not isinstance(q, list) or len(q) != 6 or any(type(v) not in (int, float) or not np.isfinite(v) for v in q):
                raise ValueError(f'{i+1}번 자세 관절값 오류')
            clean.append({'label': str(p.get('label') or f'자세 {i+1}')[:30], 'joints_deg': [round(float(v), 2) for v in q]})
        with self.lock:
            r = self.read(run); r['poses'] = clean; self.write(run, r)
        return {'ok': True, 'poses': len(clean)}

    def delete_capture(self, data):
        run = data.get('run'); name = data.get('capture')
        if not isinstance(name, str) or not CAP_FILE.match(name): raise ValueError('촬영 이름 형식 오류')
        f = self.folder(run)
        with self.lock:
            for ext in ('.npz', '.jpg'):
                (f / (name + ext)).unlink(missing_ok=True)
            r = self.read(run); r['captures'] = [c for c in r['captures'] if c['name'] != name]; self.write(run, r)
        return {'ok': True}

    # ---- capture
    def capture(self, data):
        run = data.get('run'); f = self.folder(run); label = str(data.get('label') or '')[:30]
        v = self.view
        if not v.connections.selected.get('camera'): raise ValueError('카메라 연결 버튼을 먼저 누르세요.')
        if v.task.get('busy') or v.physical.busy(): raise ValueError('팔이 움직이는 중에는 촬영할 수 없습니다.')
        a0 = v.arm.snapshot()
        if not a0.get('connected') or not 0 <= a0.get('age', 9) < .7: raise ValueError('최신 팔 관절 피드백이 없습니다.')
        if not a0.get('capture_ready'): raise ValueError('팔이 1초 이상 멈춘 상태에서 촬영하세요 (' + str(a0.get('capture_reason', '정지 확인 중')) + ').')
        info = getattr(v, 'camera_info', None)
        if info is None: raise ValueError('카메라 내부 파라미터(camera_info)를 아직 받지 못했습니다.')
        with self.lock:
            if self.capturing: raise ValueError('이미 촬영 중입니다.')
            self.capturing = True
        got, done = {}, threading.Event()
        def sink(color_bgr, depth, header):
            if done.is_set(): return
            got.update(color=color_bgr.copy(), depth=depth.copy(), stamp=f'{header.stamp.sec}.{header.stamp.nanosec:09d}', frame=header.frame_id)
            done.set()
        try:
            t0 = time.time(); capture_tap.listener = sink
            if not done.wait(3.0): raise ValueError('3초 안에 카메라 프레임이 들어오지 않았습니다.')
        finally:
            capture_tap.listener = None
            with self.lock: self.capturing = False
        a1 = v.arm.snapshot()
        q0, q1 = np.asarray(a0['joints_deg'], float), np.asarray(a1.get('joints_deg') or a0['joints_deg'], float)
        if np.max(np.abs(q1 - q0)) > .05: raise ValueError('촬영 중에 팔이 움직였습니다. 다시 촬영하세요.')
        h, w = got['depth'].shape
        if (info.width, info.height) != (w, h): raise ValueError('카메라 내부 파라미터와 영상 크기가 다릅니다.')
        K = np.asarray(info.k, float).reshape(3, 3); D = np.asarray(info.d, float)
        rgb = cv2.cvtColor(got['color'], cv2.COLOR_BGR2RGB)
        with self.lock:
            r = self.read(run); n = 1 + max([int(c['name'][4:]) for c in r['captures']] or [0]); name = f'cap-{n:03d}'
            meta = dict(label=label or f'촬영 {n}', captured_at=time.strftime('%Y-%m-%dT%H:%M:%S'), stamp=got['stamp'], camera_frame=got['frame'],
                        depth_unit_m=0.001, distortion=D.tolist(), arm_reference_deg=(a0.get('reference') or {}).get('joints_deg'),
                        joint_change_during_capture_deg=float(np.max(np.abs(q1 - q0))), capture_seconds=round(time.time() - t0, 3))
            np.savez_compressed(f / f'{name}.npz', rgb=rgb, depth=got['depth'], K=K, q_deg=(q0 + q1) / 2, meta=json.dumps(meta, ensure_ascii=False))
            thumb = cv2.resize(got['color'], (320, int(320 * h / w)))
            cv2.imwrite(str(f / f'{name}.jpg'), thumb, [cv2.IMWRITE_JPEG_QUALITY, 80])
            valid = float(np.count_nonzero(got['depth'])) / got['depth'].size
            r['captures'].append(dict(name=name, label=meta['label'], joints_deg=[round(float(x), 2) for x in (q0 + q1) / 2],
                                      captured_at=meta['captured_at'], valid_depth_percent=round(valid * 100, 1)))
            self.write(run, r)
        return {'ok': True, 'capture': name, 'valid_depth_percent': round(valid * 100, 1)}

    # ---- analysis (offline subprocess, low priority)
    def analyze(self, data):
        run = data.get('run'); f = self.folder(run)
        with self.lock:
            st = self.analysis.get(run)
            if st and st.get('state') == 'running': raise ValueError('이미 분석 중입니다.')
            if len(self.read(run)['captures']) < 3: raise ValueError('촬영이 3장 이상 필요합니다.')
            self.analysis[run] = dict(state='running', started=time.time())
        threading.Thread(target=self._analyze, args=(run, f), daemon=True).start()
        return {'ok': True}

    def _analyze(self, run, f):
        python = NAV / 'slam_benchmark/.venv/bin/python'
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
        try:
            with (f / 'analysis.log').open('w') as log:
                code = subprocess.run(['nice', '-n', '10', str(python), '-B', str(NAV / 'arm_default/calibration_fit.py'), str(f)],
                                      cwd=NAV / 'arm_default', env=env, stdout=log, stderr=subprocess.STDOUT, timeout=900).returncode
            if code: raise ValueError(((f / 'analysis.log').read_text(errors='replace').strip().splitlines() or ['분석 실패'])[-1][:300])
            with self.lock: self.analysis[run] = dict(state='completed', finished=time.time())
        except Exception as exc:
            with self.lock: self.analysis[run] = dict(state='failed', error=str(exc), finished=time.time())

    # ---- read side
    def snapshot(self, run=None):
        runs = []
        for d in sorted(RUNS.glob('*/run.json'), reverse=True)[:30]:
            try: r = json.loads(d.read_text())
            except ValueError: continue
            runs.append(dict(id=r['id'], name=r['name'], created=r['created'], captures=len(r['captures']), poses=len(r['poses']),
                             analyzed=(d.parent / 'report.json').exists()))
        out = dict(runs=runs, capturing=self.capturing)
        if run:
            r = self.read(run); rep = self.folder(run) / 'report.json'
            out['run'] = r; out['analysis'] = self.analysis.get(run) or ({'state': 'completed'} if rep.exists() else {'state': 'idle'})
            out['report'] = json.loads(rep.read_text()) if rep.exists() else None
        return out

    def image(self, run, name):
        if not CAP_FILE.match(name or ''): raise ValueError('촬영 이름 형식 오류')
        return (self.folder(run) / f'{name}.jpg').read_bytes()
