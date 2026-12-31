"""Sort what is in front of the stopped robot: runs brain/fixed_base_sort.bash unchanged (2026-12-04).

The brain (sort_objects_here) or the operator page asks; the control center owns the job:
1. interlocks: no stop lock, no mission / manual control / arm job, base stopped, PiPER connected.
2. the script opens the RealSense itself, so our camera node is released first (same path as the camera
   "disconnect" button) and connected again afterwards. Saved-map localization pauses meanwhile.
3. bash brain/fixed_base_sort.bash --no-move | --move  (SAM3 -> one Claude classification of the whole scene ->
   pick -> left (trash) / right (lost property) basket -> park, repeated). Nothing of it is re-implemented here.
4. Stop the owned navigation detector before capture. The next drive request restores it.
5. sort.json of the run is summarised for the caller.
6. after a real run the arm goes back to the drive pose (the mission's own camera path), so the next
   go_to_place is not refused for "camera not in drive pose".
Stop: SIGINT to the script's process group (its executor holds the current pose), also from the stop lock.
"""
import copy
from html import escape
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
NAV = ROOT.parent
SCRIPT = NAV / 'brain/fixed_base_sort.bash'
RUNS = ROOT / 'runs/sort'
SORT_OUTPUTS = NAV.parent / 'grasp_pipeline/runs'
SAM3_IMAGES = {'accepted': 'prompt-accepted.png', 'raw': 'prompt-raw.png'}
RUN_LIMIT_S = 1800.
CAMERA_UNIT = 'scout-camera.service'
OK_STATUS = ('preview', 'completed', 'empty', 'limit_reached')   # exit code 0 of fixed_base_sort.py
SAM3_CATEGORY_LABELS = {'trash': '쓰레기', 'lost_property': '분실물', 'unknown': '분류 보류'}


def sam3_decision_markup(preview):
    frame = next((row for row in reversed((preview or {}).get('frames', [])) if row.get('accepted_count')), {})
    return ''.join(
        f"<li><strong>#{row['rank']} · {SAM3_CATEGORY_LABELS.get(row['category'], '분류 보류')}</strong>"
        f"<p>{escape(row['reason'])}</p></li>"
        for row in frame.get('decisions', [])
    )


def summarise(report):
    """sort.json -> what a person / the brain needs (no paths, no hashes)."""
    objects = []
    for row in report.get('inventory') or []:
        decision = row.get('decision') or {}
        objects.append(dict(id=row.get('id'), status=row.get('status'), attempts=row.get('attempts'),
                            category=decision.get('category'), basket=decision.get('drop_bin'),
                            reason=decision.get('reason'), error=row.get('error')))
    out = {k: report.get(k) for k in ('status', 'picked_count', 'planned_count', 'blocked_count', 'error') if report.get(k) is not None}
    remaining = report.get('remaining_objects')
    out.update(objects=objects, remaining=len(remaining) if isinstance(remaining, list) else remaining,
               rounds=len(report.get('rounds') or []), classification_calls=report.get('classification_calls'))
    return out


class SortJobs:
    def __init__(self, view, root=RUNS, script=SCRIPT, popen=subprocess.Popen, unit_state=None, sleep=time.sleep,
                 detection=None, output_root=SORT_OUTPUTS, uploader=None):
        self.view, self.root, self.script, self.popen, self.sleep = view, Path(root), Path(script), popen, sleep
        self.unit_state = unit_state
        self.detection = detection
        self.output_root = Path(output_root).resolve()
        self.uploader = uploader
        self.lock = threading.RLock()
        self.cancelled = threading.Event()
        self.thread = self.process = None
        self.arm_phase = False
        self.state = {'busy': False, 'status': 'idle', 'stage': None, 'message': '대기'}
        self._restore_sam3_preview()

    # ---- public
    def snapshot(self):
        with self.lock:
            s = copy.deepcopy(self.state)
        camera = getattr(self.view, 'arm_camera', None)
        if camera is not None:
            try: s.update(camera=camera.state(), camera_error=camera.error)
            except Exception: pass
        return s

    def sam3_image(self, run, observation, kind):
        with self.lock:
            preview = self.state.get('sam3') or {}
            folder = self.state.get('output_dir')
        if (run != preview.get('run') or kind not in SAM3_IMAGES or
                not any(row['observation'] == observation for row in preview.get('frames', []))):
            raise FileNotFoundError('SAM3 관측 이미지가 없습니다.')
        root = self._preview_folder(folder)
        if root is None:
            raise FileNotFoundError('SAM3 관측 이미지가 없습니다.')
        path = (root / observation / 'segmentation' / SAM3_IMAGES[kind]).resolve()
        if not path.is_relative_to(root):
            raise FileNotFoundError('SAM3 관측 이미지가 없습니다.')
        return path.read_bytes()

    def busy(self):
        with self.lock: return bool(self.state['busy'])

    def arm_busy(self):
        """True while the script may move the arm (blocks missions, manual control, other arm jobs)."""
        with self.lock: return bool(self.state['busy'] and self.arm_phase)

    def blockers(self, arm_only=False, mission_owned=False):
        v = self.view; out = []
        if v.stopped: out.append('전체 정지 잠금이 걸려 있습니다. 운영 화면에서 해제해야 합니다.')
        if not v.connections.selected.get('piper'): out.append('PiPER 연결이 꺼져 있습니다.')
        if v.owner: out.append('수동 조종 중입니다.')
        mission = v.mission.state
        if mission_owned:
            if not mission.get('active') or mission.get('phase') != 'direct_sorting':
                out.append('직선 접근 미션의 수거 단계가 종료되었습니다.')
        elif mission.get('active'):
            out.append('미션이 진행 중입니다. 끝나거나 취소한 뒤 다시 시도하세요.')
        camera = getattr(v, 'arm_camera', None)
        if (v.task['busy'] or v.returning.active or v.physical.busy() or v.grasp_busy
                or (camera is not None and camera.busy()) or (v.gripper and v.gripper.snapshot()['busy'])):
            out.append('팔 작업이 진행 중입니다. 끝난 뒤 다시 시도하세요.')
        base = v.base_state()
        if base.get('moving') or base.get('other_control'): out.append('차체가 움직이는 중입니다.')
        if not arm_only and v.connections.selected.get('scout') and not base.get('fresh'):
            out.append('최신 차체 정지 확인 후 분류·수거를 시작하세요.')
        if not arm_only and not self.script.is_file(): out.append('brain/fixed_base_sort.bash가 없습니다.')
        return out

    def request(self, data, source='operator', *, mission_owned=False):
        mode = data.get('mode', 'plan')
        if mode not in ('plan', 'execute'): raise ValueError('수거 모드는 plan 또는 execute입니다.')
        if mode == 'execute' and data.get('confirmed') is not True: raise ValueError('실제 수거는 확인(confirmed)이 필요합니다.')
        intent = data.get('intent') or ''
        if not isinstance(intent, str) or len(intent) > 500 or '\x00' in intent: raise ValueError('intent는 500자 이하 문자열입니다.')
        to_drive = data.get('return_to_drive', True) is not False
        with self.lock:
            if self.state['busy']: raise ValueError('이미 분류·수거 작업이 진행 중입니다.')
            why = self.blockers(mission_owned=mission_owned)
            if why: raise ValueError(' / '.join(why))
            run = time.strftime('%Y%m%d-%H%M%S')
            self.cancelled.clear(); self.arm_phase = True
            self.state = dict(busy=True, status='running', stage='camera_release', run=run, mode=mode,
                              source=source, started=time.time(), finished=None, error=None, result=None, output_dir=None,
                              message='카메라를 분류·수거 프로그램에 넘기는 중')
            self.thread = threading.Thread(target=self._run, args=(run, mode, intent.strip(), to_drive, mission_owned), daemon=True)
            self.thread.start()
            return {'ok': True, 'run': run}

    def stop(self):
        self.cancelled.set()
        p = self.process
        if p is not None and p.poll() is None:
            try: os.killpg(p.pid, signal.SIGINT)
            except OSError: pass

    def camera_pose(self, pose):
        """Brain / operator: wrist camera to 'drive' (default pose) or 'look_down'. The mission's own arm path."""
        if pose not in ('drive', 'look_down'): raise ValueError("pose는 'drive' 또는 'look_down'입니다.")
        camera = getattr(self.view, 'arm_camera', None)
        if camera is None: raise ValueError('카메라 자세 기능이 꺼져 있습니다 (물체 미션 설정이 아님).')
        with self.lock:
            if self.state['busy']: raise ValueError('분류·수거 작업이 진행 중입니다.')
            why = self.blockers(arm_only=True)
            if why: raise ValueError(' / '.join(why))
            if camera.state() == pose: return {'ok': True, 'pose': pose, 'already': True}
            camera.move(pose)
        return {'ok': True, 'pose': pose, 'already': False}

    # ---- internals
    def _set(self, **kw):
        with self.lock: self.state.update(kw)

    def _unit_state(self):
        if self.unit_state is not None: return self.unit_state(CAMERA_UNIT)
        from device_connections import unit_state
        return unit_state(CAMERA_UNIT)

    def _release_camera(self):
        """Stop our RealSense node so the script can open the camera. Returns True when it has to be started again."""
        c = self.view.connections
        was = bool(c.selected.get('camera'))
        if was:
            c.change('camera', False)
            deadline = time.monotonic() + 70
            while 'camera' in c.releasing:
                if time.monotonic() > deadline: raise ValueError('카메라 해제 시간 초과')
                self.sleep(.2)
            if str(c.messages.get('camera', '')).startswith('해제 실패'): raise ValueError(c.messages['camera'])
        if self._unit_state() == 'active':
            raise ValueError('카메라 노드가 아직 카메라를 잡고 있어 분류·수거를 시작할 수 없습니다.')
        self.sleep(1.5)   # the D435 needs a moment after the node closed its stream
        return was

    def _restore_camera(self):
        c = self.view.connections
        deadline = time.monotonic() + 30
        while 'camera' in c.releasing and time.monotonic() < deadline: self.sleep(.2)
        c.change('camera', True)

    def _command(self, mode, intent):
        command = ['bash', str(self.script), '--move' if mode == 'execute' else '--no-move']
        if intent: command += ['--intent', intent]
        return command

    @staticmethod
    def _output_dir(log_path):
        try:
            with log_path.open(errors='replace') as log:
                for _, line in zip(range(40), log):
                    if line.startswith('Run directory:'):
                        return line.split(':', 1)[1].strip()
        except OSError:
            pass
        return None

    def _preview_folder(self, output_dir):
        if output_dir:
            folder = Path(output_dir).resolve()
            if folder.parent == self.output_root:
                return folder
        return None

    @staticmethod
    def _read_report(folder):
        try:
            return json.loads((Path(folder) / 'sort.json').read_text())
        except (OSError, ValueError):
            return {}

    def _sam3_preview(self, run, folder, report, previous=None):
        frames = {row['observation']: row for row in (previous or {}).get('frames', [])}
        for manifest in folder.glob('round-*/segmentation/prompt-review.json'):
            observation = manifest.parents[1].name
            if observation in frames or not re.fullmatch(r'round-[0-9]{3,}', observation):
                continue
            try:
                review = json.loads(manifest.read_text())
                frames[observation] = dict(observation=observation, accepted_count=review['accepted_count'])
            except (OSError, ValueError, KeyError, TypeError):
                continue
        for row in report.get('rounds') or []:
            if not row.get('observation'):
                continue
            observation = Path(row['observation']).parent.name
            decisions = row.get('decisions') or {}
            if observation in frames and decisions:
                # The sorter writes decisions in the same target order as the mask ranks.
                frames[observation] = dict(frames[observation], decisions=[
                    dict(rank=rank, category=decision['category'], reason=decision['reason'])
                    for rank, decision in enumerate(decisions.values(), 1)
                ])
        if frames:
            return dict(run=run, frames=sorted(frames.values(), key=lambda row: int(row['observation'][6:])))
        return None

    def _restore_sam3_preview(self):
        last_log = max(self.root.glob('*/sort.log'), default=None)
        if last_log is not None:
            folder = self._output_dir(last_log)
            root = self._preview_folder(folder)
            if root is not None:
                preview = self._sam3_preview(last_log.parent.name, root, self._read_report(root))
                if preview:
                    self.state.update(output_dir=folder, sam3=preview)

    def _progress(self, log_path):
        """Follow new observations and picks as the script publishes them."""
        folder = self.state.get('output_dir') or self._output_dir(log_path)
        root = self._preview_folder(folder)
        if root is None:
            return
        report = self._read_report(root)
        preview = self._sam3_preview(log_path.parent.name, root, report, self.state.get('sam3'))
        self._set(output_dir=folder, sam3=preview)
        if not report:
            return
        done = report.get('picked_count') or 0
        seen = len(report.get('inventory') or [])
        self._set(stage='sorting', picked_count=done,
                  message=f'분류·수거 중 · 물체 {seen}개 확인, {done}개 처리' if seen else '촬영·물체 분리·분류 중')

    @staticmethod
    def _lost_property_crop(entry, report):
        memory_dir = report.get('memory_dir')
        memory_id = entry.get('memory_id')
        if memory_dir and memory_id:
            path = Path(memory_dir) / f'{memory_id}.jpg'
            if path.is_file():
                return path
        binding = entry.get('binding') or {}
        scene = binding.get('scene')
        scene_index = binding.get('scene_index')
        if scene and isinstance(scene_index, int):
            path = Path(scene).parent / f'target-{scene_index:03d}' / 'target.jpg'
            if path.is_file():
                return path
        return None

    def _upload_lost_properties(self, mode, report, log_path=None, location='4층 복도'):
        if self.uploader is None or mode != 'execute' or not report or report.get('motion_requested') is not True:
            return []
        targets = []
        seen = set()
        missing = []
        for entry in report.get('inventory') or []:
            decision = entry.get('decision') or {}
            if (entry.get('status') != 'completed'
                    or decision.get('category') != 'lost_property'
                    or decision.get('drop_bin') != 'right'):
                continue
            key = entry.get('memory_id') or entry.get('id')
            if key in seen:
                continue
            crop = self._lost_property_crop(entry, report)
            if crop is None:
                missing.append(key)
                continue
            seen.add(key)
            targets.append(str(crop))
        if log_path is not None and (targets or missing):
            try:
                with Path(log_path).open('a', encoding='utf-8') as log:
                    for path in targets:
                        log.write(f'[SortJobs] 분실물 업로드 요청: {path} (location={location})\n')
                    for key in missing:
                        log.write(f'[SortJobs] 분실물 크롭 이미지를 찾지 못해 업로드 건너뜀: {key}\n')
            except OSError:
                pass
        if targets:
            def _send():
                for path in targets:
                    try:
                        self.uploader.upload_file(image_path=path, location=location)
                    except Exception as exc:
                        print(f'[SortJobs] 분실물 업로드 예외 ({path}): {exc}')
            threading.Thread(target=_send, daemon=True).start()
        return targets

    def _run(self, run, mode, intent, to_drive, mission_owned):
        folder = self.root / run
        restore = False; outcome = {}
        try:
            folder.mkdir(parents=True, exist_ok=True)
            log_path = folder / 'sort.log'
            runtime = getattr(self.view, 'model_runtime', None)
            if runtime is not None and runtime.busy():
                self._set(stage='model_warmup', message='SAM3 · GraspGenX · cuRobo 준비를 기다리는 중')
                while runtime.busy() and not self.cancelled.wait(.25):
                    pass
            if self.cancelled.is_set(): raise ValueError('취소됨')
            if self.detection is not None:
                self._set(stage='detector_suspend', message='분류·수거 전 주행 탐지 모델을 내리는 중')
                started = time.monotonic()
                suspended = self.detection.suspend_for_sort(self.view.detect_enabled)
                if suspended:
                    self.view.clear_detection_observations()
                with log_path.open('a') as log:
                    if suspended:
                        log.write(f'Navigation detector suspended in {time.monotonic()-started:.2f} s\n')
                    else:
                        log.write('Navigation detector already inactive; no shutdown requested.\n')
            if self.cancelled.is_set(): raise ValueError('취소됨')
            restore = bool(self.view.connections.selected.get('camera'))   # reconnect even when the release itself fails
            self._release_camera()
            if self.cancelled.is_set(): raise ValueError('취소됨')
            why = [w for w in self.blockers(mission_owned=mission_owned) if '팔 작업' not in w]   # we are the arm job now
            if why: raise ValueError(' / '.join(why))
            self._set(stage='starting', message='분류·수거 프로그램 시작 (모델 준비 포함)')
            env = dict(os.environ, PATH=str(Path.home() / '.local/bin') + ':/usr/local/bin:' + os.environ.get('PATH', '/usr/bin:/bin'))
            with open(log_path, 'ab') as log:
                p = self.process = self.popen(self._command(mode, intent), stdout=log, stderr=log, cwd=str(NAV),
                                              env=env, stdin=subprocess.DEVNULL, start_new_session=True)
                deadline = time.monotonic() + RUN_LIMIT_S; signalled = None
                while p.poll() is None:
                    self._progress(log_path)
                    late = time.monotonic() >= deadline
                    if (self.cancelled.is_set() or late) and signalled is None:
                        signalled = time.monotonic()
                        self._set(stage='stopping', message='정지 요청 · 현재 자세 유지 후 종료 중' if not late else '시간 초과 · 종료 중')
                        try: os.killpg(p.pid, signal.SIGINT)
                        except OSError: pass
                    elif signalled is not None and time.monotonic() - signalled > 30:
                        try: os.killpg(p.pid, signal.SIGTERM)
                        except OSError: pass
                        signalled = float('inf')
                    self.sleep(.5)
            self._progress(log_path)
            folder = self._preview_folder(self.state.get('output_dir'))
            report = self._read_report(folder) if folder is not None else {}
            self._upload_lost_properties(mode, report, log_path=log_path)
            result = summarise(report) if report else None
            status = (report.get('status') if report else None) or ('cancelled' if self.cancelled.is_set() else 'failed')
            if self.cancelled.is_set() and status == 'running': status = 'cancelled'
            ok = p.returncode == 0 and status in OK_STATUS
            if ok:
                n = (result or {}).get('picked_count') or 0
                message = {'preview': '분류·파지 계획 완료 · 팔은 움직이지 않았습니다', 'empty': '집을 물체를 찾지 못했습니다',
                           'completed': f'분류·수거 완료 · {n}개를 바구니에 넣었습니다',
                           'limit_reached': f'정한 개수만큼 수거했습니다 ({n}개)'}[status]
                outcome = dict(status=status, message=message, error=None, result=result)
            else:
                error = (report.get('error') if report else None) or self._tail(log_path) or f'종료 코드 {p.returncode}'
                if status == 'incomplete' and result and not report.get('error'):
                    error = f"일부만 처리했습니다 · {result.get('picked_count') or 0}개 수거, {result.get('remaining') or 0}개 남음 (objects의 status 참고)"
                if self.cancelled.is_set(): error = '취소됨 · ' + str(error)
                outcome = dict(status=status if status not in OK_STATUS else 'failed', message=str(error)[:600], error=str(error)[:600], result=result)
        except Exception as exc:
            outcome = dict(status='cancelled' if self.cancelled.is_set() else 'failed', message=str(exc), error=str(exc))
        finally:
            self.process = None
            notes = []
            if restore:
                self._set(stage='camera_restore', message='카메라를 주행 쪽으로 다시 연결하는 중')
                try: self._restore_camera()
                except Exception as exc: notes.append('카메라 재연결 실패: ' + str(exc) + ' (운영 화면에서 카메라 연결을 눌러 주세요)')
            with self.lock: self.arm_phase = False   # from here the arm path below is an ordinary arm job
            if (to_drive and mode == 'execute' and not self.cancelled.is_set() and not self.view.stopped
                    and outcome.get('status') in ('completed', 'limit_reached', 'incomplete')):
                self._set(stage='drive_pose', message='팔을 주행 자세로 되돌리는 중')
                try: self._to_drive_pose()
                except Exception as exc: notes.append('주행 자세 복귀 실패: ' + str(exc))
            if notes: outcome['message'] = (outcome.get('message') or '') + ' · ' + ' · '.join(notes)
            self._set(busy=False, stage='done', finished=time.time(), notes=notes, **outcome)

    def _to_drive_pose(self):
        camera = getattr(self.view, 'arm_camera', None)
        if camera is None: return
        deadline = time.monotonic() + 15
        while camera.busy() and time.monotonic() < deadline: self.sleep(.2)
        if camera.state() == 'drive': return
        camera.move('drive')
        deadline = time.monotonic() + 180
        while camera.busy():
            if self.cancelled.is_set() or self.view.stopped: camera.cancel(); raise ValueError('취소됨')
            if time.monotonic() > deadline: raise ValueError('시간 초과')
            self.sleep(.2)
        if camera.error: raise ValueError(camera.error)

    @staticmethod
    def _tail(path):
        try: lines = [x for x in path.read_text(errors='replace').strip().splitlines() if x.strip()]
        except OSError: return ''
        return lines[-1][:500] if lines else ''
