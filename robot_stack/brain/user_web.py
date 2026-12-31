"""SCOUT's user web. Robot work runs in the shared brain skill server."""

import argparse
from dataclasses import dataclass, field
from http.cookies import SimpleCookie, CookieError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import threading
import time
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

from hub import CC, Skill, TOKEN
from delivery_checks import arrived, departure_problem, gripper_is_open, resolve_destination
from user_agent import RobotAgent, RobotTurn


ROOT = Path(__file__).resolve().parent
WEB = ROOT.parent / 'user_web'
TASKS = ROOT / 'runs/collection_tasks'
COOKIE = 'scout_session'
SESSION_SECONDS = 12 * 60 * 60
MAX_AUDIO = 30 * 16000 * 2
ACTIVE_INPUT = {'receiving', 'starting'}
DELIVERY_READY_SECONDS = 300
STOP_TEXT = re.compile(r'(?:스카웃|스카우트|scout|로봇아)?(?:멈춰|멈춰줘|멈춰주세요|정지|정지해|정지해줘|정지해주세요|비상정지|스톱|스탑|stop|위험해)[.!?]*', re.I)
CANCEL_TEXT = re.compile(r'(?:스카웃|스카우트|scout|로봇아)?(?:지금)?(?:(?:순찰|수거|작업|청소|배달)(?:을|를|은|는)?)?(?:그만(?:해|둬)?|취소(?:해)?|중지(?:해)?|중단(?:해)?)(?:줘|주세요)?[.!?]*', re.I)
SWITCH_TEXT = re.compile(r'^(?:지금\s+)?(?:(?:순찰|수거|작업|청소|배달)(?:을|를|은|는)?\s*)?(?:그만\s*하고|멈추고|취소\s*하고|중단\s*하고)[\s,.]+(.+)$', re.S)
ASSETS = {'/': ('index.html', 'text/html'), '/index.html': ('index.html', 'text/html'),
          '/delivery.html': ('delivery.html', 'text/html'), '/styles.css': ('styles.css', 'text/css'),
          '/scout.webp': ('scout.webp', 'image/webp'), '/scout-delivery.webp': ('scout-delivery.webp', 'image/webp'),
          '/app.js': ('app.js', 'text/javascript'),
          '/voice-processor.js': ('voice-processor.js', 'text/javascript')}


def compact(text):
    return re.sub(r'\s+', '', text)


def readable_failure(detail):
    detail = str(detail).lower()
    for words, message in (
        (('진행 중', 'busy'), '이미 로봇이 작업 중이에요.'),
        (('잠금', '전체 정지'), '로봇이 정지 상태예요. 운영자에게 알려주세요.'),
        (('등록된 목적지', '장소'), '그 목적지를 현재 지도에서 찾을 수 없어요.'),
        (('can 제어권', 'chassis fault'), '차체의 주행 제어 상태를 확인해 주세요.'),
        (('카메라 주행 자세', '카메라를 주행 자세', '팔을 주행 자세'), '카메라를 주행 자세로 되돌리지 못했어요.'),
        (('기하 검증', '현재 위치 확인 대기', 'localization not confirmed'), '저장 지도에서 로봇 위치를 확인하지 못했어요.'),
        (('위치', 'localiz', '지도'), '로봇 위치나 순찰 경로를 확인할 수 없어요.'),
        (('카메라', 'piper', 'scout', '연결', 'depth'), '로봇의 주행·수거 준비 상태를 확인해 주세요.'),
        (('경로', '장애물', '막혔', 'obstacle'), '통로를 지나갈 수 없어 수거를 멈췄어요.'),
    ):
        if any(word in detail for word in words):
            return message
    return '수거 작업을 진행하지 못했어요.'


@dataclass
class Command:
    text: str = ''
    state: str = 'receiving'
    message: str = ''
    task_id: str = ''
    requested_at: float | None = None
    agent: RobotTurn | None = None
    delivery: bool = False
    destination: str = ''
    ready_until: float = 0.
    worker_done: threading.Event = field(default_factory=threading.Event)


@dataclass
class Session:
    expires: float
    command: Command | None = None
    history: list = field(default_factory=list)
    delivery: Command | None = None


class UserRequests:
    def __init__(self, skill, emergency, stt_url, stt_token, agent, cc, *, canceller=None):
        self.skill, self.emergency = skill, emergency
        self.canceller = canceller or skill
        self.stt_url, self.stt_token = stt_url, stt_token
        self.agent, self.cc = agent, cc
        self.lock = threading.RLock()
        self.active = None
        self.generation = 0
        self.stopping = False
        self.sessions = {}
        self.interpreting = threading.BoundedSemaphore(1)

    def new_session(self):
        with self.lock:
            now = time.monotonic()
            self.sessions = {key: s for key, s in self.sessions.items() if s.expires > now}
            if len(self.sessions) >= 128:
                self.sessions.pop(next(iter(self.sessions)))
            key = secrets.token_urlsafe(32)
            session = self.sessions[key] = Session(now + SESSION_SECONDS)
            return key, session

    def session(self, key):
        with self.lock:
            session = self.sessions.get(key)
            return session if session and session.expires > time.monotonic() else None

    def view(self, session):
        with self.lock:
            self.expire_delivery()
            cmd = session.command
            busy = self.active is not None or self.stopping
            message = cmd.message if cmd else ''
            if cmd and cmd.state == 'busy' and not busy:
                message = '이전 작업이 끝났어요. 다시 요청해 주세요.'
            return dict(state=cmd.state if cmd else 'idle', text=cmd.text if cmd else '', message=message, busy=busy)

    def update(self, cmd, state, message):
        cmd.state, cmd.message = state, message

    def expire_delivery(self):
        cmd = self.active
        if (cmd and cmd.delivery and cmd.state in ('ready', 'loaded')
                and time.monotonic() >= cmd.ready_until):
            self.update(cmd, 'stopped', '배달 준비 시간이 지났어요. 배달 모드를 다시 켜 주세요.')
            self.active = None

    def delivery_view(self, session):
        with self.lock:
            self.expire_delivery()
            cmd = session.delivery
            state = cmd.state if cmd else 'idle'
            if cmd and not cmd.worker_done.is_set():
                state = {'ready': 'preparing', 'loaded': 'starting'}.get(state, state)
            return dict(state=state, message=cmd.message if cmd else '',
                        destination=cmd.destination if cmd else '',
                        busy=self.stopping or (self.active is not None and self.active is not cmd))

    def delivery_action(self, session, action, destination=None):
        with self.lock:
            self.expire_delivery()
            cmd = session.delivery
            if self.stopping:
                raise ValueError('로봇이 정지 중이에요. 잠시 뒤 다시 시도해 주세요.')
            if action == 'prepare':
                if self.active:
                    raise ValueError('이미 로봇이 작업 중이에요.')
                cmd = Command(text='물건 배달', state='preparing', message='배달을 준비하고 있어요.', delivery=True)
                session.command = session.delivery = self.active = cmd
                work = self.prepare_delivery
            elif action == 'confirm' and cmd and self.active is cmd and cmd.state == 'ready' and cmd.worker_done.is_set():
                self.update(cmd, 'loaded', '')
                cmd.ready_until = time.monotonic() + DELIVERY_READY_SECONDS
                return self.delivery_view(session)
            elif action == 'start' and cmd and self.active is cmd and cmd.state == 'loaded' and cmd.worker_done.is_set():
                if not isinstance(destination, str) or not 0 < len(destination.strip()) <= 80:
                    raise ValueError('목적지 이름을 입력해 주세요.')
                cmd.destination = destination.strip()
                cmd.requested_at = time.time()
                self.update(cmd, 'starting', '목적지를 확인하고 있어요.')
                work = self.drive_delivery
            else:
                raise ValueError('배달 준비와 물건 전달을 먼저 확인해 주세요.')
            cmd.worker_done.clear()
            worker = threading.Thread(target=self.delivery_worker, args=(work, cmd, self.generation), daemon=True)
            try:
                worker.start()
            except RuntimeError:
                cmd.worker_done.set()
                self.update(cmd, 'failed', '배달 요청을 시작하지 못했어요. 다시 시도해 주세요.')
                self.active = None
            return self.delivery_view(session)

    def delivery_current(self, cmd, generation):
        with self.lock:
            return self.active is cmd and self.generation == generation

    def delivery_worker(self, work, cmd, generation):
        try:
            self.run_delivery_step(work, cmd, generation)
        finally:
            with self.lock:
                cmd.worker_done.set()
                if self.active is cmd and (generation != self.generation or cmd.state not in ('ready', 'loaded')):
                    self.active = None

    def run_delivery_step(self, work, cmd, generation):
        try:
            work(cmd, generation)
        except Exception as exc:
            print(f'SCOUT delivery {cmd.state} failed: {exc}', flush=True)
            if self.delivery_current(cmd, generation) and cmd.requested_at is not None:
                try:
                    self.canceller.call('cancel_task', timeout=35, collection_requested_at=cmd.requested_at)
                except Exception as cancel_exc:
                    print(f'SCOUT delivery cancellation failed: {cancel_exc}', flush=True)
            with self.lock:
                if self.delivery_current(cmd, generation):
                    self.update(cmd, 'failed', str(exc) if isinstance(exc, ValueError) else
                                '배달을 진행하지 못했어요. 로봇 상태를 확인해 주세요.')

    def prepare_delivery(self, cmd, generation):
        op = self.cc.get('/api/operator/state')
        if (not op.get('base_stopped') or op.get('stopped') or op.get('manual_active')
                or (op.get('mission') or {}).get('active')):
            raise ValueError('로봇이 정지한 상태에서 배달을 준비해 주세요.')
        if not self.delivery_current(cmd, generation): return
        self.skill.call('camera_pose', timeout=210, pose='drive')
        if not self.delivery_current(cmd, generation): return
        if not gripper_is_open(self.cc.get('/api/operator/state')):
            if not self.delivery_current(cmd, generation): return
            result = self.skill.call('gripper', timeout=12, command='open')
            if result.get('result') != 'reached':
                raise ValueError('그리퍼가 열린 상태를 확인할 수 없어요.')
        problem = departure_problem(self.cc.get('/api/operator/state'))
        if problem: raise ValueError(problem)
        with self.lock:
            if self.delivery_current(cmd, generation):
                self.update(cmd, 'ready', '')
                cmd.ready_until = time.monotonic() + DELIVERY_READY_SECONDS

    def drive_delivery(self, cmd, generation):
        listing = self.skill.call('list_places')
        try:
            destination = resolve_destination(cmd.destination, listing.get('places') or {})
        except ValueError as exc:
            with self.lock:
                if self.delivery_current(cmd, generation):
                    if cmd.agent:
                        self.update(cmd, 'failed', str(exc))
                    else:
                        cmd.requested_at = None
                        self.update(cmd, 'loaded', str(exc))
            return
        if not self.delivery_current(cmd, generation): return
        task = self.skill.call('start_delivery', timeout=50, place=destination,
                               map_id=(listing.get('map') or {}).get('id') or '', requested_at=cmd.requested_at)
        if not isinstance(task.get('task_id'), str) or not task['task_id']:
            raise ValueError('배달 주행 작업을 확인할 수 없어요.')
        with self.lock:
            if not self.delivery_current(cmd, generation): return
            cmd.task_id = task['task_id']
            self.update(cmd, 'running', '목적지로 이동하고 있어요.')
        deadline = time.monotonic() + 900
        while self.delivery_current(cmd, generation):
            status = self.canceller.call('robot_status')
            task = status.get('task') or {}
            if task.get('task_id') != cmd.task_id:
                raise ValueError('이 배달 작업의 도착 여부를 확인할 수 없어요.')
            if arrived(task, destination) and status.get('base_stopped'):
                with self.lock:
                    if self.delivery_current(cmd, generation):
                        self.update(cmd, 'done', '배달이 완료되었습니다!')
                return
            if task.get('state') in ('cancelled', 'stopped'):
                with self.lock:
                    if self.delivery_current(cmd, generation):
                        self.update(cmd, 'stopped', '배달을 중지했어요.')
                return
            if task.get('state') != 'running' and not arrived(task, destination):
                detail = next((leg.get('message') for leg in reversed(task.get('results', []))
                               if leg.get('message')), None)
                raise ValueError(detail or '목적지에 도착하지 못했어요.')
            if time.monotonic() >= deadline:
                raise ValueError('배달 주행이 제한 시간 내에 끝나지 않았어요.')
            time.sleep(.75)

    def submit(self, session, *, text='', audio=None, corridor=False):
        if text and STOP_TEXT.fullmatch(compact(text)):
            return self.stop(session, text)
        if text and CANCEL_TEXT.fullmatch(compact(text)):
            return self.cancel(session, text)
        switch = SWITCH_TEXT.match(text)
        if switch:
            return self.cancel(session, text, switch[1].strip())
        with self.lock:
            self.expire_delivery()
            if self.stopping or (session.command and session.command.state in ACTIVE_INPUT and audio is None):
                return self.view(session) | {'notice': '요청을 확인 중이에요. 잠시 뒤 다시 시도해 주세요.'}
            if self.active and audio is None:
                return self.view(session) | {'notice': '이미 로봇이 작업 중이에요.'}
            if not self.interpreting.acquire(blocking=False):
                return self.view(session) | {'notice': '다른 요청을 확인 중이에요. 잠시 뒤 다시 시도해 주세요.'}
            previous = session.command
            cmd = Command(text=text, message='음성을 확인하고 있어요.' if audio is not None else '요청을 확인하고 있어요.')
            session.command = cmd
            generation = self.generation
        threading.Thread(target=self.process, args=(session, cmd, generation, audio, corridor, previous), daemon=True).start()
        return self.view(session)

    def transcribe(self, audio):
        token = self.stt_token.read_text().strip()
        req = Request(self.stt_url + '/transcribe?language=ko', audio, headers={
            'Content-Type': 'application/octet-stream', 'X-Token': token,
            'X-Prompt': quote('4층 복도, 순찰, 쓰레기, 분실물, 수거, 물건 배달, 437호, 사삼칠, 멈춰, 순찰 그만, 안녕하세요'),
        })
        with urlopen(req, timeout=35) as response:
            return json.load(response)['text'].strip()[:500]

    def process(self, session, cmd, generation, audio, corridor, previous):
        try:
            if audio is not None:
                cmd.text = self.transcribe(audio)
                if not cmd.text:
                    with self.lock:
                        if generation == self.generation:
                            self.update(cmd, 'failed', '말소리를 듣지 못했어요. 다시 말해 주세요.')
                    return
        except Exception as exc:
            print(f'SCOUT audio failed: {type(exc).__name__}', flush=True)
            with self.lock:
                if generation == self.generation:
                    self.update(cmd, 'failed', '음성을 처리하지 못했어요. 채팅으로 입력해 주세요.')
            return
        finally:
            self.interpreting.release()
        if audio is not None:
            if STOP_TEXT.fullmatch(compact(cmd.text)):
                self.halt(session, cmd.text, emergency=True, generation=generation)
                return
            switch = SWITCH_TEXT.match(cmd.text)
            if switch or CANCEL_TEXT.fullmatch(compact(cmd.text)):
                self.cancel(session, cmd.text, switch[1].strip() if switch else '', generation=generation)
                return
        with self.lock:
            if generation != self.generation:
                return
            if self.active:
                if previous is self.active:
                    session.command = previous
                else:
                    self.update(cmd, 'busy', '이미 로봇이 작업 중이에요.')
                return
            self.active = cmd
            cmd.requested_at = time.time()
            if not corridor:
                cmd.agent = RobotTurn(self.agent.skill, lambda message: self.agent_progress(cmd, generation, message))
            self.update(cmd, 'running' if cmd.agent else 'starting', '요청을 확인하고 있어요.')
        try:
            if cmd.agent:
                self.process_agent(session, cmd, generation)
            else:
                self.process_corridor(cmd, generation)
        finally:
            if cmd.agent and cmd.agent.cancelled.is_set() and not cmd.agent.drain(0):
                if cmd.agent.drain(225):
                    try:
                        self.cancel_agent(cmd.agent)
                    except Exception as exc:
                        print(f'SCOUT delayed cancellation failed: {type(exc).__name__}', flush=True)
            with self.lock:
                if self.active is cmd:
                    self.active = None

    def process_corridor(self, cmd, generation):
        try:
            task = self.skill.call('collect_patrol', timeout=65, place=None, requested_at=cmd.requested_at)
            task_id = task.get('task_id', '')
            if not re.fullmatch(r'[a-f0-9]{6}', task_id):
                raise ValueError('No collection task acknowledged')
            message = '4층 복도를 순찰하며 수거하고 있어요.'
            with self.lock:
                if generation != self.generation:
                    return
                cmd.task_id = task_id
                self.show_running(cmd, task, message)
            self.follow(cmd, generation, message)
        except Exception as exc:
            print(f'SCOUT collection failed: {exc}', flush=True)
            with self.lock:
                if generation == self.generation:
                    self.update(cmd, 'failed', readable_failure(exc))

    def agent_progress(self, cmd, generation, message):
        with self.lock:
            if generation == self.generation:
                self.update(cmd, 'running', message)

    def process_agent(self, session, cmd, generation):
        try:
            reply = self.agent.run(cmd.agent, cmd.text, session.history[-8:])
            with self.lock:
                if generation != self.generation:
                    return
                if cmd.agent.delivery_destination:
                    cmd.delivery = True
                    cmd.destination = cmd.agent.delivery_destination
                    self.update(cmd, 'starting', '목적지를 확인하고 있어요.')
            if cmd.delivery:
                self.run_delivery_step(self.drive_delivery, cmd, generation)
                state, message = cmd.state, cmd.message
            else:
                state, message = self.follow_agent(cmd.agent, reply)
        except Exception as exc:
            print(f'SCOUT agent failed: {exc}', flush=True)
            with self.lock:
                if generation != self.generation:
                    return
            cmd.agent.stop()
            try:
                settled = self.cancel_agent(cmd.agent)
            except Exception:
                settled = False
            state = 'failed'
            message = ('요청을 끝까지 처리하지 못했어요. 다시 시도해 주세요.' if settled
                       else '작업 상태를 확인하지 못했어요. 운영 화면에서 로봇 상태를 확인해 주세요.')
        with self.lock:
            if generation == self.generation:
                self.update(cmd, state, message)
                session.history.extend(({'user': cmd.text}, {'assistant': message}))
                del session.history[:-8]

    def agent_jobs(self, agent, status):
        work, uncertain, latest, failure = agent.jobs()
        states = {}
        for kind in work:
            job = status.get(kind) or {}
            if kind == 'grasp':
                job = job.get('job') or {}
            if work[kind] == job.get('task_id' if kind == 'task' else 'run'):
                states[kind] = job
        return states, uncertain, latest, failure

    @staticmethod
    def job_running(kind, job):
        return job.get('state') == 'running' if kind == 'task' else bool(job.get('busy'))

    def follow_agent(self, agent, reply):
        work, uncertain, latest, failure = agent.jobs()
        if not work and not uncertain:
            return ('failed', reply or failure) if failure else ('done', reply or '요청을 확인했어요.')
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            if agent.cancelled.is_set():
                return 'stopped', '작업을 중지했어요.'
            status = self.canceller.call('robot_status')
            jobs, uncertain, latest, failure = self.agent_jobs(agent, status)
            if not any(self.job_running(kind, job) for kind, job in jobs.items()):
                job = jobs.get(latest, {})
                outcome = job.get('state' if latest == 'task' else 'status')
                if uncertain or not outcome:
                    return 'failed', '로봇의 마지막 작업 결과를 확인하지 못했어요.'
                if outcome in ('cancelled', 'stopped'):
                    return 'stopped', '작업을 중지했어요.'
                failed_leg = next((r for r in reversed(job.get('results', [])) if not r.get('ok')), None)
                if outcome in ('failed', 'incomplete') or failed_leg is not None:
                    if job.get('failure_cause') == 'localization_timeout':
                        return 'failed', '로봇 위치를 다시 찾지 못해 작업을 멈췄어요.'
                    detail = (failed_leg or {}).get('message') or job.get('message') or ''
                    if detail and job.get('kind') == 'collection_patrol':
                        return 'failed', readable_failure(detail)
                    return 'failed', detail[:240] or reply or '작업을 완료하지 못했어요.'
                if outcome == 'empty':
                    return 'done', '수거할 물체를 찾지 못했어요.'
                if outcome == 'preview':
                    return 'done', '실행 가능 여부를 미리보기로 확인했어요.'
                return ('failed', reply or failure) if failure else ('done', reply or '작업을 마쳤어요.')
            time.sleep(.75)
        raise TimeoutError('Robot work did not finish before the deadline')

    def cancel_agent(self, agent):
        agent.stop()
        if not agent.drain(15):
            return False
        work, uncertain, _, _ = agent.jobs()
        if not work:
            return not uncertain
        deadline = time.monotonic() + 25
        sent = set()
        while time.monotonic() < deadline:
            status = self.canceller.call('robot_status')
            jobs, _, _, _ = self.agent_jobs(agent, status)
            busy = {kind for kind, job in jobs.items() if self.job_running(kind, job)}
            driving = 'task' in jobs and ((status.get('mission') or {}).get('active') or not status.get('base_stopped'))
            if not busy and not driving:
                return not uncertain
            if ('task' in busy or driving) and 'task' not in sent:
                self.canceller.call('cancel_task')
                sent.add('task')
            if 'sort' in busy and 'sort' not in sent:
                self.canceller.call('stop_sorting')
            if 'grasp' in busy and 'grasp' not in sent:
                self.cc.raw('/api/operator/grasp-stop', data={})
            sent.update(busy)
            time.sleep(.4)
        return False

    def show_running(self, cmd, task, message):
        if task.get('preparing_drive'):
            message = '출발 전 카메라 자세를 확인하고 있어요.'
        elif task.get('localizing'):
            message = '지도에서 로봇 위치를 다시 확인하고 있어요.'
        self.update(cmd, 'running', message)

    def follow(self, cmd, generation, running_message):
        path = TASKS / f'{cmd.task_id}.json'
        deadline = time.monotonic() + 15
        next_check = deadline
        while True:
            with self.lock:
                if generation != self.generation: return
            try:
                task = json.loads(path.read_text())
            except (OSError, ValueError):
                task = None
            if task and task.get('task_id') == cmd.task_id:
                state = task.get('state')
                if state == 'running':
                    with self.lock:
                        if generation != self.generation: return
                        self.show_running(cmd, task, running_message)
                    # A quiet leg can be several minutes long. A dead skill process is checked below.
                    if time.monotonic() >= next_check and time.time() - task.get('updated', 0) > 10:
                        next_check = time.monotonic() + 15
                        running = self.skill.call('collection_running', task_id=cmd.task_id)
                        if not running.get('running') and time.time() - path.stat().st_mtime > 10:
                            raise RuntimeError('수거 작업이 종료됐지만 마지막 결과를 확인할 수 없습니다.')
                else:
                    with self.lock:
                        if generation != self.generation: return
                        if state == 'done':
                            picked = task.get('picked_categories') or {}
                            parts = [f'{label} {picked[key]}개' for key, label in (('trash', '쓰레기'), ('lost_property', '분실물')) if picked.get(key)]
                            count = task.get('objects_handled') or 0
                            result = '와 '.join(parts) if sum(picked.values()) == count and parts else f'물건 {count}개'
                            self.update(cmd, 'done', (f'수거를 마쳤어요. {result}를 수거했어요.' if count else '순찰을 마쳤어요. 수거한 물건은 없어요.'))
                        elif state == 'cancelled':
                            self.update(cmd, 'stopped', '수거를 중지했어요.')
                        elif task.get('failure_cause') == 'localization_timeout':
                            self.update(cmd, 'failed', '로봇 위치를 다시 찾지 못해 작업을 멈췄어요. 운영자에게 알려주세요.')
                        else:
                            detail = next((r['message'] for r in reversed(task.get('results', [])) if not r.get('ok') and r.get('message')), '')
                            self.update(cmd, 'failed', readable_failure(detail))
                    return
            elif time.monotonic() >= deadline:
                raise RuntimeError('공통 수거 작업 상태를 확인할 수 없습니다.')
            time.sleep(1)

    def cancel(self, session, text='', replacement='', *, generation=None):
        return self.halt(session, text, replacement=replacement, generation=generation)

    def stop(self, session, text=''):
        return self.halt(session, text, emergency=True)

    def halt(self, session, text, *, emergency=False, replacement='', generation=None):
        with self.lock:
            if generation is not None and generation != self.generation: return self.view(session)
            if self.stopping and not emergency: return self.view(session)
            self.stopping = True
            self.generation += 1
            halt_generation = self.generation
            cmd = self.active
            if cmd and cmd.agent:
                cmd.agent.stop()
            action = '정지' if emergency else '취소'
            for item in self.sessions.values():
                if item.command is cmd and cmd:
                    self.update(cmd, 'stopping', f'{action} 요청을 보내고 있어요.')
                elif item.command and item.command.state in ACTIVE_INPUT:
                    self.update(item.command, 'stopped', '요청을 취소했어요.')
            session.command = requested = Command(text, 'stopping', f'{action} 요청을 보내고 있어요.')
        try:
            if emergency:
                if not self.emergency.call('emergency_stop', reason='SCOUT 사용자 웹').get('ok'):
                    raise RuntimeError('Stop not acknowledged')
                state, message = 'stopped', '비상 정지 명령을 보냈어요.'
            elif cmd is not None:
                if cmd.delivery and cmd.requested_at is None:
                    settled = cmd.worker_done.wait(8)
                elif cmd.agent and not cmd.delivery:
                    settled = self.cancel_agent(cmd.agent)
                else:
                    settled = self.canceller.call(
                        'cancel_task', timeout=35, collection_requested_at=cmd.requested_at).get('settled')
                if settled:
                    state, message = 'stopped', '작업을 취소했어요. 다른 일을 부탁할 수 있어요.'
                else:
                    state, message = 'failed', '취소 요청을 보냈어요. 로봇이 멈췄는지 확인해 주세요.'
            else:
                state, message = 'stopped', '진행 중인 작업이 없어요.'
        except Exception as exc:
            print(f'SCOUT {action} failed: {exc}', flush=True)
            state, message = 'failed', f'{action}를 확인하지 못했어요. 운영 화면에서 상태를 확인해 주세요.'
        with self.lock:
            if halt_generation != self.generation: return self.view(session)
            if cmd: self.update(cmd, state, message)
            self.update(requested, state, message)
            self.stopping = False
            if state == 'stopped' and self.active is cmd:
                self.active = None
            if replacement and state == 'stopped':
                return self.submit(session, text=replacement)
        return self.view(session)


def make_handler(requests):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, body, content_type='application/json', cookie=None):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', content_type + ('' if content_type.startswith('image/') else '; charset=utf-8'))
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Permissions-Policy', 'camera=(), microphone=(self)')
            self.send_header('Content-Security-Policy', "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
            if cookie:
                self.send_header('Set-Cookie', cookie)
            self.end_headers()
            if self.command != 'HEAD':
                self.wfile.write(data)

        def session(self):
            try:
                cookie = SimpleCookie(self.headers.get('Cookie', '')).get(COOKIE)
            except CookieError:
                return None
            return requests.session(cookie.value) if cookie else None

        def browser_session(self):
            session = self.session()
            if session is not None:
                return session, None
            key, session = requests.new_session()
            cookie = f'{COOKIE}={key}; Path=/; HttpOnly; SameSite=Strict; Max-Age={SESSION_SECONDS}'
            if self.client_address[0] in ('127.0.0.1', '::1') and self.headers.get('X-Forwarded-Proto') == 'https':
                cookie += '; Secure'
            return session, cookie

        def body(self, limit):
            length = int(self.headers.get('Content-Length', 0))
            if not 0 <= length <= limit:
                raise ValueError('요청 길이를 확인해 주세요.')
            data = self.rfile.read(length)
            if len(data) != length:
                raise ValueError('요청을 끝까지 받지 못했어요.')
            return data

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/api/request':
                session, cookie = self.browser_session()
                return self.reply(200, requests.view(session), cookie=cookie)
            if path == '/api/delivery':
                session, cookie = self.browser_session()
                return self.reply(200, requests.delivery_view(session), cookie=cookie)
            if path not in ASSETS:
                return self.reply(404, {'error': '페이지를 찾을 수 없어요.'})
            filename, content_type = ASSETS[path]
            cookie = self.browser_session()[1] if content_type == 'text/html' else None
            return self.reply(200, (WEB / filename).read_bytes(), content_type, cookie=cookie)

        do_HEAD = do_GET

        def do_POST(self):
            path = urlsplit(self.path).path
            origin = self.headers.get('Origin')
            if origin and urlsplit(origin).netloc != self.headers.get('Host'):
                return self.reply(403, {'error': '이 페이지에서 요청해 주세요.'})
            try:
                session = self.session()
                if not session:
                    return self.reply(401, {'error': '브라우저 세션을 새로 열고 다시 시도해 주세요.'})
                if path == '/api/audio':
                    audio = self.body(MAX_AUDIO)
                    if len(audio) < 8000 or len(audio) % 2:
                        raise ValueError('마이크에 짧게라도 말한 뒤 보내 주세요.')
                    return self.reply(202, requests.submit(session, audio=audio))
                if path == '/api/text':
                    text = json.loads(self.body(4096)).get('text')
                    if not isinstance(text, str) or not 0 < len(text.strip()) <= 500:
                        raise ValueError('요청을 500자 이내로 입력해 주세요.')
                    return self.reply(202, requests.submit(session, text=text.strip()))
                if path == '/api/collection':
                    return self.reply(202, requests.submit(session, corridor=True))
                if path == '/api/delivery':
                    data = json.loads(self.body(2048))
                    return self.reply(200, requests.delivery_action(session, data.get('action'), data.get('destination')))
                if path == '/api/stop':
                    return self.reply(200, requests.stop(session))
                if path == '/api/cancel':
                    return self.reply(200, requests.cancel(session))
                return self.reply(404, {'error': '요청을 찾을 수 없어요.'})
            except (ValueError, AttributeError) as exc:
                return self.reply(400, {'error': str(exc)})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', action='append', help='repeat for the private address and an HTTPS proxy on loopback')
    parser.add_argument('--port', type=int, default=8770)
    parser.add_argument('--skill', default='http://127.0.0.1:8765/mcp')
    parser.add_argument('--cc', default='http://127.0.0.1:8080')
    parser.add_argument('--stt', default='http://127.0.0.1:8871')
    parser.add_argument('--stt-token', type=Path, default=ROOT / 'runs/scout-stt/token')
    parser.add_argument('--model', default=os.environ.get('SCOUT_MODEL', 'claude-sonnet-5-5'))
    args = parser.parse_args()
    agent = RobotAgent(Skill(args.skill, TOKEN), args.model)
    requests = UserRequests(Skill(args.skill, TOKEN), Skill(args.skill, TOKEN), args.stt.rstrip('/'), args.stt_token,
                            agent, CC(args.cc), canceller=Skill(args.skill, TOKEN))
    handler = make_handler(requests)
    servers = [ThreadingHTTPServer((host, args.port), handler) for host in (args.host or ['127.0.0.1'])]
    for server in servers[1:]:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    print('SCOUT web listening on ' + ', '.join(f'{server.server_name}:{args.port}' for server in servers), flush=True)
    servers[0].serve_forever()


if __name__ == '__main__':
    main()
