"""Claude Code turns backed by the shared robot MCP tools."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger(__name__)
READ_ONLY = frozenset({
    'observe', 'robot_status', 'list_places', 'collection_running', 'wait_for_task',
    'inspect_object', 'arm_status', 'arm_preview_pose', 'arm_preview_reach',
    'arm_plan_check', 'list_gestures', 'gesture_preview',
})
NAVIGATION = frozenset({'collect_patrol', 'go_to_place', 'go_to_point', 'patrol', 'turn', 'move_forward', 'face', 'step_to'})
PERSISTENT_WORK = dict.fromkeys(NAVIGATION, 'task') | {'sort_objects_here': 'sort', 'grasp_object': 'grasp'}
TOOLS = READ_ONLY | NAVIGATION | {
    'cancel_task', 'stop_sorting', 'emergency_stop', 'camera_pose', 'gripper',
    'resolve_object', 'set_mission_grasp', 'set_cleaning_mode', 'set_detection',
    'sort_objects_here', 'grasp_object',
}
DELIVERY_TOOL = {
    'name': 'deliver_to_place',
    'description': ('Queue delivery of an item already on SCOUT to a named destination. '
                    'The web server starts and monitors the delivery after this turn. '
                    'Use for delivery requests, and leave the arm and gripper as they are.'),
    'inputSchema': {
        'type': 'object',
        'properties': {'place': {'type': 'string', 'minLength': 1, 'maxLength': 80}},
        'required': ['place'],
        'additionalProperties': False,
    },
}
MAX_TURN_SECONDS = 30 * 60


def result_data(result):
    structured = result.get('structuredContent')
    if structured is None:
        contents = result.get('content') or []
        try:
            structured = json.loads(contents[0]['text'])
        except (IndexError, KeyError, TypeError, ValueError):
            return {}
    if isinstance(structured, dict) and set(structured) == {'result'}:
        structured = structured['result']
    return structured if isinstance(structured, dict) else {}


def tool_error(message):
    return {'isError': True, 'content': [{'type': 'text', 'text': message}]}


class RobotTurn:
    def __init__(self, skill, progress):
        self.skill, self.progress = skill, progress
        self.lock = threading.Condition()
        self.cancelled = threading.Event()
        self.proc = None
        self.inflight = 0
        self.work = {}
        self.may_have_started = set()
        self.last_job = None
        self.last_failure = ''
        self.timed_out = False
        self.delivery_destination = ''

    def stop(self, *, timeout=False):
        with self.lock:
            self.timed_out |= timeout
            self.cancelled.set()
            self.terminate_process()

    def terminate_process(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def drain(self, timeout):
        with self.lock:
            return self.lock.wait_for(lambda: not self.inflight, timeout=timeout)

    def list_tools(self, params):
        if self.cancelled.is_set():
            return {'tools': []}
        result = self.skill.request('tools/list', params)
        return result | {'tools': [tool for tool in result['tools'] if tool['name'] in TOOLS] + [DELIVERY_TOOL]}

    def queue_delivery(self, args):
        place = args.get('place')
        if not isinstance(place, str) or not 0 < len(place.strip()) <= 80:
            return tool_error('목적지 이름을 입력해 주세요.')
        place = place.strip()
        with self.lock:
            if self.cancelled.is_set():
                return tool_error('사용자가 요청을 취소했어요.')
            if self.inflight or self.work or self.may_have_started:
                return tool_error('이미 시작한 로봇 작업이 있어 배달을 접수할 수 없어요.')
            if self.delivery_destination and self.delivery_destination != place:
                return tool_error('이 요청에는 배달 목적지를 하나만 지정할 수 있어요.')
            self.delivery_destination = place
        return {'content': [{'type': 'text', 'text': '배달 요청을 접수했어요.'}]}

    def call(self, params):
        name = params.get('name')
        args = params.get('arguments', {})
        if not isinstance(name, str) or not isinstance(args, dict):
            return tool_error('사용자 웹에서 사용할 수 없는 도구예요.')
        if name == DELIVERY_TOOL['name']:
            return self.queue_delivery(args)
        if name not in TOOLS:
            return tool_error('사용자 웹에서 사용할 수 없는 도구예요.')
        args = dict(args)
        wait_for_arm_job = name in ('sort_objects_here', 'grasp_object') and args.get('wait', True) is True
        if name in ('set_mission_grasp', 'grasp_object'):
            args['override_checks'] = False
        if name in ('sort_objects_here', 'grasp_object'):
            args['wait'] = False
        if name == 'collect_patrol':
            place = args.get('place')
            if isinstance(place, str):
                place = place.strip()
                number = place[:-1].strip() if place.endswith('호') else ''
                args['place'] = number if number.isascii() and number.isdigit() else place
            args['requested_at'] = time.time()
        if name == 'cancel_task':
            args.pop('collection_requested_at', None)
        if name == 'wait_for_task':
            seconds = args.get('timeout_s', 15)
            if type(seconds) is not int:
                return tool_error('timeout_s에 정수를 넣어 주세요.')
            args['timeout_s'] = min(seconds, 20)
        changing = name not in READ_ONLY
        with self.lock:
            if self.cancelled.is_set():
                return tool_error('사용자가 요청을 취소했어요.')
            if changing and self.delivery_destination:
                return tool_error('배달 요청은 접수됐어요. 추가 로봇 동작 없이 응답을 마쳐 주세요.')
            if changing and self.inflight:
                return tool_error('먼저 시작한 로봇 도구가 끝난 뒤 다시 호출해 주세요.')
            self.inflight += changing
        run_id = None
        try:
            if name in PERSISTENT_WORK:
                self.progress('로봇이 작업을 준비하고 있어요.')
            timeout = 220 if name == 'camera_pose' else 65 if changing else 30
            result = self.skill.request('tools/call', {'name': name, 'arguments': args}, timeout=timeout)
            data = result_data(result)
            if not result.get('isError') and name in PERSISTENT_WORK:
                kind = PERSISTENT_WORK[name]
                run_id = data.get('task_id' if kind == 'task' else 'run')
                if run_id:
                    with self.lock:
                        self.work[kind] = run_id
                        self.last_job = kind
                        self.last_failure = ''
                if name == 'sort_objects_here':
                    self.progress('제자리에서 물체를 확인하고 있어요.')
                elif name == 'grasp_object':
                    self.progress('눈앞의 물체를 파지할 준비를 하고 있어요.')
                else:
                    self.progress('로봇이 주행 작업을 진행하고 있어요.')
            elif changing:
                with self.lock:
                    self.last_failure = '로봇이 요청한 작업을 시작하지 못했어요.' if result.get('isError') else ''
        except (OSError, RuntimeError, KeyError, ValueError) as exc:
            LOG.warning("Robot tool %s failed (%s)", name, type(exc).__name__)
            if name in PERSISTENT_WORK and not isinstance(exc, HTTPError):
                with self.lock:
                    self.may_have_started.add(PERSISTENT_WORK[name])
            if changing:
                with self.lock:
                    self.last_failure = '로봇 도구의 응답을 확인하지 못했어요.'
            return tool_error('로봇 도구와 연결을 확인해 주세요.')
        finally:
            with self.lock:
                self.inflight -= changing
                self.lock.notify_all()
        if wait_for_arm_job and run_id:
            return self.wait_for_arm_job(PERSISTENT_WORK[name], run_id, result)
        return result

    def wait_for_arm_job(self, kind, run_id, started):
        deadline = time.monotonic() + (900 if kind == 'sort' else 420)
        while time.monotonic() < deadline and not self.cancelled.wait(1.25):
            try:
                reply = self.skill.request('tools/call', {'name': 'robot_status'}, timeout=10)
            except (OSError, RuntimeError, KeyError, ValueError):
                continue
            job = result_data(reply).get(kind) or {}
            if kind == 'grasp':
                job = job.get('job') or {}
            if job.get('run') == run_id and not job.get('busy'):
                return {
                    'structuredContent': job,
                    'content': [{'type': 'text', 'text': json.dumps(job, ensure_ascii=False)}],
                }
        return tool_error('사용자가 요청을 취소했어요.') if self.cancelled.is_set() else started

    def jobs(self):
        with self.lock:
            return dict(self.work), set(self.may_have_started), self.last_job, self.last_failure


class RobotAgent:
    def __init__(self, skill, model):
        self.skill, self.model = skill, model
        self.active = {}
        self.lock = threading.Lock()
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), self.handler())
        self.url = f'http://127.0.0.1:{self.server.server_port}/mcp'
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @contextmanager
    def register(self, turn):
        token = secrets.token_urlsafe(32)
        with self.lock:
            self.active[token] = turn
        try:
            yield token
        finally:
            with self.lock:
                self.active.pop(token, None)

    def handler(self):
        agent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                # The client can receive every reply in the POST response.
                self.send_error(405)

            def do_POST(self):
                if self.path != '/mcp':
                    self.send_error(404)
                    return
                token = self.headers.get('Authorization', '').removeprefix('Bearer ')
                with agent.lock:
                    turn = agent.active.get(token)
                if turn is None:
                    self.send_error(401)
                    return
                request_id = None
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 < length <= 256_000:
                        raise ValueError('Invalid request size')
                    request = json.loads(self.rfile.read(length))
                    if not isinstance(request, dict):
                        raise ValueError('Invalid MCP request')
                    request_id = request.get('id')
                    method = request['method']
                    params = request.get('params') or {}
                    if 'id' not in request:
                        self.send_response(202)
                        self.end_headers()
                        return
                    response = {'jsonrpc': '2.0', 'id': request['id']}
                    if method == 'initialize':
                        response['result'] = {
                            'protocolVersion': params.get('protocolVersion', '2025-06-18'),
                            'capabilities': {'tools': {}}, 'serverInfo': {'name': 'robot', 'version': '1'},
                        }
                    elif method == 'ping':
                        response['result'] = {}
                    elif method == 'tools/list':
                        response['result'] = turn.list_tools(params)
                    elif method == 'tools/call':
                        response['result'] = turn.call(params)
                    else:
                        response['error'] = {'code': -32601, 'message': 'Method not found'}
                except Exception as exc:
                    LOG.warning("Robot MCP request failed (%s)", type(exc).__name__)
                    response = {'jsonrpc': '2.0', 'id': request_id,
                                'error': {'code': -32603, 'message': '로봇 도구의 응답을 확인하지 못했어요.'}}
                data = json.dumps(response, ensure_ascii=False).encode()
                try:
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        return Handler

    def run(self, turn, text, history):
        rules = (ROOT / 'mac/CLAUDE.md').read_text()
        web_rules = (ROOT / 'mac/SCOUT_USER.md').read_text()
        payload = json.dumps({'history': history, 'request': text}, ensure_ascii=False)
        settings = {'disableAllHooks': True, 'permissions': {'allow': ['mcp__robot']}}
        with self.register(turn) as token, tempfile.TemporaryDirectory(prefix='scout-agent-') as directory:
            config = {'mcpServers': {'robot': {
                'type': 'http', 'url': self.url, 'headers': {'Authorization': f'Bearer {token}'},
            }}}
            config_path = Path(directory) / 'mcp.json'
            config_path.write_text(json.dumps(config))
            config_path.chmod(0o600)
            command = [
                shutil.which('claude') or str(Path.home() / '.local/bin/claude'), '-p',
                '--model', self.model, '--output-format', 'stream-json', '--verbose',
                '--tools', '', '--no-chrome', '--disable-slash-commands', '--no-session-persistence',
                '--setting-sources', 'user', '--settings', json.dumps(settings),
                '--permission-mode', 'dontAsk', '--allowedTools', 'mcp__robot',
                '--strict-mcp-config', '--mcp-config', str(config_path),
                '--system-prompt', rules + '\n\n' + web_rules,
            ]
            result = None
            with turn.lock:
                if turn.cancelled.is_set():
                    return ''
                proc = subprocess.Popen(command, cwd=directory, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, encoding='utf-8', start_new_session=True)
                turn.proc = proc
            timer = threading.Timer(MAX_TURN_SECONDS, lambda: turn.stop(timeout=True))
            timer.daemon = True
            timer.start()
            try:
                proc.stdin.write(payload)
                proc.stdin.close()
                for line in proc.stdout:
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if event.get('type') == 'result':
                        result = event
                if turn.timed_out:
                    raise TimeoutError('Claude turn timed out')
                if turn.cancelled.is_set():
                    return ''
                if proc.wait() or not result or result.get('is_error'):
                    subtype = result.get('subtype') if result else 'no result'
                    raise RuntimeError(f'Claude could not finish the turn ({subtype})')
                return (result.get('result') or '').strip()[:600]
            finally:
                timer.cancel()
                turn.terminate_process()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
