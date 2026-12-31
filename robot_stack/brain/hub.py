"""Brain hub (runs on Thor): the voice/chat pipeline's control point and its web console.

  speech (Mac agent mic, or the web page's mic relayed to the agent) -> text on the 4090 (via the agent)
  text  (speech, or chat typed in the web page) -> stop reflex | wake word -> brain job -> Claude Code on the agent
  reply -> spoken by the agent (Mac speaker) and/or the web page; robot status polled from the skill server

Works without the web page: start it once (brain/services.sh start) and the Mac agent connects by itself.
The page only watches and controls: status, conversation, chat, mic, stop, cancel, settings.
usage: brain/.venv/bin/python brain/hub.py [--host 127.0.0.1] [--port 8768]   open http://HOST:8768 (operator access code)
"""
import argparse, base64, collections, itertools, json, os, re, secrets, subprocess, threading, time, urllib.error, urllib.parse, urllib.request
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import webauth
import http.client
import http.cookiejar
import places_editor as pe                      # saved-map PNG + geometry, places files
from review_events import pending_review, review_prompt

ROOT = Path(__file__).resolve().parent
TOKEN = (ROOT / ".token").read_text().strip()
PAGE = ROOT / "hub.html"
STATE_FILE = ROOT / "hub_state.json"           # settings survive restarts (git-ignored)
LOG_FILE = ROOT / "runs/hub_log.jsonl"
STOP_WORDS = ("멈춰", "멈추", "정지", "스톱", "스탑", "stop")
WAKE = re.compile(r"로\s*[봇보뽓]\s*[아야사]?")
MODELS = ["claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-5", "claude-fable-5-2"]
DEFAULTS = dict(listen=True, wake_required=True, speak_mac=True, model=MODELS[0], awake_window_s=20)


class Hub:
    def __init__(self, skill_url, cc_url):
        self.lock = threading.RLock(); self.cv = threading.Condition(self.lock)
        self.seq = itertools.count(1); self.events = collections.deque(maxlen=600); self.last_seq = 0
        self.settings = dict(DEFAULTS)
        try: self.settings.update(json.loads(STATE_FILE.read_text()))
        except Exception: pass
        self.agents = {}                            # id -> dict(last_seen, host, caps, status)
        self.work = collections.defaultdict(collections.deque)    # agent id -> queued work items
        self.brain_q = collections.deque(); self.brain_job = None; self.reset_session = False
        self.pending_review_id = None; self.dispatched_review_id = None
        self.stt_wait = {}                          # job id -> source
        self.awake_until = 0.0
        self.skill = Skill(skill_url, TOKEN); self.robot = {}
        self.cc = CC(cc_url); self.live = {}; self.trail = collections.deque(maxlen=3600); self.turns = collections.OrderedDict()
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        threading.Thread(target=self.robot_poller, daemon=True).start()
        threading.Thread(target=self.dispatcher, daemon=True).start()
        self.event("system", "허브를 시작했습니다.")

    # ---------------------------------------------------------------- events
    def event(self, kind, text, **meta):
        with self.cv:
            e = dict(seq=next(self.seq), t=round(time.time(), 2), kind=kind, text=text, **meta)
            self.events.append(e); self.last_seq = e["seq"]; self.cv.notify_all()
        try:
            with open(LOG_FILE, "a") as f: f.write(json.dumps(e, ensure_ascii=False) + "\n")
        except Exception: pass
        return e

    def events_since(self, since, wait):
        with self.cv:
            if self.last_seq <= since: self.cv.wait(timeout=wait)
            return [e for e in self.events if e["seq"] > since]

    # ---------------------------------------------------------------- agents
    def online(self, cap=None):
        now = time.time()
        return [a for a, d in self.agents.items() if now - d["last_seen"] < 8 and (cap is None or cap in d["caps"])]

    def push(self, item, cap):
        with self.cv:
            ids = self.online(cap)
            if not ids: return None
            aid = ids[0]; self.work[aid].append(item); self.cv.notify_all(); return aid

    def poll(self, aid, wait):
        with self.cv:
            d = self.agents.get(aid)
            if d: d["last_seen"] = time.time()
            if not self.work[aid]: self.cv.wait(timeout=wait)
            if aid in self.agents: self.agents[aid]["last_seen"] = time.time()
            return self.work[aid].popleft() if self.work[aid] else None

    # ---------------------------------------------------------------- text from any source
    def text_in(self, text, source):
        text = (text or "").strip()
        if not text: return dict(ok=False, why="빈 입력")
        norm = re.sub(r"[\s,.!?~]", "", text).lower()
        mic = source in ("mac-mic", "web-mic")
        self.event("heard" if mic else "user", text, source=source)
        if any(w in norm for w in STOP_WORDS) and len(norm) <= 12:
            return self.stop(f"{'음성' if mic else '채팅'}: {text}")
        if mic:
            if not self.settings["listen"] and source == "mac-mic":
                self.event("ignored", "마이크 듣기가 꺼져 있어 무시했습니다.", source=source); return dict(ok=False, why="listen off")
            m = WAKE.search(text)
            if self.settings["wake_required"] and not m and time.time() > self.awake_until:
                self.event("ignored", "부르는 말(로봇아)이 없어 무시했습니다.", source=source); return dict(ok=False, why="no wake word")
            if m: text = text[m.end():].strip(" ,.!?") or ""
            if not text:
                self.awake_until = time.time() + self.settings["awake_window_s"]; self.say("네, 말씀하세요."); return dict(ok=True, awake=True)
        job = dict(id=secrets.token_hex(3), text=text, source=source, t=time.time())
        self.turn(job["id"], text=text, source=source, state="queued")
        with self.cv:
            self.brain_q.appendleft(job) if any(j.get('source') == 'object-review' for j in self.brain_q) else self.brain_q.append(job)
            self.cv.notify_all()
        self.event("queued", text, job=job["id"], source=source)
        return dict(ok=True, job=job["id"])

    def turn(self, jid, **kw):
        if not jid: return None
        with self.lock:
            t = self.turns.setdefault(jid, dict(job=jid, tools=[], texts=[], reply=None, t_start=time.time()))
            for k, v in kw.items():
                if k in ("tools", "texts"): t[k].append(v)
                else: t[k] = v
            while len(self.turns) > 40: self.turns.popitem(last=False)
            return t

    def say(self, text, job=None):
        if job: self.turn(job, reply=text)
        self.event("reply", text)
        if self.settings["speak_mac"]: self.push(dict(type="speak", text=text), "tts")

    def stop(self, why):
        t0 = time.time(); self.cancel_brain(); ok, msg = True, ""
        try: self.skill.call("emergency_stop", reason=why)
        except Exception as e: ok, msg = False, str(e)
        self.event("stop", ("비상 정지를 보냈습니다" if ok else f"비상 정지 실패: {msg}") + f" ({time.time() - t0:.2f}s) · {why}", ok=ok)
        self.say("멈췄어요." if ok else "정지 명령을 보내지 못했어요. 운영 화면의 정지 버튼을 누르세요.")
        return dict(ok=ok, error=msg or None)

    def cancel_brain(self):
        with self.cv:
            self.brain_q.clear(); job = self.brain_job
            if job:
                for aid in self.online("brain"): self.work[aid].appendleft(dict(type="cancel", job_id=job["id"]))
                self.brain_job = None; self.cv.notify_all()
        if job: self.event("system", "진행 중이던 두뇌 처리를 중단했습니다.", job=job["id"])

    # ---------------------------------------------------------------- brain dispatch
    def dispatcher(self):
        while True:
            with self.cv:
                while not (self.brain_q and self.brain_job is None and self.online("brain")):
                    self.cv.wait(timeout=1.0)
                    if self.brain_q and not self.online("brain") and time.time() - self.brain_q[0]["t"] > 6:
                        job = self.brain_q.popleft(); self.event("error", "두뇌(맥 에이전트)가 연결되어 있지 않아 처리하지 못했습니다.", job=job["id"])
                job = self.brain_q.popleft(); self.brain_job = dict(job, started=time.time())
                if job.get('source') == 'object-review' and job.get('request_id') != self.pending_review_id:
                    self.brain_job = None
                    continue
                reset_session = self.reset_session and job.get('source') != 'object-review'
                item = dict(type="brain", job_id=job["id"], text=job["text"], model=self.settings["model"], reset_session=reset_session)
                if reset_session: self.reset_session = False
            error = None
            if reset_session:
                try: self.cc.forget_mission_retry()
                except (OSError, http.client.HTTPException) as exc:
                    error = f'이전 수거 대상 재시도를 초기화하지 못했습니다: {exc}'
            with self.cv:
                if not self.brain_job or self.brain_job['id'] != job['id']:
                    self.reset_session |= reset_session
                    continue
                if error:
                    self.reset_session = True; self.brain_job = None
                    self.turn(job['id'], state='error', t_end=time.time())
                    self.event('error', error, job=job['id'])
                    continue
                aid = self.push(item, "brain")
                if aid is None:
                    self.reset_session |= reset_session
                    self.brain_job = None; self.brain_q.appendleft(job)
                    continue
                self.turn(job["id"], state="thinking", t_start=time.time(), model=item["model"], agent=aid)
            self.event("thinking", job["text"], job=job["id"], agent=aid)

    def report(self, aid, r):
        k = r.get("kind")
        if k == "heard": return self.text_in(r.get("text", ""), "mac-mic") | dict(stt_s=r.get("stt_s"))
        if k == "status":
            with self.lock:
                if aid in self.agents: self.agents[aid]["status"] = r.get("status") or {}
            return dict(ok=True)
        if k == "tool":
            self.turn(r.get("job_id"), tools=dict(tool=r.get("tool", ""), input=r.get("input"), t=time.time()))
            self.event("tool", r.get("tool", ""), job=r.get("job_id"), input=r.get("input")); return dict(ok=True)
        if k == "prompt":
            self.turn(r.get("job_id"), prompt=r.get("text"), model=r.get("model"), resumed=r.get("resumed"), session=r.get("session")); return dict(ok=True)
        if k == "brain_text":
            self.turn(r.get("job_id"), texts=r.get("text", "")); self.event("brain_text", r.get("text", ""), job=r.get("job_id")); return dict(ok=True)
        if k == "brain_done":
            with self.cv:
                if self.brain_job and self.brain_job["id"] == r.get("job_id"): self.brain_job = None
                self.cv.notify_all()
            self.turn(r.get("job_id"), t_end=time.time(), seconds=r.get("seconds"), cost=r.get("cost"),
                      state="error" if r.get("error") else "cancelled" if r.get("cancelled") else "done")
            if r.get("error"): self.event("error", f"두뇌 오류: {r['error']}", job=r.get("job_id")); return dict(ok=True)
            if r.get("cancelled"): return dict(ok=True)
            self.awake_until = time.time() + self.settings["awake_window_s"]
            self.event("done", f"{r.get('seconds', 0):.0f}초" + (f" · ${r['cost']:.3f}" if r.get("cost") else ""), job=r.get("job_id"))
            if r.get("result"): self.say(r["result"], job=r.get("job_id"))
            return dict(ok=True)
        if k == "stt_result":
            src = self.stt_wait.pop(r.get("job_id"), "web-mic")
            if r.get("error"): self.event("error", f"음성 인식 실패: {r['error']}", source=src); return dict(ok=False)
            return self.text_in(r.get("text", ""), src)
        return dict(ok=False, why="unknown report")

    def audio_in(self, pcm, source="web-mic"):
        jid = secrets.token_hex(3)
        aid = self.push(dict(type="stt", job_id=jid, pcm_b64=base64.b64encode(pcm).decode()), "stt")
        if not aid: self.event("error", "음성 인식을 맡을 맥 에이전트가 연결되어 있지 않습니다. 채팅으로 입력하세요.", source=source); return dict(ok=False)
        self.stt_wait[jid] = source; return dict(ok=True, job=jid)

    def queue_review(self, mission, stopped=False):
        review = pending_review(mission, stopped)
        rid = review['request_id'] if review else None
        with self.cv:
            self.pending_review_id = rid
            self.brain_q = collections.deque(j for j in self.brain_q
                if j.get('source') != 'object-review' or j.get('request_id') == rid)
            if not rid or rid == self.dispatched_review_id or self.brain_job is not None or self.brain_q:
                return
            # Wait for the current agent turn to finish; reuse its session. This
            # also works when the original user requested "start and return".
            if not self.online('brain'): return
            job = dict(id=secrets.token_hex(3), text=review_prompt(review), source='object-review',
                       request_id=rid, t=time.time())
            self.brain_q.append(job); self.dispatched_review_id = rid
            self.cv.notify_all()
        self.turn(job['id'], text='접근한 물체 분류', source='object-review', state='queued')
        self.event('queued', '물체 도착 · brain 분류 요청', job=job['id'], request_id=rid)

    # ---------------------------------------------------------------- robot status (for the console)
    def robot_poller(self):
        """2 Hz from the control center (sim: the virtual robot) and the skill server's task file - not via MCP, so the
        skill server's call log contains only what the brain itself asked for."""
        self.dead_reckoning = False
        while True:
            try:
                nav, op = self.cc.get("/api/nav2/state"), self.cc.get("/api/operator/state")
                try: task = json.loads((ROOT / "runs/task.json").read_text())
                except Exception: task = None
                truth = None
                if self.cc.sim:
                    try: truth = self.cc.get("/sim/world")["pose"]
                    except Exception: pass
                p = nav.get("pose") or {}; mid = ((nav.get("control") or {}).get("session") or {}).get("map_id"); now = time.time()
                if p.get("x") is not None:
                    if self.trail and self.trail[-1] and abs(p["x"] - self.trail[-1][1]) + abs(p["y"] - self.trail[-1][2]) > 3: self.trail.append(None)
                    self.trail.append((round(now, 2), round(p["x"], 3), round(p["y"], 3), round(p.get("yaw", 0), 3)))
                m = op.get("mission") or {}; age = nav.get("last_map_match_age_s")
                self.queue_review(m, op.get('stopped', False))
                dr = bool((nav.get("drive") or {}).get("dead_reckoning"))
                loc = ("lost" if not nav.get("localized") or "localization not confirmed" in str(nav.get("reason")) else
                       "dead_reckoning" if dr else "estimated" if age is not None and age > 10 else "confirmed")
                if dr != self.dead_reckoning:      # tell people directly, whether or not the brain is following a task
                    self.dead_reckoning = dr
                    if dr: self.event("warn", f"지도와 {age or 0:.0f}초째 맞추지 못해 주행 기록(visual odom)으로 계속 가요. 위치가 수십 cm 틀릴 수 있어요.")
                    else: self.event("info", "지도와 다시 맞췄어요. 위치가 다시 정확해졌어요.")
                    if dr: self.say("지도와 맞추지 못해서 주행 기록으로 계속 갈게요.")
                try: map_name = pe.map_png(mid)[1]["name"] if mid else None
                except Exception: map_name = None
                self.live = dict(t=now, map_id=mid, pose=p if p.get("x") is not None else None, truth=truth, path=nav.get("active_path") or [],
                                 mission=dict(active=m.get("active"), phase=m.get("phase"), message=m.get("message"), target=m.get("target"),
                                              goal=m.get("original_goal")),
                                 objects=op.get("mapped_objects") or [], task=task if task and now - task.get("updated", 0) < 3600 else None)
                self.robot = dict(ok=True, t=now, virtual_robot=self.cc.sim, stop_lock=op.get("stopped"), localized=nav.get("localized"),
                                  localization=dict(state=loc, last_map_match_age_s=age), map=dict(id=mid, name=map_name),
                                  pose=self.live["pose"], mission=self.live["mission"], task=self.live["task"],
                                  detection_enabled=op.get("detect_enabled"),
                                  objects_seen=sorted({o.get("label") for o in (op.get("objects") or []) if isinstance(o, dict) and o.get("label")}),
                                  nav_ready=bool(nav.get("ready") and nav.get("drive_ready")), nav_reason=nav.get("reason"))
            except Exception as e:
                self.robot = dict(ok=False, t=time.time(), error=str(e))
            time.sleep(0.5)

    def brain_turns(self, limit=12):
        """Recent brain turns with the skill server calls (inputs, results, images) that happened during each."""
        calls = []
        try:
            with open(ROOT / "runs/brain_calls.jsonl", "rb") as f:
                f.seek(0, 2); n = f.tell(); f.seek(max(0, n - 1_500_000)); lines = f.read().decode(errors="ignore").splitlines()[1:]
            calls = [json.loads(l) for l in lines[-400:] if l.strip()]
        except Exception: pass
        with self.lock: turns = [dict(t, tools=list(t["tools"]), texts=list(t["texts"])) for t in list(self.turns.values())[-limit:]]
        for t in turns:
            t0, t1 = t.get("t_start", 0) - 1, (t.get("t_end") or time.time()) + 1
            t["calls"] = [c for c in calls if t0 <= c["t"] <= t1]
        loose = [c for c in calls if not any(t.get("t_start", 0) - 1 <= c["t"] <= (t.get("t_end") or time.time()) + 1 for t in turns)][-20:]
        return dict(turns=turns[::-1], other_calls=loose[::-1])

    def state(self):
        now = time.time()
        with self.lock:
            for a in [a for a, d in self.agents.items() if now - d["last_seen"] > 120]: self.agents.pop(a, None)   # long gone
            agents = {a: dict(host=d["host"], caps=d["caps"], online=now - d["last_seen"] < 8, seen_s=round(now - d["last_seen"], 1),
                              status=d.get("status", {})) for a, d in self.agents.items()}
            brain = dict(busy=self.brain_job is not None, job=self.brain_job, queue=len(self.brain_q),
                         awake_s=max(0, round(self.awake_until - now)))
        return dict(settings=self.settings, models=MODELS, agents=agents, brain=brain, robot=self.robot, seq=self.last_seq, now=now,
                    thor_agent=thor_agent_state())

    def set(self, d):
        with self.cv:
            for k, v in d.items():
                if k in DEFAULTS and (k != "model" or v in MODELS): self.settings[k] = type(DEFAULTS[k])(v)
            STATE_FILE.write_text(json.dumps(self.settings, ensure_ascii=False, indent=1))
            for aid in self.online(): self.work[aid].append(dict(type="settings", settings=self.settings))
            self.cv.notify_all()
        self.event("system", "설정 변경: " + ", ".join(f"{k}={v}" for k, v in d.items()))
        return self.state()


class CC:
    """Read robot state and clear the previous mission's retry on a conversation reset."""
    def __init__(self, url):
        self.url = url.rstrip("/"); self.sim = url.rstrip("/").endswith(":8090")
        self.op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())); self.logged = False

    def raw(self, path, timeout=3, *, data=None):
        request = self.url + path
        if data is not None:
            request = urllib.request.Request(request, json.dumps(data).encode(), {'Content-Type': 'application/json'})
        for attempt in (0, 1):
            if not self.sim and not self.logged:
                code = (ROOT.parent / "control_center/.access-code").read_text().strip()
                self.op.open(urllib.request.Request(self.url + "/api/login", json.dumps(dict(code=code)).encode(),
                                                    {"Content-Type": "application/json"}), timeout=timeout).read(); self.logged = True
            try: return self.op.open(request, timeout=timeout).read()
            except urllib.error.HTTPError as e:
                if e.code == 401 and not attempt: self.logged = False; continue
                raise

    def get(self, path): return json.loads(self.raw(path))

    def forget_mission_retry(self):
        if not self.sim:
            self.raw('/api/operator/mission-forget-retry', data={})


class Skill:
    """Minimal MCP client for the local skill server."""
    def __init__(self, url, token):
        self.url, self.h = url, {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", "Authorization": "Bearer " + token}
        self.sid = None; self.n = 0; self.lock = threading.Lock()

    def _post(self, body, timeout):
        h = dict(self.h, **({"mcp-session-id": self.sid} if self.sid else {}))
        r = urllib.request.urlopen(urllib.request.Request(self.url, json.dumps(body).encode(), h), timeout=timeout)
        self.sid = r.headers.get("mcp-session-id") or self.sid; text = r.read().decode()
        data = [l[6:] for l in text.splitlines() if l.startswith("data: ")]
        return json.loads(data[-1]) if data else None

    def request(self, method, params=None, timeout=8):
        """Return the complete MCP result, including image content."""
        with self.lock:
            for attempt in (0, 1):
                try:
                    if not self.sid:
                        self._post({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "hub", "version": "0"}}}, timeout)
                        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, timeout)
                    self.n += 1
                    message = {"jsonrpc": "2.0", "id": self.n, "method": method}
                    if params is not None:
                        message["params"] = params
                    reply = self._post(message, timeout)
                    if "error" in reply:
                        raise RuntimeError(reply["error"]["message"])
                    return reply["result"]
                except urllib.error.HTTPError as exc:
                    self.sid = None
                    if attempt or exc.code != 404:
                        raise

    def call(self, tool, timeout=8, **args):
        result = self.request("tools/call", {"name": tool, "arguments": args}, timeout)
        txt = (result.get("content") or [{}])[0].get("text", "")
        if result.get("isError"):
            raise RuntimeError(txt.split(": ", 1)[-1])
        try:
            return json.loads(txt)
        except ValueError:
            return dict(text=txt)


def make_handler(hub):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def reply(self, code, body, ctype="application/json; charset=utf-8", headers=None):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data)))
            for k, v in (headers or {}).items(): self.send_header(k, v)
            self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(data)

        def auth(self, q):
            return webauth.authed(self, q)              # people: access-code cookie; Mac agent: brain token

        def body(self, limit=4_000_000):
            n = int(self.headers.get("Content-Length", "0") or 0)
            if not 0 <= n <= limit: raise ValueError("too large")
            return self.rfile.read(n)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path); q = urllib.parse.parse_qs(u.query)
            if not self.auth(q):
                if u.path == "/": return self.reply(200, webauth.login_page("두뇌 관제"), "text/html; charset=utf-8")
                return self.reply(401, {"error": "login required"})
            try:
                if u.path == "/": return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                if u.path == "/api/state": return self.reply(200, hub.state())
                if u.path == "/api/live":
                    since = float((q.get("since") or ["0"])[0]); L = dict(hub.live)
                    mid = L.get("map_id"); L["places"] = pe.load("sim" if hub.cc.sim else "real").get(mid, {}) if mid else {}
                    L["trail"] = [p for p in list(hub.trail) if p is None or p[0] > since]; return self.reply(200, L)
                if u.path == "/api/map": return self.reply(200, pe.map_png((q.get("map") or [""])[0])[1])
                if u.path == "/api/map.png": return self.reply(200, pe.map_png((q.get("map") or [""])[0])[0], "image/png")
                if u.path == "/api/frame":
                    try: return self.reply(200, hub.cc.raw("/frame/color"), "image/jpeg")
                    except Exception as e: return self.reply(503, {"error": f"카메라 영상 없음: {e}"})
                if u.path == "/api/brain/turns": return self.reply(200, hub.brain_turns(int((q.get("limit") or ["12"])[0])))
                if u.path.startswith("/api/brain/media/"):
                    f = ROOT / "runs/brain_media" / Path(u.path).name
                    return self.reply(200, f.read_bytes(), "image/jpeg" if f.suffix == ".jpg" else "image/png")
                if u.path == "/api/brain/rules":
                    return self.reply(200, (ROOT / "mac/CLAUDE.md").read_bytes(), "text/plain; charset=utf-8")
                if u.path == "/api/events":
                    since = int((q.get("since") or ["0"])[0]); wait = min(25.0, float((q.get("wait") or ["0"])[0]))
                    return self.reply(200, dict(events=hub.events_since(since, wait), seq=hub.last_seq))
                if u.path == "/api/agent/poll":
                    aid = (q.get("id") or [""])[0]; wait = min(25.0, float((q.get("wait") or ["20"])[0]))
                    if aid not in hub.agents: return self.reply(200, dict(item=None, registered=False))   # hub restarted: say hello again
                    item = hub.poll(aid, wait); return self.reply(200, dict(item=item, settings=hub.settings, registered=True))
                self.reply(404, {"error": "not found"})
            except Exception as e: self.reply(400, {"error": str(e)})

        def do_POST(self):
            u = urllib.parse.urlparse(self.path); q = urllib.parse.parse_qs(u.query)
            if u.path == "/api/login":
                code, body, hdr = webauth.login(self, json.loads(self.body(2048) or b"{}")); return self.reply(code, body, headers=hdr)
            if not self.auth(q): return self.reply(401, {"error": "login required"})
            try:
                if u.path == "/api/audio": return self.reply(200, hub.audio_in(self.body(16000 * 2 * 30), "web-mic"))
                d = json.loads(self.body() or b"{}")
                if u.path == "/api/text": return self.reply(200, hub.text_in(d.get("text", ""), d.get("source", "chat")))
                if u.path == "/api/stop": return self.reply(200, hub.stop("관제 화면의 정지 버튼"))
                if u.path == "/api/cancel":
                    hub.cancel_brain()
                    try: r = hub.skill.call("cancel_task")
                    except Exception as e: r = dict(error=str(e))
                    hub.event("system", "작업 취소를 요청했습니다."); return self.reply(200, r)
                if u.path == "/api/settings": return self.reply(200, hub.set(d))
                if u.path == "/api/agent/thor":
                    r = thor_agent_switch(bool(d.get("on")))
                    hub.event("system", "Thor 두뇌 에이전트를 " + ("켰습니다 (채팅으로 사용)." if d.get("on") else "껐습니다."))
                    return self.reply(200, r)
                if u.path == "/api/reset":
                    with hub.cv: hub.reset_session = True
                    hub.event("system", "다음 요청부터 새 대화를 시작하고 이전 수거 대상 재시도를 초기화합니다.")
                    return self.reply(200, dict(ok=True))
                if u.path == "/api/agent/hello":
                    with hub.cv:
                        hub.agents[d["id"]] = dict(last_seen=time.time(), host=d.get("host", "?"), caps=d.get("caps", []), status={})
                        hub.cv.notify_all()
                    hub.event("system", f"에이전트 연결: {d.get('host', '?')} ({', '.join(d.get('caps', []))})")
                    return self.reply(200, dict(ok=True, settings=hub.settings))
                if u.path == "/api/agent/report":
                    aid = d.get("id", ""); hub.agents.get(aid, {})["last_seen"] = time.time()
                    return self.reply(200, hub.report(aid, d))
                self.reply(404, {"error": "not found"})
            except Exception as e: self.reply(400, {"error": str(e)})
    return H


SVC = ROOT / "runs/svc"


def thor_agent_state():
    """Brain agent on Thor (services.sh agent-start/stop): want = switched on in the page, running = its supervisor is alive."""
    running = False
    try:
        pid = int((SVC / "agent.pid").read_text()); os.kill(pid, 0)
        running = "while true; do" in Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="ignore")
    except (OSError, ValueError): pass
    return dict(want=(SVC / "agent.want").exists(), running=running)


def thor_agent_switch(on):
    r = subprocess.run([str(ROOT / "services.sh"), "agent-start" if on else "agent-stop"], cwd=ROOT, capture_output=True, text=True, timeout=30)
    return dict(ok=r.returncode == 0, output=(r.stdout + r.stderr).strip()[-400:], **thor_agent_state())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8768)
    ap.add_argument("--skill", default="http://127.0.0.1:8765/mcp")
    ap.add_argument("--cc", default="http://127.0.0.1:8080", help="control center (sim: http://127.0.0.1:8090)")
    a = ap.parse_args(); hub = Hub(a.skill, a.cc)
    print(f"brain hub on http://{a.host}:{a.port}  (login: operator access code)", flush=True)
    ThreadingHTTPServer((a.host, a.port), make_handler(hub)).serve_forever()


if __name__ == "__main__":
    main()
