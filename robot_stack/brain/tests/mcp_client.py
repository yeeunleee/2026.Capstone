"""Minimal MCP client for the brain skill server (used by the sim checks in this folder)."""
import base64, json, os, subprocess, sys, time, urllib.request
from pathlib import Path
BRAIN = Path(__file__).resolve().parents[1]
URL = os.environ.get("SKILL_URL", "http://127.0.0.1:8765/mcp")
TOK = (BRAIN / ".token").read_text().strip()
OUT = os.environ.get("CHECK_OUT", "/tmp/brain_checks"); os.makedirs(OUT, exist_ok=True)
H = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", "Authorization": "Bearer " + TOK}
sid = None; nid = 0
def post(body):
    global sid
    h = dict(H, **({"mcp-session-id": sid} if sid else {}))
    r = urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), h), timeout=150)
    text = r.read().decode(); sid = r.headers.get("mcp-session-id") or sid
    data = [l[6:] for l in text.splitlines() if l.startswith("data: ")]
    return json.loads(data[-1]) if data else None


def call(tool, save_as=None, **args):
    global nid
    nid += 1
    r = post({"jsonrpc": "2.0", "id": nid, "method": "tools/call", "params": {"name": tool, "arguments": args}})["result"]
    content = r.get("content") or []; texts = [c["text"] for c in content if c.get("type") == "text"]
    imgs = [c for c in content if c.get("type") == "image"]
    for k, c in enumerate(imgs):
        if save_as: open(os.path.join(OUT, f"{save_as}_{k}.{c['mimeType'].split('/')[-1]}"), "wb").write(base64.b64decode(c["data"]))
    err = r.get("isError")
    try: data = json.loads(texts[0]) if texts else None
    except Exception: data = texts[0] if texts else None
    if isinstance(data, dict) and set(data) == {"result"}: data = data["result"]
    return data, err, texts


def show(tool, **args):
    data, err, texts = call(tool, **args)
    tag = "ERROR" if err else "ok"
    if err: print(f"  {tool}({args}) -> ERROR: {texts[0][:200]}")
    elif isinstance(data, dict) and "events" in data:
        print(f"  {tool}({args}) -> {data['state']}: " + " | ".join(e["text"] for e in data["events"]))
    else: print(f"  {tool}({args}) -> {json.dumps(data, ensure_ascii=False)[:220]}")
    return data, err


def follow(limit=120):
    t0 = time.time()
    while time.time() - t0 < limit:
        d, err, _ = call("wait_for_task", timeout_s=20)
        if err or not d: print("  wait error", d); return
        for e in d.get("events", []): print(f"     t={e['t']:>5}s {e['text']}")
        if d.get("state") != "running": return d.get("state")


def pose():
    d, _, _ = call("robot_status"); p = d["pose"]
    return f"({p['x']:.2f}, {p['y']:.2f}, {p['yaw'] * 57.3:+.0f}°)" if p else "no pose"




def thor(cmd):
    """Shell on this machine (the checks run on Thor next to the virtual robot)."""
    return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=120).stdout.strip()


def connect():
    post({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "brain-checks", "version": "0"}}})
    post({"jsonrpc": "2.0", "method": "notifications/initialized"})
