"""Shared login for the brain web pages (hub :8768, places editor :8766, sim viewer :8767), like the operator page:
the same access code as the control center (control_center/.access-code), then a 12 h cookie that is valid on all
three pages (signed with brain/.token, so no server keeps session state). Machine clients (the Mac agent, test
scripts) keep using the brain token (X-Token header or ?token=); people never need it.
The cookie is named brain_session so it does not overwrite the operator's own "session" cookie (cookies ignore ports).
"""
import hashlib, hmac, secrets, threading, time
from http.cookies import SimpleCookie
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOKEN = (ROOT / ".token").read_text().strip()
CODE_FILE = ROOT.parent / "control_center/.access-code"
COOKIE, TTL = "brain_session", 43200
_fail, _lock = {}, threading.Lock()


def _sign(exp):
    return hmac.new(TOKEN.encode(), f"brain-web:{exp}".encode(), hashlib.sha256).hexdigest()[:32]


def cookie_ok(headers):
    try:
        exp, sig = SimpleCookie(headers.get("Cookie", ""))[COOKIE].value.split(".")
        return int(exp) > time.time() and hmac.compare_digest(sig, _sign(int(exp)))
    except Exception:
        return False


def token_ok(headers, query):
    tok = headers.get("X-Token", "") or (query.get("token") or [""])[0]
    return bool(tok) and secrets.compare_digest(tok, TOKEN)


def authed(handler, query):
    return cookie_ok(handler.headers) or token_ok(handler.headers, query)


def login(handler, body, *, code_file=CODE_FILE):
    """Check the access code. Returns (status, json body, extra headers)."""
    ip = handler.client_address[0]; now = time.time()
    with _lock:
        recent = [t for t in _fail.get(ip, []) if now - t < 60]; _fail[ip] = recent
        if len(recent) >= 10: return 429, {"error": "여러 번 틀렸습니다. 1분 뒤 다시 시도하세요."}, {}
    try: code = code_file.read_text().strip()                 # read each time: the operator may change it
    except OSError: return 500, {"error": "접속 코드 파일이 없습니다."}, {}
    if not code or not secrets.compare_digest(str((body or {}).get("code", "")).encode(), code.encode()):
        with _lock: _fail.setdefault(ip, []).append(now)
        time.sleep(0.3); return 403, {"error": "접속 코드가 다릅니다."}, {}
    exp = int(now) + TTL
    return 200, {"ok": True}, {"Set-Cookie": f"{COOKIE}={exp}.{_sign(exp)}; HttpOnly; SameSite=Strict; Path=/; Max-Age={TTL}"}


def login_page(title):
    """Operator-style access-code dialog shown instead of a page while logged out."""
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><link href="https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;600;700;800&display=swap" rel="stylesheet">
<style>
:root{{font-family:'Noto Sans KR',system-ui,sans-serif;color:#202d38;background:#f4f5f2}}*{{box-sizing:border-box}}
body{{margin:0;min-height:100vh;display:grid;place-items:center;padding:16px}}
form{{background:#fff;border:1px solid #e6e9e7;border-radius:18px;padding:35px;width:min(420px,100%);box-shadow:0 20px 80px #0001}}
.eyebrow{{font-size:9px;letter-spacing:2px;font-weight:700;color:#74818b}}h2{{font-size:23px;letter-spacing:-1px;margin:13px 0}}
p{{font-size:12px;line-height:1.8;color:#74818b;margin:6px 0}}label{{display:block;font-size:12px;margin:22px 0 8px;font-weight:600}}
input{{width:100%;padding:12px;border:1px solid #cdd7cf;border-radius:8px;font:inherit;font-size:16px}}
input:focus-visible,button:focus-visible{{outline:3px solid #5eab99;outline-offset:2px}}
button{{width:100%;margin-top:14px;border:1px solid #263e39;background:#263e39;color:#fff;border-radius:10px;padding:12px;font:inherit;font-weight:600;cursor:pointer}}
button:hover{{background:#36564e}}#err{{color:#b43c3c;min-height:20px}}
</style></head><body>
<form id="f"><span class="eyebrow">ROBOT BRAIN</span><h2>{title}</h2><p>운영 화면과 같은 접속 코드를 입력하세요.</p>
<label for="code">접속 코드</label><input id="code" type="password" inputmode="numeric" autocomplete="current-password" required autofocus>
<p id="err" role="alert"></p><button>연결하기</button></form>
<script>
document.getElementById('f').onsubmit = async e => {{
  e.preventDefault(); const err = document.getElementById('err'); err.textContent = '';
  try {{
    const r = await fetch('/api/login', {{ method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify({{ code: document.getElementById('code').value }}) }});
    const d = await r.json(); if (!r.ok) throw new Error(d.error || r.status);
    location.replace(location.pathname);
  }} catch (x) {{ err.textContent = x.message; document.getElementById('code').select(); }}
}};
</script></body></html>""".encode()
