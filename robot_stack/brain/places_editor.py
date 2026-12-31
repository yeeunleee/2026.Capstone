"""Named-place editor (web page) for the brain's places files. Separate from the control center.

Shows a saved map with its named places; a person can add, move, rotate, rename, describe and delete places and
save them to brain/places.json (real robot) or brain/places.sim.json (virtual robot). The skill server re-reads the
file on every call, so saved edits apply at once. Every save keeps the previous file as places*.json.bak.

usage:  brain/.venv/bin/python brain/places_editor.py [--host 127.0.0.1] [--port 8766]
open:   http://127.0.0.1:8766  (operator access code)
"""
import argparse, datetime, io, json, math, secrets, urllib.parse, urllib.request
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import numpy as np
from PIL import Image as PImage
import observe as obs
import webauth

ROOT = Path(__file__).resolve().parent
FILES = {"real": ROOT / "places.json", "sim": ROOT / "places.sim.json"}
TOKEN = (ROOT / ".token").read_text().strip()
PAGE = (ROOT / "places_editor.html")
_png = {}


def map_png(map_id):
    """Full saved map as PNG (1 px = 1 cell, row 0 at the top = highest y) plus its geometry."""
    if map_id not in _png:
        grid, xmin, ymin, res, name = obs.saved_map(map_id)
        rgb = np.full(grid.shape + (3,), 205, np.uint8); rgb[grid == 0] = 255; rgb[grid > 50] = 30
        b = io.BytesIO(); PImage.fromarray(rgb[::-1]).save(b, "PNG", optimize=True)
        _png[map_id] = (b.getvalue(), dict(map_id=map_id, name=name, xmin=xmin, ymin=ymin, res=res, width=grid.shape[1], height=grid.shape[0]))
    return _png[map_id]


def cell_state(map_id, x, y):
    grid, xmin, ymin, res, _ = obs.saved_map(map_id)
    r, c = int((y - ymin) / res), int((x - xmin) / res)
    if not (0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]): return "outside"
    v = grid[r, c]
    return "free" if v == 0 else ("wall" if v > 50 else "unknown")


def load(which):
    try: return json.loads(FILES[which].read_text())
    except Exception: return {}


def robot_pose(which):
    """Current pose of the virtual robot, or the last known pose of the real one (brain/state.json)."""
    try:
        if which == "sim":
            return dict(json.load(urllib.request.urlopen("http://127.0.0.1:8090/sim/world", timeout=1))["pose"], source="virtual robot now")
        lk = json.loads((ROOT / "state.json").read_text())["last_known"]
        return dict(x=lk["x"], y=lk["y"], yaw=lk["yaw"], map_id=lk.get("map_id"), source=f"last known ({lk.get('at')})")
    except Exception:
        return None


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def reply(self, code, body, ctype="application/json; charset=utf-8", headers=None):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data)))
        for k, v in (headers or {}).items(): self.send_header(k, v)
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(data)

    def authed(self, q):
        return webauth.authed(self, q)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path); q = urllib.parse.parse_qs(u.query)
        if not self.authed(q):
            if u.path == "/": return self.reply(200, webauth.login_page("장소 편집"), "text/html; charset=utf-8")
            return self.reply(401, {"error": "login required"})
        try:
            if u.path == "/": return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/maps":
                cat = json.loads((obs.MAPS / "catalog.json").read_text())
                maps = [dict(id=k, name=v.get("name"), nodes=v.get("nodes"), created=v.get("created")) for k, v in cat.items() if v.get("status") == "saved"]
                return self.reply(200, maps[::-1])
            mid = (q.get("map") or [""])[0]; which = (q.get("set") or ["real"])[0]
            if which not in FILES: raise ValueError("set must be real or sim")
            if u.path == "/api/map.png": return self.reply(200, map_png(mid)[0], "image/png")
            if u.path == "/api/map": return self.reply(200, map_png(mid)[1])
            if u.path == "/api/places":
                return self.reply(200, dict(places=load(which).get(mid, {}), robot=robot_pose(which), file=FILES[which].name))
            if u.path == "/api/stand":
                x, y = float(q["x"][0]), float(q["y"][0]); sp = obs.stand_point(mid, x, y)
                return self.reply(200, dict(ok=sp is not None, x=sp[0] if sp else None, y=sp[1] if sp else None, shift=sp[2] if sp else None))
            self.reply(404, {"error": "not found"})
        except Exception as e:
            self.reply(400, {"error": str(e)})

    def do_POST(self):
        u = urllib.parse.urlparse(self.path); q = urllib.parse.parse_qs(u.query)
        if u.path == "/api/login":
            n = int(self.headers.get("Content-Length", "0") or 0)
            code, body, hdr = webauth.login(self, json.loads(self.rfile.read(min(n, 2048)) or b"{}")); return self.reply(code, body, headers=hdr)
        if not self.authed(q): return self.reply(401, {"error": "login required"})
        try:
            if u.path != "/api/places": return self.reply(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length", "0") or 0)
            if not 0 < n <= 200000: raise ValueError("bad size")
            d = json.loads(self.rfile.read(n)); mid = d["map"]; which = d.get("set", "real")
            if which not in FILES: raise ValueError("set must be real or sim")
            map_png(mid)
            clean, warnings = {}, []
            for name, p in (d.get("places") or {}).items():
                name = str(name).strip()
                if not name or len(name) > 40: raise ValueError(f"이름은 1~40자여야 합니다: '{name}'")
                if name in clean: raise ValueError(f"이름이 겹칩니다: {name}")
                x, y, yaw = float(p["x"]), float(p["y"]), float(p.get("yaw", 0.0))
                if not all(math.isfinite(v) for v in (x, y, yaw)): raise ValueError(f"{name}: 좌표 오류")
                st = cell_state(mid, x, y)
                if st == "outside": raise ValueError(f"{name}: 지도 밖입니다.")
                if st != "free": warnings.append(f"{name}: {'벽/장애물' if st == 'wall' else '미관측'} 칸에 있습니다 (주행 목표로 거부될 수 있음).")
                sp = obs.stand_point(mid, x, y)
                if sp is None: warnings.append(f"{name}: 1 m 안에 로봇이 설 자리가 없습니다.")
                elif sp[2] > 0.05: warnings.append(f"{name}: 벽에 가까워 로봇은 {sp[2]:.2f} m 떨어진 통로에서 섭니다.")
                clean[name] = dict(x=round(x, 3), y=round(y, 3), yaw=round(math.atan2(math.sin(yaw), math.cos(yaw)), 4),
                                   description=str(p.get("description", ""))[:200],
                                   saved_at=p.get("saved_at") or datetime.datetime.now().isoformat(timespec="seconds"),
                                   edited_at=datetime.datetime.now().isoformat(timespec="seconds"))
            allp = load(which); path = FILES[which]
            if path.exists(): path.with_suffix(".json.bak").write_text(path.read_text())
            allp[mid] = clean
            tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(allp, ensure_ascii=False, indent=1)); tmp.replace(path)
            self.reply(200, dict(ok=True, saved=len(clean), warnings=warnings, file=path.name))
        except Exception as e:
            self.reply(400, {"error": str(e)})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    print(f"places editor on http://{a.host}:{a.port}  (login: operator access code)", flush=True)
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
