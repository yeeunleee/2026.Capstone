"""Observation packet for the LLM brain: what the robot saw in the last few seconds and where it is.

Observer (1 Hz thread) keeps the last 6 camera frames with the pose at capture time, a 60 s localized trail and
the last known pose (persisted in brain/state.json). render_map() draws a robot-centred crop of the saved map,
render_robot() draws the arm posture (forward kinematics of the assembly model) from the side and from above,
device_status() summarises every connected device. Read-only: nothing here commands the robot.
"""
import io, json, math, sqlite3, threading, time, zlib, datetime
from collections import deque
from pathlib import Path
import numpy as np
from PIL import Image as PImage, ImageDraw, ImageFont
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "nav2_baseline"))
import map_speckle   # same speckle removal as nav2_baseline/map_filter.py (what Nav2 plans on)

ROOT = Path(__file__).resolve().parent
NAV = ROOT.parent
MAPS = NAV / "slam_stack/maps"
STATE = ROOT / "state.json"
FONT = "/usr/share/fonts/truetype/nanum/NanumSquareR.ttf"


def font(size):
    try: return ImageFont.truetype(FONT, size)
    except Exception: return ImageFont.load_default()


def jpeg(img, q=75):
    b = io.BytesIO(); img.convert("RGB").save(b, "JPEG", quality=q); return b.getvalue()


def png(img):
    b = io.BytesIO(); img.save(b, "PNG", optimize=True); return b.getvalue()


# ----------------------------------------------------------------------------- 1 Hz observer
class Observer(threading.Thread):
    def __init__(self, cc, period=1.0, frames=6, frame_size=(320, 240)):
        super().__init__(daemon=True)
        self.cc, self.period, self.size = cc, period, frame_size
        self.frames = deque(maxlen=frames); self.trail = deque(maxlen=60)
        self.nav = self.op = self.st = None; self.updated = 0.0; self.error = None
        self.lock = threading.Lock()
        try: self.last_known = json.loads(STATE.read_text()).get("last_known")
        except Exception: self.last_known = None
        self._saved = 0.0

    def run(self):
        while True:
            t0 = time.time()
            try: self.tick()
            except Exception as e: self.error = f"{type(e).__name__}: {e}"
            time.sleep(max(0.05, self.period - (time.time() - t0)))

    def tick(self):
        nav = self.cc.get("/api/nav2/state"); op = self.cc.get("/api/operator/state"); st = self.cc.get("/api/state")
        now = time.time(); localized = bool(nav.get("localized") and nav.get("pose"))
        p = nav.get("pose") if localized else nav.get("raw_pose")
        pose = dict(x=p["x"], y=p["y"], yaw=p["yaw"]) if p else None
        map_id = ((nav.get("control") or {}).get("session") or {}).get("map_id")
        try:
            raw = self.cc.raw("/frame/color")
            im = PImage.open(io.BytesIO(raw)); im.thumbnail(self.size); frame = jpeg(im, 70)
        except Exception:
            frame = None
        with self.lock:
            self.nav, self.op, self.st, self.updated, self.error = nav, op, st, now, None
            self.frames.append(dict(t=now, jpeg=frame, pose=pose, localized=localized))
            if localized:
                self.trail.append((now, pose["x"], pose["y"]))
                self.last_known = dict(map_id=map_id, **{k: round(v, 3) for k, v in pose.items()},
                                       at=datetime.datetime.fromtimestamp(now).isoformat(timespec="seconds"), t=now)
        if localized and now - self._saved > 5:
            self._saved = now; STATE.write_text(json.dumps({"last_known": self.last_known}, ensure_ascii=False))

    def snapshot(self):
        with self.lock:
            return dict(nav=self.nav, op=self.op, st=self.st, frames=list(self.frames), trail=list(self.trail),
                        last_known=self.last_known, updated=self.updated, error=self.error)


# ----------------------------------------------------------------------------- saved map (RTAB-Map DB)
_maps = {}
_stand = {}
def _footprint_clearance(default=0.47):
    """Radius that keeps Nav2's padded footprint clear at ANY heading (circumscribed radius + 1 cm), read from
    nav2_baseline/config/scout.yaml. The planner refuses to start when the footprint at the current heading touches
    an obstacle (PositionGoalPlanner2D: StartOccupied), so a stand point needs this, not just the half width."""
    try:
        import yaml
        cfg = yaml.safe_load((Path(__file__).resolve().parent.parent / "nav2_baseline/config/scout.yaml").read_text())
        p = cfg["global_costmap"]["global_costmap"]["ros__parameters"]
        pts = json.loads(p["footprint"]); pad = float(p.get("footprint_padding", 0.0))
        return max(math.hypot(abs(x) + pad, abs(y) + pad) for x, y in pts) + 0.01
    except Exception:
        return default


ROBOT_RADIUS = _footprint_clearance()


def _footprint_half():
    try:
        import yaml
        p = yaml.safe_load((Path(__file__).resolve().parent.parent / "nav2_baseline/config/scout.yaml").read_text())["global_costmap"]["global_costmap"]["ros__parameters"]
        pts = json.loads(p["footprint"]); pad = float(p.get("footprint_padding", 0.0))
        return max(abs(a) for a, _ in pts) + pad, max(abs(b) for _, b in pts) + pad
    except Exception:
        return 0.342, 0.31


FOOTPRINT_HALF = _footprint_half()


def footprint_free(map_id, x, y, yaw):
    """False if the padded footprint at (x, y, yaw) overlaps an obstacle on the map Nav2 plans on - then the planner
    refuses to start (PositionGoalPlanner2D: StartOccupied)."""
    grid = nav_grid(map_id); _, xmin, ymin, res, _ = saved_map(map_id); hl, hw = FOOTPRINT_HALF; R = math.hypot(hl, hw)
    r0, r1 = max(int((y - R - ymin) / res), 0), min(int((y + R - ymin) / res) + 1, grid.shape[0])
    c0, c1 = max(int((x - R - xmin) / res), 0), min(int((x + R - xmin) / res) + 1, grid.shape[1])
    rr, cc = np.nonzero(grid[r0:r1, c0:c1] >= map_speckle.OCCUPIED)
    if not len(rr): return True
    wx = xmin + (cc + c0 + 0.5) * res - x; wy = ymin + (rr + r0 + 0.5) * res - y; c, s = math.cos(yaw), math.sin(yaw)
    return not np.any((np.abs(wx * c + wy * s) <= hl) & (np.abs(-wx * s + wy * c) <= hw))


def free_heading(map_id, x, y, yaw, step_deg=10):
    """Smallest in-place rotation (rad) after which the footprint is clear, or None if no heading is."""
    for k in range(0, 181, step_deg):
        for sgn in ((1,) if k in (0, 180) else (1, -1)):
            d = math.radians(k * sgn)
            if footprint_free(map_id, x, y, yaw + d): return d
    return None   # a place closer than this to a wall cannot be stood on (and left again)


_nav = {}
_kf = {}


def keyframes(map_id):
    """Keyframe poses of the saved map (N x 3: x, y, yaw) - where and which way the camera looked while mapping.
    Relocalization matches the live camera against these views, so facing a recorded heading helps it."""
    if map_id not in _kf:
        entry = json.loads((MAPS / "catalog.json").read_text()).get(map_id)
        db = sqlite3.connect((MAPS / entry["file"]).resolve().as_uri() + "?mode=ro", uri=True)
        ao, bo = db.execute("select opt_ids, opt_poses from Admin").fetchone()
        P = np.frombuffer(zlib.decompress(bytes(bo)[:-12]), "<f4").reshape(-1, 3, 4)
        _kf[map_id] = np.stack([P[:, 0, 3], P[:, 1, 3], np.arctan2(P[:, 1, 0], P[:, 0, 0])], axis=1).astype(float)
    return _kf[map_id]


def recorded_headings(map_id, x, y, yaw, radius=3.0, max_n=2):
    """Distinct directions (rad) the camera looked while mapping near (x, y), best first: clusters of keyframe headings
    (45 deg bins) ranked by how many views and how close they are. Used to aim the camera for relocalization."""
    K = keyframes(map_id); d = np.hypot(K[:, 0] - x, K[:, 1] - y); m = d < radius
    if not m.any(): return []
    near, dn = K[m], d[m]; bins = {}
    for (kx, ky, kyaw), dist in zip(near, dn):
        b = int(((kyaw + np.pi) // (np.pi / 4)) % 8); w = 1.0 / (0.5 + dist)
        acc = bins.setdefault(b, [0.0, 0.0, 0.0]); acc[0] += w; acc[1] += w * np.cos(kyaw); acc[2] += w * np.sin(kyaw)
    ranked = sorted(bins.values(), key=lambda a: -a[0])
    return [float(np.arctan2(a[2], a[1])) for a in ranked[:max_n]]


def recorded_heading(map_id, x, y, yaw, radius=2.0):
    """Heading (rad) of the nearest recorded view within `radius` m, preferring one close to the current heading;
    None if no keyframe is near."""
    K = keyframes(map_id); d = np.hypot(K[:, 0] - x, K[:, 1] - y); near = K[d < radius]
    if not len(near): return None
    dh = np.abs((near[:, 2] - yaw + np.pi) % (2 * np.pi) - np.pi)
    score = np.hypot(near[:, 0] - x, near[:, 1] - y) + 0.5 * dh
    return float(near[int(np.argmin(score)), 2])


def nav_grid(map_id):
    """The saved map as Nav2 sees it: obstacle speckles removed (nav2_baseline/map_filter.py -> /map_nav)."""
    if map_id not in _nav: _nav[map_id] = map_speckle.clean(saved_map(map_id)[0])[0]
    return _nav[map_id]


def standable(map_id):
    """Boolean grid (rows=y) of cells where the robot centre can stand and turn: >= ROBOT_RADIUS from walls on the map Nav2 plans
    on (speckles removed), and the cell itself not occupied on the raw /map (the control center checks goals on it)."""
    if map_id not in _stand:
        raw, xmin, ymin, res, _ = saved_map(map_id); grid = nav_grid(map_id)
        occ = (grid >= map_speckle.OCCUPIED) | (grid < 0)
        r = int(math.ceil(ROBOT_RADIUS / res)); yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        infl = np.zeros_like(occ)
        for dy, dx in zip(*np.nonzero(xx * xx + yy * yy <= r * r)):
            infl |= np.roll(np.roll(occ, dy - r, 0), dx - r, 1)
        _stand[map_id] = ~infl & (raw == 0)
    return _stand[map_id]


def stand_point(map_id, x, y, max_shift=1.0):
    """Nearest standable point to (x, y) within max_shift metres. Returns (sx, sy, shift_m) or None."""
    ok = standable(map_id); _, xmin, ymin, res, _ = saved_map(map_id)
    r0, c0 = int((y - ymin) / res), int((x - xmin) / res); k = int(max_shift / res)
    rs, cs = slice(max(0, r0 - k), r0 + k + 1), slice(max(0, c0 - k), c0 + k + 1)
    rr, cc = np.nonzero(ok[rs, cs])
    if len(rr) == 0: return None
    rr = rr + rs.start; cc = cc + cs.start
    px = xmin + (cc + 0.5) * res; py = ymin + (rr + 0.5) * res; d = np.hypot(px - x, py - y)
    i = int(np.argmin(d))
    if d[i] > max_shift: return None
    return float(px[i]), float(py[i]), float(d[i])


def saved_map(map_id):
    """Occupancy grid of a saved map from its RTAB-Map DB: (grid int8 [rows=y, cols=x], x_min, y_min, resolution)."""
    if map_id in _maps: return _maps[map_id]
    entry = json.loads((MAPS / "catalog.json").read_text()).get(map_id)
    if not entry: return None
    db = sqlite3.connect((MAPS / entry["file"]).resolve().as_uri() + "?mode=ro", uri=True)
    blob, xmin, ymin, res = db.execute("select opt_map, opt_map_x_min, opt_map_y_min, opt_map_resolution from Admin").fetchone()
    if not blob: return None
    rows, cols, typ = np.frombuffer(bytes(blob)[-12:], "<i4")
    grid = np.frombuffer(zlib.decompress(bytes(blob)[:-12]), np.int8).reshape(rows, cols)
    _maps[map_id] = (grid, float(xmin), float(ymin), float(res), entry.get("name"))
    return _maps[map_id]


def render_map(snap, places, map_id, window_m=12.0, px=512):
    """Robot-centred crop of the saved map with pose / last known pose, trail, places, objects, goal and path."""
    m = saved_map(map_id) if map_id else None
    if m is None: return None, "저장 지도를 찾을 수 없습니다."
    grid, xmin, ymin, res, name = m
    nav, op = snap["nav"] or {}, snap["op"] or {}
    lk = snap["last_known"]; cur = snap["frames"][-1]["pose"] if snap["frames"] else None
    localized = bool(snap["frames"] and snap["frames"][-1]["localized"])
    centre = cur if localized else (lk if lk and lk.get("map_id") == map_id else None)
    H, W = grid.shape
    if centre is None:                                   # no pose at all: whole map
        cx, cy = xmin + W * res / 2, ymin + H * res / 2; window_m = max(W, H) * res
    else:
        cx, cy = centre["x"], centre["y"]
    s = px / window_m                                    # pixels per metre
    def to_px(x, y): return ((x - cx) * s + px / 2, px / 2 - (y - cy) * s)
    img = PImage.new("RGB", (px, px), (205, 205, 205)); d = ImageDraw.Draw(img)
    # occupancy: free white, occupied black, unknown grey
    c0 = max(0, int((cx - window_m / 2 - xmin) / res)); c1 = min(W, int((cx + window_m / 2 - xmin) / res) + 1)
    r0 = max(0, int((cy - window_m / 2 - ymin) / res)); r1 = min(H, int((cy + window_m / 2 - ymin) / res) + 1)
    if c1 > c0 and r1 > r0:
        sub = grid[r0:r1, c0:c1]
        rgb = np.full(sub.shape + (3,), 205, np.uint8); rgb[sub == 0] = 255; rgb[sub > 50] = 30
        tile = PImage.fromarray(rgb[::-1]).resize((max(1, round((c1 - c0) * res * s)), max(1, round((r1 - r0) * res * s))), PImage.NEAREST)
        x0, y0 = to_px(xmin + c0 * res, ymin + r1 * res); img.paste(tile, (round(x0), round(y0)))
    for k in range(-int(window_m), int(window_m) + 1):   # 1 m grid
        gx = math.floor(cx) + k; gy = math.floor(cy) + k
        d.line([to_px(gx, cy - window_m), to_px(gx, cy + window_m)], fill=(225, 225, 240))
        d.line([to_px(cx - window_m, gy), to_px(cx + window_m, gy)], fill=(225, 225, 240))
    path = (nav.get("active_path") or {}).get("points") if isinstance(nav.get("active_path"), dict) else nav.get("active_path")
    if isinstance(path, list) and len(path) > 1:
        d.line([to_px(*p[:2]) for p in path if isinstance(p, (list, tuple))], fill=(40, 170, 60), width=3)
    if len(snap["trail"]) > 1:
        d.line([to_px(x, y) for _, x, y in snap["trail"]], fill=(255, 140, 0), width=3)
    f = font(15)
    for pname, p in (places or {}).items():
        x, y = to_px(p["x"], p["y"]); d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(30, 90, 220)); d.text((x + 7, y - 9), pname, fill=(30, 90, 220), font=f)
    objs = list(op.get("mapped_objects") or []) + list((op.get("object_memory") or {}).get("objects") or [])
    for o in objs:
        if isinstance(o, dict) and "x" in o and "y" in o:
            x, y = to_px(o["x"], o["y"]); d.rectangle([x - 4, y - 4, x + 4, y + 4], outline=(200, 0, 160), width=2)
            if o.get("label"): d.text((x + 6, y + 2), str(o["label"]), fill=(200, 0, 160), font=font(13))
    goal = (op.get("mission") or {}).get("original_goal")
    if goal:
        x, y = to_px(goal["x"], goal["y"]); d.line([x - 7, y - 7, x + 7, y + 7], fill=(0, 150, 0), width=3); d.line([x - 7, y + 7, x + 7, y - 7], fill=(0, 150, 0), width=3)
    note = None
    if centre is not None:
        x, y = to_px(centre["x"], centre["y"]); yaw = centre["yaw"]
        tip = (x + 16 * math.cos(yaw), y - 16 * math.sin(yaw))
        l = (x + 9 * math.cos(yaw + 2.5), y - 9 * math.sin(yaw + 2.5)); r = (x + 9 * math.cos(yaw - 2.5), y - 9 * math.sin(yaw - 2.5))
        if localized: d.polygon([tip, l, r], fill=(220, 30, 30))
        else:
            d.polygon([tip, l, r], outline=(220, 30, 30), width=3)
            note = f"위치 추정 안 됨 · 마지막 확인 위치 ({lk.get('at')})"
    else:
        note = "위치 정보 없음 · 지도 전체"
    d.rectangle([0, 0, px, 22], fill=(255, 255, 255)); d.text((6, 3), f"{name or map_id} · {window_m:.0f} m 범위 · 격자 1 m", fill=(0, 0, 0), font=f)
    if note: d.rectangle([0, px - 22, px, px], fill=(255, 240, 200)); d.text((6, px - 19), note, fill=(150, 60, 0), font=f)
    return png(img), note


# ----------------------------------------------------------------------------- robot posture (forward kinematics)
def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle(a, q):
    a = np.asarray(a, float); a = a / (np.linalg.norm(a) or 1); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(q) * K + (1 - math.cos(q)) * K @ K


def forward_kinematics(assembly, joints_deg):
    """Link poses (4x4, PiPER base frame) from the URDF-like joint list; joint_offsets_rad are added to the readings."""
    off = assembly.get("joint_offsets_rad") or [0] * 6
    q = {f"joint{i + 1}": math.radians(v) + off[i] for i, v in enumerate(joints_deg) if v is not None}
    T = {"world": np.eye(4)}; pending = list(assembly["joints"])
    for _ in range(len(pending) + 1):
        for j in list(pending):
            if j["parent"] not in T: continue
            A = np.eye(4); A[:3, :3] = rpy_matrix(*j["rpy"]); A[:3, 3] = j["xyz"]
            if j["type"] == "revolute":
                R = np.eye(4); R[:3, :3] = axis_angle(j["axis"], q.get(j["name"], 0.0)); A = A @ R
            T[j["child"]] = T[j["parent"]] @ A; pending.remove(j)
    return T


def render_robot(assembly, placement, joints_deg, px=(560, 280), ghost=None, target=None, title=None):
    """Side view (x forward, z up) and top view (x forward, y left) of base, arm chain and camera viewing ray.
    ghost: joints drawn in grey (e.g. the current pose under a preview); target: (forward, left, height above floor)."""
    known = joints_deg is not None and all(v is not None for v in joints_deg)
    T = forward_kinematics(assembly, joints_deg if known else [0] * 6) if known else None
    img = PImage.new("RGB", px, (250, 250, 250)); d = ImageDraw.Draw(img); f = font(13)
    w2 = px[0] // 2; s = 260 / 1.3                       # 1.3 m across each panel
    front = placement.get("front_bumper_x_in_piper_frame_m", 0.255); floor = placement.get("floor_z_in_piper_frame_m", -0.24)
    width = placement.get("measured_outer_width_m", 0.56); length = 0.56
    def side(x, z): return (60 + (x + 0.35) * s, px[1] - 40 - (z - floor) * s)
    def top(x, y): return (w2 + 60 + (x + 0.35) * s, px[1] / 2 - y * s)
    d.line([side(-0.4, floor), side(0.9, floor)], fill=(120, 120, 120), width=2)
    d.rectangle([side(front - length, 0.0), side(front, floor + 0.03)], outline=(90, 90, 90), width=2)
    d.rectangle([top(front - length, width / 2), top(front, -width / 2)], outline=(90, 90, 90), width=2)
    d.text((8, 6), "옆 (앞 →, 위 ↑)", fill=(0, 0, 0), font=f); d.text((w2 + 8, 6), "위 (앞 →, 왼쪽 ↑)", fill=(0, 0, 0), font=f)
    d.line([w2, 0, w2, px[1]], fill=(200, 200, 200))
    info = {}
    chain = ["base_link", "link1", "link2", "link3", "link4", "link5", "link6", "flange_link", "grasp_tcp"]
    if title: d.text((8, 22), title, fill=(60, 60, 160), font=f)
    if ghost is not None and all(v is not None for v in ghost):
        G = forward_kinematics(assembly, ghost); gp = [G[n][:3, 3] for n in chain if n in G]
        d.line([side(p[0], p[2]) for p in gp], fill=(185, 185, 185), width=4); d.line([top(p[0], p[1]) for p in gp], fill=(185, 185, 185), width=4)
    if target is not None:
        tx, ty, tz = target[0], target[1], target[2] + floor
        for cx, cy in (side(tx, tz), top(tx, ty)):
            d.line([cx - 7, cy - 7, cx + 7, cy + 7], fill=(220, 0, 0), width=3); d.line([cx - 7, cy + 7, cx + 7, cy - 7], fill=(220, 0, 0), width=3)
    if T is None:
        d.text((60, 40), "팔 관절 상태 미수신", fill=(180, 0, 0), font=font(16)); return png(img), info
    pts = [T[n][:3, 3] for n in chain if n in T]
    d.line([side(p[0], p[2]) for p in pts], fill=(30, 90, 220), width=4); d.line([top(p[0], p[1]) for p in pts], fill=(30, 90, 220), width=4)
    for p in pts: d.ellipse([*(np.array(side(p[0], p[2])) - 3), *(np.array(side(p[0], p[2])) + 3)], fill=(30, 90, 220))
    tcp = T.get("grasp_tcp", T["flange_link"])[:3, 3]
    if "flange_link" in T and assembly.get("T_flange_color_optical"):
        C = T["flange_link"] @ np.array(assembly["T_flange_color_optical"]); o = C[:3, 3]; z = C[:3, 2]; e = o + 0.5 * z
        d.line([side(o[0], o[2]), side(e[0], e[2])], fill=(220, 120, 0), width=3); d.line([top(o[0], o[1]), top(e[0], e[1])], fill=(220, 120, 0), width=3)
        pitch = math.degrees(math.asin(max(-1, min(1, z[2])))); yaw = math.degrees(math.atan2(z[1], z[0]))
        hit = o + z * ((floor - o[2]) / z[2]) if z[2] < -0.05 else None
        info["camera"] = dict(height_above_floor_m=round(float(o[2] - floor), 2), pitch_deg=round(pitch, 1), yaw_deg=round(yaw, 1),
                              looks_at_floor_m_ahead=round(float(hit[0]), 2) if hit is not None else None)
    info["tcp_m"] = dict(x=round(float(tcp[0]), 3), y=round(float(tcp[1]), 3), z_above_floor=round(float(tcp[2] - floor), 3))
    info["tcp_ahead_of_front_bumper_m"] = round(float(tcp[0] - front), 3)
    d.text((8, px[1] - 20), f"손끝 높이 {tcp[2] - floor:.2f} m · 앞범퍼 대비 {tcp[0] - front:+.2f} m", fill=(0, 0, 0), font=f)
    return png(img), info


# ----------------------------------------------------------------------------- device status
def device_status(snap):
    nav, op, st = snap["nav"] or {}, snap["op"] or {}, snap["st"] or {}
    con = op.get("connections") or {}; sf = con.get("scout_feedback") or {}; arm = st.get("arm") or {}
    safety = op.get("safety") or {}; mem = op.get("memory") or {}; gpu = op.get("gpu_cap") or {}
    ctrl = (nav.get("control") or {}).get("session") or {}
    return dict(
        dashboard=dict(setup_only=st.get("setup_only"), stop_lock=op.get("stopped"), control_armed=(st.get("control") or {}).get("armed"),
                       control_reason=(st.get("control") or {}).get("reason")),
        scout=dict(selected=(con.get("selected") or {}).get("scout"), feedback_fresh=sf.get("fresh"), error=sf.get("error"),
                   status=sf.get("status"), base_stopped=op.get("base_stopped"),
                   moving=(st.get("base_feedback") or {}).get("moving"), other_control=(st.get("base_feedback") or {}).get("other_control")),
        piper=dict(selected=(con.get("selected") or {}).get("piper"), connected=arm.get("connected"), drivers_ready=arm.get("drivers_ready"),
                   stationary=arm.get("stationary"), error=arm.get("error"), status=arm.get("status"), gripper=arm.get("gripper"),
                   joints_deg=arm.get("joints_deg")),
        camera=dict(selected=(con.get("selected") or {}).get("camera"), usb_present=con.get("camera_usb_present"),
                    color_age_s=(st.get("age") or {}).get("color"), frames=(st.get("frames") or {}).get("color")),
        detection=dict(available=op.get("detect_available"), enabled=op.get("detect_enabled"), fresh=op.get("detect_fresh"),
                       targets=(op.get("detection_targets") or {}).get("classes") if isinstance(op.get("detection_targets"), dict) else None),
        localization=dict(localized=nav.get("localized"), backend=nav.get("localization_backend"), map_id=ctrl.get("map_id"),
                          last_map_match_age_s=nav.get("last_map_match_age_s"), nav_ready=bool(nav.get("ready") and nav.get("drive_ready")),
                          reason=nav.get("reason")),
        safety=dict(reason=safety.get("reason"), recent=[e.get("message") for e in (safety.get("events") or [])[-3:]]),
        system=dict(**(st.get("system") or {}), memory_used_percent=mem.get("used_percent"),
                    gpu_cap=gpu.get("preset"), gpu_max_mhz=gpu.get("max_mhz")),
        observer=dict(updated_s_ago=round(time.time() - snap["updated"], 1) if snap["updated"] else None, error=snap["error"]))
