"""Virtual robot for testing the brain without hardware.

Serves the subset of the control center HTTP API that brain/skill_server.py uses, backed by a 2D simulation on a
saved RTAB-Map map: A* path planning on the inflated occupancy grid, a diff-drive following the path, spin and
drive-straight behaviours that stop at walls (drive gate stand-in), virtual trash objects seen when detection is on,
and a "camera" that returns the real recorded keyframe image nearest to the virtual pose. The arm is reported as
connected and resting at the saved default pose. Static robot model data is copied once from the real control
center (read-only). Nothing here talks to hardware.

usage: python virtual_robot.py [--port 8090] [--map MAP_ID] [--start NODE_ID]
"""
import argparse, heapq, json, math, random, sqlite3, struct, threading, time, urllib.request, http.cookiejar, zlib
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "nav2_baseline"))
import map_speckle   # same speckle removal as nav2_baseline/map_filter.py

ROOT = Path(__file__).resolve().parents[1]
NAV = ROOT.parent
MAPS = NAV / "slam_stack/maps"
def _footprint():
    """Half length / half width of the padded Nav2 footprint (nav2_baseline/config/scout.yaml)."""
    try:
        import yaml
        p = yaml.safe_load((Path(__file__).resolve().parents[2] / "nav2_baseline/config/scout.yaml").read_text())["global_costmap"]["global_costmap"]["ros__parameters"]
        pts = json.loads(p["footprint"]); pad = float(p.get("footprint_padding", 0.0))
        return max(abs(a) for a, _ in pts) + pad, max(abs(b) for _, b in pts) + pad
    except Exception:
        return 0.342, 0.31


FOOTPRINT = _footprint()

# Localization / odometry error model. The robot has a TRUE pose (physics, walls, camera, object sightings) and an
# ESTIMATED pose (what the control center reports and what navigation steers by). Odometry (wheel + visual) carries a
# per-run scale error, a heading drift and step noise; visual odometry sometimes loses tracking (mostly in fast turns)
# and drift grows while it is lost. Relocalization corrects the estimate only when the camera really sees a recorded
# keyframe view (near the mapping trajectory, similar heading) - and rarely picks a look-alike place along the corridor.
# Like drive_gate.py, 30 s of motion without a saved-map match stops the robot until it relocalizes.
NOISE = {
    "off": None,
    "realistic": dict(lin_scale=.015, yaw_scale=.015, yaw_bias=.003, lin_noise=.01, yaw_noise=.01, vo_loss_turn=.03, vo_loss_drive=.004,
                      vo_lost_mult=3., vo_lost_s=(2., 6.), p_match_moving=.5, p_match_still=.85, match_r=1.5, match_deg=35.,
                      res_xy=.03, res_deg=.8, p_alias=.005, alias_m=(1.0, 2.5)),
    "harsh": dict(lin_scale=.03, yaw_scale=.04, yaw_bias=.008, lin_noise=.03, yaw_noise=.03, vo_loss_turn=.10, vo_loss_drive=.02,
                  vo_lost_mult=4., vo_lost_s=(3., 10.), p_match_moving=.2, p_match_still=.5, match_r=1.0, match_deg=25.,
                  res_xy=.06, res_deg=2., p_alias=.03, alias_m=(1.0, 2.5)),
}
UNMATCHED_LIMIT_S = 30.0     # drive_gate.py: unmatched_motion_s >= 30 -> 'saved-map localization not confirmed'
DEAD_RECKONING_MAX_S = 300.0 # drive_gate.py: after an earlier match keep driving on odometry until this much unmatched motion
RECOVERY_MAX_M, RECOVERY_MAX_S = 0.0, 0.0   # drive_gate.py: spins/drives allowed while lost; optional budget per loss (0 = none)
PROGRESS_M, PROGRESS_RAD, PROGRESS_S = 0.1, 0.15, 15.0   # mirrors nav2 PoseProgressChecker in nav2_baseline/config/scout.yaml
RADIUS = 0.32                 # robot half-width + margin for inflation
# speeds: "real" = the robot's limits (controller desired_linear_vel 0.1 m/s and rotate-to-heading 0.2 rad/s, both times
# the speed multiplier; behavior_server spin max 0.2 rad/s, DriveOnHeading 0.1 m/s); "fast" = 2-3x for quick regression
SPEEDS = {"real": dict(lin=0.1, ang=0.2, spin=0.2), "fast": dict(lin=0.2, ang=0.6, spin=0.6)}
LIN, ANG, SPIN = SPEEDS["real"]["lin"], SPEEDS["real"]["ang"], SPEEDS["real"]["spin"]   # set by --speeds
DT = 0.05


def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi


class World:
    def __init__(self, map_id):
        entry = json.loads((MAPS / "catalog.json").read_text())[map_id]
        self.map_id, self.map_name = map_id, entry.get("name")
        db = sqlite3.connect((MAPS / entry["file"]).resolve().as_uri() + "?mode=ro", uri=True)
        blob, self.xmin, self.ymin, self.res = db.execute("select opt_map, opt_map_x_min, opt_map_y_min, opt_map_resolution from Admin").fetchone()
        rows, cols, _ = np.frombuffer(bytes(blob)[-12:], "<i4")
        self.grid = np.frombuffer(zlib.decompress(bytes(blob)[:-12]), np.int8).reshape(rows, cols)
        self.nav = map_speckle.clean(self.grid)[0]                # what Nav2 plans on (/map_nav, speckles removed)
        occ = (self.nav >= map_speckle.OCCUPIED) | (self.nav < 0) # occupied or unknown is not drivable
        r = int(math.ceil(RADIUS / self.res)); yy, xx = np.mgrid[-r:r + 1, -r:r + 1]; disk = (xx * xx + yy * yy) <= r * r
        infl = np.zeros_like(occ)
        for dy, dx in zip(*np.nonzero(disk)):
            infl |= np.roll(np.roll(occ, dy - r, 0), dx - r, 1)
        self.blocked = infl
        H, W = infl.shape; f = 2; self.f = f
        self.coarse = infl[:H // f * f, :W // f * f].reshape(H // f, f, W // f, f).any(axis=(1, 3))
        ao, bo = db.execute("select opt_ids, opt_poses from Admin").fetchone()
        ids = np.frombuffer(zlib.decompress(bytes(ao)[:-12]), "<i4"); P = np.frombuffer(zlib.decompress(bytes(bo)[:-12]), "<f4").reshape(-1, 3, 4)
        self.nodes = {int(i): (float(p[0, 3]), float(p[1, 3]), math.atan2(float(p[1, 0]), float(p[0, 0]))) for i, p in zip(ids, P)}
        self.db_path = (MAPS / entry["file"]).resolve()

    def cell(self, x, y): return int((y - self.ymin) / self.res), int((x - self.xmin) / self.res)
    def world(self, r, c): return self.xmin + (c + 0.5) * self.res, self.ymin + (r + 0.5) * self.res

    def free(self, x, y):
        r, c = self.cell(x, y)
        return 0 <= r < self.blocked.shape[0] and 0 <= c < self.blocked.shape[1] and not self.blocked[r, c]

    def footprint_hits(self, x, y, yaw):
        """Nav2 PositionGoalPlanner2D refuses to start (StartOccupied) when the padded footprint at the current heading
        overlaps an obstacle; check the same rectangle on the map Nav2 plans on."""
        hl, hw = FOOTPRINT; c, s = math.cos(yaw), math.sin(yaw); R = math.hypot(hl, hw)
        r0, c0 = self.cell(x - R, y - R); r1, c1 = self.cell(x + R, y + R)
        for r in range(max(r0, 0), min(r1 + 1, self.nav.shape[0])):
            for cc in range(max(c0, 0), min(c1 + 1, self.nav.shape[1])):
                if self.nav[r, cc] < map_speckle.OCCUPIED: continue
                wx, wy = self.world(r, cc); dx, dy = wx - x, wy - y
                if abs(dx * c + dy * s) <= hl and abs(-dx * s + dy * c) <= hw: return True
        return False

    def plan(self, start, goal, yaw=None):
        """8-connected A* on the inflated grid at 0.1 m; returns waypoints (world) or raises."""
        if yaw is not None and self.footprint_hits(start[0], start[1], yaw):
            raise ValueError("시작 위치에서 차체가 장애물에 닿아 Nav2가 경로를 만들 수 없습니다 (StartOccupied, 가상).")
        r, c = self.cell(*goal)          # the control center checks goals on the raw /map (nav_view.py), then Nav2 plans
        if not (0 <= r < self.grid.shape[0] and 0 <= c < self.grid.shape[1]) or self.grid[r, c] < 0 or self.grid[r, c] >= map_speckle.OCCUPIED or not self.free(*goal):
            raise ValueError("미관측 영역 또는 장애물에는 목표를 지정할 수 없습니다.")
        f = self.f; grid = self.coarse; res = self.res * f
        s = tuple(v // f for v in self.cell(*start)); g = tuple(v // f for v in self.cell(*goal))
        H, W = grid.shape
        if not (0 <= s[0] < H and 0 <= s[1] < W): raise ValueError("현재 위치가 지도 밖입니다.")
        start_blocked = not self.free(*start)           # judge the start by the robot's own fine cell, not the coarse one
        if grid[g] or grid[s]: grid = grid.copy(); grid[g] = False; grid[s] = False
        dist = {s: 0.0}; prev = {}; pq = [(0.0, s)]; steps = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        while pq:
            _, u = heapq.heappop(pq)
            if u == g: break
            for dr, dc in steps:
                v = (u[0] + dr, u[1] + dc)
                if not (0 <= v[0] < H and 0 <= v[1] < W) or (grid[v] and not (start_blocked and dist[u] < 0.5 / res)): continue
                nd = dist[u] + math.hypot(dr, dc)
                if nd < dist.get(v, 1e18):
                    dist[v] = nd; prev[v] = u; heapq.heappush(pq, (nd + math.hypot(v[0] - g[0], v[1] - g[1]), v))
        if g not in dist: raise ValueError("Nav2가 경로를 찾지 못했습니다 (가상).")
        path = [g]
        while path[-1] != s: path.append(prev[path[-1]])
        to_w = lambda rc: (self.xmin + (rc[1] + 0.5) * res, self.ymin + (rc[0] + 0.5) * res)
        return [to_w(p) for p in path[::-1]][1:] + [tuple(goal)]     # dense; the follower shortcuts from where it really is

    def clear(self, a, b):
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.025))
        return all(self.free(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(1, n + 1))

    def nearest_frame(self, x, y, yaw):
        # strict match first; where the mapping run never looked this way, fall back to the closest view so the brain
        # gets an approximate picture instead of a false "camera down" (the real robot always has a live camera)
        best = None
        for dmax, amax in ((2.5, 70), (5.0, 120), (1e9, 180)):
            for i, (nx, ny, nyaw) in self.nodes.items():
                d = math.hypot(nx - x, ny - y); a = abs(wrap(nyaw - yaw))
                if d > dmax or a > math.radians(amax): continue
                score = d + 0.8 * a
                if best is None or score < best[0]: best = (score, i, d, a)
            if best: break
        if best is None: return None, None
        with sqlite3.connect(self.db_path.as_uri() + "?mode=ro", uri=True) as db:
            img = db.execute("select image from Data where id=?", (best[1],)).fetchone()[0]
        return bytes(img), dict(node=best[1], dist_m=round(best[2], 2), angle_deg=round(math.degrees(best[3]), 1))


class Robot:
    def __init__(self, world, start, objects, static, noise="off", seed=None):
        self.w = world; self.x, self.y, self.yaw = start; self.lock = threading.RLock()
        self.static = static; self.objects = objects; self.done_objects = set()
        self.stopped = False; self.detect = False
        self.mission = dict(active=False, phase="idle", mode="idle", message="지도에서 목적지를 선택해 시작하세요.", original_goal=None, camera="drive")
        self.path = []; self.goal = None; self.auto = False; self.speed = 1.0; self.hold_until = 0.0; self.target = None
        self.behavior = dict(state="idle"); self.bgoal = None; self.execution = dict(state="idle")
        self.block_next = []; self.refuse_next = []      # test hooks: real control-center start failures (2026-11-22 run)
        self.moving = False; self.events = []; self.progress = (self.x, self.y, self.yaw, time.time())
        self.tx, self.ty, self.tyaw = self.x, self.y, self.yaw          # true pose (x, y, yaw above = estimate)
        self.set_noise(noise, seed)
        threading.Thread(target=self.loop, daemon=True).start()

    # ---- localization / odometry error model
    def set_noise(self, profile="off", seed=None):
        if profile not in NOISE: raise ValueError(f"noise profile must be one of {list(NOISE)}")
        self.noise_name = profile; self.nz = NOISE[profile]; self.rng = random.Random(seed)
        nz = self.nz or {}
        g = lambda k: self.rng.gauss(0, nz.get(k, 0.0)) if nz else 0.0
        self.k_lin, self.k_yaw, self.bias = g("lin_scale"), g("yaw_scale"), g("yaw_bias")
        self.vo_ok = True; self.vo_until = 0.0; self.unmatched = 0.0; self.last_match = time.time(); self.next_match = 0.0
        self.matches = 0; self.aliases = 0; self.vo_losses = 0; self.lost_events = 0
        self.moving_recent = False; self.turn_rate = 0.0; self.moved = False; self.was_lost = False
        self.recovery_m = 0.0; self.recovery_s = 0.0; self.recovery_limit_m = RECOVERY_MAX_M; self.recovery_limit_s = RECOVERY_MAX_S
        if not self.nz: self.x, self.y, self.yaw = self.tx, self.ty, self.tyaw

    def localized(self): return self.unmatched < DEAD_RECKONING_MAX_S     # 30 s rule + dead reckoning, like drive_gate
    def dead_reckoning(self): return UNMATCHED_LIMIT_S <= self.unmatched < DEAD_RECKONING_MAX_S
    def recovery_ok(self):
        """drive_gate recovery moves: lost, no mission, budget left (a map match resets it)."""
        return (not self.localized() and not self.mission["active"]
                and (self.recovery_limit_m <= 0 or self.recovery_m < self.recovery_limit_m)
                and (self.recovery_limit_s <= 0 or self.recovery_s < self.recovery_limit_s))

    def apply(self, dx, dy, dyaw):
        """Move by (dx, dy, dyaw) in the ESTIMATED frame (what odometry reports); the true pose moves by the same body
        motion with odometry error. Returns False (nothing moves) if the true footprint centre would enter a wall."""
        f = dx * math.cos(self.yaw) + dy * math.sin(self.yaw); l = -dx * math.sin(self.yaw) + dy * math.cos(self.yaw)
        nz = self.nz
        if nz:
            m = nz["vo_lost_mult"] if not self.vo_ok else 1.0; dist = math.hypot(f, l)
            dth = dyaw * (1 + self.k_yaw) + (self.bias * m * DT if (dist > 0 or dyaw) else 0.0) + self.rng.gauss(0, nz["yaw_noise"] * m * math.sqrt(abs(dyaw) + 0.2 * dist + 1e-12))
            sc = 1 + self.k_lin; nf = f * sc + self.rng.gauss(0, nz["lin_noise"] * m * math.sqrt(dist + 1e-12)); nl = l * sc
        else:
            dth, nf, nl = dyaw, f, l
        ty = self.tyaw + dth / 2
        ntx = self.tx + nf * math.cos(ty) - nl * math.sin(ty); nty = self.ty + nf * math.sin(ty) + nl * math.cos(ty)
        # Nav2 (RPP collision checking, behaviour simulate-ahead) checks the whole footprint on the live local costmap:
        # under noise, never move or turn the TRUE footprint into a wall (moving out of an overlap is always allowed)
        hit_now = nz and self.w.footprint_hits(self.tx, self.ty, self.tyaw)
        fp_ok = lambda x_, y_, a_: (not nz) or hit_now or not self.w.footprint_hits(x_, y_, a_)
        if not (nf or nl) and not fp_ok(self.tx, self.ty, self.tyaw + dth): return False
        if (nf or nl) and ((not self.w.free(ntx, nty) and self.w.free(self.tx, self.ty)) or not fp_ok(ntx, nty, self.tyaw + dth)):
            if not nz: return False                                 # really blocked (noise off: identical to before)
            # Nav2's local costmap sees the real wall in live depth and steers around it although the estimate is off:
            # try the same step turned up to +-60 deg away from the wall (odometry measures the detour too)
            for off in (0.4, -0.4, 0.8, -0.8, 1.05, -1.05):
                c, s_ = math.cos(off), math.sin(off); f2, l2 = nf * c - nl * s_, nf * s_ + nl * c
                ax = self.tx + f2 * math.cos(ty) - l2 * math.sin(ty); ay = self.ty + f2 * math.sin(ty) + l2 * math.cos(ty)
                if self.w.free(ax, ay) and fp_ok(ax, ay, self.tyaw + dth):
                    ntx, nty = ax, ay; ef, el = f * c - l * s_, f * s_ + l * c
                    dx, dy = ef * math.cos(self.yaw) - el * math.sin(self.yaw), ef * math.sin(self.yaw) + el * math.cos(self.yaw)
                    break
            else:
                return False
        self.x += dx; self.y += dy; self.yaw = wrap(self.yaw + dyaw)
        self.tx, self.ty, self.tyaw = ntx, nty, wrap(self.tyaw + dth)
        if dx or dy or dyaw: self.moved = True
        return True

    def localize_tick(self, now):
        """1 Hz: visual odometry loss/recovery, saved-map matching, the 30 s unmatched-motion rule."""
        nz = self.nz
        if not nz:
            self.last_match = now; self.unmatched = 0.0; return
        turning = abs(getattr(self, "turn_rate", 0.0)) > 0.3
        if self.vo_ok and self.rng.random() < (nz["vo_loss_turn"] if turning else nz["vo_loss_drive"] if self.moving_recent else 0.0):
            self.vo_ok = False; self.vo_until = now + self.rng.uniform(*nz["vo_lost_s"]); self.vo_losses += 1
        elif not self.vo_ok and now > self.vo_until and not turning: self.vo_ok = True
        if not self.vo_ok or now < getattr(self, "no_match_until", 0): return
        seen = [n for n in self.w.nodes.values() if math.hypot(n[0] - self.tx, n[1] - self.ty) < nz["match_r"] and abs(wrap(n[2] - self.tyaw)) < math.radians(nz["match_deg"])]
        if seen and self.rng.random() < (nz["p_match_moving"] if self.moving_recent else nz["p_match_still"]):
            if self.rng.random() < nz["p_alias"]:          # corridor look-alike: wrong place along the heading
                sh = self.rng.choice([-1, 1]) * self.rng.uniform(*nz["alias_m"])
                self.x, self.y, self.yaw = self.tx + sh * math.cos(self.tyaw), self.ty + sh * math.sin(self.tyaw), self.tyaw; self.aliases += 1
            else:
                self.x = self.tx + self.rng.gauss(0, nz["res_xy"]); self.y = self.ty + self.rng.gauss(0, nz["res_xy"])
                self.yaw = wrap(self.tyaw + math.radians(self.rng.gauss(0, nz["res_deg"])))
            self.last_match = now; self.unmatched = 0.0; self.matches += 1; self.recovery_m = self.recovery_s = 0.0
            if self.path and self.goal is not None and self.mission["active"]:    # Nav2 replans from the corrected pose
                try: self.path = self.w.plan((self.x, self.y), self.path[-1])
                except ValueError: pass

    def noise_status(self):
        return dict(profile=self.noise_name, visual_odom_ok=self.vo_ok, unmatched_motion_s=round(self.unmatched, 1),
                    last_map_match_age_s=round(time.time() - self.last_match, 1), matches=self.matches, aliases=self.aliases,
                    vo_losses=self.vo_losses, lost_events=self.lost_events, k_lin=round(self.k_lin, 4), k_yaw=round(self.k_yaw, 4),
                    yaw_bias_deg_s=round(math.degrees(self.bias), 3),
                    error_m=round(math.hypot(self.x - self.tx, self.y - self.ty), 3), error_deg=round(math.degrees(wrap(self.yaw - self.tyaw)), 2))

    # ---- simulation
    def follow(self, v):
        """Pure-pursuit style follower on the dense path: drop points already passed, aim at the farthest of the next
        waypoints that is in clear line of sight from the actual pose (re-picked 4x/s, so small drift never strands it)."""
        path = self.path; self.tick = getattr(self, "tick", 0) + 1
        if self.tick % 5 == 1 or not hasattr(self, "aim"):
            n = min(len(path), 60); i = min(range(n), key=lambda j: math.hypot(path[j][0] - self.x, path[j][1] - self.y))
            del path[:i]
            self.aim = next((k for k in range(min(len(path) - 1, 60), 0, -1) if self.w.clear((self.x, self.y), path[k])), 0)
        aim = min(self.aim, len(path) - 1)
        if self.step_towards(*path[aim], v) < 0.08: del path[:aim + 1]; self.aim = 0

    def step_towards(self, tx, ty, v):
        d = math.hypot(tx - self.x, ty - self.y); head = math.atan2(ty - self.y, tx - self.x); e = wrap(head - self.yaw)
        ang = ANG * getattr(self, "speed", 1.0)
        if abs(e) > 0.35: self.apply(0, 0, math.copysign(min(abs(e), ang * DT), e)); return d
        self.apply(0, 0, max(-ang * DT, min(ang * DT, e)))
        step = min(d, v * DT); nx, ny = self.x + step * math.cos(self.yaw), self.y + step * math.sin(self.yaw)
        near_goal = self.goal is not None and math.hypot(self.goal["x"] - self.x, self.goal["y"] - self.y) < 0.3
        if (self.w.free(nx, ny) or not self.w.free(self.x, self.y) or near_goal) and self.apply(nx - self.x, ny - self.y, 0): pass
        elif self.w.free(nx, self.y) and self.apply(nx - self.x, 0, 0): pass   # diagonal step clips an inflated corner: slide
        elif self.w.free(self.x, ny) and self.apply(0, ny - self.y, 0): pass
        else:                                                    # off the line in a narrow gap: replan from here (nav2 replans ~1 Hz)
            self.stuck = getattr(self, "stuck", 0) + 1
            if self.stuck % 5 == 0 and getattr(self, "path", None):
                try: self.path[:] = self.w.plan((self.x, self.y), self.path[-1])
                except ValueError: pass
            return d
        self.stuck = 0
        return d - step

    def visible(self):
        """Objects the camera sees (true pose), with map positions as the robot would map them (through its estimate)."""
        out = []; c, s = math.cos(self.yaw - self.tyaw), math.sin(self.yaw - self.tyaw)
        for o in self.objects:
            dx, dy = o["x"] - self.tx, o["y"] - self.ty; d = math.hypot(dx, dy); a = abs(wrap(math.atan2(dy, dx) - self.tyaw))
            if d < 3.5 and a < math.radians(35):
                out.append(dict(o, x=round(self.x + c * dx - s * dy, 2), y=round(self.y + s * dx + c * dy, 2), distance_m=round(d, 2)))
        return out

    def loop(self):
        while True:
            time.sleep(DT)
            with self.lock:
                now = time.time(); y0 = self.yaw; self.moved = False
                if now >= self.next_match: self.next_match = now + 1.0; self.localize_tick(now)
                self.step_once()
                self.turn_rate = wrap(self.yaw - y0) / DT
                if self.moved: self.unmatched += DT if self.nz else 0.0
                self.moving_recent = self.moved or (getattr(self, "moving_recent", False) and now - getattr(self, "moved_at", 0) < 1.0)
                if self.moved: self.moved_at = now
                if self.moved and not self.localized() and not getattr(self, "was_lost", False):
                    self.was_lost = True; self.lost_events += 1
                    why = f"저장 지도 위치 확인 안 됨: {DEAD_RECKONING_MAX_S:.0f}초 넘게 지도와 일치하지 않아 멈췄습니다 (가상 drive_gate)"
                    if self.mission["active"]:
                        self.finish("Nav2가 취소·실패 결과를 반환했지만 상세 사유가 비어 있습니다. 아래 최근 실행 로그를 확인하세요.", phase="blocked",
                                    error="저장 지도에서 위치를 확인할 수 없어 정지했습니다.", stop_reason="saved-map localization not confirmed")
                    if self.behavior["state"] == "running" and not self.recovery_ok(): self.behavior = dict(state="aborted", error=why)
                if self.localized(): self.was_lost = False

    def step_once(self):
        """One control tick of the mission (called by loop() under the lock)."""
        self.moving = False
        if self.stopped:
            if self.mission["active"]: self.finish("전체 정지로 미션 종료")
            if self.behavior["state"] == "running": self.behavior = dict(state="canceled")
            return
        if self.behavior["state"] == "running": self.run_behavior(); return
        if not self.mission["active"]: return
        now = time.time(); m = self.mission
        if m["phase"] == "planning_point":
            if self.block_next:                          # accepted, then refused at execute (readiness / preview expiry)
                self.finish(self.block_next.pop(0), phase="blocked"); return
            m.update(phase="driving_point", message="목적지로 이동 중입니다."); self.execution = dict(state="running"); return
        if m["phase"] == "handoff_ready":
            return            # like the real control center: waits (no timeout) for the grasp team or mission-resume
        if self.auto and self.detect and m["phase"] == "driving_point":
            seen = [o for o in self.visible() if o["id"] not in self.done_objects]
            if seen:
                o = min(seen, key=lambda o: o["distance_m"]); self.target = o
                ang = math.atan2(o["y"] - self.y, o["x"] - self.x); sx = o["x"] - 0.55 * math.cos(ang); sy = o["y"] - 0.55 * math.sin(ang)
                try: self.path = self.w.plan((self.x, self.y), (sx, sy))
                except ValueError: self.path = [(self.x, self.y)]
                m.update(phase="approaching_object", message=f"{o['label']} 확정 · 접근 위치로 이동합니다.", target=o["label"]); return
        if self.path:
            self.moving = True; self.follow(LIN * self.speed)
            px, py, pyaw, pt = self.progress
            if math.hypot(self.x - px, self.y - py) > PROGRESS_M or abs(wrap(self.yaw - pyaw)) > PROGRESS_RAD:
                self.progress = (self.x, self.y, self.yaw, now)
            elif now - pt > PROGRESS_S:
                self.finish(f"{PROGRESS_S:.0f}초 동안 진행이 없어 주행 실패 (가상 progress checker)", phase="failed")
            return
        if m["phase"] == "approaching_object":
            m.update(phase="handoff_ready", message=f"{self.target['label']} 앞 도착 · 파지 팀 연결을 기다립니다 (가상)", camera="look_down"); return
        self.finish("목적지 도착 · 미션 종료", phase="point_reached")

    def run_behavior(self):
        b = self.bgoal
        if not self.localized():                          # recovery move: budget counted like drive_gate (moving time, distance)
            if not self.recovery_ok():
                self.behavior = dict(state="aborted", error="복구 동작 한도 초과 · saved-map localization not confirmed (가상 drive_gate)"); return
            self.recovery_s += DT; self.recovery_m += 0.1 * DT if b["kind"] == "drive" else 0.0
        if b["kind"] == "spin":
            rem = wrap(b["target"] - self.yaw) if b.get("abs") else b["left"]
            stepa = math.copysign(min(abs(rem), SPIN * DT), rem); self.apply(0, 0, stepa); b["left"] = rem - stepa; self.moving = True
            if abs(b["left"]) < 1e-3: self.behavior = dict(state="succeeded")
        else:
            step = min(b["left"], 0.1 * DT); nx, ny = self.x + step * math.cos(self.yaw), self.y + step * math.sin(self.yaw)
            ahead = (self.tx + (step + 0.25) * math.cos(self.tyaw), self.ty + (step + 0.25) * math.sin(self.tyaw))   # depth sees the real wall
            if not self.w.free(*ahead) or not self.apply(nx - self.x, ny - self.y, 0): self.behavior = dict(state="aborted", error="앞에 장애물 (가상 주행 게이트)"); return
            b["left"] -= step; self.moving = True
            if b["left"] < 1e-3: self.behavior = dict(state="succeeded")

    def finish(self, msg, phase="idle", error=None, stop_reason=None):
        self.mission.update(active=False, phase=phase, message=msg, camera="drive"); self.path = []
        # like the real stack: after a safety stop the execution is still being torn down for a moment
        self.execution = (dict(state="canceled", completed_at=time.time(), error=error, stop_reason=stop_reason, error_source="safety",
                               settle_until=time.time() + 1.0) if error else dict(state="idle"))

    # ---- API
    def mission_start(self, d):
        with self.lock:
            if self.stopped: raise ValueError("전체 정지 잠금을 먼저 해제하세요.")
            if self.mission["active"]: raise ValueError("현재 미션을 먼저 종료하세요.")
            if self.behavior["state"] == "running": raise ValueError("다른 동작이 진행 중입니다.")
            if self.execution.get("settle_until", 0) > time.time(): raise ValueError("다른 주행 작업이 진행 중입니다.")
            if self.refuse_next: raise ValueError(self.refuse_next.pop(0))
            if not self.localized(): raise ValueError("저장 지도 위치가 확인되지 않아 주행할 수 없습니다 (saved-map localization not confirmed).")
            auto = d.get("auto_switch", True)
            if auto and not self.detect: raise ValueError("물체 발견 시 전환하려면 탐지를 먼저 켜 주세요.")
            goal = {k: float(d[k]) for k in ("x", "y", "yaw")}
            self.path = self.w.plan((self.x, self.y), (goal["x"], goal["y"]), self.yaw)
            self.goal, self.auto, self.speed = goal, auto, float(d.get("speed_multiplier", 1))
            self.progress = (self.x, self.y, self.yaw, time.time()); self.done_objects = set()   # like missions/point_navigation.py: ignored = []
            self.mission.update(active=True, phase="planning_point", mode="point", message="목적지까지 경로를 계산하고 있습니다.", original_goal=goal)
            return self.op_state()

    def behavior_start(self, d):
        with self.lock:
            if self.stopped: raise ValueError("전체 정지 잠금")
            if self.mission["active"] or self.behavior["state"] == "running": raise ValueError("다른 주행이 진행 중입니다.")
            if not self.localized() and not self.recovery_ok():
                raise ValueError("저장 지도 위치가 확인되지 않아 주행할 수 없습니다 (saved-map localization not confirmed).")
            if d["kind"] == "spin": self.bgoal = dict(kind="spin", left=float(d["value"]))
            else: self.bgoal = dict(kind="drive", left=float(d["value"]))
            self.behavior = dict(state="running", kind=d["kind"], value=float(d["value"])); return dict(self.behavior)

    def nav_state(self):
        with self.lock:
            pose = dict(x=self.x, y=self.y, yaw=self.yaw, age_s=0.0); loc = self.localized()
            return dict(localized=loc, pose=pose, raw_pose=pose, ready=loc, drive_ready=loc,
                        reason="" if loc else "saved-map localization not confirmed",
                        control=dict(session=dict(map_id=self.w.map_id, localization_backend="virtual")),
                        localization_backend="virtual", last_map_match_age_s=round(time.time() - self.last_match, 1), execution=dict(self.execution),
                        physical_drive_enabled=True,
                        drive=dict(dead_reckoning=self.dead_reckoning(), unmatched_motion_s=round(self.unmatched, 1),
                                   recovery_move_ready=self.recovery_ok() and self.behavior["state"] != "running",
                                   recovery_distance_m=round(self.recovery_m, 2), recovery_motion_s=round(self.recovery_s, 1)),
                        behavior=dict(self.behavior), active_path=[[self.x, self.y]] + [list(p) for p in self.path])

    def mission_resume(self):
        """Skip the confirmed object and continue to the original goal (control_center/missions/point_navigation.py)."""
        with self.lock:
            if not (self.mission["active"] and self.mission["phase"] in ("handoff_ready", "object_review", "object_lost")):
                raise ValueError("계속할 목적지 이동이 없습니다.")
            if self.target: self.done_objects.add(self.target["id"]); self.target = None
            self.path = self.w.plan((self.x, self.y), (self.goal["x"], self.goal["y"]))
            self.progress = (self.x, self.y, self.yaw, time.time())
            self.mission.update(phase="planning_point", message="확인한 물체를 건너뛰고 원래 목적지로 이동합니다.", camera="drive", target=None)
            return self.op_state()

    def op_state(self):
        with self.lock:
            vis = self.visible() if self.detect else []
            mission = dict(self.mission, resume_available=self.mission["phase"] in ("handoff_ready", "object_review", "object_lost"))
            return dict(mission=mission, stopped=self.stopped, base_stopped=not self.moving,
                        connections=dict(selected=dict(scout=True, piper=True, camera=True), camera_usb_present=True,
                                         scout_feedback=dict(fresh=True, error=None, status=dict(battery_voltage=25.1, error_code=0))),
                        detect_available=True, detect_enabled=self.detect, detect_fresh=self.detect,
                        detection_targets=dict(classes=["bottle", "can", "cup", "plastic bag", "paper"]),
                        objects=[dict(label=o["label"], score=0.8) for o in vis], mapped_objects=[dict(label=o["label"], x=o["x"], y=o["y"]) for o in vis],
                        object_memory=dict(objects=[]), safety=dict(reason=None, events=[]),
                        memory=dict(used_percent=12.0), gpu_cap=dict(preset="off", max_mhz=1386),
                        manual_owned=False, manual_other=False, manual_active=False)

    def state(self):
        s = dict(self.static["state"]); arm = dict(s["arm"]); ref = arm.get("reference") or {}
        arm.update(connected=True, drivers_ready=True, stationary=True, joints_deg=list(ref.get("joints_deg") or [0] * 6), age=0.1, capture_ready=True)
        s.update(arm=arm, setup_only=False, base_feedback=dict(observed=True, fresh=True, moving=self.moving, other_control=False),
                 control=dict(armed=True, reason="가상 로봇"), age=dict(robot=0.05, color=0.1, depth=0.1), frames=dict(color=int(time.time()), depth=int(time.time())))
        return s


def fetch_static():
    op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    op.open(urllib.request.Request("http://127.0.0.1:8080/api/login", data=json.dumps({"code": (NAV / "control_center/.access-code").read_text().strip()}).encode(),
                                   headers={"Content-Type": "application/json"}), timeout=4).read()
    g = lambda p: json.load(op.open("http://127.0.0.1:8080" + p, timeout=6))
    return dict(assembly=g("/api/assembly"), scout=g("/api/scout-model"), state=g("/api/state"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--map", default="map-20261113-163248-7c55ab521f6a"); ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--noise", default="off", choices=list(NOISE)); ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--speeds", default="real", choices=list(SPEEDS))
    a = ap.parse_args()
    global LIN, ANG, SPIN
    LIN, ANG, SPIN = SPEEDS[a.speeds]["lin"], SPEEDS[a.speeds]["ang"], SPEEDS[a.speeds]["spin"]
    w = World(a.map); ids = sorted(w.nodes); start = w.nodes[a.start] if a.start in w.nodes else w.nodes[ids[10]]
    # virtual trash a little off the recorded trajectory, on drivable floor
    rng = random.Random(3); objects = []
    for k, (label, nid) in enumerate([("bottle", ids[60]), ("can", ids[200]), ("cup", ids[420])]):
        x, y, yaw = w.nodes[nid]
        for _ in range(40):
            ox, oy = x + 1.2 * math.cos(yaw) + rng.uniform(-0.3, 0.3), y + 1.2 * math.sin(yaw) + rng.uniform(-0.3, 0.3)
            if w.free(ox, oy): objects.append(dict(id=k, label=label, x=round(ox, 2), y=round(oy, 2))); break
    robot = Robot(w, start, objects, fetch_static(), a.noise, a.seed)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def reply(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            p = self.path
            try:
                if p == "/api/nav2/state": return self.reply(200, robot.nav_state())
                if p == "/api/operator/state": return self.reply(200, robot.op_state())
                if p == "/api/state": return self.reply(200, robot.state())
                if p == "/api/assembly": return self.reply(200, robot.static["assembly"])
                if p == "/api/scout-model": return self.reply(200, robot.static["scout"])
                if p == "/api/assembly-preview": return self.reply(200, dict(state="idle"))
                if p == "/frame/color":
                    with robot.lock: x, y, yaw = robot.tx, robot.ty, robot.tyaw          # the camera sees the real place
                    img, info = w.nearest_frame(x, y, yaw)
                    return self.reply(200, img, "image/jpeg") if img else self.reply(503, dict(error="이 위치·방향의 기록 영상 없음 (가상 카메라)"))
                if p == "/sim/world":           # ground truth for tests: pose = TRUE pose, estimate = what the robot believes
                    with robot.lock:
                        return self.reply(200, dict(map=w.map_id, objects=robot.objects, done=sorted(robot.done_objects),
                                                    pose=dict(x=robot.tx, y=robot.ty, yaw=robot.tyaw, age_s=0.0),
                                                    estimate=dict(x=robot.x, y=robot.y, yaw=robot.yaw), noise=robot.noise_status()))
                self.reply(404, dict(error="Not found"))
            except Exception as e: self.reply(400, dict(error=str(e)))
        def do_POST(self):
            p = self.path; n = int(self.headers.get("Content-Length", "0") or 0); d = json.loads(self.rfile.read(n) or b"{}")
            try:
                if p == "/api/login": return self.reply(200, dict(ok=True))
                if p == "/api/operator/mission-start": return self.reply(200, robot.mission_start(d))
                if p == "/api/operator/mission-resume": return self.reply(200, robot.mission_resume())
                if p == "/api/operator/mission-cancel":
                    with robot.lock:
                        if robot.mission["active"]: robot.finish("미션 종료 · 정지 확인")
                    return self.reply(200, robot.op_state())
                if p == "/api/operator/detect":
                    robot.detect = bool(d.get("enabled")); return self.reply(200, dict(ok=True))
                if p == "/api/operator/stop":
                    with robot.lock: robot.stopped = True
                    return self.reply(200, dict(ok=True, results=dict(mission="정지 요청 전송 (가상)")))
                if p == "/sim/behavior": return self.reply(200, robot.behavior_start(d))
                if p == "/sim/behavior_cancel":
                    with robot.lock:
                        if robot.behavior.get("state") == "running": robot.behavior = dict(state="canceled")
                    return self.reply(200, dict(ok=True))
                if p == "/sim/noise":
                    with robot.lock: robot.set_noise(d.get("profile", "off"), d.get("seed"))
                    return self.reply(200, robot.noise_status())
                if p == "/sim/teleport":        # test harness: put the robot (truth AND estimate) at a pose, localized
                    with robot.lock:
                        x_, y_, a_ = float(d["x"]), float(d["y"]), float(d.get("yaw", 0.0))
                        if not w.free(x_, y_): raise ValueError("teleport target is not free space")
                        robot.tx, robot.ty, robot.tyaw = robot.x, robot.y, robot.yaw = x_, y_, a_
                        robot.unmatched = 0.0; robot.last_match = time.time(); robot.path = []; robot.recovery_m = robot.recovery_s = 0.0
                        if robot.mission["active"]: robot.finish("teleport")
                        return self.reply(200, robot.noise_status())
                if p == "/sim/kidnap":          # test hook: move the TRUE pose (estimate unchanged); lost=true forces the 30 s rule
                    with robot.lock:
                        nx, ny = robot.tx + float(d.get("dx", 0)), robot.ty + float(d.get("dy", 0))
                        if not w.free(nx, ny): raise ValueError("kidnap target is not free space")
                        robot.tx, robot.ty, robot.tyaw = nx, ny, wrap(robot.tyaw + math.radians(float(d.get("dyaw_deg", 0))))
                        if d.get("lost"): robot.unmatched = DEAD_RECKONING_MAX_S + 1; robot.last_match = time.time() - 400   # past the backstop
                        if d.get("unmatched_s") is not None:     # dead reckoning: as if this long without a match
                            robot.unmatched = float(d["unmatched_s"]); robot.last_match = time.time() - float(d["unmatched_s"])
                        if d.get("no_match_s"): robot.no_match_until = time.time() + float(d["no_match_s"])
                        if d.get("recovery_m") is not None: robot.recovery_m = float(d["recovery_m"])   # recovery-move budget used
                        if d.get("recovery_limit_m") is not None: robot.recovery_limit_m = float(d["recovery_limit_m"])   # optional budget
                        return self.reply(200, robot.noise_status())
                if p == "/sim/start_failures":   # test hook: {"block": [msg, ...], "refuse": [msg, ...]} for the next starts
                    with robot.lock:
                        robot.block_next = list(d.get("block") or []); robot.refuse_next = list(d.get("refuse") or [])
                    return self.reply(200, dict(ok=True))
                if p == "/sim/reset_stop":
                    with robot.lock: robot.stopped = False
                    return self.reply(200, dict(ok=True))
                if p == "/api/assembly-preview": raise ValueError("가상 로봇에서는 정밀 경로 계산(cuRobo)을 쓸 수 없습니다.")
                self.reply(404, dict(error="Not found"))
            except Exception as e: self.reply(400, dict(error=str(e)))

    print(f"virtual robot on 127.0.0.1:{a.port} map={w.map_name} start=({start[0]:.2f},{start[1]:.2f}) noise={a.noise} speeds={a.speeds} objects={objects}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
