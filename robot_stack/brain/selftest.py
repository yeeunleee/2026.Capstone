"""Offline self-test of the brain: no robot, no control center, no network.

usage: brain/.venv/bin/python -B brain/selftest.py        (exit 0 = all passed; JSON report on stdout)
Robot model (arm assembly, Scout placement, joint limits, default pose) comes from fixtures/robot_model.json, a
snapshot of the control center's /api/assembly, /api/scout-model and /api/state (refresh: --refresh-fixture, needs
the virtual robot or control center running).
"""
import argparse, json, math, sys, time, itertools, urllib.request
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "sim"))
import arm_preview as arm_mod
import gestures as gest
import map_speckle
import observe as obs
FIX = ROOT / "fixtures/robot_model.json"
results = {}


def check(name, fn):
    t0 = time.time()
    try: ok, info = fn()
    except Exception as e: ok, info = False, f"{type(e).__name__}: {e}"
    results[name] = dict(ok=bool(ok), info=info, s=round(time.time() - t0, 2))


def refresh_fixture(url):
    g = lambda p: json.load(urllib.request.urlopen(url + p, timeout=5))
    st = g("/api/state")["arm"]
    FIX.write_text(json.dumps(dict(assembly=g("/api/assembly"), placement=g("/api/scout-model").get("placement") or {},
                                   limits_deg=st["limits_deg"], reference_deg=st["reference"]["joints_deg"]), ensure_ascii=False, indent=1))


def model():
    d = json.loads(FIX.read_text()); return d["assembly"], d["placement"], d["limits_deg"], d["reference_deg"]


def t_gestures():
    a, p, lim, ref = model(); out = {}
    for name, direction in [("wave", 0), ("nod", 0), ("shake", 0), ("point", -60), ("point", 0), ("point", 60)]:
        v = gest.validate(a, p, lim, ref, name, direction); out[f"{name}{direction or ''}"] = v["ok"] or v["problems"]
    return all(x is True for x in out.values()), out


def t_arm_poses():
    a, p, lim, ref = model(); out = {}
    for k, q in arm_mod.named_poses(ref).items():
        c = arm_mod.check(a, p, q, lim); out[k] = c["ok"] or c["problems"]
    return all(x is True for x in out.values()), out


def t_arm_ik():
    a, p, lim, ref = model(); target = (0.45, 0.0, 0.15)
    q, res = arm_mod.ik(a, p, target, ref, lim)
    inside = all(lo - 1e-6 <= v <= hi + 1e-6 for v, (lo, hi) in zip(q, lim))
    return res < 0.01 and inside, dict(target=target, residual_m=round(res, 4), within_limits=inside)


def t_speckle_rules():
    g = np.zeros((40, 40), np.int8); g[:, 0] = 100; g[0, :] = 100      # walls
    g[20, 20] = 100                                                     # isolated dot -> removed
    g[1, 10] = 100                                                      # touching the wall -> kept (part of the wall blob)
    g[30:33, 30:34] = 100                                               # 12-cell blob -> kept (too big)
    g[10, 30] = 100; g[9:12, 28:33][g[9:12, 28:33] == 0] = -1           # dot surrounded by unknown -> kept
    m = map_speckle.speckle_mask(g); c, n = map_speckle.clean(g)
    ok = m[20, 20] and not m[1, 10] and not m[30:33, 30:34].any() and not m[10, 30] and n == 1 and (c[g == -1] == -1).all()
    return ok, dict(removed=n)


def first_map():
    return list(json.loads((ROOT / "places.sim.json").read_text()))[0]


def t_speckle_real_map():
    mid = first_map(); raw = obs.saved_map(mid)[0]; nav = obs.nav_grid(mid)
    changed = raw != nav
    ok = changed.any() and (raw[changed] >= map_speckle.OCCUPIED).all() and (nav[changed] == 0).all() and ((raw < 0) == (nav < 0)).all()
    return ok, dict(map=mid, removed_cells=int(changed.sum()))


def t_stand_points():
    mid = first_map(); places = json.loads((ROOT / "places.sim.json").read_text())[mid]; raw, xmin, ymin, res, _ = obs.saved_map(mid)
    out = {}
    for k, pl in places.items():
        sp = obs.stand_point(mid, pl["x"], pl["y"])
        if sp is None: out[k] = "no stand point"; continue
        r, c = int((sp[1] - ymin) / res), int((sp[0] - xmin) / res)
        out[k] = round(sp[2], 2) if raw[r, c] == 0 else "stand cell not free on raw map"
    return all(isinstance(v, float) for v in out.values()), out


def t_stand_points_footprint_free():
    """Nav2 must be able to plan OUT of every stand point at any heading (footprint clear, no StartOccupied)."""
    import virtual_robot as vr
    mid = first_map(); places = json.loads((ROOT / "places.sim.json").read_text())[mid]; w = vr.World(mid); bad = {}
    for k, p in places.items():
        sx, sy, _ = obs.stand_point(mid, p["x"], p["y"])
        hits = [d for d in range(0, 360, 15) if w.footprint_hits(sx, sy, math.radians(d))]
        if hits: bad[k] = hits[:6]
    # the brain's footprint check (unstick) must agree with the virtual robot's (StartOccupied) on random poses
    rng = __import__("random").Random(5); ok_map = obs.standable(mid) | (obs.nav_grid(mid) == 0); rr, cc = np.nonzero(ok_map); dis = 0
    for _ in range(400):
        k = rng.randrange(len(rr)); x, y = w.world(rr[k], cc[k]); yaw = rng.uniform(-math.pi, math.pi)
        dis += obs.footprint_free(mid, x, y, yaw) == w.footprint_hits(x, y, yaw)
    return not bad and dis == 0, dict(footprint_half_m=[round(v, 3) for v in vr.FOOTPRINT], clearance_m=round(obs.ROBOT_RADIUS, 3),
                                      blocked_headings=bad, brain_vs_sim_disagreements=f"{dis}/400")


def t_localization_helpers():
    import skill_server as ss
    mid = first_map(); K = obs.keyframes(mid); x, y, yaw = K[len(K) // 2]
    h_near = obs.recorded_heading(mid, x + 0.3, y, yaw + 2.0); h_far = obs.recorded_heading(mid, 500.0, 500.0, 0.0)
    q_ok = ss.localization_quality(dict(localized=True, last_map_match_age_s=1.0, reason=""))["state"]
    q_est = ss.localization_quality(dict(localized=True, last_map_match_age_s=25.0, reason=""))["state"]
    q_lost = ss.localization_quality(dict(localized=False, last_map_match_age_s=60.0, reason="saved-map localization not confirmed"))["state"]
    ok = (len(K) > 100 and h_near is not None and h_far is None and (q_ok, q_est, q_lost) == ("confirmed", "estimated", "lost")
          and ss.is_localization_loss("saved-map localization not confirmed") and not ss.is_localization_loss("odom stale"))
    return ok, dict(keyframes=len(K), heading_near_deg=None if h_near is None else round(math.degrees(h_near), 1), quality=(q_ok, q_est, q_lost),
                    assist_after_s=ss.ASSIST_AFTER_S, reloc_wait_s=ss.RELOC_WAIT_S)


def t_sim_follower():
    import virtual_robot as vr
    mid = first_map(); places = json.loads((ROOT / "places.sim.json").read_text())[mid]; w = vr.World(mid)
    class R(vr.Robot):
        def __init__(s, x, y, yaw, goal, path):
            s.w = w; s.x, s.y, s.yaw = x, y, yaw; s.goal = goal; s.path = path
            s.tx, s.ty, s.tyaw = x, y, yaw; s.nz = None; s.moved = False          # noise off: true pose = estimate
    stand = {k: obs.stand_point(mid, p["x"], p["y"])[:2] for k, p in places.items()}
    stalls, n = [], 0
    for a, b in itertools.permutations(places, 2):
        for yaw0 in (0, math.pi / 2, math.pi, -math.pi / 2):
            n += 1; path = w.plan(stand[a], stand[b]); r = R(*stand[a], yaw0, dict(x=stand[b][0], y=stand[b][1]), path)
            t, last = 0.0, (r.x, r.y, r.yaw, 0.0)
            while path and t < 400:
                r.follow(vr.LIN * 2); t += vr.DT
                if math.hypot(r.x - last[0], r.y - last[1]) > vr.PROGRESS_M or abs(vr.wrap(r.yaw - last[2])) > vr.PROGRESS_RAD: last = (r.x, r.y, r.yaw, t)
                elif t - last[3] > vr.PROGRESS_S: stalls.append(f"{a}->{b}@{math.degrees(yaw0):.0f}"); break
            if path and t >= 400: stalls.append(f"{a}->{b}@{math.degrees(yaw0):.0f} too slow")
    return not stalls, dict(drives=n, stalls=stalls[:10])


def t_patrol_helpers():
    import skill_server as ss
    m1 = dict(target=dict(label="bottle", x=1.0, y=2.0)); m2 = dict(target="cup"); pose = dict(x=0.0, y=0.0, yaw=math.pi / 2)
    p1 = ss.object_position(m1, pose); p2 = ss.object_position(m2, pose)
    ok = (ss.target_label(m1) == "bottle" and ss.target_label(m2) == "cup" and ss.target_label({}) == "물체"
          and p1 == dict(x=1.0, y=2.0) and abs(p2["x"]) < 1e-9 and abs(p2["y"] - 0.55) < 1e-9 and ss.object_position(m2, None) is None
          and "handoff_ready" in ss.HOLD_PHASES and ss.SUCCESS_PHASES == {"point_reached"})
    return ok, dict(hold_phases=ss.HOLD_PHASES, stall_s=ss.STALL_S, repeat_m=ss.REPEAT_M)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--refresh-fixture", metavar="URL", help="e.g. http://127.0.0.1:8090")
    a = ap.parse_args()
    if a.refresh_fixture: refresh_fixture(a.refresh_fixture); print("fixture refreshed:", FIX)
    for name, fn in [("gestures_valid", t_gestures), ("arm_named_poses_safe", t_arm_poses), ("arm_ik_reaches", t_arm_ik),
                     ("speckle_rules", t_speckle_rules), ("speckle_real_map", t_speckle_real_map), ("stand_points", t_stand_points), ("stand_points_footprint_free", t_stand_points_footprint_free),
                     ("patrol_helpers", t_patrol_helpers), ("localization_helpers", t_localization_helpers), ("sim_follower_no_stalls", t_sim_follower)]:
        check(name, fn)
    passed = all(r["ok"] for r in results.values())
    print(json.dumps(dict(passed=passed, checks=results), ensure_ascii=False, indent=1, default=str))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
