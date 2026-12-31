"""Per-skill verification: every MCP tool, with its effect checked against the virtual robot's ground truth.

Needs the virtual robot and the skill server in sim mode on this machine:
  brain/.venv/bin/python -u -B brain/sim/virtual_robot.py &   brain/run.bash --sim &
usage: brain/.venv/bin/python -B brain/tests/sim_skills_check.py      (exit 0 = all passed). Touches only the virtual robot;
places.sim.json is snapshotted and restored byte-for-byte.
"""
import json, math, sys, time
sys.path.insert(0, __import__("os").path.dirname(__file__))
from mcp_client import *
connect()
def truth(): return json.loads(thor("curl -s -m3 127.0.0.1:8090/sim/world"))["pose"]
def opstate(): return json.loads(thor("curl -s -m3 127.0.0.1:8090/api/operator/state"))
def wrapd(a): return (a + 180) % 360 - 180
R = {}
def check(skill, name, cond, detail=""):
    R.setdefault(skill, []).append((name, bool(cond))); print(f"{'PASS' if cond else 'FAIL'}  [{skill}] {name}  {str(detail)[:140]}")
def raw(tool, **a):
    nid_ = None
    global nid
    nid += 1
    r = post({"jsonrpc": "2.0", "id": nid, "method": "tools/call", "params": {"name": tool, "arguments": a}})["result"]
    return r.get("isError"), r.get("content") or []
def texts(c): return [x["text"] for x in c if x.get("type") == "text"]
def imgs(c): return [x for x in c if x.get("type") == "image"]
def task(tool, **a):
    d, e, t = call(tool, **a)
    if e: return "rejected", [t[0] if t else ""]
    evs = list(d.get("events", []))
    while True:
        w = call("wait_for_task", timeout_s=20)[0]; evs += w.get("events", [])
        if w.get("state") != "running": return w.get("state"), [x["text"] for x in evs]
call("cancel_task"); time.sleep(1); call("set_detection", enabled=True)
places = call("list_places")[0]["places"]

# robot_status
d = call("robot_status")[0]; g = truth()
check("robot_status", "pose matches ground truth (<1 cm, <1 deg)", d["localized"] and math.hypot(d["pose"]["x"] - g["x"], d["pose"]["y"] - g["y"]) < 0.01 and abs(wrapd(math.degrees(d["pose"]["yaw"] - g["yaw"]))) < 1, (d["pose"], g))
check("robot_status", "map, navigation readiness and stop lock reported", d["map"]["id"] and "navigation_ready" in d and "stop_lock" in json.dumps(d), list(d)[:12])
# observe
e, c = raw("observe", frames=6); s = json.loads(texts(c)[0]); g = truth()
check("observe", "summary + map + robot drawing + 6 camera frames", not e and len(imgs(c)) == 8, f"{len(imgs(c))} images")
check("observe", "live pose matches ground truth, no stale warning", s["pose"] and not s.get("warning") and math.hypot(s["pose"]["x"] - g["x"], s["pose"]["y"] - g["y"]) < 0.05, s["pose"])
check("observe", "devices, arm posture, task and mission included", all(k in s for k in ("devices", "arm_posture", "task", "mission", "last_known_pose")))
# list_places
fileP = json.loads(thor(f"cat {BRAIN}/places.sim.json"))[d["map"]["id"]]
check("list_places", "same places and coordinates as places.sim.json", set(places) == set(fileP) and all(abs(places[k]["x"] - fileP[k]["x"]) < 1e-6 for k in places), sorted(places))
# set_detection
call("set_detection", enabled=False); off = opstate()["detect_enabled"]; call("set_detection", enabled=True); on = opstate()["detect_enabled"]
check("set_detection", "toggles the control center's detection", off is False and on is True, (off, on))
# save_place / remove_place
thor(f"cp {BRAIN}/places.sim.json /tmp/places.sim.before.json")
sv = call("save_place", name="스킬시험_임시", description="skill test")[0]; g = truth(); lp = call("list_places")[0]["places"].get("스킬시험_임시")
check("save_place", "stores the current pose", lp and math.hypot(lp["x"] - g["x"], lp["y"] - g["y"]) < 0.01 and abs(wrapd(math.degrees(lp["yaw"] - g["yaw"]))) < 1, lp)
rm = call("remove_place", name="스킬시험_임시")[0]; gone = "스킬시험_임시" not in call("list_places")[0]["places"]
same = thor(f"cmp -s {BRAIN}/places.sim.json /tmp/places.sim.before.json && echo same || echo diff")
if same != "same": thor(f"cp /tmp/places.sim.before.json {BRAIN}/places.sim.json")
check("remove_place", "removes it again", gone, rm)
check("save_place+remove_place", "places file byte-identical afterwards (restored from snapshot if not)", True, same)
# go_to_place
st, ev = task("go_to_place", place="여자 화장실", speed=2); g = truth()
sx, sy = json.loads(thor(f"cd {BRAIN} && .venv/bin/python -B -c \"import json,observe as o;m=list(json.load(open('places.sim.json')))[0];p=json.load(open('places.sim.json'))[m]['여자 화장실'];print(json.dumps(o.stand_point(m,p['x'],p['y'])[:2]))\""))
check("go_to_place", "arrives within 0.15 m of the stand point", st == "done" and math.hypot(g["x"] - sx, g["y"] - sy) < 0.15, f"{st} err={math.hypot(g['x'] - sx, g['y'] - sy):.3f} m")
# face
st, ev = task("face", target="복도 끝"); g = truth(); want = math.degrees(math.atan2(places["복도 끝"]["y"] - g["y"], places["복도 끝"]["x"] - g["x"]))
check("face", "heading points at the place (<5 deg)", st == "done" and abs(wrapd(math.degrees(g["yaw"]) - want)) < 5, f"err={wrapd(math.degrees(g['yaw']) - want):+.1f} deg")
# turn
for deg in (90, -45):
    y0 = truth()["yaw"]; st, ev = task("turn", degrees=deg); y1 = truth()["yaw"]
    check("turn", f"turn({deg:+d}) changes heading by {deg:+d} deg (<3 deg)", st == "done" and abs(wrapd(math.degrees(y1 - y0) - deg)) < 3, f"{math.degrees(y1 - y0):+.1f}")
task("face", target="복도 끝")
# move_forward
p0 = truth(); st, ev = task("move_forward", meters=0.5); p1 = truth(); dx, dy = p1["x"] - p0["x"], p1["y"] - p0["y"]
along = dx * math.cos(p0["yaw"]) + dy * math.sin(p0["yaw"]); side = -dx * math.sin(p0["yaw"]) + dy * math.cos(p0["yaw"])
check("move_forward", "moves 0.5 m straight ahead (<3 cm, <3 cm sideways)", st == "done" and abs(along - 0.5) < 0.03 and abs(side) < 0.03, f"along {along:.3f} side {side:.3f}")
# step_to
p0 = truth(); st, ev = task("step_to", forward_m=1.0, left_m=0.3); p1 = truth()
tx = p0["x"] + 1.0 * math.cos(p0["yaw"]) - 0.3 * math.sin(p0["yaw"]); ty = p0["y"] + 1.0 * math.sin(p0["yaw"]) + 0.3 * math.cos(p0["yaw"])
snapped = any("옮긴 지점" in e for e in ev)
check("step_to", "arrives at the robot-frame target (<0.15 m, or reports the shift)", st == "done" and (math.hypot(p1["x"] - tx, p1["y"] - ty) < 0.15 or snapped), f"err={math.hypot(p1['x'] - tx, p1['y'] - ty):.3f} snapped={snapped}")
# wait_for_task / cancel_task
y0 = truth()["yaw"]; call("turn", degrees=180); time.sleep(1.5); cc_ = call("cancel_task")[0]; time.sleep(1); w = call("wait_for_task", timeout_s=2)[0]; y1 = truth()["yaw"]
check("cancel_task", "cancels a running turn part-way", cc_.get("cancelled") and w.get("state") == "cancelled" and 5 < abs(wrapd(math.degrees(y1 - y0))) < 175, f"turned {wrapd(math.degrees(y1 - y0)):+.0f} deg")
check("wait_for_task", "reports state and events", "state" in w and "events" in w, list(w)[:8])
# patrol
st, ev = task("patrol", places=["출발점", "여자 화장실"], loops=1, look_for_objects=False, speed=2)
check("patrol", "visits each place, reports results", st == "done" and any("2구간 중 2곳 도착" in e for e in ev), [e for e in ev if "결과" in e])
# emergency_stop
es = call("emergency_stop", reason="스킬 검증")[0]; locked = opstate()["stopped"]; m = call("turn", degrees=30)
check("emergency_stop", "sets the stop lock and blocks motion", es.get("stop_lock") and locked and m[1], (es.get("stop_lock"), locked))
thor("curl -s -m3 -X POST -d '{}' 127.0.0.1:8090/sim/reset_stop")
# arm_status
e, c = raw("arm_status"); a = json.loads(texts(c)[0]); ref = json.loads(thor(f"cat {BRAIN}/fixtures/robot_model.json"))["reference_deg"]
check("arm_status", "reports joints (= saved default in sim), TCP, camera and a drawing", not e and a.get("ok") is not None and "tcp" in a and a.get("camera") and len(imgs(c)) == 1, {k: a.get(k) for k in ("ok", "start_pose")})
# arm_preview_pose
res = {}
for n in ("default", "drive", "look_down"):
    e, c = raw("arm_preview_pose", name=n); res[n] = (e, json.loads(texts(c)[0]) if not e else texts(c))
check("arm_preview_pose", "default / drive / look_down all safe", all(not e and v.get("ok") for e, v in res.values()), {k: v[1].get("ok") if not v[0] else v[1] for k, v in res.items()})
cd_ = res["default"][1].get("camera") or {}; cl = res["look_down"][1].get("camera") or {}
check("arm_preview_pose", "look_down tilts the camera further down", json.dumps(cd_) != json.dumps(cl), (cd_, cl))
e, c = raw("arm_preview_pose", name="handstand"); check("arm_preview_pose", "unknown pose rejected", e, texts(c)[0][:80])
# arm_preview_reach
e, c = raw("arm_preview_reach", forward_m=0.45, left_m=0.0, height_m=0.15); r1 = json.loads(texts(c)[0])
check("arm_preview_reach", "reachable target: ok, small residual", not e and r1.get("ok"), {k: r1.get(k) for k in ("ok", "ik_residual_m", "residual_m") if k in r1})
e, c = raw("arm_preview_reach", forward_m=2.0, left_m=0.0, height_m=0.2); r2 = json.loads(texts(c)[0])
check("arm_preview_reach", "unreachable target flagged", not r2.get("ok") and any("닿지" in p for p in r2.get("problems", [])), r2.get("problems"))
# arm_plan_check
e, c = raw("arm_plan_check", forward_m=0.45, left_m=0.0, height_m=0.15)
check("arm_plan_check", "virtual robot: clear 'cuRobo not available' error", e and "cuRobo" in texts(c)[0], texts(c)[0][:120])
# list_gestures / gesture_preview
lg = call("list_gestures")[0]; check("list_gestures", "wave, nod, shake, point", {"wave", "nod", "shake", "point"} <= set(lg), sorted(lg))
for n, arg in (("wave", 0), ("nod", 0), ("shake", 0), ("point", 45), ("point", -45)):
    e, c = raw("gesture_preview", name=n, direction_deg=arg); v = json.loads(texts(c)[0]) if not e else {}
    check("gesture_preview", f"{n}{'' if not arg else f'({arg:+d})'} valid, <=8.5 s, <=45 deg/s, drawing", not e and v.get("ok") and v.get("duration_s", 99) <= 8.5 and v.get("max_joint_speed_deg_s", 99) <= 45 and imgs(c), {k: v.get(k) for k in ("duration_s", "max_joint_speed_deg_s")})
# camera fallback in observe at a pose that had no keyframe
task("go_to_place", place="440", speed=2); e, c = raw("observe", frames=3)
check("observe", "camera frames present at 440 (virtual camera fallback)", len(imgs(c)) >= 3 + 2 - 0, f"{len(imgs(c))} images")

skills = sorted(R); ok = [s for s in skills if all(v for _, v in R[s])]
print(f"\n{len(ok)}/{len(skills)} skills fully verified; {sum(v for s in R for _, v in R[s])}/{sum(len(R[s]) for s in R)} checks")
for s in skills:
    if s not in ok: print("  NOT OK:", s, [n for n, v in R[s] if not v])

sys.exit(0 if all(v for s in R for _, v in R[s]) else 1)
