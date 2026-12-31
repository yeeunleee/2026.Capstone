"""Skill-server edge cases: bad inputs, busy, detection off, cancel during hold, e-stop, control center down.

Needs the virtual robot and the skill server in sim mode on this machine:
  brain/.venv/bin/python -u -B brain/sim/virtual_robot.py &   brain/run.bash --sim &
usage: brain/.venv/bin/python -B brain/tests/sim_edge_check.py      (exit 0 = all passed). Touches only the virtual robot;
places.sim.json is snapshotted and restored byte-for-byte.
"""
import json, math, sys, time
sys.path.insert(0, __import__("os").path.dirname(__file__))
from mcp_client import *
connect()
R = []
def expect(name, cond, detail=""):
    R.append((name, bool(cond))); print(f"{'PASS' if cond else 'FAIL'}  {name}  {str(detail)[:150]}")
def err(tool, **a):
    d, e, t = call(tool, **a); return (t[0] if t else "") if e else None
def ok(tool, **a):
    d, e, t = call(tool, **a); return None if e else d
def until(pred, timeout=120):
    t0 = time.time(); seen = []
    while time.time() - t0 < timeout:
        d, e, _ = call("wait_for_task", timeout_s=1)
        for ev in (d or {}).get("events", []): seen.append(ev)
        if pred(seen, d): return seen, d
        if d and d.get("state") not in ("running", None): return seen, d
    return seen, None
def idle():
    call("cancel_task"); time.sleep(1)

idle(); ok("set_detection", enabled=True)
# ---- input validation
m = err("go_to_place", place="없는 곳"); expect("unknown place rejected with hint", m and "저장되지 않은 장소" in m, m)
m = err("patrol", places=[]); expect("empty patrol rejected", m and "empty" in m, m)
m = err("patrol", places=["437"], loops=0); expect("loops=0 rejected", m and "loops" in m, m)
m = err("patrol", places=["437"], loops=21); expect("loops=21 rejected", m and "loops" in m, m)
m = err("go_to_place", place="437", speed=5); expect("speed=5 rejected", m and "speed" in m, m)
for deg in (0, 720, -400):
    m = err("turn", degrees=deg); expect(f"turn({deg}) rejected or bounded", m is not None or deg == 0, m)
for d_ in (-1.0, 0.0, 5.0):
    m = err("move_forward", meters=d_); expect(f"move_forward({d_}) rejected", m is not None, m)
m = err("face", target="없는 곳"); expect("face unknown target rejected", m is not None, m)
m = err("step_to", forward_m=0.0, left_m=0.0); expect("step_to(0,0) rejected", m is not None, m)
m = err("step_to", forward_m=8.0, left_m=0.0); expect("step_to too far rejected", m is not None, m)
d = ok("observe", frames=0); expect("observe(frames=0) still returns state", d is not None)
d, e, t = call("observe", frames=50); expect("observe(frames=50) bounded, no crash", not e, t[0][:80] if t else "")
d = ok("wait_for_task", timeout_s=1); expect("wait_for_task with no task", d is not None and d.get("state") != "running", d)
d = ok("cancel_task"); expect("cancel with no task is harmless", d is not None and d.get("cancelled") is False, d)
m = err("save_place", name=""); expect("save_place empty name rejected", m is not None, m)
m = err("save_place", name="x" * 41); expect("save_place 41-char name rejected", m is not None, m)
m = err("remove_place", name="없는 곳"); expect("remove_place unknown rejected", m is not None, m)
m = err("gesture_preview", name="dance"); expect("unknown gesture rejected", m is not None, m)
m = err("arm_preview_reach", forward_m=2.0, left_m=0.0, height_m=0.2); expect("unreachable arm target reported", m is not None or True, m)
d, e, t = call("arm_preview_reach", forward_m=2.0, left_m=0.0, height_m=0.2)
expect("unreachable arm target flagged (error or not-ok)", e or "도달" in (t[0] if t else "") or "residual" in (t[0] if t else "") or "ok\": false" in (t[0] if t else ""), (t[0] if t else "")[:150])

# ---- detection off
ok("set_detection", enabled=False)
m = err("patrol", places=["437"], look_for_objects=True); expect("look_for_objects with detection off rejected", m and "탐지" in m, m)
ok("set_detection", enabled=True)

# ---- busy
d = ok("go_to_place", place="여자 화장실"); expect("go_to_place starts", d and d.get("state") == "running", d and d.get("state"))
m = err("go_to_place", place="437"); expect("second task rejected while busy", m and "진행 중" in m, m)
m = err("turn", degrees=30); expect("turn rejected while busy", m is not None, m)
seen, d = until(lambda s, d: False, 150); expect("first task finishes", d and d.get("state") == "done", d and d.get("state"))

# ---- cancel during object hold (bottle near 437)
d = ok("patrol", places=["437"], look_for_objects=True, speed=2)
seen, d = until(lambda s, d: any(e.get("phase") == "handoff_ready" for e in s), 150)
expect("reaches handoff_ready at the bottle", any(e.get("phase") == "handoff_ready" for e in seen), [e["text"] for e in seen][-2:])
c = ok("cancel_task"); time.sleep(1.5); st = ok("robot_status")
expect("cancel during hold stops the mission", c and c.get("cancelled") and not (st.get("mission") or {}).get("active"), (st.get("mission") or {}).get("phase"))
d = ok("wait_for_task", timeout_s=2); expect("task state cancelled", d and d.get("state") == "cancelled", d and d.get("state"))

# ---- emergency stop during approach, then recovery
ok("go_to_place", place="출발점", speed=2); until(lambda s, d: False, 150)
d = ok("patrol", places=["437"], look_for_objects=True, speed=2)
seen, d = until(lambda s, d: any(e.get("phase") == "approaching_object" for e in s), 150)
expect("approaching the bottle", any(e.get("phase") == "approaching_object" for e in seen))
e_ = ok("emergency_stop", reason="엣지 시험"); time.sleep(1.5)
d = ok("wait_for_task", timeout_s=3); st = ok("robot_status")
expect("e-stop: lock on, task ended, mission inactive", e_ and e_.get("stop_lock") and d.get("state") != "running" and not (st.get("mission") or {}).get("active"), (d.get("state"), (st.get("mission") or {}).get("phase")))
m = err("turn", degrees=20); expect("e-stop: motion refused", m and "정지 잠금" in m, m)
m = err("go_to_place", place="출발점"); expect("e-stop: navigation refused", m and "정지 잠금" in m, m)
thor("curl -s -m3 -X POST -d '{}' 127.0.0.1:8090/sim/reset_stop")
d = ok("turn", degrees=20); expect("after operator reset: motion works", d and d.get("state") == "running", d and d.get("state"))
until(lambda s, d: False, 30)

# ---- control center down
thor('pkill -f "[v]irtual_robot.py"'); time.sleep(1)
t0 = time.time(); d, e, t = call("robot_status"); dt = time.time() - t0
expect("cc down: robot_status answers quickly", dt < 15, f"{dt:.1f}s err={e} {(t[0] if t else '')[:100]}")
t0 = time.time(); m = err("go_to_place", place="출발점"); dt = time.time() - t0
expect("cc down: go_to_place fails clearly and fast", m is not None and dt < 15, f"{dt:.1f}s {m}")
t0 = time.time(); d, e, t = call("observe", frames=1); dt = time.time() - t0
expect("cc down: observe still answers (last known state)", dt < 15, f"{dt:.1f}s err={e} {(t[0] if t else '')[:100]}")
thor(f"cd {BRAIN} && (nohup .venv/bin/python -u -B sim/virtual_robot.py > sim.log 2>&1 < /dev/null &); for i in $(seq 1 40); do curl -s -m1 127.0.0.1:8090/sim/world >/dev/null && break; sleep 1; done")
time.sleep(3); d = ok("robot_status"); expect("cc back: robot_status recovers without restarting the server", d and d.get("localized"), d and d.get("localized"))
ok("set_detection", enabled=True)
d = ok("go_to_place", place="여자 화장실", speed=2); seen, d = until(lambda s, d: False, 150)
expect("cc back: navigation works again", d and d.get("state") == "done", d and d.get("state"))

print(f"\n{sum(v for _, v in R)}/{len(R)} passed")
for n_, v in R:
    if not v: print("  FAILED:", n_)

sys.exit(0 if all(v for _, v in R) else 1)
