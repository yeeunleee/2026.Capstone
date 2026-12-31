"""Saved-map localization trouble during a drive (2026-11-22, real run to 437).
1. Dead reckoning: no map match for over 30 s but odometry fine -> the robot keeps driving and people are told
   (task event; with HUB_URL also the hub console warning), then told again when the map matches.
2. Hard loss (past the dead-reckoning backstop), reported the way the real control center does it: generic mission
   message, the real reason only in the Nav2 execution record, the next drive refused for a moment. The brain must read
   the real reason, stand still until the position is found again, retry the SAME leg, and only then go on - never
   start the next leg into "다른 주행 작업이 진행 중".
3. Native moves without localization: lost while facing a wall, turn / step_to still work (the drive gate allows
   standalone spins and straight drives with every sensor check, no map); a task stands still first, then turns toward
   the goal side from the last estimate until the map matches, then drives on.
4. Start failures from the real robot: refused while the previous drive settles, blocked right after planning ->
   wait and retry the same leg.
Also checks the default driving speed (2x = 0.2 m/s).

Needs the virtual robot (:8090) and the skill server in sim mode (SKILL_URL, default :8765) on this machine.
usage: brain/.venv/bin/python -B brain/tests/sim_loss_check.py      (exit 0 = all passed). Touches only the virtual robot.
"""
import json, math, sys, time
sys.path.insert(0, __import__("os").path.dirname(__file__))
from mcp_client import *
connect()
R = []
def expect(name, cond, detail=""):
    R.append((name, bool(cond))); print(f"{'PASS' if cond else 'FAIL'}  {name}  {str(detail)[:200]}")
def sim(path, body=None):
    if body is None: return json.loads(thor(f"curl -s -m3 127.0.0.1:8090{path}"))
    return json.loads(thor(f"curl -s -m3 -X POST -d '{json.dumps(body)}' 127.0.0.1:8090{path}"))
def truth(): return sim("/sim/world")["pose"]

import os
HUB = os.environ.get("HUB_URL")      # e.g. http://127.0.0.1:8778 (a hub started against this sim); optional
def hub_events():
    return json.loads(thor(f"curl -s -m3 -H 'X-Token: {TOK}' '{HUB}/api/events?since=0&wait=0'")).get("events", []) if HUB else []

# ---- 1. dead reckoning: keeps driving, tells people
call("cancel_task"); time.sleep(1); sim("/sim/reset_stop", {})
sim("/sim/noise", {"profile": "off"}); sim("/sim/teleport", {"x": 2.5, "y": -0.3, "yaw": 0.0})
sim("/sim/noise", {"profile": "realistic", "seed": 3})
d, e, t = call("go_to_place", place="437")
seen = []
def pump(timeout_s=1):
    d, e, _ = call("wait_for_task", timeout_s=timeout_s)
    for ev in (d or {}).get("events", []): seen.append(ev["text"]); print(f"     t={ev['t']:>5}s {ev['text']}")
    return d
t0 = time.time()
while time.time() - t0 < 40 and truth()["x"] < 4.5: pump()
sim("/sim/kidnap", {"dx": 0, "dy": 0, "unmatched_s": 31, "no_match_s": 12}); x0 = truth()["x"]
print("  -> 31 s without a map match, no matches for 12 s, at x=%.2f" % x0)
time.sleep(3); st = call("robot_status")[0] or {}
expect("status says dead reckoning while it continues", (st.get("localization") or {}).get("state") == "dead_reckoning", st.get("localization"))
t1 = time.time()
while time.time() - t1 < 8: pump()
x1 = truth()["x"]
expect("kept driving without map matches", x1 - x0 > 1.0, f"moved {x1 - x0:.2f} m in {time.time() - t1 + 3:.0f} s")
expect("user told: continuing on visual odom", any("주행 기록(visual odom)으로 계속" in s_ for s_ in seen))
t2 = time.time()
while time.time() - t2 < 90:
    d = pump()
    if d and d.get("state") not in ("running", None): break
expect("user told when the map matched again", any("지도와 다시 맞췄습니다" in s_ for s_ in seen))
expect("arrived without stopping", d and d.get("state") == "done" and not any(s_.startswith("정지 원인") for s_ in seen),
       f"state={d and d.get('state')}")
if HUB:
    hk = [(ev["kind"], ev["text"]) for ev in hub_events() if ev["kind"] in ("warn", "info")]
    expect("hub console warned and cleared", any(k == "warn" and "visual odom" in x for k, x in hk) and any(k == "info" and "다시 맞췄" in x for k, x in hk), hk[-2:])

# ---- 2. hard loss past the backstop
call("cancel_task"); time.sleep(1); sim("/sim/reset_stop", {})
sim("/sim/noise", {"profile": "off"}); sim("/sim/teleport", {"x": 2.5, "y": -0.3, "yaw": 0.0})
sim("/sim/noise", {"profile": "realistic", "seed": 7})

d, e, t = call("patrol", places=["437", "여자 화장실"], look_for_objects=False)     # no speed given: default
expect("patrol starts with the default speed", not e and d and d.get("state") == "running", t[0][:150] if e else d.get("state"))
seen = []

# default speed: wait until it drives, then measure 5 s of true motion (2x = 0.2 m/s -> ~1 m; 1x would be ~0.5 m)
t0 = time.time()
while time.time() - t0 < 30 and not any("point_navigation" in s or "driving_point" in s for s in seen): pump()
time.sleep(2); a = truth(); time.sleep(5); b = truth(); dist = math.hypot(b["x"] - a["x"], b["y"] - a["y"])
expect("default driving speed is 2x (about 0.2 m/s)", 0.7 < dist < 1.3, f"{dist:.2f} m in 5 s")

# lose the position mid-leg (estimate unchanged, unmatched-motion rule forced)
while time.time() - t0 < 60 and truth()["x"] < 5.0: pump()
sim("/sim/kidnap", {"dx": 0, "dy": 0, "lost": True}); print("  -> localization forced lost (past the backstop) at x=%.2f" % truth()["x"])
t1 = time.time(); retried = False
while time.time() - t1 < 120:
    d = pump()
    if not retried and any("다시 갑니다" in s for s in seen):
        retried = True; sim("/sim/noise", {"profile": "off"})     # rest of the run without noise: only the recovery is under test
    if d and d.get("state") not in ("running", None): break
t2 = time.time()
while time.time() - t2 < 150 and d and d.get("state") == "running": d = pump(5)

stop_ev = [s for s in seen if s.startswith("정지 원인")]
expect("real stop reason read from the execution record", stop_ev and "saved-map localization not confirmed" in stop_ev[0]
       and "저장 지도에서 위치를 확인할 수 없어" in stop_ev[0], stop_ev[:1])
expect("waited standing still for relocalization", any("위치를 다시 찾는 중" in s for s in seen) and any("위치를 다시 찾았습니다" in s for s in seen))
expect("retried the same leg (437), not the next one", any("437(으)로 다시 갑니다" in s for s in seen))
expect("no 'another drive running' failure", not any("다른 주행 작업이 진행 중" in s for s in seen))
res = (d or {}).get("results") or []
expect("both legs arrived after the recovery", d and d.get("state") == "done" and [r["place"] for r in res if r["ok"]] == ["437", "여자 화장실"],
       f"state={d and d.get('state')} results={[(r['place'], r['ok'], r['end']) for r in res]}")
# ---- 3. native moves without localization: lost while facing a wall (no recorded view that way)
def finish(timeout_s=60):
    t = time.time(); d = None
    while time.time() - t < timeout_s:
        d = pump()
        if d and d.get("state") not in ("running", None): break
    return d
def rel(a, b): return math.degrees(math.atan2(math.sin(a - b), math.cos(a - b)))
call("cancel_task"); time.sleep(1); sim("/sim/reset_stop", {})
sim("/sim/noise", {"profile": "off"}); sim("/sim/teleport", {"x": 2.5, "y": -0.3, "yaw": 0.0})
sim("/sim/noise", {"profile": "realistic", "seed": 11})
sim("/sim/kidnap", {"dyaw_deg": 90, "lost": True}); time.sleep(2)     # map views here face east/west only
st = call("robot_status")[0] or {}; loc = st.get("localization") or {}
expect("lost status says native moves still work", loc.get("state") == "lost" and "turn" in (loc.get("note") or ""), loc)
seen = []; y0 = truth()["yaw"]
d, e, t = call("turn", degrees=30)
expect("turn allowed while lost", not e, t[0][:160] if e else d.get("state"))
d = finish(30); dy = rel(truth()["yaw"], y0)
expect("turned 30 deg without the saved map", d and d.get("state") == "done" and 25 < dy < 35, f"state={d and d.get('state')} turned={dy:.0f}")
a = -truth()["yaw"]; p0 = truth()                                    # step toward the corridor (east) relative to the robot
d, e, t = call("step_to", forward_m=round(0.5 * math.cos(a), 2), left_m=round(0.5 * math.sin(a), 2))
d = finish(40); p1 = truth()
expect("step_to while lost = turn + straight drive", not e and d and d.get("state") == "done" and 0.35 < p1["x"] - p0["x"] < 0.65,
       (t[0][:160] if e else f"state={d and d.get('state')} dx={p1['x'] - p0['x']:.2f}"))
sim("/sim/kidnap", {"recovery_limit_m": 3.0, "recovery_m": 3.0, "lost": True})
d, e, t = call("turn", degrees=30)
expect("an optional gate budget, when set and used up, refuses with a plain reason", e and "주행 게이트" in t[0], t[0][:160] if t else "")
sim("/sim/kidnap", {"recovery_limit_m": 0.0, "recovery_m": 0.0, "dyaw_deg": 90 - math.degrees(truth()["yaw"]), "lost": True}); time.sleep(1)   # facing north, lost again
seen = []
d, e, t = call("go_to_place", place="437")
expect("go_to_place starts while lost (the task relocalizes first)", not e, t[0][:160] if e else d.get("state"))
seen += [ev["text"] for ev in ((d or {}).get("events") or [])]      # events returned with the start reply
t1 = time.time(); relocated = False
while not e and time.time() - t1 < 150:
    d = pump()
    if not relocated and any("위치를 다시 찾았습니다" in s for s in seen):
        relocated = True; sim("/sim/noise", {"profile": "off"})
    if d and d.get("state") not in ("running", None): break
expect("stood still first, then turned toward the goal side using the last estimate", any("위치를 다시 찾는 중" in s for s in seen)
       and any("마지막 추정 위치" in s and "지도상" in s for s in seen), [s for s in seen if "찾" in s or "지도상" in s][:4])
expect("relocalized by turning, then drove to the place", relocated and d and d.get("state") == "done"
       and [r["place"] for r in d.get("results") or [] if r["ok"]] == ["437"],
       f"state={d and d.get('state')} results={[(r['place'], r['ok'], r['end']) for r in (d or {}).get('results') or []]}")

# ---- 4. start failures seen on the real robot (18:18 / 18:23): refused while the previous drive settles, and blocked
# right after planning. The brain must wait and retry the SAME leg, never skip ahead or fail the whole task.
call("cancel_task"); time.sleep(1); sim("/sim/reset_stop", {})
sim("/sim/noise", {"profile": "off"}); sim("/sim/teleport", {"x": 2.5, "y": -0.3, "yaw": 0.0})
sim("/sim/start_failures", {"refuse": ["다른 주행 작업이 진행 중입니다."],
                            "block": ["위치·CAN 차체 연결·센서 상태와 경로 유효시간(30초)을 확인하세요.", "주행 준비 상태가 바뀌었습니다. 다시 확인하세요."]})
seen = []
d, e, t = call("patrol", places=["437", "여자 화장실"], look_for_objects=False)
d = finish(150)
res = (d or {}).get("results") or []
expect("blocked right after start -> waited and retried the same leg", sum("출발 직후 막혔습니다" in s for s in seen) == 2, [s for s in seen if "막혔" in s][:2])
expect("refused start ('다른 주행 작업') retried, task not failed", not any(s.startswith("실패:") for s in seen) and d and d.get("state") == "done", f"state={d and d.get('state')}")
expect("both places reached, none skipped", [r["place"] for r in res] == ["437", "여자 화장실"] and all(r["ok"] for r in res),
       [(r["place"], r["ok"], r["end"]) for r in res])
sim("/sim/noise", {"profile": "off"})
print(f"\n{sum(v for _, v in R)}/{len(R)} passed")
sys.exit(0 if all(v for _, v in R) else 1)
