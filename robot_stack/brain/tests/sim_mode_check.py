"""Cleaning mode by voice/chat (2026-11-22): "청소 모드 켜/꺼", "탐지 모드 켜/꺼".
set_cleaning_mode(true) turns detection on and makes go_to_place / patrol look for trash by default; off cancels a
running cleaning task and turns detection off; set_detection(false) also ends cleaning mode; the mode is saved
(runs/brain_mode.json) and a cleaning task turns detection back on if someone switched it off.

Needs the virtual robot (:8090) and the skill server in sim mode (SKILL_URL, default :8765) on this machine.
usage: brain/.venv/bin/python -B brain/tests/sim_mode_check.py      (exit 0 = all passed). Touches only the virtual robot.
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from mcp_client import *
connect()
R = []
def expect(name, cond, detail=""):
    R.append((name, bool(cond))); print(f"{'PASS' if cond else 'FAIL'}  {name}  {str(detail)[:200]}")
def sim(path, body=None):
    if body is None: return json.loads(thor(f"curl -s -m3 127.0.0.1:8090{path}"))
    return json.loads(thor(f"curl -s -m3 -X POST -d '{json.dumps(body)}' 127.0.0.1:8090{path}"))
def detect(): return sim("/api/operator/state").get("detect_enabled")
def status(): return call("robot_status")[0] or {}

call("cancel_task"); time.sleep(1); sim("/sim/reset_stop", {}); sim("/sim/noise", {"profile": "off"})
sim("/sim/teleport", {"x": 2.5, "y": -0.3, "yaw": 0.0})

d, e, t = call("set_cleaning_mode", enabled=True)
expect("cleaning mode on turns detection on", not e and d.get("cleaning_mode") is True and detect() is True, t[0][:160] if e else d)
expect("robot_status reports cleaning mode", status().get("cleaning_mode") is True)
mode_file = json.loads(thor("cat ~/capstone_ws/robot_stack/brain_simcheck/runs/brain_mode.json 2>/dev/null || echo '{}'") or "{}")
expect("mode saved for restarts", mode_file.get("cleaning") is True, mode_file)

d, e, t = call("patrol", places=["437"])                       # look_for_objects left out -> follows the mode
expect("patrol without look_for_objects follows cleaning mode", not e and d.get("look_for_objects") is True, t[0][:160] if e else d.get("look_for_objects"))
time.sleep(2)
d, e, t = call("set_cleaning_mode", enabled=False)
time.sleep(1.5); w = call("wait_for_task", timeout_s=5)[0] or {}
expect("cleaning mode off cancels the cleaning task and turns detection off",
       not e and d.get("cancelled_task") and w.get("state") == "cancelled" and detect() is False and status().get("cleaning_mode") is False,
       t[0][:160] if e else (d, w.get("state"), detect()))

d, e, t = call("go_to_place", place="437")
expect("with cleaning mode off, go_to_place does not look for trash", not e and d.get("look_for_objects") is False, t[0][:160] if e else d.get("look_for_objects"))
call("cancel_task"); time.sleep(2)

call("set_cleaning_mode", enabled=True); call("set_detection", enabled=False)
expect("set_detection(false) also ends cleaning mode", status().get("cleaning_mode") is False and detect() is False)

call("set_cleaning_mode", enabled=True); sim("/api/operator/detect", {"enabled": False})   # someone switched detection off
d, e, t = call("patrol", places=["437"])
expect("cleaning task turns detection back on", not e and d.get("look_for_objects") is True and detect() is True, t[0][:160] if e else detect())
call("cancel_task"); time.sleep(1); call("set_cleaning_mode", enabled=False)
print(f"\n{sum(v for _, v in R)}/{len(R)} passed")
sys.exit(0 if all(v for _, v in R) else 1)
