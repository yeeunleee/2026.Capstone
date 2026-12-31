"""Offline checks for nav2_baseline/deferred_startup.py and the launch wiring. No robot interfaces.
    cd ~/capstone_ws/robot_stack && source /opt/ros/jazzy/setup.bash && python3 diagnostics/check_deferred_startup.py
"""
import sys
from pathlib import Path
NAV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(NAV / 'nav2_baseline'))
ok = lambda c, m: (print('PASS', m) if c else (print('FAIL', m), sys.exit(1)))
import deferred_startup as D
from nav2_msgs.srv import ManageLifecycleNodes as M


class Fut:
    def __init__(self, success=None): self.success_value = success
    def done(self): return self.success_value is not None
    def result(self):
        r = M.Response(); r.success = self.success_value; return r


class Clock:
    t = 0.
    def __call__(self): return self.t


clock = Clock(); calls = []; futs = []
def call(cmd): calls.append(cmd); f = Fut(); futs.append(f); return f
s = D.Starter(call, clock)
def run(seconds, pose, ready=True):
    end = clock.t + seconds
    while clock.t < end: s.tick(pose, ready); clock.t += .5

run(30, False); ok(s.state == 'waiting_for_map_pose' and not calls, 'no map pose: Nav2 stays down, no lifecycle call (30 s)')
run(1., True); ok(not calls, 'map pose for 1 s: not yet (needs 2 s stable)')
run(.5, False); run(1.5, True); ok(not calls, 'pose flicker resets the stability timer')
run(1., True); ok(calls == [M.Request.STARTUP] and s.state == 'starting', 'stable map pose: STARTUP requested')
run(3., True); ok(len(calls) == 1, 'no duplicate request while waiting for the answer')
futs[-1].success_value = True; run(.5, True); ok(s.state == 'started', 'startup success -> started')
run(10, False); ok(s.state == 'started' and len(calls) == 1, 'later pose loss does not touch the lifecycle')

clock.t = 0.; calls.clear(); futs.clear(); s = D.Starter(call, clock)
run(2.5, True); futs[-1].success_value = False; run(.5, True)
ok(s.state == 'needs_reset', 'bringup failure -> reset before retry')
run(1.5, True); ok(calls[-1] == M.Request.RESET, 'RESET requested')
futs[-1].success_value = True; run(.5, True); ok(s.state == 'waiting_for_map_pose', 'after reset: wait again')
run(D.RETRY_S + 3, True); ok(calls[-1] == M.Request.STARTUP and s.attempts == 2, 'retry STARTUP after the retry delay')
futs[-1].success_value = False; run(.5, True); run(1.5, True); futs[-1].success_value = True; run(.5, True)
run(D.RETRY_S + 3, True); futs[-1].success_value = False; run(.5, True)
ok(s.state == 'failed' and s.attempts == D.MAX_ATTEMPTS, f'gives up after {D.MAX_ATTEMPTS} attempts')
n = len(calls); run(30, True); ok(len(calls) == n, 'no more calls after giving up')

clock.t = 0.; calls.clear(); futs.clear(); s = D.Starter(call, clock)
run(2.5, True); run(D.CALL_TIMEOUT_S + 1, True); ok(s.state in ('needs_reset', 'waiting_for_map_pose') or calls[-1] == M.Request.RESET, 'unanswered startup times out into reset')
run(5., True, ready=False); ok(True, 'service not ready: no crash')

# launch wiring: CRICA -> autostart false + starter; rtabmap -> autostart true, no starter
from launch import LaunchContext
from launch.actions import ExecuteProcess, IncludeLaunchDescription
import importlib.util
spec = importlib.util.spec_from_file_location('loc_launch', NAV / 'nav2_baseline/launch/localization.launch.py')
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
ok(L.generate_launch_description() is not None, 'localization.launch.py builds')
def ctx(backend):
    c = LaunchContext(); c.launch_configurations.update({'localization_backend': backend, 'map_id': 'm', 'database': '/tmp/x.db'}); return c
inc = L.nav2_bringup(ctx('cricavpr_efficientloftr_opt_fp16'))[0]
args = dict((k[0].text if hasattr(k[0], 'text') else str(k), v[0].text if hasattr(v[0], 'text') else str(v)) for k, v in inc.launch_arguments)
ok(isinstance(inc, IncludeLaunchDescription) and args.get('autostart') == 'false', f'CRICA: Nav2 autostart false ({args})')
inc = L.nav2_bringup(ctx('rtabmap'))[0]
args = dict((k[0].text if hasattr(k[0], 'text') else str(k), v[0].text if hasattr(v[0], 'text') else str(v)) for k, v in inc.launch_arguments)
ok(args.get('autostart') == 'true', 'rtabmap: Nav2 autostart true (unchanged)')
acts = L.optional_localizer(ctx('cricavpr_efficientloftr_opt_fp16'))
def flat(cmd):
    out = []
    for part in cmd:
        for sub in (part if isinstance(part, (list, tuple)) else [part]): out.append(str(getattr(sub, 'text', sub)))
    return ' '.join(out)
cmds = [flat(a.cmd) if isinstance(a, ExecuteProcess) else '' for a in acts]
ok(any('deferred_startup.py' in c for c in cmds), 'CRICA: deferred starter launched with the localizer')
ok(L.optional_localizer(ctx('rtabmap')) == [], 'rtabmap: no localizer, no starter')
print('ALL PASS')
