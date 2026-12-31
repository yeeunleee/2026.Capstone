"""File-only planning to a joint pose near the saved default (object mission: camera look-down). No CAN, enable or actuator imports.

Same planner and collision checks as live_preview (default return); only the goal joints differ. The plan keeps the
saved default as goal_reference, so the existing execution checks (start pose, default unchanged) still apply.
"""
from pathlib import Path
import argparse, copy, json, time
import default_pose as d
from live_preview import build as joint_plan, forced_direct

MAX_JOINT_DELTA_DEG = 40.   # wrist-sized moves near the default pose only


def build(source):
    began = time.perf_counter(); arm = source['arm']; reference = copy.deepcopy(arm['reference'])
    goal = [float(x) for x in source['target_joints_deg']]
    # free_joint_goal: a pose the operator set explicitly (operator page joint editor) - no 'near default' bound;
    # the planner's joint limits and collision checks below still apply in full
    free = bool(source.get('free_joint_goal'))
    if len(goal) != 6 or (not free and max(abs(g - r) for g, r in zip(goal, reference['joints_deg'])) > MAX_JOINT_DELTA_DEG):
        raise ValueError('목표 관절이 default 자세에서 40도 이상 떨어져 있습니다.')
    changed = copy.deepcopy(source); changed['arm']['reference']['joints_deg'] = goal
    force = free and bool(source.get('force_joint_goal'))   # operator chose 'force': skip the collision rule if it fails
    try:
        result = joint_plan(changed)
    except ValueError as exc:
        if not force: raise
        result = forced_direct(changed, exc)
    else:
        if force and result['status'] != 'clear':
            result = forced_direct(changed, f"collision check: {result['status']}")
    result.update(target_kind='joint_pose', goal_reference=reference, target_joints_deg=goal, free_joint_goal=free, calculation_s=time.perf_counter() - began)
    result['source_hashes']['pose_preview.py'] = d.sha256(d.ROOT / 'pose_preview.py')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--source', type=Path, required=True); p.add_argument('--out', type=Path, required=True); a = p.parse_args()
    if any(not path.resolve().is_relative_to(d.ROOT) for path in (a.source, a.out)): raise ValueError('navigation 폴더 밖 경로')
    result = build(json.loads(a.source.read_text()))
    with a.out.open('x') as f: json.dump(result, f, allow_nan=False)
    print(json.dumps({'status': result['status'], 'samples': len(result['positions_deg']), 'duration_s': result['duration_s']}))
