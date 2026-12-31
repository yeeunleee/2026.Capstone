"""Artifact and frame contracts shared by the server and offline tests."""
import math
from pathlib import Path

OPERATIONS=('generate','plan','check','execute')
PHASES=('approach','grasp','lift')

def checked_file(value, root, suffix):
    if not value:raise ValueError('Required input artifact is missing')
    p=Path(value).expanduser().resolve()
    if not p.is_relative_to(Path(root).resolve()):raise ValueError('Input artifacts must be under robot_stack/')
    if not p.is_file() or p.suffix!=suffix:raise ValueError(f'Expected existing {suffix} input: {p}')
    return str(p)

def validate(request, navigation_root, allow_motion=False):
    r=dict(request);op=r['operation']
    if op not in OPERATIONS:raise ValueError(f'operation must be one of {OPERATIONS}')
    if r['planning_frame']!='piper_base_link':
        raise ValueError('Use piper_base_link coordinates; Scout base_link/map coordinates require an explicit transform upstream')
    if r['stop_after'] not in PHASES:raise ValueError('Unknown stop_after phase')
    if not math.isfinite(r['confidence_threshold']) or not 0<=r['confidence_threshold']<=1:raise ValueError('confidence_threshold must be within [0,1]')
    if not math.isfinite(r['max_age_s']) or not 0<r['max_age_s']<=3600:raise ValueError('max_age_s must be within (0,3600]')
    if op in ('generate','plan'):r['object_path']=checked_file(r['object_path'],navigation_root,'.npz')
    if op=='plan':
        r['scene_path']=checked_file(r['scene_path'],navigation_root,'.npz')
        if len(r['start_joints'])!=6 or not all(math.isfinite(x) for x in r['start_joints']):raise ValueError('start_joints must be six finite MODEL joint values in radians')
    if op in ('check','execute'):r['plan_path']=checked_file(r['plan_path'],navigation_root,'.json')
    if op=='execute' and not allow_motion:raise ValueError('Execution disabled: start the server with allow_motion:=true to enable explicit execute goals')
    return r
