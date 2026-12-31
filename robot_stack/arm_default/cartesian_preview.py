"""File-only small Cartesian target planning. No CAN, enable or actuator imports."""
from pathlib import Path
import argparse,copy,json,time
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import default_pose as d
from clearance import ClearanceGate
from live_preview import build as joint_plan

MAX_DRAG_M=.05
MAX_JOINT_DELTA=np.radians(10)

def solve_target(gate,start,offsets,limits,target):
    target=np.asarray(target,dtype=float)
    if target.shape!=(3,) or not np.isfinite(target).all():raise ValueError('목표 XYZ는 유한한 3개 숫자여야 합니다.')
    q0=np.asarray(start)+offsets;initial=gate.transforms(q0)['grasp_tcp']
    distance=float(np.linalg.norm(target-initial[:3,3]))
    if distance>MAX_DRAG_M+1e-9:raise ValueError('한 번에 최대 5cm까지만 조정할 수 있습니다. 현재 위치에서 다시 시작하세요.')
    if distance<.0005:raise ValueError('목표 이동량이 0.5mm보다 작습니다.')
    lower=np.maximum(limits[:,0]+1e-6,q0-MAX_JOINT_DELTA)
    upper=np.minimum(limits[:,1]-1e-6,q0+MAX_JOINT_DELTA)
    if np.any(q0<=lower) or np.any(q0>=upper):raise ValueError('시작 관절이 제한에 너무 가깝습니다.')
    def residual(q):
        T=gate.transforms(q)['grasp_tcp']
        rot=Rotation.from_matrix(initial[:3,:3].T@T[:3,:3]).as_rotvec()
        return np.r_[T[:3,3]-target,.2*rot]
    solved=least_squares(residual,q0,bounds=(lower,upper),max_nfev=100,ftol=1e-10,xtol=1e-10,gtol=1e-10)
    T=gate.transforms(solved.x)['grasp_tcp'];position_error=np.linalg.norm(T[:3,3]-target)
    angle_error=np.linalg.norm(Rotation.from_matrix(initial[:3,:3].T@T[:3,:3]).as_rotvec())
    if position_error>.001 or angle_error>np.radians(.5):raise ValueError('현재 방향을 유지하며 도달할 수 없는 목표입니다. 더 가까운 위치로 조정하세요.')
    return solved.x-offsets,{'position_error_m':float(position_error),'orientation_error_rad':float(angle_error),'start_tcp_m':initial[:3,3].tolist(),'target_tcp_m':target.tolist()}

def build(source):
    began=time.perf_counter();arm=source['arm']
    _,_,offsets,_,limits=d.configuration();gate=ClearanceGate(d.MODEL)
    start=np.radians(d.six(arm['joints_deg'],'live start'))
    goal,ik=solve_target(gate,start,offsets,limits,source['target_tcp_m'])
    changed=copy.deepcopy(source);reference=copy.deepcopy(arm['reference'])
    changed['arm']['reference']['joints_deg']=np.degrees(goal).tolist()
    result=joint_plan(changed)
    # A drag is a local adjustment, never a large detour around the robot.
    if np.max(np.abs(np.radians(result['positions_deg'])-start))>MAX_JOINT_DELTA+1e-8:raise ValueError('우회 경로가 작은 위치 조정 범위를 넘습니다. 목표를 줄이세요.')
    points=np.asarray(result['tcp_base_m'])
    if np.max(np.linalg.norm(points-np.asarray(ik['start_tcp_m']),axis=1))>.055:raise ValueError('경로가 5cm 위치 조정 범위를 벗어납니다.')
    result.update(target_kind='cartesian',goal_reference=reference,cartesian=ik,calculation_s=time.perf_counter()-began)
    result['source_hashes']['cartesian_preview.py']=d.sha256(d.ROOT/'cartesian_preview.py')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if any(not path.resolve().is_relative_to(d.ROOT) for path in (a.source,a.out)):raise ValueError('navigation 폴더 밖 경로')
    result=build(json.loads(a.source.read_text()))
    with a.out.open('x') as f:json.dump(result,f,allow_nan=False)
