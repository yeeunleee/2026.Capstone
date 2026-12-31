"""Offline path preview. File inputs/outputs only; no ROS, CAN or motion transport."""
from pathlib import Path
import argparse,hashlib,json,math,time,copy
import numpy as np
from scipy.spatial.distance import cdist
import default_pose as d
from execution_profile import segment_duration,MAX_SPEED,MAX_ACCELERATION,MAX_JERK,REQUESTED_SPEEDUP,retime_waypoints,DRAG_LIMITS,TARGET_MOVE_SECONDS,TARGET_TOTAL_SECONDS,profile_limits,speed_factor
from clearance import ClearanceGate,box_clearance,ENVIRONMENT_EXCLUDED_LINKS


class EscapeCheck:
    """Every initially offending primitive must improve without new offenders."""
    def __init__(self, gaps):
        self.previous=np.asarray(gaps).copy()
        self.initial=self.previous.copy()
        self.best=np.minimum(self.previous,0)
        self.tolerance=1e-6  # one micrometre, bounded against best-ever clearance
        self.offending=self.initial < 0
        self.new_collision=False;self.worsened=False;self.finished=False

    def step(self,gaps):
        gaps=np.asarray(gaps)
        if gaps.shape!=self.initial.shape or not np.isfinite(gaps).all():raise ValueError('Invalid clearance vector')
        self.new_collision |= bool(np.any(gaps[~self.offending] < -1e-8))
        # Once a primitive has cleared its margin, re-entering it is a new violation.
        self.new_collision |= bool(np.any((self.previous >= 0)&(gaps < -1e-8)))
        active=self.offending & (self.previous < 0)
        self.worsened |= bool(np.any(gaps[active] < self.best[active]-self.tolerance))
        self.best=np.maximum(self.best,np.minimum(gaps,0))
        self.previous=gaps.copy();self.finished=bool(np.all(gaps>=0))

    def result(self):
        return {'initially_in_violation':bool(self.offending.any()),
                'new_violation':self.new_collision,'worsened':self.worsened,
                'final_clear':self.finished,
                'accepted_for_preview':self.finished and not self.new_collision and not self.worsened,
                'numerical_tolerance_m':self.tolerance,
                'execution_authorized':False}


def simplify_recovery(geometry,path,budget_s=2.):
    if len(path)<3:return path,{'before':len(path)-1,'after':len(path)-1}
    began=time.perf_counter();tracker=EscapeCheck(geometry.distances(path[0]));result=[path[0]];index=0;attempts=0
    while index<len(path)-1:
        for end in range(len(path)-1,index,-1):
            attempts+=1
            if attempts>128 or time.perf_counter()-began>budget_s:
                return path,{'before':len(path)-1,'after':len(path)-1,'fallback':'shortcut budget reached'}
            count=max(2,int(math.ceil(np.max(np.abs(path[end]-path[index]))/math.radians(.05)))+1)
            gaps,_=geometry.path_distances(np.linspace(path[index],path[end],count));trial=copy.deepcopy(tracker)
            for gap in gaps:
                trial.step(gap)
                if trial.new_collision or trial.worsened:break
            if not trial.new_collision and not trial.worsened:
                result.append(path[end]);index=end;tracker=trial;break
        else:return path,{'before':len(path)-1,'after':len(path)-1,'fallback':'no verified shortcut'}
    return result,{'before':len(path)-1,'after':len(result)-1,'verified_step_deg':.05,'calculation_s':time.perf_counter()-began}


class PathGeometry:
    def __init__(self,gate):
        self.gate=gate;self.names=list(gate.kin['collision_link_names'])
        self.centers={k:np.asarray([s['center'] for s in gate.spheres[k]]) for k in self.names}
        self.radii={k:np.asarray([s['radius'] for s in gate.spheres[k]]) for k in self.names}
        ignored=gate.kin.get('self_collision_ignore',{});buffers=gate.kin.get('self_collision_buffer',{})
        self.pairs=[(a,b,float(buffers.get(a,0))+float(buffers.get(b,0)))
                    for i,a in enumerate(self.names) for b in self.names[i+1:]
                    if b not in ignored.get(a,[]) and a not in ignored.get(b,[])]
        self.pair_radii={(a,b):self.radii[a][:,None]+self.radii[b][None,:]+buffer for a,b,buffer in self.pairs}

    def evaluate(self,q):
        frames=self.gate.transforms(q)
        points={k:self.centers[k]@frames[k][:3,:3].T+frames[k][:3,3] for k in self.names}
        gaps=[];violations=[];env_min=math.inf;self_min=math.inf
        for link in self.gate.environment_collision_links:
            for box in self.gate.boxes:
                distances=box_clearance(points[link],self.radii[link],box['center'],box['dims'])
                gaps.append(distances-box['margin_m']);minimum=float(distances.min());env_min=min(env_min,minimum)
                if minimum<box['margin_m']:
                    violations.append({'kind':'environment','link':link,'other':box['name'],'clearance_m':minimum,'required_m':box['margin_m']})
        for a,b,buffer in self.pairs:
            distances=cdist(points[a],points[b])-self.pair_radii[a,b]
            gaps.append(distances.reshape(-1));minimum=float(distances.min());self_min=min(self_min,minimum)
            if minimum<0:violations.append({'kind':'self','link':a,'other':b,'clearance_m':minimum,'required_m':0})
        return np.concatenate(gaps),{'violations':violations,'environment_min_m':env_min,'self_min_m':self_min},frames


def captured_aperture(arm):
    feedback = arm.get('gripper') or {}
    age, value = arm.get('gripper_age'), feedback.get('value')
    if (feedback.get('position_valid') is True and feedback.get('unit') == 'm'
            and type(age) in (int, float) and 0 <= age < .7
            and type(value) in (int, float) and 0 <= value <= .08):
        return value
    return None


def build(source):
    began=time.perf_counter()
    arm=source['arm']
    if not arm.get('capture_ready') or not arm.get('connected') or not 0<=arm.get('age',1)<.7:
        raise ValueError('최신 정상 관절 피드백과 정지 상태가 필요합니다.')
    reference=arm.get('reference')
    if not reference:raise ValueError('저장된 default 자세가 없습니다.')
    _,context,offsets,_,limits=d.configuration()
    if reference['model_sha256']!=d.sha256(d.ROOT/'config/capture_model.urdf'):
        raise ValueError('저장 default의 관절 모델이 달라졌습니다.')
    start=np.radians(d.six(arm['joints_deg'],'live start'))
    goal=np.radians(d.six(reference['joints_deg'],'saved default'))
    for q in [start+offsets,goal+offsets]:
        if np.any(q<limits[:,0]) or np.any(q>limits[:,1]):raise ValueError('시작 또는 목표 관절 한계 초과')
    from recovery_planner import return_geometry, escape, connect_clear
    geometry = return_geometry(d.MODEL, captured_aperture(arm))
    gate = geometry.gate
    start_model=start+offsets;goal_model=goal+offsets
    gaps=np.asarray(geometry.distances(goal_model))
    if np.any(gaps<0):
        keys=getattr(geometry,'keys',None);i=int(np.argmin(gaps));what=f' ({keys[i][1]}–{keys[i][2]} {gaps[i]*1000:.0f} mm)' if keys else ''
        raise ValueError('Goal violates the configured collision margins'+what)
    recovery,recovery_report=escape(geometry,start_model,goal_model,limits)
    if not recovery_report['found']:raise ValueError('Recovery search failed: '+recovery_report['reason'])
    recovery,shortcut=simplify_recovery(geometry,recovery)
    clear_path,connection=connect_clear(geometry,recovery[-1],goal_model,limits)
    waypoints=np.asarray(recovery+clear_path[1:])
    search={'recovery':{k:v for k,v in recovery_report.items() if k!='history'},'connection':connection,'recovery_shortcut':shortcut}
    return timed_result(source,arm,reference,gate,geometry,offsets,waypoints,len(recovery)-1,search,began)


def timed_result(source,arm,reference,gate,geometry,offsets,waypoints,recovery_count,search,began):
    """Time the waypoints (speed factor from source), sample them densely and run the batched clearance checks."""
    segments=[];times=[];duration=0.;recovery_end_sample=0;motion_segments=[]
    cartesian='target_tcp_m' in source
    speed=1. if cartesian else speed_factor(source)
    spans,minimum_duration=retime_waypoints(waypoints,recovery_count,cartesian,speed)
    velocity,acceleration,jerk=DRAG_LIMITS if cartesian else profile_limits({'speed_factor':speed})
    for segment,(a,b) in enumerate(zip(waypoints[:-1],waypoints[1:])):
        delta=b-a;amplitude=float(np.max(np.abs(delta)))
        span=spans[segment]
        motion_segments.append({'start_s':duration,'duration_s':span,'start_deg':np.degrees(a-offsets).tolist(),'end_deg':np.degrees(b-offsets).tolist()})
        count=max(3,int(math.ceil(amplitude/math.radians(.05)))+1)
        blend=np.linspace(0,1,count)
        # Uniform geometric sampling preserves 0.05-degree coverage without
        # oversampling the slow ends of the quintic timing profile.
        lower=np.zeros(count);upper=np.ones(count)
        for _ in range(40):
            mid=(lower+upper)/2;value=10*mid**3-15*mid**4+6*mid**5
            lower=np.where(value<blend,mid,lower);upper=np.where(value>=blend,mid,upper)
        u=(lower+upper)/2;u[0]=0.;u[-1]=1.
        q=a[None,:]+blend[:,None]*delta
        segments.append(q if segment==0 else q[1:]);times.extend((duration+u*span).tolist() if segment==0 else (duration+u[1:]*span).tolist())
        duration+=span
        if segment<recovery_count:recovery_end_sample=len(times)-1
    model_path=np.concatenate(segments);path=model_path-offsets
    gaps_batch,tcp=geometry.path_distances(model_path)
    tracker=EscapeCheck(gaps_batch[0]);checks=[];first_blocked=None
    env_count = sum(kind == 'environment' for kind, _, _, _ in geometry.keys)
    for i,gaps in enumerate(gaps_batch):
        tracker.step(gaps);violations=[]
        for k in np.flatnonzero(gaps<0):
            kind,link,other,margin=geometry.keys[k]
            violations.append({'kind':kind,'link':link,'other':other,'clearance_m':float(gaps[k]+margin),'required_m':margin})
        checks.append({'violations':violations,'environment_min_m':float(min(gaps[k]+geometry.keys[k][3] for k in range(env_count))),'self_min_m':float(gaps[env_count:].min())})
        if violations and first_blocked is None:first_blocked=i
    rule=tracker.result();initial_bad=bool(checks[0]['violations'])
    normal=not any(c['violations'] for c in checks)
    recovering=initial_bad and rule['accepted_for_preview']
    status='clear' if normal else 'escape_candidate' if recovering else 'blocked'
    import os
    model_key=os.path.relpath(d.MODEL,d.ROOT)
    urdf_key=os.path.relpath(gate.kin['urdf_path'],d.ROOT)
    profile_path=d.ROOT.parents[1]/'grasp_pipeline/config/robot_profiles.json'
    hashes={**gate.source_hashes,model_key:d.sha256(d.MODEL),
            os.path.relpath(profile_path,d.ROOT):d.sha256(profile_path),
            'execution_profile.py':d.sha256(d.ROOT/'execution_profile.py'),
            'recovery_guard.py':d.sha256(d.ROOT/'recovery_guard.py'),
            'recovery_planner.py':d.sha256(d.ROOT/'recovery_planner.py'),
            urdf_key:d.sha256(gate.kin['urdf_path']),
            'clearance.py':d.sha256(d.ROOT/'clearance.py'),'live_preview.py':d.sha256(Path(__file__))}
    aperture = captured_aperture(arm)
    if aperture is not None:
        from capstone_curobo import cad_clearance
        sources = cad_clearance.collision_mesh_paths(gate.kin['urdf_path'])
        sources.add(Path(cad_clearance.__file__).resolve())
        hashes.update({os.path.relpath(p, d.ROOT): d.sha256(p) for p in sorted(sources)})
    return {'schema':'navigation.live_preview.v1','status':status,
        'method':'Constrained recovery search + collision-checked connection (RRT-Connect fallback) + batched dense validation',
        'search':search,
        'recovery_end_sample':recovery_end_sample,'calculation_s':time.perf_counter()-began,
        'collision_assumption':'User accepts current model placement and basket 1cm / Scout 3cm margins',
        'escape_check_scope':'Minimum clearance per link-obstacle or non-ignored self-collision link pair; no new offending pair, no deepening, no re-entry',
        'preview_only':True,'execution_authorized':False,'motion_commands_sent':False,
        'captured_at':source['captured_at'],'calculated_at':time.time(),
        'start_deg':arm['joints_deg'],'goal_deg':reference['joints_deg'],'goal_reference':reference,
        'duration_s':duration,'time_s':times,'positions_deg':np.degrees(path).tolist(),
        'tcp_base_m':tcp.tolist(),'sample_checks':checks,'first_violation_sample':first_blocked,
        'escape_rule':rule,'environment_excluded_links':list(ENVIRONMENT_EXCLUDED_LINKS),
        'collision_excluded_pairs': [list(pair) for pair in sorted(geometry.excluded_pairs)],
        'self_collision_checked':True,'self_collision_exclusions':'Copied model self_collision_ignore pairs',
        'max_joint_step_deg':float(np.max(np.abs(np.diff(np.degrees(path),axis=0)))),
        'max_velocity_rad_s':velocity,'max_acceleration_rad_s2':acceleration,'max_jerk_rad_s3':jerk,
        'recovery_segment_count':recovery_count,'speed_factor':None if cartesian else speed,'minimum_duration_s':minimum_duration,'target_motion_s':None if cartesian else TARGET_MOVE_SECONDS,'target_total_s':None if cartesian else TARGET_TOTAL_SECONDS,
        'requested_speedup':REQUESTED_SPEEDUP,'motion_segments':motion_segments,
        'gripper_assumption_m': .08 if aperture is None else aperture,
        'gripper_aperture_m': aperture, 'keep_gripper_open': source.get('keep_gripper_open') is True,
        'continuous_collision_certified':False,
        'source_hashes':hashes,'base_translation_m':d.read_json(d.ROOT/'assembly/scene.json')['display_mount_adjustment']['translation_m'],
        'limitations': (['Missing gripper feedback: fixed 80 mm preview only'] if aperture is None else [])
        + ['Cables, held object and live surroundings absent', 'Sampled check is not physical execution permission']}



def forced_direct(source,reason):
    """Operator-forced move (CAD/zero errors can make the model collide where the robot does not): a straight
    joint-space path from the live start to the goal, no collision search. Joint limits are still enforced and the
    dense clearance checks are still computed and reported; status 'forced' is executable only with force_requested."""
    began=time.perf_counter();arm=source['arm']
    if not arm.get('capture_ready') or not arm.get('connected') or not 0<=arm.get('age',1)<.7:
        raise ValueError('최신 정상 관절 피드백과 정지 상태가 필요합니다.')
    reference=arm.get('reference')
    if not reference:raise ValueError('저장된 default 자세가 없습니다.')
    if 'target_tcp_m' in source:raise ValueError('강제 실행은 관절 목표에만 허용합니다.')
    _,context,offsets,_,limits=d.configuration()
    start=np.radians(d.six(arm['joints_deg'],'live start'));goal=np.radians(d.six(reference['joints_deg'],'goal'))
    for q in [start+offsets,goal+offsets]:
        if np.any(q<limits[:,0]) or np.any(q>limits[:,1]):raise ValueError('시작 또는 목표 관절 한계 초과')
    from recovery_planner import return_geometry
    geometry = return_geometry(d.MODEL, captured_aperture(arm))
    gate = geometry.gate
    result=timed_result(source,arm,reference,gate,geometry,offsets,np.asarray([start+offsets,goal+offsets]),0,
                        {'forced':True,'reason':str(reason)[:300]},began)
    if result['status']!='clear':result['status']='forced'
    result.update(force_requested=True,forced_reason=str(reason)[:300],method='Operator-forced straight joint path (collision rule skipped; checks reported only)')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    for p in [args.source,args.out]:
        if not p.resolve().is_relative_to(d.ROOT.resolve()):raise ValueError('Preview files must remain inside arm_default')
    result=build(json.loads(args.source.read_text()))
    with args.out.open('x') as f:json.dump(result,f,allow_nan=False)
    print(json.dumps({'status':result['status'],'samples':len(result['positions_deg']),'duration_s':result['duration_s'],'first_violation_sample':result['first_violation_sample']}))
