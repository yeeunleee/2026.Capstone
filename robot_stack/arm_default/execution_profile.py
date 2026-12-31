"""Pure trajectory timing and execution validation. No device access."""
import math
import numpy as np

MAX_SPEED=.6
MAX_ACCELERATION=.8
MAX_JERK=4.
START_POSE_TOLERANCE_RAD = .005
REQUESTED_SPEEDUP=60
TARGET_MOVE_SECONDS=12.
TARGET_TOTAL_SECONDS=15.
RECOVERY_LIMITS=(.12,.2,1.)
DRAG_LIMITS=(.03,.01,.05)
SPEED_FACTOR_RANGE=(.25,3.)   # operator speed multiplier for joint moves; 1 = the default slow profile

def segment_duration(delta,velocity=MAX_SPEED,acceleration=MAX_ACCELERATION,jerk=MAX_JERK):
    distance=float(np.max(np.abs(delta)))
    return max(.1,1.875*distance/velocity,math.sqrt(5.78*distance/acceleration),(60*distance/jerk)**(1/3))

def speed_factor(plan):
    f=plan.get('speed_factor',1.)
    if f is None:f=1.
    if type(f) not in (int,float) or not math.isfinite(f) or not SPEED_FACTOR_RANGE[0]<=f<=SPEED_FACTOR_RANGE[1]:raise ValueError('속도 배율은 0.25~3배만 허용합니다.')
    return float(f)
def profile_limits(plan):
    # time scaling by f multiplies velocity by f, acceleration by f^2 and jerk by f^3 along the same path
    if plan.get('target_kind')=='cartesian':return DRAG_LIMITS
    f=speed_factor(plan)
    return (MAX_SPEED,MAX_ACCELERATION,MAX_JERK) if f==1. else (MAX_SPEED*f,MAX_ACCELERATION*f*f,MAX_JERK*f**3)
def retime_waypoints(waypoints,recovery_segments=0,cartesian=False,speed=1.):
    limits=DRAG_LIMITS if cartesian else (MAX_SPEED,MAX_ACCELERATION,MAX_JERK)
    spans=[segment_duration(b-a,*(RECOVERY_LIMITS if i<recovery_segments and not cartesian else limits)) for i,(a,b) in enumerate(zip(waypoints[:-1],waypoints[1:]))]
    minimum=sum(spans)
    # Short local moves stay quick. Longer returns use a 12s motion target.
    target=TARGET_MOVE_SECONDS if not cartesian and np.max(np.abs(waypoints[-1]-waypoints[0]))>=math.radians(15) else minimum
    stretch=max(1.,target/minimum) if minimum else 1.
    # speed factor: normal segments faster/slower; initial-overlap recovery segments keep their own slow limits
    return [span*stretch/(1. if cartesian or i<recovery_segments else speed) for i,span in enumerate(spans)],minimum

def sample_at(segments,seconds):
    segment=segments[-1]
    for item in segments:
        if seconds<=item['start_s']+item['duration_s']:
            segment=item;break
    u=float(np.clip((seconds-segment['start_s'])/segment['duration_s'],0,1))
    blend=10*u**3-15*u**4+6*u**5
    a=np.radians(segment['start_deg']);b=np.radians(segment['end_deg'])
    return a+(b-a)*blend

def validate_execution_plan(plan,allow_initial_overlap=False):
    if plan.get('status')=='escape_candidate':
        from recovery_guard import validate_recovery
        validate_recovery(plan,allow_initial_overlap)
    elif plan.get('status')=='forced':
        # operator-forced straight joint path: collision rule deliberately skipped, timing/limits checks below still apply
        if plan.get('force_requested') is not True or plan.get('target_kind')=='cartesian':raise ValueError('강제 실행 요청이 없는 경로입니다.')
    elif plan.get('status')!='clear':raise ValueError('검증되지 않은 경로 실행 차단')
    elif not plan.get('escape_rule',{}).get('accepted_for_preview') or any(s['violations'] for s in plan['sample_checks']):
        raise ValueError('전체 경로 충돌 검사가 통과되지 않았습니다.')
    caps=profile_limits(plan)
    if (plan.get('max_velocity_rad_s'),plan.get('max_acceleration_rad_s2'),plan.get('max_jerk_rad_s3'))!=caps:
        raise ValueError('속도 프로파일이 바뀌었습니다. 경로를 다시 계산하세요.')
    segments=plan.get('motion_segments');cursor=0.;previous=None
    if not segments:raise ValueError('실행용 시간 정보가 없습니다. 다시 계산하세요.')
    recovery_count=plan.get('recovery_segment_count',0)
    if type(recovery_count) is not int or not 0<=recovery_count<=len(segments) or plan.get('status')=='escape_candidate' and recovery_count==0:raise ValueError('탈출 구간 수 오류')
    for index,seg in enumerate(segments):
        velocity,acceleration,jerk=RECOVERY_LIMITS if index<recovery_count and plan.get('target_kind')!='cartesian' else caps
        a=np.radians(seg['start_deg']);b=np.radians(seg['end_deg']);span=float(seg['duration_s'])
        if a.shape!=(6,) or b.shape!=(6,) or not np.isfinite([a,b]).all() or not math.isfinite(span) or span<=0:raise ValueError('유효하지 않은 궤적 구간')
        if abs(seg['start_s']-cursor)>1e-8 or previous is not None and np.max(np.abs(a-previous))>1e-8:raise ValueError('불연속 궤적')
        distance=float(np.max(np.abs(b-a)))
        if 1.875*distance/span>velocity+1e-8 or 5.774*distance/span**2>acceleration+1e-8 or 60*distance/span**3>jerk+1e-8:raise ValueError('속도·가속도·저크 한계 초과')
        cursor+=span;previous=b
    if abs(cursor-plan['duration_s'])>1e-8:raise ValueError('경로 시간 불일치')
    times=np.asarray(plan['time_s']);q=np.radians(plan['positions_deg'])
    if times.ndim!=1 or q.shape!=(len(times),6) or not np.isfinite(q).all() or not np.isfinite(times).all() or np.any(np.diff(times)<=0):raise ValueError('유효하지 않은 경로 시각')
    if recovery_count and (not 0<=plan.get('recovery_end_sample',-1)<len(times) or abs(times[plan['recovery_end_sample']]-sum(x['duration_s'] for x in segments[:recovery_count]))>1e-6):raise ValueError('탈출 시간 경계 불일치')
    if abs(times[0])>1e-8 or abs(times[-1]-cursor)>1e-8:raise ValueError('경로 시간 범위 불일치')
    if np.max(np.abs(np.diff(q,axis=0)))>math.radians(.05)+1e-8:raise ValueError('검사 간격 초과')
    for stamp,position in zip(times,q):
        if np.max(np.abs(sample_at(segments,float(stamp))-position))>1e-7:raise ValueError('검사 경로와 실행 경로 불일치')
    if np.max(np.abs(q[0]-np.radians(plan['start_deg'])))>1e-8 or np.max(np.abs(q[-1]-np.radians(plan['goal_deg'])))>1e-8:raise ValueError('시작·목표 불일치')
    return segments
