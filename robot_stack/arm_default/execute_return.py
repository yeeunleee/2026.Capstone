"""Explicit arm-only execution worker. Importing or validating never opens CAN."""
from pathlib import Path
import argparse,hashlib,json,math,signal,sys,time,tomllib
from contextlib import ExitStack
from collections import deque
import numpy as np
from execution_profile import validate_execution_plan,sample_at,MAX_SPEED,MAX_ACCELERATION,START_POSE_TOLERANCE_RAD

ROOT=Path(__file__).resolve().parent

def atomic(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,allow_nan=False));temp.replace(path)

_MODEL_CACHE={}   # 2026-12-03: model_context + YAML parse took ~250 ms and ran inside the 0.1 s control loop every 0.5 s
                  # ('제어 주기 지연'). Cached per exact model-file bytes; every source hash below is still re-checked each call.
def verify_hashes(plan):
    import default_pose as d
    key=hashlib.sha256(d.MODEL.read_bytes()).hexdigest()
    if key not in _MODEL_CACHE:
        from capstone_curobo import cad_clearance
        from capstone_curobo.physical import model_context
        from capstone_curobo.profiles import ROOT as profile_root
        context=model_context(d.MODEL)
        import yaml
        kin=yaml.safe_load(d.MODEL.read_text())['robot_cfg']['kinematics']
        urdf = Path(kin['urdf_path']).resolve()
        cad_files = cad_clearance.collision_mesh_paths(urdf)
        cad_files.add(Path(cad_clearance.__file__).resolve())
        _MODEL_CACHE.clear()
        _MODEL_CACHE[key] = (context['config_sha256'],
                             cad_files | {d.MODEL.resolve(), urdf, profile_root/'config/robot_profiles.json'})
    config_sha256,allowed=_MODEL_CACHE[key];context={'config_sha256':config_sha256}
    if plan.get('model_sha256',context['config_sha256'])!=context['config_sha256']:
        raise ValueError('Selected robot profile changed; recalculate the path')
    for name,digest in plan['source_hashes'].items():
        path=(ROOT/name).resolve()
        if (not path.is_relative_to(ROOT) and path not in allowed) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('검사 모델 변경: '+name)

def verify_lease(folder,token,clock=time.monotonic):
    stop = folder/'stop'
    if stop.exists():raise RuntimeError(stop.read_text().strip() or '사용자/감시기 정지 요청')
    lease=json.loads((folder/'lease.json').read_text())
    if lease.get('token')!=token or lease.get('allow') is not True or not 0<lease.get('deadline',0)-clock()<=2:
        raise RuntimeError('브라우저 실행 허용/연결 만료')
    if lease.get('base_safe') is not True:raise RuntimeError('차체 정지 확인 해제')

def verify_aperture(pose, planned_m, tolerance_m, keep_gripper_open=False):
    actual_m = pose.gripper_m
    if not (math.isfinite(actual_m) and 0 <= actual_m <= .08 and abs(actual_m - planned_m) <= tolerance_m):
        raise ValueError('그리퍼 실측 폭이 검사 경로와 다릅니다. 현재 상태에서 다시 계산하세요.')
    if keep_gripper_open and not pose.gripper_enabled:
        raise ValueError('그리퍼 개방 토크를 확인할 수 없습니다.')


def run(folder,*,session_factory=None,clock=time.monotonic,sleep=time.sleep):
    request=json.loads((folder/'request.json').read_text());plan=json.loads((folder/'plan.json').read_text())
    if request.get('execute') is not True or request.get('operator_confirmed') is not True:raise ValueError('명시적 실물 실행 확인 없음')
    if hashlib.sha256((folder/'plan.json').read_bytes()).hexdigest()!=request['plan_sha256']:raise ValueError('실행 경로 파일 변경')
    segments=validate_execution_plan(plan,request.get('allow_initial_overlap') is True);verify_hashes(plan)
    verify_lease(folder,request['token'],clock)
    if time.time()-plan['captured_at']>120:raise ValueError('캡처가 120초 이상 경과했습니다. 다시 계산하세요.')
    sys.path.insert(0,str(ROOT/'execution_vendor'))
    sys.path.insert(0,str(ROOT.parents[1]/'piper_realsense/src'))
    from capstone_mobile.canbus import adapter_lock,find_adapter,require_link
    from capstone_mobile.piper import PiperSession
    from recovery_planner import return_geometry
    import default_pose as d
    from capstone_curobo.cad_clearance import GRIPPER_APERTURE_TOLERANCE_M
    from capstone_curobo.profiles import execution_settings
    cfg=tomllib.loads((ROOT/'config/execution_mobile.toml').read_text())
    cfg.setdefault('piper',{}).update(execution_settings())
    aperture = plan.get('gripper_aperture_m')
    if type(aperture) not in (int, float) or not 0 <= aperture <= .08:
        raise ValueError('최신 그리퍼 폭을 포함해 경로를 다시 계산하세요.')
    forced = plan['status'] == 'forced'
    recovery=plan.get('status')=='escape_candidate'
    keep_gripper_open = plan.get('keep_gripper_open') is True
    if not forced:
        geometry = return_geometry(d.MODEL, aperture)
        _,_,offsets,_,_=d.configuration()
        gaps, _ = geometry.path_distances(np.radians(plan['positions_deg']) + offsets)
        if not recovery and np.any(gaps < 0):
            raise ValueError('실행 전 CAD 경로 재검사 실패')
    worsening=request.get('allow_initial_worsening') is True
    if worsening and (not recovery or request.get('allow_initial_overlap') is not True or request.get('max_initial_worsening_m')!='unlimited'):raise ValueError('초기 간섭 완전 허용 요청 검증 실패')
    measured_guard=target_guard=None
    if recovery:
        from recovery_guard import RecoveryGuard,MEASURED_RECOVERY_TOLERANCE_M
        checked=RecoveryGuard(gaps[0])
        for gap in gaps:checked.check(gap)
        checked.finish()
        measured_guard=RecoveryGuard(gaps[0],MEASURED_RECOVERY_TOLERANCE_M,getattr(geometry,'keys',None),worsening_budget_m=float('inf') if worsening else 0.);target_guard=RecoveryGuard(gaps[0],keys=getattr(geometry,'keys',None))
    trace=deque(maxlen=200)
    report={'state':'preflight' ,'motion_commands_sent':False,'progress':0.,'message':'실행 직전 상태 재확인'}
    atomic(folder/'state.json',report);armed=False;session=None;last_target=None;stop_signal=False
    def signal_stop(*_):
        nonlocal stop_signal
        stop_signal=True
    signal.signal(signal.SIGTERM,signal_stop);signal.signal(signal.SIGINT,signal_stop)
    def guard():
        if stop_signal:raise RuntimeError('프로세스 정지 요청')
        verify_lease(folder,request['token'],clock)
    adapter_scope=ExitStack()
    try:
        adapter_scope.enter_context(adapter_lock(cfg['piper']['adapter_serial']))
        interface=find_adapter(cfg['piper']['adapter_serial']);require_link(interface,cfg['piper']['bitrate'])
        session=(session_factory or PiperSession)(interface,cfg);session.connect()
        report['stage']='preflight';p=session.preflight();guard()
        report['observed_joints_deg']=np.degrees(p.joints).tolist()
        verify_aperture(p, aperture, GRIPPER_APERTURE_TOLERANCE_M, keep_gripper_open)
        if p.ctrl_mode!=1 or not all(p.enabled):raise ValueError('CAN 제어 모드와 6개 관절 활성화가 필요합니다. 자동 전환/활성화하지 않습니다.')
        start_error = np.asarray(p.joints) - np.radians(plan['start_deg'])
        if np.max(np.abs(start_error)) > START_POSE_TOLERANCE_RAD:
            report.update(code='START_POSE_CHANGED', start_error_deg=np.degrees(start_error).tolist())
            raise ValueError('시작 자세가 바뀌었습니다. 다시 계산하세요.')
        if any(r['max_velocity_rad_s']<plan['max_velocity_rad_s'] or r['max_acceleration_rad_s2']<plan['max_acceleration_rad_s2'] for r in session.limit_records):raise ValueError('펌웨어 속도/가속도 한계 초과')
        for q in np.radians(plan['positions_deg']):session.validate_pose(q,0.)
        if recovery:
            try:RecoveryGuard(gaps[0],MEASURED_RECOVERY_TOLERANCE_M,getattr(geometry,'keys',None)).check(geometry.distances(np.asarray(p.joints)+offsets))
            except ValueError as exc:
                report['preflight_clearance_failure']=getattr(exc,'details',{})
                raise ValueError('계산 이후 시작 자세의 간섭 상태가 달라졌습니다. 현재 자세로 다시 계산하세요.') from exc
        elif not forced and np.any(geometry.distances(np.asarray(p.joints)+offsets)<-1e-6):raise ValueError('현재 실측 관절 자세의 충돌 여유 부족')
        guard();last_target=np.asarray(p.joints);armed=True
        session.driver.set_speed_percent(10 if plan.get('target_kind')=='cartesian' else int(min(100,round(25*(plan.get('speed_factor') or 1.)))))
        session.command(last_target.tolist(),0.,1.,move_gripper=False)
        # The arm is already enabled. No enable/reset/gripper/role commands.
        started=clock();previous=started;last_saved=started;last_hash=started
        report.update(state='executing',initial_overlap_authorized=recovery,initial_worsening_authorized=worsening,max_initial_worsening_m='unlimited' if worsening else 0.,motion_commands_sent=True,message='저속 위치 조정 중' if plan.get('target_kind')=='cartesian' else 'default 복귀 중')
        atomic(folder/'state.json',report)
        while True:
            now=clock();guard()
            if now-previous>.1:raise RuntimeError('제어 주기 지연: 다음 목표 전송 중단')
            previous=now;p=session.pose(require_enabled=True)
            if p.ctrl_mode!=1:raise RuntimeError('CAN 제어 모드 이탈')
            verify_aperture(p, aperture, GRIPPER_APERTURE_TOLERANCE_M, keep_gripper_open)
            q=np.asarray(p.joints);elapsed=min(plan['duration_s'],now-started)
            target=sample_at(segments,elapsed)
            if np.max(np.abs(q-last_target))>.025 or np.max(np.abs(q-target))>.025:raise RuntimeError('경로 추종 오차 0.025rad 초과')
            trace.append({'elapsed_s':elapsed,'joints_deg':np.degrees(q).tolist(),'target_deg':np.degrees(target).tolist()})
            report.update(stage='measured_clearance',observed_joints_deg=np.degrees(q).tolist(),target_joints_deg=np.degrees(target).tolist(),elapsed_s=elapsed)
            if not forced:
                live_gaps, _ = geometry.path_distances(np.asarray([q, target]) + offsets)
                if recovery:
                    measured_guard.check(live_gaps[0])
                    report['stage']='target_clearance'
                    target_guard.check(live_gaps[1])
                elif np.any(live_gaps < -1e-6):
                    raise RuntimeError('실측 또는 다음 목표 자세의 충돌 여유 부족')
            report['stage']='tracking'
            if now-last_hash>.5:verify_hashes(plan);last_hash=now
            if clock() - now > .1:
                raise RuntimeError('충돌 검사 중 제어 주기 지연: 다음 목표 전송 중단')
            guard();session.command(target.tolist(),0.,1.,move_gripper=False);last_target=target
            if now-last_saved>.1:
                report.update(progress=elapsed/plan['duration_s'],elapsed_s=elapsed,joints_deg=np.degrees(q).tolist());atomic(folder/'state.json',report);last_saved=now
            if elapsed>=plan['duration_s']:break
            sleep(max(0.,.02-(clock()-now)))
        history=[];deadline=clock()+5
        while clock()<deadline:
            guard();p=session.pose(require_enabled=True);q=np.asarray(p.joints)
            if p.ctrl_mode!=1:raise RuntimeError('CAN 제어 모드 이탈')
            verify_aperture(p, aperture, GRIPPER_APERTURE_TOLERANCE_M, keep_gripper_open)
            if np.max(np.abs(q-last_target))>.025:raise RuntimeError('도착 확인 중 추종 오차 초과')
            if not forced and np.any(geometry.distances(q+offsets)<-1e-6):raise RuntimeError('도착 확인 중 충돌 여유 부족')
            now=clock();history.append((now,q));history=[x for x in history if now-x[0]<=.4]
            if np.max(np.abs(q-last_target))<.005 and len(history)>5 and now-history[0][0]>=.3 and np.max(np.ptp([x[1] for x in history],axis=0))<.0005:
                report.update(state='completed',progress=1.,message='목표 위치 실제 도착·정지 확인');break
            sleep(.02)
        else:raise RuntimeError('목표 도착·정지 확인 시간 초과')
    except BaseException as exc:
        report.update(state='stopped' if armed else 'blocked',message=str(exc),stop_cause=str(exc))
        report['feedback_trace']=list(trace)
        if hasattr(exc,'details'):report['clearance_failure']=exc.details
    finally:
        if session is not None:
            if armed:
                try:
                    p=session.pose(require_enabled=True)
                    if p.ctrl_mode!=1:raise RuntimeError('제어 모드 변경으로 위치 유지 전송 불가')
                    hold=list(p.joints)
                    report['hold_joints_deg']=np.degrees(hold).tolist()
                    session.command(hold,0.,1.,move_gripper=False)
                    report['hold_command_sent']=True
                except Exception as exc:report.update(state='stop_unconfirmed',hold_error=str(exc),message='정지 명령 전달을 확인할 수 없습니다. 현장 정지 장치를 사용하세요.')
            try:session.disconnect()
            except Exception as exc:report['disconnect_error']=str(exc)
        adapter_scope.close()
        report['motion_commands_sent']=armed;atomic(folder/'state.json',report)
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true');parser.add_argument('--folder',type=Path,required=True);args=parser.parse_args()
    folder=args.folder.resolve()
    if not folder.is_relative_to(ROOT/'runs/physical-return'):raise ValueError('실행 폴더 경로 오류')
    if not args.execute:
        plan=json.loads((folder/'plan.json').read_text());validate_execution_plan(plan);verify_hashes(plan);print(json.dumps({'validated':True,'motion_commands_sent':False}));raise SystemExit(0)
    result=run(folder);print(json.dumps(result));raise SystemExit(0 if result['state']=='completed' else 1)
