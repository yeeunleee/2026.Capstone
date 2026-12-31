"""Explicit current-pose activation. No default target, reset, role or gripper writes."""
from pathlib import Path
import argparse,json,signal,sys,time,tomllib
from contextlib import ExitStack
import numpy as np
from execute_return import atomic,verify_lease
ROOT=Path(__file__).resolve().parent
# Torque-off rest exception, as yelee's piper_realsense arm_cli park start (2026-11-24): the folded arm sags J3
# slightly above its 0 deg upper limit. Only J3, only above the upper limit, only up to 3 deg, only with every joint
# off: the hold target is then 1 deg inside the limit, so enabling moves J3 by at most ~4 deg at 5 % speed.
J3_REST_MARGIN=np.radians(3.);ENTRY_INSET=np.radians(1.);TRACKING_LIMIT=.018

def start_target(session,p):
    q=np.asarray(p.joints,dtype=float);target=q.copy();recovered=[]
    for i,(v,(lo,hi)) in enumerate(zip(q,session.limits)):
        if lo<=v<=hi:continue
        if i==2 and not any(p.enabled) and hi<v<=hi+J3_REST_MARGIN:
            target[i]=hi-min(ENTRY_INSET,(hi-lo)/2);recovered.append(i);continue
        session.validate_pose(q.tolist(),0.)   # the usual 'outside validated software limits' error
    session.validate_pose(target.tolist(),0.)
    return target,recovered

def within_limits(session,q):
    return all(lo-1e-8<=v<=hi+1e-8 for v,(lo,hi) in zip(q,session.limits))

def activate(session,guard,report,save,clock=time.monotonic,sleep=time.sleep):
    session.validate_metadata();p=session.observe_pose();guard()
    if p.ctrl_mode not in (0,1):raise ValueError('티칭 해제 후 대기/CAN 상태가 필요합니다.')
    if any(p.enabled):raise ValueError('이미 활성화된 관절이 있습니다. 재활성화하지 않습니다.')
    start=np.asarray(p.joints,dtype=float);target,recovered=start_target(session,p)
    # Confirm a stationary measured pose before seeding the position controller.
    for _ in range(15):
        sleep(.02);guard();p=session.observe_pose()
        if p.ctrl_mode not in (0,1) or np.max(np.abs(np.asarray(p.joints)-start))>.003:raise ValueError('준비 중 자세/모드 변경')
    if recovered:
        report['j3_rest_recovery_deg']=[float(np.degrees(start[2])),float(np.degrees(target[2]))]
        report.update(state='activating',message=f'J3가 상한을 {np.degrees(start[2]-session.limits[2][1]):.1f}° 넘은 접힌 자세 · J3를 {np.degrees(target[2]):.1f}°로 넣으며 활성화')
    else:report.update(state='activating',message='현재 각도를 유지 목표로 설정 · 모터 활성화 준비')
    save(report);guard()
    report['motion_commands_sent']=True
    session.driver.set_speed_percent(5)
    session.driver.set_motion_mode(session.driver.OPTIONS.MOTION_MODE.J)
    guard();session.command(target.tolist(),0.,1.,move_gripper=False)
    guard();report['torque_commands_sent']=True;save(report)
    enabled_at=clock();session.driver.enable()
    history=[];deadline=clock()+(8 if recovered else 3)
    while clock()<deadline:
        guard();p=session.observe_pose();now=clock();q=np.asarray(p.joints)
        if p.ctrl_mode!=1:
            if p.ctrl_mode==0 and now-enabled_at<.25:sleep(.02);continue
            raise RuntimeError('CAN 제어 모드 전환 미확인')
        if recovered:   # each joint between its measured start and the target, with the normal following tolerance
            if np.max(np.maximum(np.maximum(np.minimum(start,target)-q,q-np.maximum(start,target)),0.))>TRACKING_LIMIT:raise RuntimeError('활성화 중 J3 진입 경로 이탈')
        elif np.max(np.abs(q-target))>.005:raise RuntimeError('활성화 중 자세 변화 0.005rad 초과')
        if all(p.enabled) and recovered and not within_limits(session,q):sleep(.02);continue   # J3 still moving inside
        if all(p.enabled):
            # Only count post-enable frames once the session verifies their age.
            try:p=session.pose(enabled_after=enabled_at,require_enabled=True)
            except RuntimeError as exc:
                if 'Waiting for fresh post-enable' not in str(exc):raise
                sleep(.02);continue
            history.append((now,np.asarray(p.joints)));history=[x for x in history if now-x[0]<=.6]
            if len(history)>10 and now-history[0][0]>=.5 and np.max(np.ptp([x[1] for x in history],axis=0))<.0005:
                report.update(state='completed',message='현재 자세 유지 확인 · 새 경로 계산 후 복귀 가능',progress=1.,hold_verified=True,joints_deg=np.degrees(p.joints).tolist())
                save(report);return
        else:history=[]
        sleep(.02)
    raise RuntimeError('모터 활성화·자세 유지 확인 시간 초과')

def run(folder):
    request=json.loads((folder/'request.json').read_text())
    if request.get('execute') is not True or request.get('operation')!='hold' or request.get('operator_confirmed') is not True:raise ValueError('명시적 자세 유지 활성화 요청 필요')
    sys.path.insert(0,str(ROOT/'execution_vendor'))
    from capstone_mobile.canbus import adapter_lock,find_adapter,require_link
    from capstone_mobile.piper import PiperSession
    cfg=tomllib.loads((ROOT/'config/execution_mobile.toml').read_text());stopped=[False]
    def stop(*_):stopped[0]=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def guard():
        if stopped[0]:raise RuntimeError('정지 요청')
        verify_lease(folder,request['token'])
    report={'state':'preflight','message':'현재 자세 유지 사전 검사','motion_commands_sent':False,'torque_commands_sent':False,'progress':0.}
    save=lambda r:atomic(folder/'state.json',r)
    with ExitStack() as stack:
        session=None
        try:
            guard();stack.enter_context(adapter_lock(cfg['piper']['adapter_serial']))
            interface=find_adapter(cfg['piper']['adapter_serial']);require_link(interface,cfg['piper']['bitrate'])
            session=PiperSession(interface,cfg);session.connect();guard()
            activate(session,guard,report,save)
        except Exception as exc:report.update(state='stopped' if report['motion_commands_sent'] else 'blocked',message=str(exc))
        finally:
            if session:
                if report['motion_commands_sent'] and report.get('state')!='completed':
                    try:
                        p=session.pose()
                        if p.ctrl_mode!=1:raise RuntimeError('CAN 모드 이탈')
                        session.command(list(p.joints),0.,1.,move_gripper=False);report['hold_command_sent']=True
                        if not all(p.enabled):raise RuntimeError('일부 관절 비활성화: 유지 불확실')
                    except Exception as exc:report.update(state='stop_unconfirmed',message='자세 유지 확인 불가 · 현장 상태 확인 필요',hold_error=str(exc))
                session.disconnect()
            save(report)
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true');parser.add_argument('--folder',type=Path,required=True);args=parser.parse_args()
    folder=args.folder.resolve()
    if not args.execute or not folder.is_relative_to(ROOT/'runs/physical-return'):parser.error('Explicit --execute and navigation execution folder required')
    print(json.dumps(run(folder),ensure_ascii=False))
