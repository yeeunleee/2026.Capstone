"""Preview and guarded execution through external MoveIt/trajectory controllers.
Never opens CAN or enables a motor. Missing validation disables execution.
"""
import hashlib,json,math,secrets,threading,time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
NAMES=[f'joint{i}' for i in range(1,7)]

def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

def validate_points(points,limits,start,goal):
    if not points or len(points)>5000:raise ValueError('잘못된 궤적 크기')
    last=-1.
    for p in points:
        q=p['positions'];t=p['time']
        if len(q)!=6 or not all(math.isfinite(x) for x in q) or not math.isfinite(t) or t<=last:raise ValueError('궤적 값 또는 시간 오류')
        if any(not lo-1e-6<=x<=hi+1e-6 for x,(lo,hi) in zip(q,limits)):raise ValueError('궤적 관절 한계 초과')
        if last>=0:
            speed=np.max(np.abs(np.array(q)-previous)/(t-last))
            if speed>math.radians(8):raise ValueError('궤적 속도 제한 8 deg/s 초과')
        previous=np.array(q);last=t
    if np.max(np.abs(np.array(points[0]['positions'])-start))>math.radians(.5):raise ValueError('궤적 시작 자세 불일치')
    if np.max(np.abs(np.array(points[-1]['positions'])-goal))>math.radians(.5):raise ValueError('궤적 목표 자세 불일치')
    if last>180:raise ValueError('궤적 시간 180초 초과')

class ReturnDefault:
    def __init__(self,arm,base_check,mounting_mode="mobile"):
        if mounting_mode not in ('mobile','fixed'):raise ValueError('Unknown arm mounting mode')
        self.mounting_mode=mounting_mode
        self.arm=arm;self.base_check=(lambda:True) if mounting_mode=='fixed' else base_check;self.lock=threading.RLock();self.node=None
        self.plan_client=None;self.action_client=None;self.import_error=None
        self.state='idle';self.reason='경로 미리보기를 먼저 만드세요.';self.plan=None;self.owner=None
        self.lease=0.;self.goal_handle=None;self.progress=0.;self.action_ready=False;self.planner_ready=False
    def bind(self,node):
        self.node=node
        try:
            from moveit_msgs.srv import GetMotionPlan
            from control_msgs.action import FollowJointTrajectory
            from rclpy.action import ActionClient
            self.plan_client=node.create_client(GetMotionPlan,'/plan_kinematic_path')
            self.action_client=ActionClient(node,FollowJointTrajectory,'/piper_controller/follow_joint_trajectory')
        except ImportError as e:self.import_error=str(e)
    def refresh(self):
        self.planner_ready=bool(self.plan_client and self.plan_client.service_is_ready())
        self.action_ready=bool(self.action_client and self.action_client.server_is_ready())
    def validation_blockers(self):
        blockers=[];path=ROOT/'planning/validation.json'
        try:v=json.loads(path.read_text())
        except (OSError,ValueError):v={}
        if v.get('model_sha256')!=self.arm.model.hash:blockers.append('팔 모델 검증 필요')
        for field,label in [('arm_model_verified','팔 모델과 실기구 검증'),('base_mount_verified','고정 스탠드·바닥 충돌 형상 검증' if self.mounting_mode=='fixed' else '차체 장착 위치 검증'),('camera_tool_geometry_verified','카메라·그리퍼·케이블 충돌 형상 검증'),('scene_verified','주변 환경 충돌 장면 검증'),('controller_verified','팔 궤적 컨트롤러·취소/정지 동작 검증')]:
            if v.get(field) is not True:blockers.append(label+' 필요')
        if self.mounting_mode=='mobile':
            try:
                tray=json.loads((ROOT/'planning/tray_geometry.json').read_text())
                required=[tray.get('tray_floor_z'),tray.get('clearance_margin')]
                for side in ('left_lip','right_lip'):
                    lip=tray.get(side,{})
                    required.extend(lip.get(key) for key in ('inner_face_y','top_z','x_min','x_max','thickness'))
                if tray.get('measured') is not True or any(type(x) not in (int,float) or not math.isfinite(x) for x in required):
                    blockers.append('트레이 양옆 턱 실측 치수 필요')
            except (OSError,ValueError,TypeError):blockers.append('트레이 양옆 턱 실측 치수 필요')
        calibration=ROOT.parents[1]/'rgbd_capture/calibration/handeye.json'
        try:c=json.loads(calibration.read_text())
        except (OSError,ValueError):c={}
        if c.get('verified') is not True:blockers.append('손목 카메라 보정 검증 필요')
        if not self.planner_ready:blockers.append('MoveIt 계획 서버 연결 필요')
        if not self.action_ready:blockers.append('FollowJointTrajectory 컨트롤러 연결 필요')
        if not self.base_check():blockers.append('차체 정지 피드백 확인·수동 조종 해제 필요')
        return blockers
    def snapshot(self):
        with self.lock:
            return {'mounting_mode':self.mounting_mode,'state':self.state,'reason':self.reason,'progress':round(self.progress,3),
                'blockers':self.validation_blockers(),'plan':self.public_plan(),
                'executing':self.state in ('starting','executing','settling')}
    def public_plan(self):
        if not self.plan:return None
        p=self.plan
        return {k:p[k] for k in ['id','kind','checked','duration','preview','start_deg','goal_deg','blockers']}
    def busy(self):return self.state in ('planning','starting','executing','settling')
    def preview(self,owner):
        with self.lock:
            if self.busy():raise ValueError('이미 계획 또는 복귀 중입니다.')
            self.state='planning';self.owner=owner;self.plan=None;self.progress=0
        try:
            a=self.arm.snapshot()
            if not a['capture_ready']:raise ValueError('팔의 최신 정상 피드백과 정지 상태가 필요합니다.')
            ref=a['reference']
            if not ref:raise ValueError('default 자세를 먼저 저장하세요.')
            if ref['model_sha256']!=self.arm.model.hash:raise ValueError('저장 자세의 모델이 바뀌었습니다.')
            start=np.radians(a['joints_deg']);goal=np.radians(ref['joints_deg'])
            limits=np.radians(a['limits_deg']);limits[5]=[max(limits[5][0],-math.radians(120)),min(limits[5][1],math.radians(120))]
            for q in [start,goal]:
                if not np.isfinite(q).all() or any(not lo<=v<=hi for v,(lo,hi) in zip(q,limits)):raise ValueError('현재 또는 목표 자세가 관절 한계를 벗어납니다.')
            blockers=self.validation_blockers();checked=False;trajectory=None
            if self.planner_ready:
                trajectory,points=self.moveit_plan(start,goal)
                validate_points(points,limits,start,goal)
                checked=not blockers
                kind='MoveIt 충돌 검사 경로' if checked else 'MoveIt 팔 모델 경로 · 설치환경 미검증 · 실행 불가'
            else:
                # Display-only quintic interpolation; never executable.
                duration=max(2.,float(np.max(np.abs(goal-start)))/math.radians(3)*1.875)
                points=[{'positions':(start+(goal-start)*(10*t**3-15*t**4+6*t**5)).tolist(),'time':t*duration} for t in np.linspace(0,1,61)]
                kind='참고 보간 · 충돌 미검증 · 실행 불가'
            preview=[]
            sampled=points[::max(1,len(points)//50)]
            if sampled[-1] is not points[-1]:sampled.append(points[-1])
            for point in sampled:
                preview.append(self.arm.model.fk(np.degrees(point['positions']))['points_m'])
            with self.lock:
                self.plan={'id':secrets.token_urlsafe(18),'kind':kind,'checked':checked,'duration':points[-1]['time'],
                    'preview':preview,'start_deg':np.degrees(start).tolist(),'goal_deg':np.degrees(goal).tolist(),
                    'blockers':blockers,'created':time.monotonic(),'reference_hash':fingerprint(ref),'trajectory':trajectory,'points':points}
                self.state='ready' if checked else 'blocked';self.reason=kind
                return self.public_plan()
        except Exception as e:
            with self.lock:self.state='failed';self.reason=str(e)
            raise ValueError(str(e))
    def wait(self,future,timeout):
        deadline=time.monotonic()+timeout
        while not future.done() and time.monotonic()<deadline:time.sleep(.02)
        if not future.done():future.cancel();raise ValueError('계획/제어 서버 응답 시간 초과')
        return future.result()
    def moveit_plan(self,start,goal):
        from moveit_msgs.srv import GetMotionPlan
        from moveit_msgs.msg import Constraints,JointConstraint
        req=GetMotionPlan.Request();m=req.motion_plan_request;m.group_name='piper_arm'
        m.pipeline_id='ompl';m.planner_id='RRTConnect'
        m.workspace_parameters.header.frame_id='world'
        m.workspace_parameters.min_corner.x=-2.;m.workspace_parameters.min_corner.y=-2.;m.workspace_parameters.min_corner.z=-2.
        m.workspace_parameters.max_corner.x=2.;m.workspace_parameters.max_corner.y=2.;m.workspace_parameters.max_corner.z=2.
        m.start_state.joint_state.name=NAMES;m.start_state.joint_state.position=start.tolist();m.start_state.is_diff=False
        c=Constraints();c.name='navigation_default'
        for name,q in zip(NAMES,goal):
            j=JointConstraint();j.joint_name=name;j.position=float(q);j.tolerance_above=.003;j.tolerance_below=.003;j.weight=1.;c.joint_constraints.append(j)
        m.goal_constraints=[c];m.allowed_planning_time=3.;m.num_planning_attempts=3;m.max_velocity_scaling_factor=.03;m.max_acceleration_scaling_factor=.03
        response=self.wait(self.plan_client.call_async(req),6).motion_plan_response
        if response.error_code.val!=1:raise ValueError('MoveIt 계획 실패: '+str(response.error_code.val))
        t=response.trajectory.joint_trajectory
        if t.joint_names!=NAMES:raise ValueError('컨트롤러 관절 순서 불일치')
        points=[{'positions':list(p.positions),'time':p.time_from_start.sec+p.time_from_start.nanosec/1e9} for p in t.points]
        return t,points
    def execute(self,owner,identifier):
        with self.lock:
            p=self.plan
            if self.state!='ready' or not p or not p['checked'] or p['id']!=identifier or owner!=self.owner:raise ValueError('현재 로그인에서 검증된 경로를 먼저 계획하세요.')
            if self.validation_blockers():raise ValueError('검증 또는 연결 조건이 바뀌었습니다.')
            if time.monotonic()-p['created']>30:raise ValueError('계획이 만료됐습니다. 다시 계획하세요.')
            a=self.arm.snapshot()
            if not a['capture_ready'] or a['status']['control_mode']!=1:raise ValueError('팔 정지·정상 상태와 CAN 제어 모드가 필요합니다. 자동 활성화하지 않습니다.')
            if fingerprint(a['reference'])!=p['reference_hash']:raise ValueError('default가 변경됐습니다. 다시 계획하세요.')
            if max(abs(q-r) for q,r in zip(a['joints_deg'],p['start_deg']))>.5:raise ValueError('시작 자세가 바뀌었습니다. 다시 계획하세요.')
            if not self.base_check():raise ValueError('이동 베이스의 정지·수동 조종 해제가 필요합니다.')
            self.state='starting';self.reason='컨트롤러에 검증된 궤적 전달';self.lease=time.monotonic()+.8
            threading.Thread(target=self._execute,args=(p,),daemon=True).start()
    def heartbeat(self,owner):
        with self.lock:
            if owner!=self.owner:raise ValueError('복귀 실행 소유자가 아닙니다.')
            self.lease=time.monotonic()+.8
    def cancel(self,reason='사용자 취소'):
        with self.lock:
            if self.state in ('starting','executing','settling'):
                self.state='cancelled';self.reason=reason
                if self.goal_handle:self.goal_handle.cancel_goal_async()
    def _execute(self,p):
        try:
            from control_msgs.action import FollowJointTrajectory
            goal=FollowJointTrajectory.Goal();goal.trajectory=p['trajectory']
            goal.goal_time_tolerance.sec=3
            handle=self.wait(self.action_client.send_goal_async(goal),3)
            with self.lock:
                self.goal_handle=handle
                if self.state=='cancelled':handle.cancel_goal_async();return
                if not handle.accepted:raise ValueError('팔 컨트롤러가 궤적을 거부했습니다.')
                self.state='executing';self.reason='default 복귀 중'
            result=handle.get_result_async();start=time.monotonic()
            while not result.done():
                a=self.arm.snapshot()
                with self.lock:
                    if self.state=='cancelled':return
                    if time.monotonic()>self.lease or not a['connected'] or a['status']['arm_status']!=0 or a['status']['error_code']!=0 or a['status']['control_mode']!=1 or not self.base_check():
                        self.cancel('연결/로봇 상태/차체 정지 조건 이탈');return
                    self.progress=min(.98,(time.monotonic()-start)/max(.1,p['duration']))
                    if time.monotonic()-start>p['duration']+5:self.cancel('실행 시간 초과');return
                time.sleep(.05)
            if result.result().status!=4 or result.result().result.error_code!=0:raise ValueError('궤적 실행 실패 또는 취소')
            with self.lock:self.state='settling';self.reason='실제 도착과 정지 확인 중'
            end=time.monotonic()+3
            while time.monotonic()<end:
                a=self.arm.snapshot()
                with self.lock:
                    if self.state=='cancelled':return
                    if time.monotonic()>self.lease or not self.base_check():self.cancel('도착 확인 연결 끊김');return
                if a['capture_ready'] and max(abs(q-r) for q,r in zip(a['joints_deg'],p['goal_deg']))<.5:
                    with self.lock:self.state='arrived';self.reason='default 도착 확인 · 모든 관절 오차 < 0.5°';self.progress=1.
                    return
                time.sleep(.1)
            raise ValueError('컨트롤러 완료 후 실제 자세 도착 확인 실패')
        except Exception as e:
            with self.lock:
                if self.goal_handle:self.goal_handle.cancel_goal_async()
                self.state='failed';self.reason=str(e)
