"""ROS action adapter for the dashboard's ONE shared planning/execution manager."""
import threading,time,uuid
from rclpy.action import ActionServer,GoalResponse,CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from navigation_arm_interfaces.action import ReturnToDefault
from physical_return import START_POSE_CHANGED
class ReturnAction:
    def __init__(self,node,arm,jobs,physical):
        self.arm,self.jobs,self.physical=arm,jobs,physical
        self.lock=threading.RLock();self.active=False;self.stop_requested=threading.Event()
        self.reserved_plan = None
        self.server=ActionServer(node,ReturnToDefault,'/arm/return_to_default',self.execute,goal_callback=self.goal,cancel_callback=self.cancel,callback_group=ReentrantCallbackGroup())
    def guard_web(self,path):
        if self.reserved_plan is not None:
            if path in ('/api/stop','/api/physical-return/stop'):
                self.physical.stop(reason='웹 화면에서 팔 정지 요청')
                self.stop_requested.set();return
            raise ValueError('배달 팔 동작 진행 중: 다른 실행·계획·설정 변경 차단')
        if self.active:
            if path in ('/api/stop','/api/physical-return/stop'):
                self.stop_requested.set();return
            if path=='/api/physical-return/heartbeat':return
            raise ValueError('ROS 복귀 Action 진행 중: 다른 실행·계획·설정 변경 차단')
    def goal(self,request):
        with self.lock,self.physical.lock:
            p=self.physical
            if self.reserved_plan is not None and (not self.reserved_plan or not request.execute
                                                   or request.plan_id != self.reserved_plan):
                return GoalResponse.REJECT
            if self.active or p.busy() or self.jobs.snapshot().get('state')=='running':return GoalResponse.REJECT
            if request.execute and not request.operator_confirmed:return GoalResponse.REJECT
            if p.owner and p.deadline>p.clock() and (not request.execute or request.plan_id!=self.jobs.snapshot().get('id')):return GoalResponse.REJECT
            self.active=True;self.stop_requested.clear();return GoalResponse.ACCEPT
    def cancel(self,handle):
        self.stop_requested.set();return CancelResponse.ACCEPT
    def execute(self,handle):
        result=ReturnToDefault.Result();owner='ros-action:'+uuid.uuid4().hex;started=False;cancelled=False
        def feedback(phase,message,progress=0.):
            f=ReturnToDefault.Feedback();f.phase=phase;f.message=message;f.progress=float(progress);f.plan_id=result.plan_id;handle.publish_feedback(f)
        def stopping():return handle.is_cancel_requested or self.stop_requested.is_set()
        try:
            req=handle.request
            if not req.plan_id:
                self.jobs.start(self.arm.snapshot())
                while self.jobs.snapshot().get('state')=='running':
                    feedback('planning','현재 자세의 default 복귀 경로 계산 중')
                    if stopping():
                        cancelled=True;raise ValueError('계획 취소 · 이동 명령 없음')
                    time.sleep(.1)
            job=self.jobs.snapshot();result.plan_id=job.get('id','')
            if stopping() or cancelled:cancelled=True;raise ValueError('계획 취소 · 이동 명령 없음')
            if job.get('state')!='completed':raise ValueError(job.get('message','경로 계산 실패'))
            if req.plan_id and req.plan_id!=job['id']:raise ValueError('지정한 경로가 변경됨')
            plan=job['result']
            if plan.get('target_kind')=='cartesian':raise ValueError('default 복귀 경로만 허용')
            if plan.get('status') not in ('clear','escape_candidate','forced'):raise ValueError('경로 검증 실패')
            if plan.get('status')=='forced' and plan.get('force_requested') is not True:raise ValueError('강제 실행 요청이 없는 경로')
            if not req.execute:
                result.success=True;result.code='PLANNED';result.message='계획 완료 · 실제 이동 없음';handle.succeed();return result
            p=self.physical
            with self.lock,p.lock:
                if stopping():cancelled=True;raise ValueError('실행 전 취소')
                # Recovery permits existing overlap and measured worsening for pairs already in contact.
                overlap=plan['status']=='escape_candidate'
                if p.owner and p.deadline>p.clock():
                    if p.plan_id!=job['id']:raise ValueError('다른 경로 실행 허용 중')
                    p.owner=owner
                p.arm_permission(owner,True,req.operator_confirmed,overlap,job['id'],allow_initial_worsening=overlap)
                p.start(owner,job['id']);started=True
            deadline=time.monotonic()+max(30.,plan['duration_s']+30.)
            stop_sent=False
            while p.busy():
                if stopping() or time.monotonic()>deadline:
                    cancelled=stopping()
                    if not stop_sent:
                        p.stop(reason='ROS Action 취소' if cancelled else 'ROS Action 실행 시간 초과')
                        stop_sent=True
                elif not stop_sent:
                    try:p.heartbeat(owner)
                    except ValueError:stop_sent=True;p.stop(reason='실행 허용 해제')
                state=p.snapshot(owner);feedback(state.get('state','executing'),state.get('message',''),state.get('progress',0.))
                time.sleep(.1)
            state=p.snapshot(owner);result.motion_commands_sent=bool(state.get('motion_commands_sent'))
            result.stop_confirmed=state.get('state') in ('completed','stopped') and state.get('hold_command_sent') is True
            result.message=state.get('message','');result.code=state.get('state','failed').upper()
            if result.code=='BLOCKED' and not result.motion_commands_sent and state.get('code')=='START_POSE_CHANGED':
                result.code='START_POSE_CHANGED'
            if not cancelled and result.stop_confirmed and result.code=='STOPPED':
                base_stop=state.get('base_stop') or {}
                if base_stop.get('code')=='BASE_FEEDBACK_LOST':
                    result.code='BASE_FEEDBACK_LOST'
            if cancelled and handle.is_cancel_requested and result.stop_confirmed:handle.canceled()
            elif state.get('state')=='completed':result.success=True;handle.succeed()
            else:handle.abort()
        except Exception as exc:
            result.code='CANCELED' if cancelled else 'BLOCKED';result.message=str(exc)
            if not cancelled and not started and result.message==START_POSE_CHANGED:
                result.code='START_POSE_CHANGED'
            if started:
                self.physical.stop(reason='Action 오류');
                while self.physical.busy():time.sleep(.1)
                state=self.physical.snapshot(owner);result.motion_commands_sent=bool(state.get('motion_commands_sent'));result.stop_confirmed=state.get('hold_command_sent') is True and state.get('state')!='stop_unconfirmed'
            if cancelled and handle.is_cancel_requested and not started:handle.canceled()
            else:handle.abort()
        finally:
            with self.lock:
                if self.physical.owner==owner:self.physical.stop(reason='ROS Action 종료')
                self.active=False
        return result
