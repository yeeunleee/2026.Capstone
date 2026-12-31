"""Session-scoped physical return consent and process supervision. Default OFF."""
from pathlib import Path
import hashlib,json,math,os,secrets,subprocess,threading,time

START_POSE_CHANGED = '시작 자세 변경: 재계산 필요'

class PhysicalReturn:
    def __init__(self,root,arm,jobs,base_state,clock=time.monotonic):
        self.root=Path(root);self.arm=arm;self.jobs=jobs;self.base_state=base_state;self.clock=clock
        self.lock=threading.RLock();self.owner=None;self.plan_id=None;self.deadline=0.;self.confirmed=False
        self.folder=None;self.process=None;self.state={'state':'idle','message':'실제 실행 OFF','motion_commands_sent':False}
        self.allow_initial_overlap=False;self.allow_initial_worsening=False;self.operation='return';self.activation_after=0.;self.token=None;self.link_cache=None;self.link_seen=0.

    def link_ok(self):
        if self.clock()-self.link_seen<2 and self.link_cache is not None:return self.link_cache
        try:
            interface=self.arm.snapshot()['interface']
            data=json.loads(subprocess.check_output(['ip','-json','-details','link','show','dev',interface],timeout=1,text=True))[0]
            info=data['linkinfo']['info_data']
            self.link_cache='UP' in data['flags'] and data.get('txqlen')==64 and info['bittiming']['bitrate']==1000000 and info.get('state') not in ('BUS-OFF','STOPPED')
        except Exception:self.link_cache=False
        self.link_seen=self.clock();return self.link_cache

    def base_stop_reason(self, status):
        if status.get('other_control'):
            return 'BASE_OTHER_CONTROL', '다른 차체 제어 감지'
        if status.get('fresh'):
            if status.get('moving'):
                return 'BASE_MOVING', 'Scout 차체 이동 감지'
            return None
        if status.get('feedback_issue') == 'invalid_can_feedback':
            return 'BASE_FEEDBACK_INVALID', 'Scout CAN 상태 또는 속도 데이터 이상'
        if status.get('observed'):
            return 'BASE_FEEDBACK_LOST', 'Scout 정지 피드백 수신 지연'
        if not self.confirmed:
            return 'BASE_STOP_UNCONFIRMED', 'Scout 차체 정지 미확인'
        return None

    def base_safe(self):
        return self.base_stop_reason(self.base_state()) is None

    def blockers(self,job=None,allow_initial_overlap=None):
        allow=self.allow_initial_overlap if allow_initial_overlap is None else allow_initial_overlap
        job=job or self.jobs.snapshot();a=self.arm.snapshot();why=[]
        if job.get('state')!='completed':why.append('현재 자세의 복귀 경로 계산 필요')
        else:
            p=job['result']
            if p.get('status')=='escape_candidate':
                try:
                    from recovery_guard import validate_recovery
                    validate_recovery(p,allow)
                except ValueError as exc:why.append(str(exc))
            elif p.get('status')=='forced':
                if p.get('force_requested') is not True:why.append('강제 실행 요청이 없는 경로')
            elif p.get('status')!='clear':why.append('검증되지 않은 경로 실행 차단')
            if p.get('gripper_aperture_m') is None:
                why.append('최신 그리퍼 폭을 포함해 경로를 다시 계산하세요.')
            from execution_profile import START_POSE_TOLERANCE_RAD,profile_limits
            if not p.get('motion_segments') or p.get('max_velocity_rad_s')!=profile_limits(p)[0]:why.append('새 복귀 시간 프로파일로 재계산 필요')
            if p['captured_at']<self.activation_after:why.append('자세 유지 활성화 후 새 경로 계산 필요')
            if time.time()-p['captured_at']>120:why.append('캡처 120초 경과: 재계산 필요')
            if a.get('connected') and max(abs(q-r) for q,r in zip(a['joints_deg'],p['start_deg'])) > math.degrees(START_POSE_TOLERANCE_RAD):
                why.append(START_POSE_CHANGED)
            if a.get('reference')!=p.get('goal_reference'):why.append('저장 default 변경: 재계산 필요')
        if not a.get('capture_ready'):why.append(a.get('capture_reason','정지·피드백 확인 필요'))
        s=a.get('status') or {}
        if s.get('control_mode')!=1 or s.get('teach_status')!=0:why.append('티칭 해제 및 CAN 제어 모드 필요: 자동 전환 안 함')
        if not a.get('drivers_ready'):why.append('6개 관절의 최신 활성화·정상 피드백 필요: 자동 활성화 안 함')
        if not self.link_ok():why.append('팔 CAN 포트: bitrate 1000000 / txqueuelen 64 설정 필요')
        b=self.base_state()
        if b.get('fresh') and b.get('moving') or b.get('other_control'):why.append('Scout 정지 및 다른 제어 해제 필요')
        if b.get('observed') and not b.get('fresh'):why.append('Scout 상태 피드백 끊김')
        return why

    def snapshot(self,owner=None):
        with self.lock:
            state=dict(self.state)
            if self.folder and (self.folder/'state.json').exists():
                try:state=json.loads((self.folder/'state.json').read_text())
                except (ValueError,OSError):pass
            if self.folder:
                try:state['base_stop']=json.loads((self.folder/'base_stop.json').read_text())
                except (ValueError,OSError):pass
            return {**state,'enabled':bool(self.owner==owner and self.deadline>self.clock()),
                    'busy':bool(self.process and self.process.poll() is None),
                    'initial_worsening_approved':bool(self.allow_initial_worsening and self.owner==owner and self.deadline>self.clock()),
                    'initial_overlap_approved':bool(self.allow_initial_overlap and self.owner==owner and self.deadline>self.clock()),
                    'initial_overlap_required':self.jobs.snapshot().get('result',{}).get('status')=='escape_candidate',
                    'blockers':self.blockers(allow_initial_overlap=True) if not self.process or self.process.poll() is not None else [],
                    'target_total_s':15.,'target_motion_s':12.,'max_velocity_rad_s':.6,'max_acceleration_rad_s2':.8,'max_jerk_rad_s3':4.,
                    'execution_requires_click':True,'operation':self.operation,'hold_blockers':self.hold_blockers(),'recent':self.recent()}

    def arm_permission(self,owner,enabled,confirmed=False,allow_initial_overlap=False,plan_id=None,allow_initial_worsening=False):
        with self.lock:
            if not enabled:self.stop(owner,'실제 실행 토글 OFF');return self.snapshot(owner)
            if self.owner and self.owner!=owner and self.deadline>self.clock():raise ValueError('다른 로그인에서 실행 허용 중입니다.')
            if self.process and self.process.poll() is None:raise ValueError('이미 실행 중입니다.')
            if confirmed is not True:raise ValueError('차체 정지·주변 공간·그리퍼 범위 확인이 필요합니다.')
            if type(allow_initial_worsening) is not bool:raise ValueError('악화 허용 형식 오류')
            if allow_initial_worsening and not allow_initial_overlap:raise ValueError('초기 간섭 허용을 먼저 켜세요.')
            job=self.jobs.snapshot()
            if allow_initial_overlap is True and plan_id!=job.get('id'):raise ValueError('허용한 탈출 경로가 바뀌었습니다. 다시 확인하세요.')
            why=self.blockers(job,allow_initial_overlap)
            if why:raise ValueError('; '.join(why))
            from execution_profile import validate_execution_plan
            validate_execution_plan(job['result'],allow_initial_overlap)
            self.folder=None;self.token=None
            self.allow_initial_overlap=allow_initial_overlap is True;self.allow_initial_worsening=allow_initial_worsening is True
            self.operation='return';self.owner=owner;self.plan_id=job['id'];self.confirmed=True;self.deadline=self.clock()+1.
            self.state={'state':'armed','message':'실제 실행 허용 · 시작 버튼을 눌러야 이동','motion_commands_sent':False}
            return self.snapshot(owner)

    def heartbeat(self,owner):
        with self.lock:
            if self.owner!=owner or self.deadline<=self.clock():raise ValueError('실행 허용이 만료됐습니다.')
            self.deadline=self.clock()+1.
        return {'ok':True}

    def write_lease(self, base_safe=None):
        if not self.folder:return
        if base_safe is None:base_safe=self.base_safe()
        data={'token':self.token,'allow':bool(self.owner),'deadline':self.deadline,'base_safe':base_safe}
        temp=self.folder/'lease.tmp';temp.write_text(json.dumps(data));temp.replace(self.folder/'lease.json')

    @staticmethod
    def signal_stop(folder, reason):
        marker=folder/'stop'
        if marker.exists():return
        temp=folder/'stop.tmp'
        try:
            temp.write_text(reason)
            os.link(temp,marker)
        except FileExistsError:
            pass
        finally:
            temp.unlink(missing_ok=True)

    def start(self,owner,plan_id):
        with self.lock:
            if self.operation!='return' or owner!=self.owner or self.deadline<=self.clock():raise ValueError('실제 실행 토글을 먼저 켜세요.')
            if self.process and self.process.poll() is None:raise ValueError('이미 실행 중입니다.')
            job=self.jobs.snapshot()
            if job.get('id')!=self.plan_id or plan_id!=self.plan_id:raise ValueError('허용한 경로가 바뀌었습니다.')
            why=self.blockers(job)
            if why:raise ValueError('; '.join(why))
            from execution_profile import validate_execution_plan
            validate_execution_plan(job['result'],self.allow_initial_overlap)
            self.token=secrets.token_hex(24);folder=self.root/'runs/physical-return'/secrets.token_hex(12);folder.mkdir(parents=True)
            self.folder=folder;(folder/'plan.json').write_text(json.dumps(job['result']))
            (folder/'request.json').write_text(json.dumps({'execute':True,'operator_confirmed':True,'allow_initial_overlap':self.allow_initial_overlap,'allow_initial_worsening':self.allow_initial_worsening,'max_initial_worsening_m':'unlimited' if self.allow_initial_worsening else 0.,'token':self.token,'plan_sha256':hashlib.sha256((folder/'plan.json').read_bytes()).hexdigest()}))
            self.write_lease();self.started_at=time.time()
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(self.root)+':'+str(self.root/'vendor'),TMPDIR='/tmp')
            with (folder/'worker.log').open('w') as log:
                self.process=subprocess.Popen([str(self.root.parents[1]/'grasp_pipeline/.venv/bin/python'),'-B',str(self.root/'execute_return.py'),'--execute','--folder',str(folder)],cwd=self.root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            self.state={'state':'preflight','message':'실행 직전 펌웨어·피드백 재확인','motion_commands_sent':False}
            threading.Thread(target=self.watch,args=(folder,self.process),daemon=True).start()
            return {'ok':True,'state':'preflight'}

    def watch(self,folder,process):
        while process.poll() is None:
            with self.lock:
                expired = self.deadline<=self.clock()
                base = self.base_state()
                reason = self.base_stop_reason(base)
                if expired or reason:
                    first_stop = not (folder/'stop').exists()
                    self.signal_stop(folder, '실행 허용 갱신 시간 초과' if expired else reason[1])
                    self.owner=None;self.deadline=0.
                    if not expired and first_stop:
                        code, message = reason
                        try:
                            (folder/'base_stop.json').write_text(json.dumps(
                                {'code':code,'reason':message,'time':time.time(),'feedback':base}, ensure_ascii=False))
                        except OSError:
                            pass
                self.write_lease(base_safe=reason is None)
            time.sleep(.05)
        with self.lock:
            self.owner=None;self.deadline=0.;self.confirmed=False;self.allow_initial_overlap=False
            path=folder/'state.json'
            try:state=json.loads(path.read_text())
            except (OSError,ValueError):state={}
            if self.operation=='hold' and state.get('hold_verified'):self.activation_after=time.time()
            if state.get('state') not in ('completed','blocked','stopped','stop_unconfirmed'):
                self.state={'state':'failed','message':'실행 작업 종료: 현장 상태와 작업 로그 확인 필요','motion_commands_sent':state.get('motion_commands_sent',False)}
                path.write_text(json.dumps(self.state))
                state=self.state
            self.record_recent(folder,state)

    def busy(self):
        with self.lock:return bool(self.process and self.process.poll() is None)

    def shutdown(self):
        self.stop(reason='서버 종료')
        if self.process and self.process.poll() is None:
            try:self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:pass  # Lease expires independently; never SIGKILL a moving worker.

    def stop(self,owner=None,reason='사용자 정지 요청'):
        with self.lock:
            if self.folder and self.process and self.process.poll() is None:self.signal_stop(self.folder,reason)
            self.owner=None;self.deadline=0.;self.confirmed=False;self.allow_initial_overlap=False
            self.write_lease()
            self.state={'state':'off','message':reason,'motion_commands_sent':False}
        return {'ok':True}

    def hold_blockers(self):
        a=self.arm.snapshot();s=a.get('status') or {};why=[]
        if not a.get('capture_ready'):why.append('최신 정상 피드백과 1초 이상 정지 필요')
        if s.get('control_mode') not in (0,1) or s.get('teach_status')!=0:why.append('티칭 종료 후 대기/CAN 상태 필요 · 자동 티칭 해제 안 함')
        drivers=a.get('drivers',{})
        if len(drivers)!=6 or any(x.get('enabled') or x.get('fault_bits') for x in drivers.values()):why.append('6개 관절이 모두 비활성·정상일 때만 활성화 가능')
        if not self.link_ok():why.append('팔 CAN 설정 확인 필요')
        b=self.base_state()
        if b.get('other_control') or b.get('moving') or b.get('observed') and not b.get('fresh'):why.append('차체 정지·통신·다른 제어 확인 필요')
        return why

    def hold_permission(self,owner,confirmed=False):
        with self.lock:
            if self.busy() or self.owner and self.owner!=owner and self.deadline>self.clock():raise ValueError('다른 실행 작업/허용이 있습니다.')
            if confirmed is not True:raise ValueError('차체 정지·팔 주변 공간 확인이 필요합니다.')
            why=self.hold_blockers()
            if why:raise ValueError('; '.join(why))
            self.allow_initial_overlap=False;self.allow_initial_worsening=False;self.folder=None;self.token=None;self.operation='hold';self.owner=owner;self.confirmed=True;self.deadline=self.clock()+1.
            self.state={'state':'armed','message':'현재 자세 유지 활성화 준비','motion_commands_sent':False}
            return {'ok':True}

    def start_hold(self,owner):
        with self.lock:
            if self.operation!='hold' or owner!=self.owner or self.deadline<=self.clock() or self.busy():raise ValueError('자세 유지 활성화 허용 필요')
            why=self.hold_blockers()
            if why:raise ValueError('; '.join(why))
            self.token=secrets.token_hex(24);folder=self.root/'runs/physical-return'/secrets.token_hex(12);folder.mkdir(parents=True)
            self.folder=folder
            (folder/'request.json').write_text(json.dumps({'execute':True,'operation':'hold','operator_confirmed':True,'token':self.token}))
            self.write_lease();self.started_at=time.time()
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(self.root)+':'+str(self.root/'vendor'),TMPDIR='/tmp')
            with (folder/'worker.log').open('w') as log:
                self.process=subprocess.Popen([str(self.root.parents[1]/'grasp_pipeline/.venv/bin/python'),'-B',str(self.root/'hold_position.py'),'--execute','--folder',str(folder)],cwd=self.root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            self.state={'state':'preflight','message':'자세 유지 활성화 전 상태 검사','motion_commands_sent':False}
            threading.Thread(target=self.watch,args=(folder,self.process),daemon=True).start()
            return {'ok':True}

    def recent(self):
        path=self.root/'runs/physical-return/recent.json'
        try:return json.loads(path.read_text())[-10:][::-1]
        except (OSError,ValueError):return []

    def record_recent(self,folder,state):
        path=self.root/'runs/physical-return/recent.json'
        rows=self.recent()[::-1]
        rows.append({'id':folder.name,'operation':self.operation,'started_at':getattr(self,'started_at',time.time()),'finished_at':time.time(),'state':state.get('state','failed'),'message':state.get('message','작업 종료'),'motion_commands_sent':state.get('motion_commands_sent',False)})
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(rows[-20:],ensure_ascii=False));temp.replace(path)
