"""File-only offline planning jobs. No actuator or ROS publishers."""
from pathlib import Path
import hashlib,json,os,secrets,signal,subprocess,threading,time

class ArmPlanFeedbackError(ValueError):
    def __init__(self, reason, diagnostics):
        super().__init__(reason)
        self.diagnostics=diagnostics


class PreviewJobs:
    def __init__(self,arm_root):
        self.root=Path(arm_root);self.lock=threading.RLock();self.job=None
        self.directory=self.root/'runs/live-preview';self.directory.mkdir(parents=True,exist_ok=True)
        self.latest=self.directory/'latest.json'
        if self.latest.exists():
            try:
                job=json.loads(self.latest.read_text())
                if job.get('state')=='completed':self.job=job
            except (OSError,ValueError):pass

    def snapshot(self):
        with self.lock:
            job=json.loads(json.dumps(self.job)) if self.job else {'state':'idle'}
        if job.get('state')=='completed':
            for relative,digest in job['result']['source_hashes'].items():
                path=(self.root/relative).resolve()
                ws = self.root.resolve().parents[1]
                core = ws/'grasp_pipeline'
                inside = (any(path.is_relative_to(root) for root in (self.root.resolve(), core/'models',
                          core/'assets', ws/'rgbd_capture/models'))
                          or path in (core/'config/robot_profiles.json', core/'src/capstone_curobo/cad_clearance.py'))
                if not inside or not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                    return {'state':'stale','message':'모델이 변경됐습니다. 현재 자세에서 다시 계산하세요.'}
        return job

    def start(self,arm,target=None,joints=None,free=False,speed=1.,force=False,keep_gripper_open=False):
        """target: small Cartesian TCP move; joints: joint pose near default (object-mission camera look-down)."""
        age=arm.get('age')
        if not arm.get('capture_ready') or not arm.get('connected') or age is None or not -.05<=age<.7:   # 2026-12-08: feedback stamps can lead the planner clock by a few ms
            diagnostics=dict(arm.get('capture_diagnostics') or {})
            diagnostics['plan_joint_age_s']=age
            reason=arm.get('capture_reason') if not arm.get('capture_ready') else None
            if not reason:
                reason='경로 계획에 필요한 현재 관절 피드백 시각을 확인할 수 없습니다.'
                diagnostics['failed_checks']=[*(diagnostics.get('failed_checks') or []),'plan_joint_age']
            raise ArmPlanFeedbackError(reason,diagnostics)
        if target is not None:
            import math
            if not isinstance(target,list) or len(target)!=3 or any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>2 for x in target):raise ValueError('목표 XYZ 형식 오류')
        if joints is not None:
            import math
            if not isinstance(joints,list) or len(joints)!=6 or any(type(x) not in (int,float) or not math.isfinite(x) or abs(x)>360 for x in joints):raise ValueError('목표 관절 형식 오류')
        with self.lock:
            if self.job and self.job['state']=='running':raise ValueError('경로 계산 중입니다.')
            ident=secrets.token_hex(12);folder=self.directory/ident;folder.mkdir()
            source={'captured_at':time.time(),'arm':arm}
            if target is not None:source['target_tcp_m']=target
            if joints is not None:source['target_joints_deg']=joints
            if joints is not None and free:source['free_joint_goal']=True   # operator-set pose: no near-default bound
            if joints is not None and speed!=1.:source['speed_factor']=float(speed)
            if joints is not None and free and force:source['force_joint_goal']=True   # straight path if the collision rule fails
            if keep_gripper_open:source['keep_gripper_open']=True
            (folder/'source.json').write_text(json.dumps(source))
            self.job={'id':ident,'state':'running','message':('드래그 목표 IK·충돌 검사 중' if target is not None else '지정 관절 자세 경로·충돌 검사 중' if free else '현재 자세 → default 모델 검사 중')+' · 실제 구동 없음'}
            script='cartesian_preview.py' if target is not None else 'pose_preview.py' if joints is not None else 'live_preview.py'
            threading.Thread(target=self.run,args=(ident,folder,script),daemon=True).start()
            return dict(self.job)

    def run(self,ident,folder,script='live_preview.py'):
        try:
            python=self.root.parents[1]/'grasp_pipeline/.venv/bin/python'
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(self.root/'vendor')+':'+str(self.root),XDG_CACHE_HOME=str(self.root/'.cache'))
            with (folder/'check.log').open('w') as log:
                proc=subprocess.Popen([str(python),'-B',str(self.root/script),'--source',str(folder/'source.json'),'--out',str(folder/'result.json')],cwd=self.root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:code=proc.wait(timeout=180)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=5);raise ValueError('오프라인 경로 계산 시간 초과')
            if code:
                tail=(folder/'check.log').read_text(errors='replace').splitlines()
                raise ValueError('경로 계산 실패: '+(tail[-1] if tail else '로그 확인 필요')[:300])
            result=json.loads((folder/'result.json').read_text())
            with self.lock:
                self.job={'id':ident,'state':'completed','result':result}
                tmp=self.latest.with_suffix('.tmp');tmp.write_text(json.dumps(self.job));tmp.replace(self.latest)
        except Exception as exc:
            with self.lock:self.job={'id':ident,'state':'failed','message':str(exc)}
