"""Web vocabulary transactions for our perception service only. No actuator API."""
from pathlib import Path
import fcntl,hashlib,json,os,secrets,subprocess,sys,threading,time,shutil
import yaml
DETECTION=Path(__file__).resolve().parents[1]/'detection_skill'
sys.path.insert(0,str(DETECTION))
from target_vocabulary import normalize
class DetectionTargets:
    UNIT='navigation-perception.service'
    SORT_RESTORE_WAIT = '주행 탐지 모델을 복구 중입니다. 최신 탐지 입력을 기다려 주세요.'

    def __init__(self,root=DETECTION,ready=lambda:False,enable=lambda value:None,guard=lambda:None,fresh=lambda:False):
        self.root=Path(root);self.ready=ready;self.enable=enable;self.guard=guard;self.lock=threading.RLock()
        self.fresh = fresh
        self.sort_restore = self.root/'runs/sort-perception.json'
        cfg=yaml.safe_load((self.root/'config/detection.yaml').read_text())
        self.state={'busy':False,'phase':'idle','message':'탐지 대상 이름을 편집할 수 있습니다.','classes':cfg['classes'],'model':cfg['model'],'service':'unknown','owned':False,'error':None}
        threading.Thread(target=self.monitor,daemon=True).start()
    def command(self,args,timeout=20):
        return subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=timeout)
    def service(self):
        p=self.command(['systemctl','--user','show',self.UNIT,'--property=ActiveState,LoadState,ExecStart','--no-pager'],3)
        fields=dict(x.split('=',1) for x in p.stdout.splitlines() if '=' in x)
        status=fields.get('ActiveState','unknown');owned=str(self.root/'run.bash') in fields.get('ExecStart','')
        return status,owned
    def monitor(self):
        while True:
            try:
                status,owned=self.service()
                with self.lock:self.state.update(service=status,owned=owned)
            except Exception:pass
            time.sleep(1.)
    def snapshot(self):
        with self.lock:return {**self.state,'classes':list(self.state['classes']),'manageable':self.state['service'] in ('inactive','failed') or self.state['owned'],
                               'sort_restore_pending':self.sort_restore_pending()}

    def sort_restore_pending(self):
        return self.sort_restore.exists()

    def suspend_for_sort(self, enabled):
        with self.lock:
            if self.state['busy']:
                raise ValueError('탐지 모델 작업이 끝난 뒤 분류·수거를 시작하세요.')
            self.state.update(busy=True,phase='sort_stopping',message='수거 전 주행 탐지 모델을 내리는 중',error=None)
        try:
            status, owned = self.service()
            if status in ('inactive', 'failed', 'unknown') and not self.ready():
                return False
            if status != 'active' or not owned:
                raise ValueError('주행 탐지 서비스가 전환 중이거나 소유 상태를 확인할 수 없습니다.')
            if not self.sort_restore_pending():
                self.sort_restore.parent.mkdir(parents=True, exist_ok=True)
                self.atomic(self.sort_restore, json.dumps({'enabled': enabled}).encode())
                with self.sort_restore.open('rb') as marker:
                    os.fsync(marker.fileno())
                fd = os.open(self.sort_restore.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            self.check(['systemctl','--user','stop',self.UNIT],25)
            if self.service()[0] != 'inactive':
                raise ValueError('주행 탐지 서비스 종료를 확인하지 못했습니다.')
            return True
        finally:
            with self.lock:
                self.state.update(busy=False,phase='idle',message='다음 주행에서 탐지 모델을 복구합니다.'
                                  if self.sort_restore_pending() else '탐지 서비스 상태 유지')

    def request_sort_restore(self, enabled):
        """Schedule restoration only. The caller retries its original drive request."""
        with self.lock:
            if not self.sort_restore_pending():
                return
            if self.state['phase'] == 'sort_restore_failed':
                error = self.state['error']
                self.state.update(phase='idle')
                raise ValueError(error)
            if not self.state['busy']:
                self.state.update(busy=True,phase='sort_restoring',message=self.SORT_RESTORE_WAIT,error=None)
                threading.Thread(target=self.restore_after_sort,args=(enabled,),daemon=True).start()
            raise ValueError(self.SORT_RESTORE_WAIT)

    def restore_after_sort(self, enabled):
        try:
            if enabled is None:
                enabled = json.loads(self.sort_restore.read_text())['enabled']
            if enabled is None:
                config = yaml.safe_load((self.root/'config/detection.yaml').read_text())
                enabled = config.get('input_enabled', True)
            status, owned = self.service()
            if status in ('inactive', 'failed'):
                self.start_service()
            elif status != 'active' or not owned:
                raise ValueError('주행 탐지 서비스의 소유 상태를 확인할 수 없습니다.')
            self.enable(enabled)
            if enabled:
                deadline = time.monotonic() + 8
                while not self.fresh():
                    if time.monotonic() >= deadline:
                        raise ValueError('새 주행 탐지 영상이 들어오지 않았습니다.')
                    time.sleep(.2)
            with self.lock:
                self.sort_restore.unlink(missing_ok=True)
                self.state.update(busy=False,phase='ready',message='주행 탐지 모델 복구 완료',error=None)
        except Exception as exc:
            error = '수거 후 주행 탐지 복구 실패: ' + str(exc)
            with self.lock:
                self.state.update(busy=False,phase='sort_restore_failed',message=error,error=error)

    def request(self,classes=None,start=False):
        if classes is None and not start:raise ValueError('탐지할 물체 이름을 입력하세요.')
        names=normalize(classes) if classes is not None else None
        self.guard()
        with self.lock:
            if self.state['busy']:raise ValueError('탐지 설정을 적용하고 있습니다.')
            if not self.snapshot()['manageable']:raise ValueError('우리 탐지 서비스의 소유 상태를 확인할 수 없습니다.')
            if names==self.state['classes'] and not start:return self.snapshot()
            self.state.update(busy=True,phase='starting' if start else 'preparing',error=None,message='탐지 서비스를 시작합니다.' if start else '텍스트 대상을 모델에 적용하고 있습니다. 탐지는 잠시 중지됩니다.')
        threading.Thread(target=self.work,args=(names,start),daemon=True).start()
        return self.snapshot()
    def check(self,args,timeout=20):
        p=self.command(args,timeout)
        if p.returncode:raise RuntimeError(p.stdout[-1200:] or '탐지 서비스 명령 실패')
    def start_service(self):
        self.check(['/bin/bash',str(self.root/'service.bash'),'start'])
        began=time.monotonic();deadline=began+90
        while time.monotonic()<deadline:
            if self.ready():return
            status,_=self.service()
            if status=='failed' or status=='inactive' and time.monotonic()-began>5:raise RuntimeError('탐지 노드 시작 실패. 탐지 서비스 로그를 확인하세요.')
            time.sleep(.2)
        raise RuntimeError('탐지 노드 준비 시간 초과')
    def work(self,names,start):
        cfg_path=self.root/'config/detection.yaml';manifest_path=self.root/'models/manifest.json'
        before=manifest_before=None;changed=False;was_active=False;folder=None;service_stopped=False
        try:
            before=cfg_path.read_bytes();manifest_before=manifest_path.read_bytes()
            (self.root/'runs').mkdir(exist_ok=True)
            with (self.root/'runs/web-targets.lock').open('w') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                status,owned=self.service();was_active=status=='active'
                if status not in ('inactive','failed','active') or was_active and not owned:raise ValueError('다른 서비스 또는 시작·중단 작업이 진행 중입니다.')
                self.guard()
                if start:
                    if not was_active:self.start_service()
                    self.guard();self.enable(True)
                    with self.lock:self.state.update(message='탐지 시작 · 설정된 물체를 찾습니다.',phase='ready')
                    return
                # Prepare away from the live checkpoint. A failure leaves all current files intact.
                folder=self.root/'runs/web-targets'/secrets.token_hex(12);folder.mkdir(parents=True)
                (folder/'before.yaml').write_bytes(before);(folder/'before-manifest.json').write_bytes(manifest_before)
                (folder/'request.json').write_text(json.dumps({'classes':names}))
                env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','YOLO_CONFIG_DIR':str(self.root/'.cache/ultralytics'),'XDG_CACHE_HOME':str(self.root/'.cache'),'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'}
                with (folder/'prepare.log').open('w') as log:
                    p=subprocess.run([str(self.root/'.venv/bin/python'),'-B',str(self.root/'web/prepare_targets.py'),'--folder',str(folder)],stdout=log,stderr=subprocess.STDOUT,env=env,timeout=180)
                if p.returncode:raise RuntimeError('텍스트 모델 준비 실패: '+(folder/'prepare.log').read_text(errors='replace')[-900:])
                manifest=json.loads((folder/'manifest.json').read_text())
                if manifest['classes']!=names or hashlib.sha256((folder/'prepared.pt').read_bytes()).hexdigest()!=manifest['model_sha256']:raise ValueError('준비된 모델 검증 실패')
                self.guard()
                if cfg_path.read_bytes()!=before or manifest_path.read_bytes()!=manifest_before:raise ValueError('준비 중 다른 설정 변경이 감지됐습니다. 기존 파일을 유지합니다.')
                if was_active:
                    self.check(['systemctl','--user','stop',self.UNIT],25);service_stopped=True
                filename='floor-web-'+folder.name+'.pt';shutil.copy2(folder/'prepared.pt',self.root/'models'/filename)
                cfg=yaml.safe_load(before);cfg.update(classes=names,model=filename,input_enabled=False)
                # The model is immutable. The atomic config is the single commit pointer.
                self.atomic(manifest_path,json.dumps(manifest,indent=2).encode());changed=True
                self.atomic(cfg_path,yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False).encode())
                if was_active:self.start_service();self.enable(False)
                with self.lock:self.state.update(classes=names,model=filename,phase='ready',message='대상 적용 완료 · 탐지를 켜면 새 대상으로 찾습니다.')
                (folder/'result.json').write_text(json.dumps({'success':True,'classes':names,'motion_commands_sent':False}))
        except Exception as exc:
            if start and not was_active:
                try:
                    status,owned=self.service()
                    if status=='active' and owned:self.check(['systemctl','--user','stop',self.UNIT],25)
                except Exception:pass
            if service_stopped and not changed:
                try:self.start_service();self.enable(False)
                except Exception as restore:exc=RuntimeError(str(exc)+' · 기존 탐지 재시작 확인 필요: '+str(restore))
            if changed:
                try:
                    status,owned=self.service()
                    if status=='active' and owned:self.check(['systemctl','--user','stop',self.UNIT],25)
                    self.atomic(manifest_path,manifest_before);self.atomic(cfg_path,before)
                    if was_active:self.start_service();self.enable(False)
                except Exception as rollback:exc=RuntimeError(str(exc)+' · 복원 확인 필요: '+str(rollback))
            with self.lock:self.state.update(phase='failed',message=str(exc),error=str(exc))
        finally:
            with self.lock:self.state['busy']=False
    @staticmethod
    def atomic(path,data):
        tmp=path.with_name(path.name+'.web-tmp');tmp.write_bytes(data);os.replace(tmp,path)
