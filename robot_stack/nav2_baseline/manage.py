"""Headless service management shared by diagnostic clients; no HTTP dependency."""
import json, subprocess, threading, time, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'localization_runtime'))
from contract import checked_backend, BACKENDS, LABELS

class PipelineManager:
    UNIT='nav2-baseline.service'
    def __init__(self,root):
        self.root=Path(root).resolve();self.lock=threading.RLock()
        self.state={'state':'unknown','busy':False,'message':'파이프라인 상태 확인 중','maps':[]}
        threading.Thread(target=self.monitor,daemon=True).start()
    def command(self,args):
        return subprocess.run(args,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=8)
    def catalog(self):
        return json.loads((self.root.parent/'slam_stack/maps/catalog.json').read_text())
    def snapshot(self):
        with self.lock:return dict(self.state)
    def monitor(self):
        while True:
            try:
                p=self.command(['systemctl','--user','show',self.UNIT,'--property=ActiveState,SubState,MainPID,InvocationID','--no-pager'])
                fields=dict(s.split('=',1) for s in p.stdout.splitlines() if '=' in s)
                active=fields.get('ActiveState','inactive')
                manifest=self.root/'runs/session.json'
                session=json.loads(manifest.read_text()) if manifest.exists() else None
                if session:session.setdefault('localization_backend','rtabmap')
                cat=self.catalog();maps=[dict(e,id=k) for k,e in reversed(list(cat.items())) if e.get('status')=='saved' and not e.get('hidden')]
                preflight=self.root/'runs/chassis-preflight.json'
                chassis=json.loads(preflight.read_text()) if preflight.exists() else None
                logs=self.command(['journalctl','--user','-u',self.UNIT,'-n','25','--no-pager','-o','cat']).stdout
                invocation=fields.get('InvocationID','')
                diagnostic_log=self.command(['journalctl','--user','_SYSTEMD_INVOCATION_ID='+invocation,'-n','16','--no-pager','-o','short-iso','--grep=Rejected loop closure|Not enough inliers|Failed to make progress|plugin failed to plan|Chassis not ready|Localization was good|Failed to get.*frame transform|Goal canceled|Aborting handle|invalid source|detected collision ahead|Controller patience exceeded|Path is empty|Goal failed']).stdout if invocation else ''
                errors=[s for s in logs.splitlines() if any(x in s for x in ['Chassis not ready','Existing pipeline','checksum mismatch','No valid Scout','ERROR','Traceback'])]
                error=errors[-1].split(', cmd ')[0][:220] if errors else None
                if active not in ('active','activating') and chassis and not chassis.get('healthy'):
                    if (chassis.get('system') or {}).get('error_code',0)&4:
                        error='마지막 CAN 시작 점검: 차체가 RC 신호 유실 오류(4)를 유지합니다. CAN 전환·정상 초기화 결과를 로그에서 확인하세요.'
                    else:error='마지막 시작 점검에서 유효한 차체 피드백을 받지 못했습니다.'
                with self.lock:
                    self.state.update(state=active,substate=fields.get('SubState'),pid=int(fields.get('MainPID','0')),
                        invocation=fields.get('InvocationID',''),maps=maps,session=session,chassis_preflight=chassis,
                        localization_backends=[{'id':k,'label':LABELS[k]} for k in BACKENDS],
                        chassis_checked_at=preflight.stat().st_mtime if preflight.exists() else None,
                        diagnostic_log=diagnostic_log,last_error=error,log_tail=logs[-5000:],checked_at=time.time())
            except Exception as e:
                with self.lock:self.state.update(state='unknown',last_error=str(e))
            time.sleep(1.5)
    def request(self,action,map_id=None,localization_backend='rtabmap'):
        checked_backend(localization_backend)
        if action not in ('start','stop'):raise ValueError('지원하지 않는 작업')
        with self.lock:
            if self.state['busy']:raise ValueError('시작/중단 처리 중입니다.')
            if action=='start':
                manual=self.command(['systemctl','--user','is-active','scout-manual.service']).stdout.strip()
                if manual in ('active','activating','deactivating'):raise ValueError('수동 조종 연결을 먼저 끄세요. 지도 생성 중에는 수동 연결을 사용하세요.')
                if self.state['state'] in ('active','activating'):raise ValueError('이미 실행 중입니다.')
                entry=self.catalog().get(map_id)
                if not entry or entry.get('status')!='saved':raise ValueError('저장 완료된 지도를 선택하세요.')
            self.state.update(busy=True,message='파이프라인 시작 요청' if action=='start' else '파이프라인 중단 요청')
        threading.Thread(target=self.work,args=(action,map_id,localization_backend),daemon=True).start()
        return self.snapshot()
    def work(self,action,map_id,localization_backend):
        try:
            if action=='start':
                self.command(['systemctl','--user','reset-failed',self.UNIT])
                args=['systemd-run','--user','--unit='+self.UNIT,'--property=KillSignal=SIGINT',
                      '--property=TimeoutStopSec=20','--working-directory='+str(self.root),
                      '/bin/bash',str(self.root/'run.bash'),'localization',map_id,localization_backend]
            else:
                proc=self.command(['systemctl','--user','show',self.UNIT,'--property=ExecStart','--value'])
                if str(self.root/'run.bash') not in proc.stdout:raise ValueError('관리 대상 Nav2 서비스가 실행 중이 아닙니다.')
                args=['systemctl','--user','stop',self.UNIT,'--no-block']
            result=self.command(args)
            if result.returncode:raise RuntimeError(result.stdout.strip())
            with self.lock:self.state['message']='요청 전달 완료 · 센서와 Nav2 상태를 확인합니다.'
        except Exception as e:
            with self.lock:self.state.update(message=str(e),last_error=str(e))
        finally:
            with self.lock:self.state['busy']=False
