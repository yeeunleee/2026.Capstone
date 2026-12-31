"""Headless service management shared by diagnostic clients; no HTTP dependency."""
import json, subprocess, threading, time
from startup_diagnostics import startup_error
from pathlib import Path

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
                cat=self.catalog();maps=[dict(e,id=k) for k,e in reversed(list(cat.items())) if e.get('status')=='saved']
                preflight=self.root/'runs/chassis-preflight.json'
                chassis=json.loads(preflight.read_text()) if preflight.exists() else None
                logs=self.command(['journalctl','--user','-u',self.UNIT,'-n','25','--no-pager','-o','cat']).stdout
                invocation=fields.get('InvocationID','')
                diagnostic_log=self.command(['journalctl','--user','_SYSTEMD_INVOCATION_ID='+invocation,'-n','5','--no-pager','-o','short-iso','--grep=Rejected loop closure|Not enough inliers|Failed to make progress|plugin failed to plan|Chassis not ready']).stdout if invocation else ''
                errors=[s for s in logs.splitlines() if any(x in s for x in ['Chassis not ready','Existing pipeline','checksum mismatch','No valid Scout','ERROR','Traceback'])]
                error=errors[-1].split(', cmd ')[0][:220] if errors else None
                if active not in ('active','activating') and chassis and not chassis.get('healthy'):
                    error=startup_error(chassis)
                with self.lock:
                    self.state.update(state=active,substate=fields.get('SubState'),pid=int(fields.get('MainPID','0')),
                        invocation=fields.get('InvocationID',''),maps=maps,session=session,chassis_preflight=chassis,
                        chassis_checked_at=preflight.stat().st_mtime if preflight.exists() else None,
                        diagnostic_log=diagnostic_log,last_error=error,log_tail=logs[-5000:],checked_at=time.time())
            except Exception as e:
                with self.lock:self.state.update(state='unknown',last_error=str(e))
            time.sleep(1.5)
    def request(self,action,map_id=None):
        if action not in ('start','stop'):raise ValueError('지원하지 않는 작업')
        with self.lock:
            if self.state['busy']:raise ValueError('시작/중단 처리 중입니다.')
            if action=='start':
                if self.state['state'] in ('active','activating'):raise ValueError('이미 실행 중입니다.')
                entry=self.catalog().get(map_id)
                if not entry or entry.get('status')!='saved':raise ValueError('저장 완료된 지도를 선택하세요.')
            self.state.update(busy=True,message='파이프라인 시작 요청' if action=='start' else '파이프라인 중단 요청')
        threading.Thread(target=self.work,args=(action,map_id),daemon=True).start()
        return self.snapshot()
    def work(self,action,map_id):
        try:
            if action=='start':
                self.command(['systemctl','--user','reset-failed',self.UNIT])
                args=['systemd-run','--user','--unit='+self.UNIT,'--property=KillSignal=SIGINT',
                      '--property=TimeoutStopSec=20','--working-directory='+str(self.root),
                      '/bin/bash',str(self.root/'run.bash'),'localization',map_id]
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
