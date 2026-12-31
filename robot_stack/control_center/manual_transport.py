"""On-demand manual-only transport lifecycle. No ROS goals or velocity messages."""
from pathlib import Path
import subprocess,threading,time

UNIT='scout-manual.service'

class ManualTransport:
    def __init__(self,nav):
        self.nav=nav;self.root=Path(__file__).resolve().parents[1]/'nav2_baseline'
        self.lock=threading.RLock()
        self.state={'state':'unknown','busy':False,'message':'수동 연결 확인 중','error':None}
        threading.Thread(target=self.monitor,daemon=True).start()
    def command(self,args):
        return subprocess.run(args,capture_output=True,text=True,timeout=8)
    def snapshot(self):
        with self.lock:return dict(self.state)
    def monitor(self):
        while True:
            try:
                result=self.command(['systemctl','--user','show',UNIT,'--property=ActiveState,SubState,MainPID','--no-pager'])
                values=dict(line.split('=',1) for line in result.stdout.splitlines() if '=' in line)
                with self.lock:
                    self.state.update(state=values.get('ActiveState','inactive'),pid=int(values.get('MainPID',0)))
                    if self.state['state']=='failed' and not self.state['busy']:
                        logs=self.command(['journalctl','--user','-u',UNIT,'-n','8','--no-pager','-o','cat'])
                        self.state['error']=logs.stdout[-1200:]
            except Exception as exc:
                with self.lock:self.state.update(state='unknown',error=str(exc))
            time.sleep(1.)
    def request(self,enabled):
        if type(enabled) is not bool:raise ValueError('수동 연결 형식 오류')
        with self.lock:
            if self.state['busy']:raise ValueError('수동 연결 변경 중입니다.')
            if enabled:
                nav=self.nav.manager.snapshot()
                if nav.get('busy') or nav.get('state') not in ('inactive','failed'):
                    raise ValueError('Nav2 주행 연결을 먼저 끄세요. 연결 중에는 기존 수동 조종을 사용하세요.')
                if self.state['state'] in ('active','activating'):return dict(self.state)
            self.state.update(busy=True,error=None,message='수동 조종 연결 준비 중' if enabled else '수동 조종 연결 종료 중')
        threading.Thread(target=self.work,args=(enabled,),daemon=True).start()
        return self.snapshot()
    def work(self,enabled):
        try:
            if enabled:
                self.command(['systemctl','--user','reset-failed',UNIT])
                args=['systemd-run','--user','--unit='+UNIT,'--property=KillSignal=SIGINT','--property=TimeoutStopSec=20',
                      '--working-directory='+str(self.root),'/bin/bash',str(self.root/'run.bash'),'manual']
            else:
                proc=self.command(['systemctl','--user','show',UNIT,'--property=ExecStart','--value'])
                if str(self.root/'run.bash') not in proc.stdout:raise ValueError('관리 중인 수동 연결이 없습니다.')
                args=['systemctl','--user','stop',UNIT,'--no-block']
            result=self.command(args)
            if result.returncode:raise ValueError((result.stderr or result.stdout).strip())
            with self.lock:self.state['message']='연결 요청 전달 · CAN 상태 확인 중' if enabled else '종료 요청 전달 완료'
        except Exception as exc:
            with self.lock:self.state.update(error=str(exc),message='수동 연결 실패: '+str(exc))
        finally:
            with self.lock:self.state['busy']=False
