"""Operator-owned attachment. Disconnect fully releases the device: our own units that open it are stopped.
Never lowers a shared CAN link and never touches other users' processes."""
from pathlib import Path
import json,os,subprocess,threading,time
SERIALS={'piper':'REPLACE_WITH_DEVICE_SERIAL','scout':'REPLACE_WITH_DEVICE_SERIAL'}
RATES={'piper':1000000,'scout':500000}
HELPER='/usr/local/sbin/navigation-device-connect'
# our user units that hold each device (camera: RealSense node; scout: Nav2 drive gate / manual-only CAN transport)
UNITS={'camera':('scout-camera.service',),'scout':('nav2-baseline.service','scout-manual.service'),'piper':()}
def unit_state(unit):
    return subprocess.run(['systemctl','--user','is-active',unit],text=True,capture_output=True,timeout=5).stdout.strip()
def stop_unit(unit):
    if unit=='scout-camera.service' and unit_state(unit)=='active':
        # SIGINT first so the RealSense node closes its stream cleanly (SIGTERM kills can leave the D435 stuck "busy").
        # Done here because the unit file lives outside navigation (~/.config/systemd/user) and keeps the default KillSignal.
        subprocess.run(['systemctl','--user','kill','--signal=SIGINT',unit],text=True,capture_output=True,timeout=5)
        end=time.monotonic()+8
        while time.monotonic()<end and unit_state(unit)=='active':time.sleep(.3)
    subprocess.run(['systemctl','--user','stop',unit],text=True,capture_output=True,timeout=40)
    state=unit_state(unit)
    if state not in ('inactive','failed','unknown'):raise ValueError(unit+' 종료 확인 실패 ('+state+')')
def usb_serial_present(wanted):
    """2026-12-03: a USB device unplugged mid-scan raises ENODEV; skip it instead of failing the whole state request."""
    for d in Path('/sys/bus/usb/devices').glob('*'):
        try:
            if (d/'serial').read_text().strip()==wanted:return True
        except OSError:continue
    return False
class DeviceConnections:
    def __init__(self,arm,clear):
        self.arm=arm;self.clear=clear;self.lock=threading.RLock()
        self.selected={k:False for k in ('piper','scout','camera')};self.messages={k:'연결 버튼을 누르세요.' for k in self.selected}
        self.cached=None;self.cached_at=0.;self.releasing=set()
    def can_info(self):
        rows={}
        for interface in Path('/sys/class/net').glob('can*'):
            device=(interface/'device').resolve();serial=None
            for parent in [device,*device.parents]:
                f=parent/'serial'
                if f.exists():serial=f.read_text().strip();break
            for role,wanted in SERIALS.items():
                if serial!=wanted:continue
                data=json.loads(subprocess.check_output(['/usr/sbin/ip','-json','-details','link','show','dev',interface.name],text=True,timeout=2))[0]
                info=data.get('linkinfo',{}).get('info_data',{})
                ready='UP' in data['flags'] and info.get('bittiming',{}).get('bitrate')==RATES[role] and info.get('state') not in ('BUS-OFF','STOPPED') and (role!='piper' or data.get('txqlen')==64)
                rows[role]={'interface':interface.name,'ready':ready,'serial':serial,'bitrate':info.get('bittiming',{}).get('bitrate')}
        return rows
    def snapshot(self):
        with self.lock:
            if self.cached is None or time.monotonic()-self.cached_at>1:
                try:can=self.can_info()
                except Exception:can={}
                self.cached={'can':can};self.cached_at=time.monotonic()
            return {'camera_usb_present':usb_serial_present('REPLACE_WITH_DEVICE_SERIAL'),'selected':dict(self.selected),'messages':dict(self.messages),**self.cached,'scout_feedback':self.scout_feedback.snapshot() if hasattr(self,'scout_feedback') else None,'manual_only':True,'can_helper_installed':Path(HELPER).exists()}
    def change(self,role,enabled):
        if role not in self.selected or type(enabled) is not bool:raise ValueError('장치/연결 값 오류')
        with self.lock:
            if role in self.releasing:raise ValueError('연결 해제 처리 중입니다. 잠시 후 다시 시도하세요.')
            if enabled:
                if role in SERIALS:
                    info=self.can_info().get(role)
                    if not info:raise ValueError('지정된 '+role+' USB-CAN이 없습니다. 시리얼을 확인하세요.')
                    if not info['ready']:
                        if not Path(HELPER).exists():raise ValueError('CAN 연결 관리자 도우미 설치 필요 · 관리자가 install-system.bash를 실행하세요.')
                        result=subprocess.run(['/usr/bin/sudo','-n',HELPER,role],text=True,capture_output=True,timeout=6)
                        if result.returncode:raise ValueError('CAN 연결 실패: '+(result.stderr or result.stdout)[-240:])
                        if not self.can_info().get(role,{}).get('ready'):raise ValueError('CAN 통신 설정이 맞지 않습니다. 다른 연결은 변경하지 않았습니다.')
                else:
                    # Fixed serial camera service only; never reset USB or kill external camera nodes.
                    result=subprocess.run(['systemctl','--user','start','scout-camera.service'],text=True,capture_output=True,timeout=6)
                    if result.returncode:raise ValueError('우리 카메라 서비스 시작 실패: '+result.stderr[-200:])
                self.selected[role]=True
                self.messages[role]='우리 수신 연결됨 · 실제 데이터 수신은 아래 상태 확인'
            else:
                self.selected[role]=False;self.clear(role)
                if role=='scout' and hasattr(self,'scout_feedback'):self.scout_feedback.clear('Scout 수신 해제됨')
                self.messages[role]='연결 해제 중 · 우리 프로세스 종료 중'
                self.releasing.add(role);threading.Thread(target=self.release,args=(role,),daemon=True).start()
            if role=='piper':self.arm.set_connection(enabled)
            self.cached_at=0.
            return {'ok':True,'connections':self.snapshot()}
    def release(self,role):
        try:
            for unit in UNITS[role]:stop_unit(unit)
            if role=='camera' and subprocess.run(['pgrep','-u',str(os.getuid()),'-f','realsense2_camera_node'],capture_output=True).returncode==0:
                raise ValueError('우리 다른 카메라 노드(지도 작성 등)가 카메라를 잡고 있습니다. 그 작업을 먼저 끄세요.')
            message={'camera':'완전 해제됨 · RealSense 노드 종료 (다른 사람이 사용 가능)',
                     'scout':'완전 해제됨 · Nav2/수동 연결 종료 (CAN 링크는 공유라 유지)',
                     'piper':'완전 해제됨 · 수신 종료 (팔은 현재 자세 유지, CAN 링크는 공유라 유지)'}[role]
        except Exception as exc:message='해제 실패: '+str(exc)
        with self.lock:self.messages[role]=message;self.releasing.discard(role);self.cached_at=0.
