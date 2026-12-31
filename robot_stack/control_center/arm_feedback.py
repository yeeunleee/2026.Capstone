"""Passive SocketCAN feedback and URDF forward kinematics. No transmit API."""
import socket,struct,threading,time,math,json,hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
from collections import deque
import numpy as np

ROOT=Path(__file__).resolve().parent

def rotation(axis,angle):
    a=np.array(axis,dtype=float);a/=np.linalg.norm(a)
    x,y,z=a;K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+math.sin(angle)*K+(1-math.cos(angle))*(K@K)

class Model:
    def __init__(self,path):
        self.hash=hashlib.sha256(Path(path).read_bytes()).hexdigest()
        root=ET.parse(path).getroot();self.joints=[]
        for i in range(1,7):
            j=root.find(f"joint[@name='joint{i}']")
            origin=j.find('origin');limit=j.find('limit')
            self.joints.append({'name':j.attrib['name'],'xyz':list(map(float,origin.attrib['xyz'].split())),
               'rpy':list(map(float,origin.attrib['rpy'].split())),'axis':list(map(float,j.find('axis').attrib['xyz'].split())),
               'limits_deg':[math.degrees(float(limit.attrib[k])) for k in ['lower','upper']]})
    def fk(self,angles):
        T=np.eye(4);points=[[0.,0.,0.]];axes=[]
        for j,q in zip(self.joints,angles):
            r,p,y=j['rpy'];O=np.eye(4)
            O[:3,:3]=rotation([0,0,1],y)@rotation([0,1,0],p)@rotation([1,0,0],r)
            O[:3,3]=j['xyz'];T=T@O
            points.append(T[:3,3].tolist());axes.append((T[:3,:3]@j['axis']).tolist())
            Q=np.eye(4);Q[:3,:3]=rotation(j['axis'],math.radians(q));T=T@Q
        return {'points_m':points,'joint_axes':axes,'flange_xyz_m':T[:3,3].tolist(),'flange_rotation':T[:3,:3].tolist()}

def interface_for_serial(serial):
    for interface in Path('/sys/class/net').glob('can*'):
        device=(interface/'device').resolve()
        for parent in [device,*device.parents]:
            f=parent/'serial'
            if f.exists() and f.read_text().strip()==serial:
                if not int((interface/'flags').read_text().strip(),16)&1:
                    raise OSError(f'{interface.name} DOWN: USB-CAN 활성화 필요')
                return interface.name
    raise OSError('팔 USB-CAN 어댑터를 찾을 수 없습니다.')

class ArmMonitor:
    def __init__(self,interface='can4',clock=time.monotonic):
        self.connection_enabled=False;self.interface=interface;self.clock=clock;self.lock=threading.RLock()
        device_file=ROOT.parent/'arm_default/config/feedback_device.json'
        self.usb_serial=json.loads(device_file.read_text()).get('usb_serial') if device_file.exists() else None
        self.model=Model(ROOT/'models/piper.urdf');self.joints=[None]*6;self.seen={};self.status=None
        self.pose=[None]*6;self.gripper=None;self.count=0;self.error=None;self.history=deque();self.drivers={}
        self.reference_path=ROOT/'default_pose.json';self.reference=None
        if self.reference_path.exists():
            try:self.reference=json.loads(self.reference_path.read_text())
            except (OSError,ValueError):self.error='default 저장 파일을 읽지 못했습니다.'
    def decode(self,canid,data):
        if len(data)!=8:return
        now=self.clock()
        with self.lock:
            self.count+=1
            if 0x2a5<=canid<=0x2a7:
                i=(canid-0x2a5)*2;self.joints[i:i+2]=[x*.001 for x in struct.unpack('>ii',data)]
                self.seen[f'j{i}']=now
                if None not in self.joints:
                    self.history.append((now,list(self.joints)))
                    while self.history and now-self.history[0][0]>1.5:self.history.popleft()
            elif 0x261<=canid<=0x266:
                index=canid-0x261
                self.drivers[index]={'enabled':bool(data[5]&0x40),'fault_bits':data[5]&0xbf}
                self.seen[f'driver{index}']=now
            elif canid==0x2a1:
                self.status={'control_mode':data[0],'arm_status':data[1],'motion_mode':data[2],'teach_status':data[3],
                    'motion_status':data[4],'error_code':int.from_bytes(data[6:8],'big')};self.seen['status']=now
            elif 0x2a2<=canid<=0x2a4:
                i=(canid-0x2a2)*2;values=struct.unpack('>ii',data)
                self.pose[i:i+2]=[x*(1e-6 if i+k<3 else .001) for k,x in enumerate(values)];self.seen[f'p{i}']=now
            elif canid==0x2a8:
                self.gripper={'value':int.from_bytes(data[:4],'big',signed=True)*(.001 if data[7]==1 else 1e-6),
                    'unit':'deg' if data[7]==1 else 'm','effort':int.from_bytes(data[4:6],'big',signed=True)*.001,'status':data[6]}
                # Receipt of a zero-filled frame does not prove physical closure.
                # The homed bit (0x80) is reported but not required: the gripper on the arm attached 2026-11-24 never sets it,
                # yet reached commanded widths (0->59 mm, 49->0.2 mm) on 2026-11-25.
                g=self.gripper;all_zero=not any(data);faults=data[6]&0x3f;homed=bool(data[6]&0x80)
                g.update(raw_hex=data.hex(),driver_enabled=bool(data[6]&0x40),homed=homed,fault_bits=faults,
                    position_valid=bool(not all_zero and not faults and g['unit']=='m' and 0<=g['value']<=.081),
                    position_reason=('전체 0값 수신 · 개방폭 미확인' if all_zero else '그리퍼 오류 비트' if faults else
                        '지원 범위/단위 확인 필요' if g['unit']!='m' or not 0<=g['value']<=.081 else '피드백 조건 충족 · 실물 검증 별도'))
                self.seen['gripper']=now
    def set_connection(self,enabled):
        with self.lock:
            self.connection_enabled=bool(enabled);self.seen.clear();self.history.clear()
            self.error=None if enabled else 'operator에서 팔 연결 버튼을 누르세요.'
    def run(self):
        while True:
            if not self.connection_enabled:
                time.sleep(.1);continue
            try:
                if self.usb_serial:
                    resolved=interface_for_serial(self.usb_serial)
                    with self.lock:self.interface=resolved
                with socket.socket(socket.PF_CAN,socket.SOCK_RAW,socket.CAN_RAW) as s:
                    # Filter only documented feedback IDs; never call send/sendall.
                    s.setsockopt(socket.SOL_CAN_RAW,socket.CAN_RAW_FILTER,b''.join(struct.pack('=II',i,0xC00007FF) for i in [*range(0x2a1,0x2a9),*range(0x261,0x267)]))
                    s.bind((self.interface,));s.settimeout(1)
                    with self.lock:self.error=None
                    while self.connection_enabled:
                        try:raw=s.recv(16)
                        except socket.timeout:continue
                        if len(raw)==16:
                            cid,length,data=struct.unpack('=IB3x8s',raw)
                            if length==8:
                                with self.lock:
                                    if self.connection_enabled:self.decode(cid,data)
            except OSError as e:
                with self.lock:self.error=str(e)
                time.sleep(2)
    def snapshot(self):
        with self.lock:
            now=self.clock()
            ages=[now-self.seen.get(f'j{i}',-1e9) for i in [0,2,4]]
            fresh=self.connection_enabled and max(ages)<.7 and None not in self.joints
            fk=self.model.fk(self.joints) if fresh else None
            recent=[q for t,q in self.history if now-t<=1]
            history_span=now-self.history[0][0] if self.history else 0.
            enough=history_span>=1 and len(recent)>10
            joint_span=np.ptp(np.array(recent),axis=0).tolist() if recent else []
            still=enough and max(joint_span,default=999)<.3
            status_age=now-self.seen['status'] if 'status' in self.seen else None
            status_fresh=status_age is not None and status_age<.7
            status_normal=bool(self.status and self.status['error_code']==0 and self.status['arm_status']==0)
            safe=bool(fresh and still and status_fresh and status_normal)
            failures={}
            if not fresh:
                missing_joints=not self.connection_enabled or None in self.joints or any(f'j{i}' not in self.seen for i in (0,2,4))
                failures['joint_feedback']=('팔 관절 피드백 연결을 확인하세요.' if missing_joints else
                                            f'팔 관절 피드백이 {max(ages):.3f}초 지났습니다. 기준은 0.7초 미만입니다.')
            if not enough:
                failures['stationary_samples']=f'팔 정지 관측이 부족합니다. 최근 1초 샘플 {len(recent)}개, 관측 {history_span:.3f}초입니다.'
            elif not still:
                index=int(np.argmax(joint_span))
                failures['joint_motion']=f'최근 1초 동안 {index+1}번 관절이 {joint_span[index]:.3f}° 변했습니다. 정지 기준은 0.300° 미만입니다.'
            if not status_fresh or not self.status:
                failures['arm_status_feedback']=('팔 상태 피드백을 받지 못했습니다.' if status_age is None or not self.status else
                                                f'팔 상태 피드백이 {status_age:.3f}초 지났습니다. 기준은 0.7초 미만입니다.')
            if not status_normal and self.status:
                failures['arm_status_fault']=f"팔 상태 이상 · 상태 코드 {self.status['arm_status']}, 오류 코드 {self.status['error_code']}."
            capture_reason=next(iter(failures.values()),'저장 가능 · 현재 관절 각도만 기록합니다.')
            capture_diagnostics=dict(
                failed_checks=list(failures), link_enabled=self.connection_enabled,
                joint_feedback_age_s={f'J{i+1}–J{i+2}':round(age,6) if f'j{i}' in self.seen else None
                                      for i,age in zip((0,2,4),ages)},
                arm_status_age_s=round(status_age,6) if status_age is not None else None,
                arm_status=self.status.get('arm_status') if self.status else None,
                arm_error_code=self.status.get('error_code') if self.status else None,
                stationary_samples=len(recent), history_span_s=round(history_span,6),
                joint_span_deg=[round(value,6) for value in joint_span] or None)
            return {'interface':self.interface,'usb_serial':self.usb_serial,'connected':fresh,'age':round(max(ages),3) if None not in self.joints else None,
                'drivers_ready':all(now-self.seen.get(f'driver{i}',-1e9)<.25 and self.drivers.get(i,{}).get('enabled') and not self.drivers.get(i,{}).get('fault_bits') for i in range(6)),
                'drivers':dict(self.drivers),
                'joints_deg':list(self.joints),'limits_deg':[j['limits_deg'] for j in self.model.joints],'kinematics':fk,
                'status':dict(self.status) if self.status else None,'reported_pose':{'xyz_m':self.pose[:3],'rpy_deg':self.pose[3:]},
                'gripper':self.gripper,'gripper_age':round(now-self.seen['gripper'],2) if 'gripper' in self.seen else None,
                'rx_count':self.count,'error':self.error,'stationary':bool(still),'capture_ready':safe,
                'capture_reason':capture_reason,'capture_diagnostics':capture_diagnostics,
                'reference':self.reference,
                'reference_kinematics':self.model.fk(self.reference['joints_deg']) if self.reference and self.reference.get('model_sha256')==self.model.hash else None}
    def capture(self):
        with self.lock:
            if not self.snapshot()['capture_ready']:raise ValueError('최신 피드백·정상 상태·1초 이상 정지 상태에서만 저장할 수 있습니다.')
            reference={'name':'default','joints_deg':list(self.joints),'saved_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                'frame':'base_link','model_sha256':self.model.hash,'source':'CAN joint feedback','motion_executed':False}
            tmp=self.reference_path.with_suffix('.tmp');tmp.write_text(json.dumps(reference,indent=2));tmp.replace(self.reference_path)
            self.reference=reference
            return reference
