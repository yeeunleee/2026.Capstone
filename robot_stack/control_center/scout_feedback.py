"""Scout V2 feedback only. No send API, controller or command subscriptions.
Layout: scout/ros2_ws/src/ugv_sdk/src/protocol_v2/agilex_protocol_v2.h
and agilex_msg_parser_v2.c (network big-endian state fields).
"""
import socket,struct,threading,time
from arm_feedback import interface_for_serial
from base_feedback import MOTION_FEEDBACK_MAX_AGE_S
import os

SERIAL = os.environ.get('SCOUT_ADAPTER_SERIAL', 'REPLACE_WITH_SCOUT_ADAPTER_SERIAL')
SYSTEM_FEEDBACK_MAX_AGE_S = 1.
class ScoutFeedback:
    def __init__(self,node,enabled):
        from scout_msgs.msg import ScoutStatus
        self.node=node;self.message_type=ScoutStatus;self.enabled=enabled
        self.pub=node.create_publisher(ScoutStatus,'/navigation/scout_status_passive',10)
        self.lock=threading.RLock();self.frames={};self.error='Scout 연결 버튼을 누르세요.';self.interface=None
        self.last_publish=0.;self.stop=threading.Event()
    def decode(self,cid,data,now):
        if cid not in (0x211,0x221) or len(data)!=8:return False
        with self.lock:self.frames[cid]=(now,bytes(data))
        return True
    def state(self,now):
        with self.lock:
            if not all(cid in self.frames and 0<=now-self.frames[cid][0]<limit for cid, limit in (
                    (0x211, SYSTEM_FEEDBACK_MAX_AGE_S), (0x221, MOTION_FEEDBACK_MAX_AGE_S))):
                return None
            system=self.frames[0x211][1];motion=self.frames[0x221][1]
            v,w,lateral,steering=struct.unpack('>hhhh',motion)
            # Four ordinary tires: nonzero lateral is unexpected; do not certify stop.
            if lateral!=0:return None
            return {'vehicle_state':system[0],'control_mode':system[1],'battery_voltage':int.from_bytes(system[2:4],'big',signed=True)*.1,'error_code':int.from_bytes(system[4:6],'big'),'linear_velocity':v/1000.,'angular_velocity':w/1000.}
    def snapshot(self):
        with self.lock:
            now = time.monotonic()
            enabled = self.enabled()
            state = self.state(now) if enabled else None
            ages = {hex(k): now-t for k,(t,_) in self.frames.items()}
            system = self.frames.get(0x211)
            motion = self.frames.get(0x221)
            healthy_system = bool(system and system[1][0] == 0 and system[1][1] == 1 and system[1][4:6] == b'\0\0')
            valid_motion = bool(motion and motion[1][4:6] == b'\0\0')
            issue = None
            if enabled:
                if (system and not healthy_system) or (motion and not valid_motion):
                    issue = 'invalid_can_feedback'
                elif state is None:
                    issue = 'stale_can_feedback'
            fallback = (issue == 'stale_can_feedback' and healthy_system and valid_motion
                        and 0 <= ages['0x211'] < SYSTEM_FEEDBACK_MAX_AGE_S
                        and ages['0x221'] >= MOTION_FEEDBACK_MAX_AGE_S)
            return {'frame_age_s':{key:round(age,3) for key,age in ages.items()},'fresh':state is not None,
                    'interface':self.interface,'error':None if state else self.error,'status':state,'receive_only':True,
                    'feedback_issue':issue,'wheel_fallback_allowed':fallback}
    def clear(self,message):
        with self.lock:self.frames.clear();self.error=message
    def run(self):
        while not self.stop.is_set():
            if not self.enabled():self.clear('Scout 수신 해제됨');self.stop.wait(.1);continue
            try:
                interface=interface_for_serial(SERIAL);index=socket.if_nametoindex(interface);self.interface=interface
                with socket.socket(socket.PF_CAN,socket.SOCK_RAW,socket.CAN_RAW) as s:
                    s.setsockopt(socket.SOL_CAN_RAW,socket.CAN_RAW_FILTER,b''.join(struct.pack('=II',cid,0xC00007FF) for cid in (0x211,0x221)))
                    s.bind((interface,));s.settimeout(.1);self.clear('차체 CAN 상태 프레임 수신 대기')
                    while self.enabled() and not self.stop.is_set():
                        if socket.if_nametoindex(interface)!=index:raise OSError('USB-CAN 재연결: 수신 재시작')
                        try:raw=s.recv(16)
                        except socket.timeout:continue
                        cid,n,data=struct.unpack('=IB3x8s',raw)
                        if cid & 0xE0000000 or n!=8:continue
                        now=time.monotonic();self.decode(cid,data,now);state=self.state(now)
                        if state is not None and now-self.last_publish>=.05 and self.enabled():
                            msg=self.message_type();msg.header.stamp=self.node.get_clock().now().to_msg()
                            for key,value in state.items():setattr(msg,key,value)
                            self.pub.publish(msg);self.last_publish=now
            except (OSError,ValueError) as exc:self.clear(str(exc));self.stop.wait(.2)
