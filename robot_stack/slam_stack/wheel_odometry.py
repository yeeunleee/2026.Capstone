"""Receive-only Scout V2 chassis-feedback odometry. Never transmits CAN frames.

0x221 decoding follows ugv_sdk/src/protocol_v2/agilex_msg_parser_v2.c.
Coordinates: x forward, y left, yaw CCW; base_link is the navigation
ground-projected Scout CAD origin. Covariances are conservative initial
estimates, not a calibrated wheel-slip model. No IMU fusion is implied.
"""
import fcntl
import json
import math
import socket
import struct
import time
from pathlib import Path


def decode_motion(data):
    if len(data) != 8:
        raise ValueError('Scout motion frame must have 8 bytes')
    v, w, lateral, steering = struct.unpack('>hhhh', data)
    return v / 1000.0, w / 1000.0


def integrate(x, y, yaw, v, w, dt):
    angle = w * dt
    if abs(angle) < 1e-8:
        dx, dy = v * dt, 0.0
    else:
        dx, dy = v * math.sin(angle) / w, v * (1 - math.cos(angle)) / w
    return (x + math.cos(yaw)*dx - math.sin(yaw)*dy,
            y + math.sin(yaw)*dx + math.cos(yaw)*dy,
            math.atan2(math.sin(yaw + angle), math.cos(yaw + angle)))


class Track:
    def __init__(self, max_gap=.25):
        self.x = self.y = self.yaw = self.distance = self.turn = 0.0
        self.last = None
        self.v = self.w = 0.0
        self.max_gap = max_gap
        self.fault = None
        self.count = 0

    def update(self, stamp, v, w):
        if self.fault:
            return False
        if not all(map(math.isfinite, (stamp, v, w))) or abs(v)>6 or abs(w)>6:
            self.fault = 'Invalid/out-of-range chassis feedback'
            return False
        if self.last is not None:
            dt = stamp - self.last
            if not 0 < dt <= self.max_gap:
                self.fault = f'CAN timestamp gap {dt:.6f}s; pose continuity unknown; restart mapping after checking bus'
                return False
            av, aw = (self.v+v)/2, (self.w+w)/2
            self.x, self.y, self.yaw = integrate(self.x,self.y,self.yaw,av,aw,dt)
            self.distance += abs(av)*dt
            self.turn += abs(aw)*dt
        self.last, self.v, self.w = stamp, v, w
        self.count += 1
        return True


def resolve_interface(serial):
    for net in Path('/sys/class/net').glob('can*'):
        device = (net/'device').resolve()
        for parent in [device, *device.parents]:
            f = parent/'serial'
            if f.exists() and f.read_text().strip() == serial:
                if not int((net/'flags').read_text().strip(),16)&1:
                    raise RuntimeError(f'{net.name} is DOWN')
                return net.name
    raise RuntimeError('Configured Scout USB-CAN serial not found')


def main():
    import rclpy
    from rclpy.node import Node
    from nav_msgs.msg import Odometry
    from geometry_msgs.msg import TransformStamped
    from std_msgs.msg import String
    from tf2_ros import TransformBroadcaster
    from tf2_msgs.msg import TFMessage

    class WheelOdometry(Node):
        def __init__(self):
            super().__init__('scout_wheel_odometry',namespace='navigation')
            defaults = {'usb_serial':'REPLACE_WITH_DEVICE_SERIAL', 'publish_tf':True,
                        'odom_topic':'/odom', 'odom_frame':'odom', 'base_frame':'base_link'}
            for k,v in defaults.items(): self.declare_parameter(k,v)
            self.p={k:self.get_parameter(k).value for k in defaults}
            # Refuse a second odom publisher or a competing odom -> base TF.
            conflicting=[]
            probe=self.create_subscription(TFMessage,'/tf',lambda m:conflicting.extend(
                t for t in m.transforms if t.header.frame_id==self.p['odom_frame'] and
                t.child_frame_id==self.p['base_frame']),10)
            deadline=time.monotonic()+1.5
            while time.monotonic()<deadline:rclpy.spin_once(self,timeout_sec=.1)
            self.destroy_subscription(probe)
            if self.count_publishers(self.p['odom_topic']) or (self.p['publish_tf'] and conflicting):
                raise RuntimeError('Existing odometry/TF publisher detected; refusing duplicate ownership')
            self.interface=resolve_interface(self.p['usb_serial'])
            lock_path=Path(__file__).resolve().parent/'runs'/'wheel-odometry.lock'
            self.lockfile=lock_path.open('a')
            fcntl.flock(self.lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.sock=socket.socket(socket.PF_CAN,socket.SOCK_RAW,socket.CAN_RAW)
            self.sock.setsockopt(socket.SOL_CAN_RAW,socket.CAN_RAW_FILTER,
                b''.join(struct.pack('=II',i,0xC00007FF) for i in [0x211,0x221]))
            # Linux SO_TIMESTAMPNS: use kernel receive time, not queued callback time.
            self.sock.setsockopt(socket.SOL_SOCKET,35,1)
            self.sock.setsockopt(socket.SOL_SOCKET,40,1)  # SO_RXQ_OVFL: detect actual queue loss
            self.queue_overflow=0;self.delayed_samples=0
            self.sock.bind((self.interface,)); self.sock.setblocking(False)
            self.track=Track();self.system=None;self.system_stamp=0.;self.start=time.time()
            self.pub=self.create_publisher(Odometry,self.p['odom_topic'],10)
            self.status=self.create_publisher(String,'wheel_odom_status',10)
            self.tf=TransformBroadcaster(self) if self.p['publish_tf'] else None
            self.create_timer(.005,self.receive);self.create_timer(1.,self.report)
            self.get_logger().info(f'Receive-only Scout V2 on {self.interface}; topic={self.p["odom_topic"]}; TF={self.p["publish_tf"]}; CAN transmit API absent')

        def receive(self):
            newest=None;drained=False
            for _ in range(256):
                try: raw,anc,flags,address=self.sock.recvmsg(16,128)
                except BlockingIOError:
                    drained=True;break
                if len(raw)!=16: continue
                cid,length,data=struct.unpack('=IB3x8s',raw)
                if length!=8 or cid not in (0x211,0x221): continue
                stamps=[struct.unpack('=qq',value[:16]) for level,typ,value in anc if level==socket.SOL_SOCKET and typ==35]
                if not stamps: self.track.fault='Kernel receive timestamp missing';continue
                sec,ns=stamps[0];stamp=sec+ns/1e9
                drops=[struct.unpack('=I',value[:4])[0] for level,typ,value in anc if level==socket.SOL_SOCKET and typ==40]
                if drops and drops[-1]!=self.queue_overflow:
                    self.queue_overflow=drops[-1];self.track.fault='CAN receive queue overflow; motion samples lost';continue
                age=time.time()-stamp
                if age<-.05:self.track.fault='CAN receive timestamp is in the future';continue
                # Scheduling delay is not missing motion: integrate complete, contiguous
                # kernel-timestamped samples, then publish only the newest fresh sample.
                if age>.25:self.delayed_samples+=1
                if cid==0x211:
                    self.system={'vehicle_state':data[0],'control_mode':data[1],
                                 'battery_voltage':int.from_bytes(data[2:4],'big')/10,
                                 'error_code':int.from_bytes(data[4:6],'big')}
                    self.system_stamp=stamp
                    continue
                if self.system is None: continue
                if stamp-self.system_stamp>1 or self.system['vehicle_state']!=0 or self.system['error_code']!=0:
                    self.track.fault='Chassis system feedback stale or faulted';continue
                v,w=decode_motion(data)
                if not self.track.update(stamp,v,w): continue
                newest=(sec,ns,v,w)
            if drained and self.track.last is not None and time.time()-self.track.last>self.track.max_gap and not self.track.fault:
                self.track.fault='CAN motion feedback timeout; pose continuity unknown; restart mapping after checking bus'
            if newest and not self.track.fault and 0<=time.time()-self.track.last<=.25:
                self.publish_latest(*newest)

        def publish_latest(self,sec,ns,v,w):
            t=self.track;msg=Odometry()
            msg.header.stamp.sec=sec;msg.header.stamp.nanosec=ns
            msg.header.frame_id=self.p['odom_frame'];msg.child_frame_id=self.p['base_frame']
            msg.pose.pose.position.x=t.x;msg.pose.pose.position.y=t.y
            msg.pose.pose.orientation.z=math.sin(t.yaw/2);msg.pose.pose.orientation.w=math.cos(t.yaw/2)
            msg.twist.twist.linear.x=v;msg.twist.twist.angular.z=w
            for i,value in zip([0,7,14,21,28,35],[.001+.01*t.distance,.001+.02*t.distance,1e6,1e6,1e6,.001+.02*t.turn+.005*t.distance]):msg.pose.covariance[i]=value
            for i,value in zip([0,7,14,21,28,35],[.01,.02,1e6,1e6,1e6,.02]):msg.twist.covariance[i]=value
            self.pub.publish(msg)
            if self.tf:
                tf=TransformStamped();tf.header=msg.header;tf.child_frame_id=msg.child_frame_id
                tf.transform.translation.x=t.x;tf.transform.translation.y=t.y
                tf.transform.rotation=msg.pose.pose.orientation;self.tf.sendTransform(tf)

        def report(self):
            t=self.track;age=None if t.last is None else time.time()-t.last
            data={'interface':self.interface,'valid':t.last is not None and not t.fault,'fault':t.fault,
                  'received':t.count,'age_s':age,'v_mps':t.v,'w_radps':t.w,'distance_m':t.distance,
                  'pose':[t.x,t.y,t.yaw],'system':self.system,'can_tx_frames':0,
                  'queue_overflow':self.queue_overflow,'delayed_samples_integrated':self.delayed_samples}
            msg=String();msg.data=json.dumps(data);self.status.publish(msg)
            self.get_logger().info(msg.data)
            if t.last is None and time.time()-self.start>5:
                raise RuntimeError('No valid Scout V2 feedback within five seconds')

    rclpy.init();node=None
    try:
        node=WheelOdometry();rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        if node: node.sock.close();node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__=='__main__': main()
