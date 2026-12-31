"""Receive-only wrist TF and synchronized RGB-D gate. No motion publishers."""
import os,sys,json,threading,time,copy
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data,QoSProfile,ReliabilityPolicy
from sensor_msgs.msg import Image,CameraInfo
from std_msgs.msg import String
from geometry_msgs.msg import TransformStamped
from tf2_ros import Buffer,TransformListener,TransformBroadcaster
from message_filters import Subscriber,ApproximateTimeSynchronizer
from mount import Mount,NAV

class Guard(Node):
    def __init__(self):
        super().__init__('input_guard',namespace='navigation')
        self.declare_parameter('synthetic',False)
        self.synthetic=self.get_parameter('synthetic').value
        if self.synthetic and os.environ.get('ROS_DOMAIN_ID')!='91':raise RuntimeError('Synthetic input requires isolated ROS_DOMAIN_ID=91')
        self.mount=Mount();self.monitor=None
        if not self.synthetic:
            sys.path.insert(0,str(NAV/'control_center'))
            from arm_feedback import ArmMonitor
            self.monitor=ArmMonitor(os.environ.get('PIPER_CAN_INTERFACE','can0'))
            threading.Thread(target=self.monitor.run,daemon=True).start()
        self.buffer=Buffer();self.listener=TransformListener(self.buffer,self);self.tf=TransformBroadcaster(self)
        self.pub_rgb=self.create_publisher(Image,'input/rgb',qos_profile_sensor_data)
        self.pub_depth=self.create_publisher(Image,'input/depth',QoSProfile(depth=2,reliability=ReliabilityPolicy.RELIABLE))
        self.pub_info=self.create_publisher(CameraInfo,'input/camera_info',QoSProfile(depth=2,reliability=ReliabilityPolicy.RELIABLE))
        # Obstacle perception must not wait for RGB keyframes or RGB-D synchronization.
        reliable=QoSProfile(depth=2,reliability=ReliabilityPolicy.RELIABLE)
        self.obstacle_depth_pub=self.create_publisher(Image,'obstacle_input/depth',reliable)
        self.obstacle_info_pub=self.create_publisher(CameraInfo,'obstacle_input/camera_info',reliable)
        self.obstacle_info=None;self.obstacle_info_seen=0.;self.obstacle_seen=0.;self.obstacle_count=0
        self.status=self.create_publisher(String,'input_status',10)
        self.forward_allowed=False;self.count=0;self.last_image=None;self.last_reason='카메라/TF 대기'
        self.subs=[Subscriber(self,typ,topic,qos_profile=qos_profile_sensor_data) for typ,topic in [(Image,'/camera/camera/color/image_raw'),(Image,'/camera/camera/aligned_depth_to_color/image_raw'),(CameraInfo,'/camera/camera/color/camera_info')]]
        self.subs[1].registerCallback(self.obstacle_depth)
        self.subs[2].registerCallback(self.cache_obstacle_info)
        self.sync=ApproximateTimeSynchronizer(self.subs,10,.03);self.sync.registerCallback(self.images)
        self.create_timer(.05,self.transforms);self.create_timer(1.,self.report)
    def arm(self):
        if self.synthetic:return {'connected':True,'age':0.,'stationary':True,'joints_deg':self.mount.reference['joints_deg']}
        return self.monitor.snapshot()
    def transforms(self):
        state=self.arm()
        if not state.get('connected') or state.get('age') is None or state['age']>=.7:return
        try:
            t=self.buffer.lookup_transform('camera_link','camera_color_optical_frame',rclpy.time.Time()).transform
            camera_optical=np.eye(4);camera_optical[:3,3]=[t.translation.x,t.translation.y,t.translation.z]
            camera_optical[:3,:3]=Rotation.from_quat([t.rotation.x,t.rotation.y,t.rotation.z,t.rotation.w]).as_matrix()
            matrix=self.mount.optical(state['joints_deg'])@np.linalg.inv(camera_optical)
            out=TransformStamped();out.header.stamp=self.get_clock().now().to_msg();out.header.frame_id='base_link';out.child_frame_id='camera_link'
            out.transform.translation.x,out.transform.translation.y,out.transform.translation.z=map(float,matrix[:3,3])
            q=Rotation.from_matrix(matrix[:3,:3]).as_quat();out.transform.rotation.x,out.transform.rotation.y,out.transform.rotation.z,out.transform.rotation.w=map(float,q)
            self.tf.sendTransform(out)
        except Exception as e:self.last_reason='카메라 내부 TF 대기: '+str(e)[:150]
    def images(self,rgb,depth,info):
        self.forward_allowed=False
        self.last_image=time.monotonic();allowed,reason=self.mount.gate(self.arm());self.last_reason=reason
        if not allowed:return
        if (rgb.width,rgb.height)!=(depth.width,depth.height) or (rgb.width,rgb.height)!=(info.width,info.height) or info.k[0]<=0:
            self.last_reason='정합 깊이/CameraInfo 크기 또는 내부 보정 오류';return
        if rgb.header.frame_id!=depth.header.frame_id or rgb.header.frame_id!=info.header.frame_id:
            self.last_reason='RGB-D optical frame 불일치';return
        age=(self.get_clock().now().nanoseconds-(rgb.header.stamp.sec*10**9+rgb.header.stamp.nanosec))/1e9
        if not -.1<=age<=.5:self.last_reason='이미지 시각 지연';return
        if not self.buffer.can_transform('base_link',rgb.header.frame_id,rclpy.time.Time()):self.last_reason='base→camera TF 없음';return
        self.pub_rgb.publish(rgb);self.pub_depth.publish(depth);self.pub_info.publish(info);self.count+=1;self.forward_allowed=True
    def cache_obstacle_info(self,info):
        self.obstacle_info=info;self.obstacle_info_seen=time.monotonic()
    def obstacle_depth(self,depth):
        info=self.obstacle_info
        if info is None or time.monotonic()-self.obstacle_info_seen>1.:return
        if not self.mount.gate(self.arm())[0]:return
        if (depth.width,depth.height)!=(info.width,info.height) or depth.header.frame_id!=info.header.frame_id:return
        if info.k[0]<=0 or info.k[4]<=0 or depth.encoding not in ('16UC1','32FC1'):return
        age=(self.get_clock().now().nanoseconds-(depth.header.stamp.sec*10**9+depth.header.stamp.nanosec))/1e9
        if not -.1<=age<.3:return
        if not self.buffer.can_transform('base_link',depth.header.frame_id,rclpy.time.Time()):return
        # Intrinsics are calibration metadata; attach them to this depth exposure.
        paired=copy.deepcopy(info);paired.header=copy.deepcopy(depth.header)
        self.obstacle_depth_pub.publish(depth);self.obstacle_info_pub.publish(paired)
        self.obstacle_seen=time.monotonic();self.obstacle_count+=1
    def report(self):
        out=String();out.data=json.dumps({'allowed':self.forward_allowed and self.mount.gate(self.arm())[0] and self.last_image is not None and time.monotonic()-self.last_image<1.,'forwarded':self.count,'reason':self.last_reason,'camera_age_s':None if self.last_image is None else time.monotonic()-self.last_image,'obstacle_forwarded':self.obstacle_count,'obstacle_camera_age_s':time.monotonic()-self.obstacle_seen if self.obstacle_seen else None,'synthetic':self.synthetic,'motion_commands_sent':False},ensure_ascii=False);self.status.publish(out)

if __name__=='__main__':
    rclpy.init();node=Guard()
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
