"""Receive-only wrist TF and synchronized RGB-D gate. No motion publishers."""
import os,sys,json,threading,time,copy
from pathlib import Path
from collections import deque
from depth_filter import filter_message
import numpy as np
from scipy.spatial.transform import Rotation
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data,QoSProfile,ReliabilityPolicy
from sensor_msgs.msg import Image,CameraInfo
from std_msgs.msg import String
from geometry_msgs.msg import TransformStamped
from tf2_ros import Buffer,TransformListener,TransformBroadcaster
from message_filters import Subscriber,ApproximateTimeSynchronizer
from mount import Mount,NAV
from wrist_mask import mask_image_msg


def feedback_state(monitor):
    # Camera TF needs six measured angles, not UI FK or the 1s motion history.
    now=monitor.clock()
    with monitor.lock:
        q=list(monitor.joints)
        age=max(now-monitor.seen.get('j'+str(i),-1e9) for i in (0,2,4))
        return {'connected':monitor.connection_enabled and None not in q and age<.7,
                'age':age if None not in q else None,'joints_deg':q}

class Guard(Node):
    def __init__(self):
        super().__init__('input_guard',namespace='navigation')
        self.declare_parameter('synthetic',False)
        self.synthetic=self.get_parameter('synthetic').value
        if self.synthetic and os.environ.get('ROS_DOMAIN_ID')!='91':raise RuntimeError('Synthetic input requires isolated ROS_DOMAIN_ID=91')
        self.mount=Mount();self.monitor=None;self.obstacle_received=0;self.obstacle_drops={}
        if not self.synthetic:
            sys.path.insert(0,str(NAV/'control_center'))
            from arm_feedback import ArmMonitor
            self.monitor=ArmMonitor(os.environ.get('PIPER_CAN_INTERFACE','can0'))
            # Explicit SLAM start opens feedback reception only; never enables motors.
            self.monitor.set_connection(True)
            threading.Thread(target=self.monitor.run,daemon=True).start()
        self.buffer=Buffer();self.listener=TransformListener(self.buffer,self);self.tf=TransformBroadcaster(self)
        self.declare_parameter('corner_mask',True);self.corner_mask=bool(self.get_parameter('corner_mask').value)
        self.pub_rgb=self.create_publisher(Image,'input/rgb',qos_profile_sensor_data)
        self.pub_depth=self.create_publisher(Image,'input/depth',qos_profile_sensor_data)
        self.pub_info=self.create_publisher(CameraInfo,'input/camera_info',qos_profile_sensor_data)
        # Obstacle perception must not wait for RGB keyframes or RGB-D synchronization.
        reliable=QoSProfile(depth=2,reliability=ReliabilityPolicy.RELIABLE)
        self.obstacle_depth_pub=self.create_publisher(Image,'obstacle_input/depth',reliable)
        self.obstacle_info_pub=self.create_publisher(CameraInfo,'obstacle_input/camera_info',reliable)
        self.obstacle_info=None;self.obstacle_info_seen=0.;self.obstacle_seen=0.;self.obstacle_count=0
        self.pending_lock=threading.Lock();self.depth_event=threading.Event();self.running=True;self.tf_group=MutuallyExclusiveCallbackGroup();self.tf_seen=0.;self.tf_count=0;self.tf_error=None;self.rgbd_seen=0.;self.rgbd_pair_delta_s=None
        self.tf_timer_last=None;self.tf_timer_gap_ms=0.;self.tf_callback_ms=0.;self.tf_callback_cpu_ms=0.;self.depth_cpu_ms=0.
        self.pending_depth=deque(maxlen=6);self.pending_rgbd=deque(maxlen=6);self.filter_stats={};self.filter_ms=0.;self.tf_wait_drops=0
        self.status=self.create_publisher(String,'input_status',10)
        # While the object mission moves the wrist camera (base stopped), depth projected with feedback-delayed joint
        # angles leaves false marks in the local costmap: skip obstacle depth for that window (operator nav_view flag).
        self.fine={};self.fine_seen=0.
        self.create_subscription(String,'/navigation/fine_approach',self.on_fine,10)
        self.forward_allowed=False;self.count=0;self.last_image=None;self.last_reason='카메라/TF 대기'
        self.subs=[Subscriber(self,typ,topic,qos_profile=qos_profile_sensor_data) for typ,topic in [(Image,'/camera/camera/color/image_raw'),(Image,'/camera/camera/aligned_depth_to_color/image_raw'),(CameraInfo,'/camera/camera/color/camera_info')]]
        self.subs[1].registerCallback(self.obstacle_depth)
        self.subs[2].registerCallback(self.cache_obstacle_info)
        self.sync=ApproximateTimeSynchronizer(self.subs[:2],10,.03);self.sync.registerCallback(self.images)
        self.create_timer(.05,self.transforms,callback_group=self.tf_group);self.create_timer(.02,self.flush_pending);self.create_timer(.1,self.report)
        self.depth_thread=threading.Thread(target=self.depth_worker,daemon=True);self.depth_thread.start()
    def on_fine(self,msg):
        try:
            d=json.loads(msg.data)
            if isinstance(d,dict):self.fine=d;self.fine_seen=time.monotonic()
        except ValueError:pass
    def wrist_moving(self):
        return time.monotonic()-self.fine_seen<1. and self.fine.get('camera')=='moving'
    def arm(self):
        if self.synthetic:return {'connected':True,'age':0.,'stationary':True,'joints_deg':self.mount.reference['joints_deg']}
        return feedback_state(self.monitor)
    def transforms(self):
        began=time.perf_counter();cpu=time.thread_time()
        if self.tf_timer_last is not None:self.tf_timer_gap_ms=(began-self.tf_timer_last)*1000
        self.tf_timer_last=began
        try:self.publish_wrist_transform()
        finally:
            self.tf_callback_ms=(time.perf_counter()-began)*1000
            self.tf_callback_cpu_ms=(time.thread_time()-cpu)*1000
    def publish_wrist_transform(self):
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
            self.tf.sendTransform(out);self.tf_seen=time.monotonic();self.tf_count+=1;self.tf_error=None
        except Exception as e:self.tf_error=str(e)[:150]
    def images(self,rgb,depth):
        self.forward_allowed=False
        self.last_image=time.monotonic();allowed,reason=self.mount.gate(self.arm());self.last_reason=reason
        info=self.obstacle_info
        if info is None or time.monotonic()-self.obstacle_info_seen>1.:self.last_reason='RGB-D CameraInfo 대기';return
        self.rgbd_pair_delta_s=abs((rgb.header.stamp.sec-depth.header.stamp.sec)+(rgb.header.stamp.nanosec-depth.header.stamp.nanosec)/1e9)
        if not allowed:return
        if (rgb.width,rgb.height)!=(depth.width,depth.height) or (rgb.width,rgb.height)!=(info.width,info.height) or info.k[0]<=0:
            self.last_reason='정합 깊이/CameraInfo 크기 또는 내부 보정 오류';return
        if rgb.header.frame_id!=depth.header.frame_id or rgb.header.frame_id!=info.header.frame_id:
            self.last_reason='RGB-D optical frame 불일치';return
        age=(self.get_clock().now().nanoseconds-(rgb.header.stamp.sec*10**9+rgb.header.stamp.nanosec))/1e9
        if not -.1<=age<=.5:self.last_reason='이미지 시각 지연';return
        if not self.buffer.can_transform('base_link',rgb.header.frame_id,rclpy.time.Time()):self.last_reason='base→camera TF 없음';return
        self.pending_rgbd.append((rgb,depth,info));self.flush_pending()
    def cache_obstacle_info(self,info):
        self.obstacle_info=info;self.obstacle_info_seen=time.monotonic()
    def obstacle_drop(self,reason):
        self.obstacle_drops[reason]=self.obstacle_drops.get(reason,0)+1
    def obstacle_depth(self,depth):
        self.obstacle_received+=1
        info=self.obstacle_info
        if info is None or time.monotonic()-self.obstacle_info_seen>1.:self.obstacle_drop('camera_info_unavailable');return
        allowed,reason=self.mount.gate(self.arm())
        if not allowed:self.obstacle_drop(reason);return
        if (depth.width,depth.height)!=(info.width,info.height) or depth.header.frame_id!=info.header.frame_id:self.obstacle_drop('calibration_mismatch');return
        if info.k[0]<=0 or info.k[4]<=0 or depth.encoding not in ('16UC1','32FC1'):self.obstacle_drop('invalid_depth_or_intrinsics');return
        age=(self.get_clock().now().nanoseconds-(depth.header.stamp.sec*10**9+depth.header.stamp.nanosec))/1e9
        if not -.1<=age<.3:self.obstacle_drop('depth_timestamp_stale');return
        if not self.buffer.can_transform('base_link',depth.header.frame_id,rclpy.time.Time()):self.obstacle_drop('camera_tf_unavailable');return
        with self.pending_lock:
            if len(self.pending_depth)==self.pending_depth.maxlen:self.obstacle_drop('tf_queue_full')
            self.pending_depth.append((depth,info))
        self.depth_event.set()
    def exact_tf(self,header):
        return self.buffer.can_transform('base_link',header.frame_id,rclpy.time.Time.from_msg(header.stamp))
    def process_depth_pending(self):
        candidate=None
        with self.pending_lock:
            while self.pending_depth:
                depth,info=self.pending_depth[0]
                age=(self.get_clock().now().nanoseconds-depth.header.stamp.sec*10**9-depth.header.stamp.nanosec)/1e9
                if age>=.3 or age<-.1:
                    self.pending_depth.popleft();self.tf_wait_drops+=1;self.obstacle_drop('exact_camera_tf_timeout');continue
                if not self.exact_tf(depth.header):break
                self.pending_depth.popleft()
                if candidate is not None:self.obstacle_drop('superseded_depth')
                candidate=(depth,info)
        if candidate is None:return
        depth,info=candidate;allowed,reason=self.mount.gate(self.arm())
        if not allowed:self.obstacle_drop(reason);return
        if self.wrist_moving():self.obstacle_drop('wrist_camera_moving');return
        began=time.monotonic();cpu=time.thread_time();filtered,stats=filter_message(depth);elapsed=time.monotonic()-began
        self.depth_cpu_ms=(time.thread_time()-cpu)*1000
        age=(self.get_clock().now().nanoseconds-depth.header.stamp.sec*10**9-depth.header.stamp.nanosec)/1e9
        if not -.1<=age<.3:self.obstacle_drop('filter_output_stale');return
        self.filter_stats=stats;self.filter_ms=elapsed*1000
        paired=copy.deepcopy(info);paired.header=copy.deepcopy(depth.header)
        self.obstacle_depth_pub.publish(filtered);self.obstacle_info_pub.publish(paired)
        self.obstacle_seen=time.monotonic()-max(0.,age);self.obstacle_count+=1
    def depth_worker(self):
        while self.running:
            self.depth_event.wait(.02);self.depth_event.clear()
            if not self.running:break
            try:self.process_depth_pending()
            except Exception as e:self.obstacle_drop('depth_worker_error');self.tf_error='깊이 처리 오류: '+str(e)[:120]
    def flush_pending(self):
        candidate=None
        while self.pending_rgbd:
            rgb,depth,info=self.pending_rgbd[0]
            age=(self.get_clock().now().nanoseconds-rgb.header.stamp.sec*10**9-rgb.header.stamp.nanosec)/1e9
            if age>=.5 or age<-.1:self.pending_rgbd.popleft();self.last_reason='RGB-D 시각/TF 지연';continue
            if not self.exact_tf(rgb.header) or not self.exact_tf(depth.header):break
            self.pending_rgbd.popleft();candidate=(rgb,depth,info)
        if candidate is None:return
        rgb,depth,info=candidate
        if not self.mount.gate(self.arm())[0]:return
        # CameraInfo is calibration, not a third exposure to synchronize.
        paired=copy.deepcopy(info);paired.header=copy.deepcopy(rgb.header)
        # Gripper fingers are fixed in the wrist camera view; hide them from SLAM/VO/relocalization inputs.
        if self.corner_mask:rgb,depth=mask_image_msg(rgb),mask_image_msg(depth)
        self.pub_rgb.publish(rgb);self.pub_depth.publish(depth);self.pub_info.publish(paired)
        self.count+=1;self.forward_allowed=True
        self.rgbd_seen=time.monotonic()-max(0.,(self.get_clock().now().nanoseconds-rgb.header.stamp.sec*10**9-rgb.header.stamp.nanosec)/1e9)
    def close(self):
        self.running=False;self.depth_event.set();self.depth_thread.join(timeout=2.)
    def report(self):
        arm_allowed,arm_reason=self.mount.gate(self.arm())
        obstacle_age=time.monotonic()-self.obstacle_seen if self.obstacle_seen else None
        out=String();out.data=json.dumps({'obstacle_allowed':bool(arm_allowed and obstacle_age is not None and obstacle_age<.5),'arm_allowed':arm_allowed,'arm_reason':arm_reason,'allowed':self.forward_allowed and self.mount.gate(self.arm())[0] and self.last_image is not None and time.monotonic()-self.last_image<1.,'forwarded':self.count,'reason':self.last_reason,'camera_age_s':None if self.last_image is None else time.monotonic()-self.last_image,'obstacle_forwarded':self.obstacle_count,'obstacle_camera_age_s':time.monotonic()-self.obstacle_seen if self.obstacle_seen else None,'synthetic':self.synthetic,'pose_filter_enabled':False,'obstacle_received':self.obstacle_received,'obstacle_drops':dict(self.obstacle_drops),'motion_commands_sent':False,'depth_filter':dict(self.filter_stats,processing_ms=self.filter_ms,thread_cpu_ms=self.depth_cpu_ms),'exact_tf_queue_depth':len(self.pending_depth),'exact_tf_timeout_drops':self.tf_wait_drops,'rgbd_forward_age_s':time.monotonic()-self.rgbd_seen if self.rgbd_seen else None,'rgbd_pair_delta_s':self.rgbd_pair_delta_s,'wrist_tf_age_s':time.monotonic()-self.tf_seen if self.tf_seen else None,'wrist_tf_published':self.tf_count,'wrist_tf_error':self.tf_error,'executor':'single_threaded_ros_with_depth_worker','wrist_tf_timer_gap_ms':self.tf_timer_gap_ms,'wrist_tf_callback_ms':self.tf_callback_ms,'wrist_tf_callback_cpu_ms':self.tf_callback_cpu_ms},ensure_ascii=False);self.status.publish(out)

if __name__=='__main__':
    rclpy.init();node=Guard()
    # The multi-threaded wait-set loop starved Python callbacks on this runtime.
    # Keep ROS dispatch serial; native depth filtering runs in depth_thread.
    executor=SingleThreadedExecutor();executor.add_node(node)
    try:executor.spin()
    except KeyboardInterrupt:pass
    finally:
        node.close();executor.shutdown(timeout_sec=2.);node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
