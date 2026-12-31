"""Saved RGB-D -> geometry -> confirmation -> map TF, isolated ROS domain 94.

No CAN, drivers, action clients or command publishers. Reject default domain.
"""
import argparse,json,math,os,time
from pathlib import Path
assert os.environ.get('ROS_DOMAIN_ID')=='94','Only isolated domain 94 is permitted'
import cv2,numpy as np,rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import Image,CameraInfo
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster,StaticTransformBroadcaster
from scipy.spatial.transform import Rotation
from rclpy.qos import qos_profile_sensor_data
from ros_node import Localizer
from contract import valid_status

ROOT=Path(__file__).resolve().parent.parent
row=next(r for r in json.loads((ROOT/'relocalization_benchmark/data/map.json').read_text()) if r['id']==803)
rgb=cv2.imread(row['rgb']);dep=cv2.imread(row['depth'],-1)
class Fixture(Node):
    def __init__(self):
        super().__init__('offline_localization_fixture');self.tf=TransformBroadcaster(self);self.static=StaticTransformBroadcaster(self)
        self.image=self.create_publisher(Image,'/navigation/input/rgb',qos_profile_sensor_data)
        self.depth=self.create_publisher(Image,'/navigation/input/depth',qos_profile_sensor_data)
        self.info=self.create_publisher(CameraInfo,'/navigation/input/camera_info',qos_profile_sensor_data)
        self.odom=self.create_publisher(Odometry,'/odom',qos_profile_sensor_data)
        self.guard=self.create_publisher(String,'/navigation/input_status',10);self.hybrid=self.create_publisher(String,'/navigation/hybrid_status',10)
        self.status=None;self.statuses=[];self.create_subscription(String,'/navigation/localization_status',self.on_status,10)
        self.last_image=0.;self.create_timer(.05,self.tick)
        B=np.asarray(row['base_from_camera']);q=Rotation.from_matrix(B[:3,:3]).as_quat();t=TransformStamped();t.header.frame_id='base_link';t.child_frame_id='offline_camera'
        t.header.stamp=self.get_clock().now().to_msg();t.transform.translation.x=float(B[0,3]);t.transform.translation.y=float(B[1,3]);t.transform.translation.z=float(B[2,3]);t.transform.rotation.x=float(q[0]);t.transform.rotation.y=float(q[1]);t.transform.rotation.z=float(q[2]);t.transform.rotation.w=float(q[3]);self.static.sendTransform(t)
    def on_status(self,msg):self.status=json.loads(msg.data);self.statuses.append(self.status['state'])
    def tick(self):
        now=self.get_clock().now().to_msg();tf=TransformStamped();tf.header.stamp=now;tf.header.frame_id='odom';tf.child_frame_id='base_link';tf.transform.rotation.w=1.;self.tf.sendTransform(tf)
        odom=Odometry();odom.header=tf.header;odom.child_frame_id='base_link';odom.pose.pose.orientation.w=1.;self.odom.publish(odom)
        for pub,data in [(self.guard,{'arm_allowed':True,'allowed':True}),(self.hybrid,{'wheel_valid':True})]:
            msg=String();msg.data=json.dumps(data);pub.publish(msg)
        if time.monotonic()-self.last_image<.5:return
        self.last_image=time.monotonic()
        a=Image();a.header.stamp=now;a.header.frame_id='offline_camera';a.width=640;a.height=480;a.encoding='bgr8';a.step=640*3;a.data=rgb.tobytes()
        b=Image();b.header=a.header;b.width=640;b.height=480;b.encoding='16UC1';b.step=640*2;b.data=dep.astype('<u2').tobytes()
        c=CameraInfo();c.header=a.header;c.width=640;c.height=480;c.k=np.asarray(row['K']).ravel().tolist()
        self.image.publish(a);self.depth.publish(b);self.info.publish(c)

rclpy.init();args=argparse.Namespace(map_id='map-20261113-163248-7c55ab521f6a',session='isolated-replay-94',shadow=False)
localizer=Localizer(args);fixture=Fixture();executor=MultiThreadedExecutor(num_threads=2);executor.add_node(localizer);executor.add_node(fixture)
result=None;start=time.monotonic();deadline=start+35
try:
    while time.monotonic()<deadline:
        executor.spin_once(timeout_sec=.05)
        # model loading (cold CUDA/JIT caches) is not what this test measures: the 35 s window starts once models are ready
        if fixture.status and fixture.status.get('state')=='loading_models' and time.monotonic()-start<240:deadline=time.monotonic()+35
        if not fixture.status or not valid_status(fixture.status,args.session,fixture.get_clock().now().nanoseconds/1e9):continue
        try:t=fixture.get_clock().now();tf=localizer.buffer.lookup_transform('map','base_link',rclpy.time.Time()).transform
        except Exception:continue
        truth=np.asarray(row['map_from_base']);error=math.hypot(tf.translation.x-truth[0,3],tf.translation.y-truth[1,3])
        angle=2*math.atan2(tf.rotation.z,tf.rotation.w);truth_angle=math.atan2(truth[1,0],truth[0,0]);rotation_error=abs(math.atan2(math.sin(angle-truth_angle),math.cos(angle-truth_angle)))
        assert error<.05 and rotation_error<math.radians(2),(error,rotation_error)
        result={'isolated_domain':94,'map_tf_verified':True,'position_error_m':error,'yaw_error_deg':math.degrees(rotation_error),'states':sorted(set(fixture.statuses)),'hardware_commands':False};break
    assert result is not None,fixture.status
    print(json.dumps(result))
finally:
    localizer.closed.set();localizer.worker.join(timeout=2);executor.shutdown();fixture.destroy_node();localizer.destroy_node();rclpy.shutdown()
