"""Isolated synthetic integration test: never opens CAN or a camera."""
import os,time,json,subprocess,signal,sys
from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile,DurabilityPolicy
from sensor_msgs.msg import Image,CameraInfo,PointCloud2
from nav_msgs.msg import Odometry,OccupancyGrid
from geometry_msgs.msg import TransformStamped
from tf2_ros import StaticTransformBroadcaster
from lifecycle_msgs.srv import GetState
ROOT=Path(__file__).resolve().parent
assert os.environ.get('ROS_DOMAIN_ID')=='91'
rclpy.init();n=Node('synthetic_fixture')
q=qos_profile_sensor_data
pubs=[n.create_publisher(t,p,q) for t,p in [(Image,'/camera/camera/color/image_raw'),(Image,'/camera/camera/aligned_depth_to_color/image_raw'),(CameraInfo,'/camera/camera/color/camera_info')]]
tf=StaticTransformBroadcaster(n);t=TransformStamped();t.header.frame_id='camera_link';t.child_frame_id='camera_color_optical_frame';t.transform.rotation.w=1.;tf.sendTransform(t)
rng=np.random.default_rng(42);pixels=rng.integers(0,256,(240,320,3),dtype=np.uint8)
rgb=Image();rgb.width=320;rgb.height=240;rgb.encoding='rgb8';rgb.step=960;rgb.data=pixels.tobytes()
depth=Image();depth.width=320;depth.height=240;depth.encoding='16UC1';depth.step=640;depth.data=np.full((240,320),2000,dtype=np.uint16).tobytes()
info=CameraInfo();info.width=320;info.height=240;info.distortion_model='plumb_bob';info.d=[0.]*5;info.k=[250.,0.,160.,0.,250.,120.,0.,0.,1.];info.p=[250.,0.,160.,0.,0.,250.,120.,0.,0.,0.,1.,0.]
counts={};subs=[]
for typ,topic in [(Image,'/navigation/input/rgb'),(Odometry,'/navigation/visual_odom'),(PointCloud2,'/navigation/depth_cloud'),(OccupancyGrid,'/map')]:
    def cb(msg,topic=topic):counts[topic]=counts.get(topic,0)+1
    subs.append(n.create_subscription(typ,topic,cb,q))
stamp=time.strftime('%Y%m%d-%H%M%S');log=ROOT/'runs'/('smoke-'+stamp+'.log')
with log.open('w') as out:
    database=str(ROOT/'maps'/('smoke-'+stamp+'.db')) if len(sys.argv)<2 else sys.argv[1]
    p=subprocess.Popen(['bash',str(ROOT/'run.bash'),'mapping','synthetic:=true','full_nav2:=true','database:='+database,'localization:='+str(len(sys.argv)>1).lower()],stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        end=time.monotonic()+45;last=0
        while time.monotonic()<end and p.poll() is None:
            if time.monotonic()-last>.1:
                last=time.monotonic()
                now=n.get_clock().now().to_msg()
                for pub,msg in zip(pubs,[rgb,depth,info]):msg.header.stamp=now;msg.header.frame_id='camera_color_optical_frame';pub.publish(msg)
            rclpy.spin_once(n,timeout_sec=.01)
        states={}
        for name in ['planner_server','smoother_server','controller_server','behavior_server','bt_navigator','waypoint_follower']:
            c=n.create_client(GetState,'/navigation_preview/'+name+'/get_state')
            if c.wait_for_service(timeout_sec=1):
                f=c.call_async(GetState.Request());rclpy.spin_until_future_complete(n,f,timeout_sec=2)
                if f.done():states[name]=f.result().current_state.label
        report={'counts':counts,'lifecycle':states,'actual_cmd_vel_publishers':n.count_publishers('/cmd_vel'),'log':str(log),'database':database,'localization':len(sys.argv)>1,'domain':91}
        report['passed']=all(counts.get(x,0)>0 for x in ['/navigation/input/rgb','/navigation/visual_odom','/navigation/depth_cloud','/map']) and len(states)==6 and all(x=='active' for x in states.values()) and report['actual_cmd_vel_publishers']==0
        (ROOT/'runs'/('localization-report.json' if len(sys.argv)>1 else 'smoke-report.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    finally:
        if p.poll() is None:
            p.send_signal(signal.SIGINT)
            try:p.wait(timeout=15)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=10)
n.destroy_node();rclpy.shutdown()
raise SystemExit(0 if report['passed'] else 1)
