"""Read-only live camera/arm readiness check."""
import json,time,threading,sys
from pathlib import Path
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image,CameraInfo
from mount import Mount,NAV
sys.path.insert(0,str(NAV/'control_center'))
from arm_feedback import ArmMonitor
rclpy.init();n=Node('slam_preflight');m=Mount();a=ArmMonitor('can0');a.set_connection(True);threading.Thread(target=a.run,daemon=True).start();seen={};subs=[]
for typ,topic in [(Image,'/camera/camera/color/image_raw'),(Image,'/camera/camera/aligned_depth_to_color/image_raw'),(CameraInfo,'/camera/camera/color/camera_info')]:
    def cb(msg,topic=topic):
        old=seen.get(topic,{});seen[topic]={'count':old.get('count',0)+1,'width':msg.width,'height':msg.height,'frame':msg.header.frame_id,'stamp':msg.header.stamp.sec+msg.header.stamp.nanosec/1e9,'encoding':getattr(msg,'encoding',None),'fx':list(msg.k)[0] if hasattr(msg,'k') else None}
    subs.append(n.create_subscription(typ,topic,cb,qos_profile_sensor_data))
end=time.monotonic()+8
while time.monotonic()<end:rclpy.spin_once(n,timeout_sec=.1)
state=a.snapshot();allowed,reason=m.gate(state)
report={'camera':seen,'arm_ready':allowed,'arm_reason':reason,'joints_deg':state.get('joints_deg'),'odom_publishers':n.count_publishers('/odom'),'nodes':n.get_node_names(),'mount':m.base_piper.tolist()}
Path(__file__).with_name('runs').joinpath('preflight.json').write_text(json.dumps(report,indent=2,ensure_ascii=False));print(json.dumps(report,indent=2,ensure_ascii=False));n.destroy_node();rclpy.shutdown()
