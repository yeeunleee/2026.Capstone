"""Always-on passive transport trace. No robot command publishers or action clients."""
import json,os,time
from pathlib import Path
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image,PointCloud2
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from latency_metrics import Metrics,TraceWriter

class Trace(Node):
    def __init__(self):
        super().__init__('latency_trace',namespace='navigation');self.metrics=Metrics()
        stamp=time.strftime('%Y%m%d-%H%M%S');folder=Path(os.environ.get('LATENCY_LOG_DIR',str(Path(__file__).resolve().parent/'runs')));path=folder/f'latency-{stamp}-{os.getpid()}.jsonl'
        self.writer=TraceWriter(path);self.status=self.create_publisher(String,'/navigation/latency_status',2)
        self.subs=[]
        for name,typ,topic in [('native_depth',Image,'/camera/camera/depth/image_rect_raw'),('raw_rgb',Image,'/camera/camera/color/image_raw'),('raw_depth',Image,'/camera/camera/aligned_depth_to_color/image_raw'),('filtered_depth',Image,'/navigation/obstacle_input/depth'),('raw_cloud',PointCloud2,'/navigation/depth_cloud'),('odom_cloud',PointCloud2,'/navigation/collision_cloud'),('odom',Odometry,'/odom')]:
            self.subs.append(self.create_subscription(typ,topic,lambda m,n=name:self.observe(n,m.header),qos_profile_sensor_data))
        self.subs.append(self.create_subscription(TFMessage,'/tf',self.tf,qos_profile_sensor_data))
        for name,topic in [('guard','/navigation/input_status'),('cloud_bridge','/navigation/collision_cloud_status')]:
            self.subs.append(self.create_subscription(String,topic,lambda m,n=name:self.source_status(n,m),2))
        self.latest={};self.metadata_available=False
        try:
            from realsense2_camera_msgs.msg import Metadata
            for stream in ('color','depth'):
                self.subs.append(self.create_subscription(Metadata,'/camera/camera/'+stream+'/metadata',lambda m,n=stream:self.metadata(n,m),qos_profile_sensor_data))
            self.metadata_available=True
        except ImportError:pass
        self.create_timer(1.,self.report)
        self.writer.put({'event':'start','stamp':time.time(),'pid':os.getpid(),'motion_commands_sent':False})
    def observe(self,name,header):
        now=time.monotonic();wall=self.get_clock().now().nanoseconds/1e9;stamp=header.stamp.sec+header.stamp.nanosec/1e9
        d=self.metrics.observe(name,stamp,now,wall);d['frame']=header.frame_id;self.writer.put(d)
    def tf(self,msg):
        for t in msg.transforms:
            if (t.header.frame_id,t.child_frame_id) in [('base_link','camera_link'),('odom','base_link'),('map','odom')]:self.observe('TF:'+t.header.frame_id+'->'+t.child_frame_id,t.header)
    def source_status(self,name,msg):
        try:self.latest[name]=json.loads(msg.data)
        except ValueError:pass
    def metadata(self,name,msg):
        try:d=json.loads(msg.json_data)
        except (ValueError,AttributeError):return
        selected={k:v for k,v in d.items() if any(t in k.lower() for t in ('fps','exposure','counter','timestamp','frame_number'))}
        self.observe('camera_metadata:'+name,msg.header)
        self.writer.put({'event':'camera_metadata','stream':name,'data':selected})
    def report(self):
        d=self.metrics.summary(time.monotonic());d.update(stamp=self.get_clock().now().nanoseconds/1e9,log_path=str(self.writer.path),log_queue_dropped=self.writer.dropped,camera_metadata_available=self.metadata_available,motion_commands_sent=False)
        self.writer.put({'event':'summary',**d,'sources':self.latest})
        msg=String();msg.data=json.dumps(d,ensure_ascii=False);self.status.publish(msg)

def main():
    rclpy.init();node=Trace()
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        node.writer.close();node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
if __name__=='__main__':main()
