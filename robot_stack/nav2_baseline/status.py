"""Read-only pipeline inspection, usable without the web dashboard."""
import json, time
from pathlib import Path
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy, ReliabilityPolicy
from lifecycle_msgs.srv import GetState
from nav_msgs.msg import Odometry, OccupancyGrid
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from rtabmap_msgs.msg import Info
from tf2_ros import Buffer, TransformListener

ROOT=Path(__file__).resolve().parent
rclpy.init();node=Node('nav2_baseline_status');counts={};latest={};seen={};subs=[];matches=[]
buffer=Buffer();listener=TransformListener(buffer,node)
def callback(topic):
    def cb(m):
        counts[topic]=counts.get(topic,0)+1;seen[topic]=time.monotonic()
        if isinstance(m,String):
            try:latest[topic]=json.loads(m.data)
            except ValueError:pass
        elif isinstance(m,OccupancyGrid):latest[topic]={'width':m.info.width,'height':m.info.height,'resolution':m.info.resolution}
        elif isinstance(m,Info):
            latest[topic]={'loop_closure_id':m.loop_closure_id,'proximity_detection_id':m.proximity_detection_id}
            if m.loop_closure_id>0 or m.proximity_detection_id>0:matches.append(latest[topic])
    return cb
mapqos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE)
for typ,topic in [(Odometry,'/odom'),(PointCloud2,'/navigation/depth_cloud'),(OccupancyGrid,'/map'),
                  (String,'/navigation/input_status'),(String,'/navigation/hybrid_status'),(Info,'/navigation/info')]:
    subs.append(node.create_subscription(typ,topic,callback(topic),mapqos if typ==OccupancyGrid else qos_profile_sensor_data))
names=['controller_server','planner_server','smoother_server','route_server','bt_navigator','behavior_server',
       'velocity_smoother','collision_monitor','waypoint_follower','docking_server']
clients={s:node.create_client(GetState,f'/nav2_baseline/{s}/get_state') for s in names}
end=time.monotonic()+10
while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.1)
states={}
for name,client in clients.items():
    if client.service_is_ready():
        f=client.call_async(GetState.Request());rclpy.spin_until_future_complete(node,f,timeout_sec=1.)
        if f.done():states[name]=f.result().current_state.label
report={'counts':counts,'latest':latest,'age_s':{t:round(time.monotonic()-v,3) for t,v in seen.items()},
        'lifecycle':states,'map_matches_observed':len(matches),
        'tf_map_to_base_available':buffer.can_transform('map','base_link',rclpy.time.Time()),
        'root_cmd_vel_publishers':[p.node_name for p in node.get_publishers_info_by_topic('/cmd_vel')],
        'baseline_command_subscribers':[p.node_name for p in node.get_subscriptions_info_by_topic('/nav2_baseline/cmd_vel')],
        'physical_driver_connected':False}
if report['tf_map_to_base_available']:
    t=buffer.lookup_transform('map','base_link',rclpy.time.Time())
    report['pose']={'x':t.transform.translation.x,'y':t.transform.translation.y,'stamp':t.header.stamp.sec+t.header.stamp.nanosec/1e9}
(ROOT/'verification').mkdir(exist_ok=True)
(ROOT/'verification/live-status.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False,indent=2));node.destroy_node();rclpy.shutdown()
