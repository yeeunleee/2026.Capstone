"""Closed-loop test of upstream Nav2 on DDS domain 92, with a synthetic chassis only."""
import json, math, os, signal, subprocess, time
from pathlib import Path
if os.environ.get('ROS_DOMAIN_ID') != '92':
    raise SystemExit('Synthetic verification requires ROS_DOMAIN_ID=92')
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from geometry_msgs.msg import Twist, TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path as NavPath
from nav2_msgs.action import NavigateToPose, ComputePathToPose
from lifecycle_msgs.srv import GetState
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header, Bool
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster

ROOT=Path(__file__).resolve().parent
SERVERS=['controller_server','smoother_server','planner_server','route_server','behavior_server',
         'velocity_smoother','collision_monitor','bt_navigator','waypoint_follower','docking_server']

class Fixture(Node):
    def __init__(self):
        super().__init__('nav2_baseline_fixture')
        self.x=self.y=self.yaw=0.0
        self.v=self.w=0.0; self.command_time=0.; self.obstacle=False; self.cloud_on=True
        self.commands=[]; self.paths=0; self.feedback=0
        self.tf=TransformBroadcaster(self); self.static=StaticTransformBroadcaster(self)
        t=TransformStamped();t.header.frame_id='map';t.child_frame_id='odom';t.transform.rotation.w=1.
        self.static.sendTransform(t)
        qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE)
        self.map_pub=self.create_publisher(OccupancyGrid,'/map',qos)
        m=OccupancyGrid();m.header.frame_id='map';m.info.resolution=.05;m.info.width=m.info.height=160
        m.info.origin.position.x=m.info.origin.position.y=-4.;m.info.origin.orientation.w=1.
        m.data=[100 if i<160 or i>=160*159 or i%160 in (0,159) else 0 for i in range(160*160)]
        self.map_pub.publish(m)
        self.odom=self.create_publisher(Odometry,'/odom',10)
        self.cloud=self.create_publisher(PointCloud2,'/navigation/depth_cloud',10)
        # Collision Monitor reads the separate collision cloud (slam_stack/collision_cloud.py on the robot).
        self.collision=self.create_publisher(PointCloud2,'/navigation/collision_cloud',10)
        # drive_gate.py publishes this at 50 Hz; the navigate BT (FreshNavigationInputs) runs only while it is fresh (<0.6 s)
        # and true. Here: true while the synthetic depth cloud flows, like drive_gate's 'cloud stale' input check.
        self.inputs_ready=self.create_publisher(Bool,'/navigation/nav_inputs_ready',1)
        self.create_subscription(Twist,'/nav2_baseline/cmd_vel',self.command,10)
        self.create_subscription(NavPath,'/nav2_baseline/plan',self.path,10)
        self.create_timer(.02,self.tick)
        self.create_timer(.1,self.sensor)
        self.nav=ActionClient(self,NavigateToPose,'/nav2_baseline/navigate_to_pose')
        self.planner=ActionClient(self,ComputePathToPose,'/nav2_baseline/compute_path_to_pose')
    def command(self,m):
        self.v=m.linear.x;self.w=m.angular.z;self.command_time=time.monotonic()
        self.commands.append((self.command_time,self.v,self.w))
    def path(self,m):self.paths+=1
    def tick(self):
        now=time.monotonic()
        v,w=(self.v,self.w) if now-self.command_time<.3 else (0.,0.)
        self.yaw+=w*.02;self.x+=v*math.cos(self.yaw)*.02;self.y+=v*math.sin(self.yaw)*.02
        stamp=self.get_clock().now().to_msg()
        m=Odometry();m.header.frame_id='odom';m.child_frame_id='base_link';m.header.stamp=stamp
        m.pose.pose.position.x=self.x;m.pose.pose.position.y=self.y
        m.pose.pose.orientation.z=math.sin(self.yaw/2);m.pose.pose.orientation.w=math.cos(self.yaw/2)
        m.twist.twist.linear.x=v;m.twist.twist.angular.z=w;self.odom.publish(m)
        t=TransformStamped();t.header=m.header;t.child_frame_id='base_link'
        t.transform.translation.x=self.x;t.transform.translation.y=self.y;t.transform.rotation=m.pose.pose.orientation
        self.tf.sendTransform(t)
    def sensor(self):
        self.inputs_ready.publish(Bool(data=bool(self.cloud_on)))
        if not self.cloud_on:return
        h=Header();h.frame_id='base_link';h.stamp=self.get_clock().now().to_msg()
        points=[(3.*math.cos(i*.1),3.*math.sin(i*.1),.3) for i in range(63)]
        # An imminent collision intersects the footprint. Outside it, the default
        # Approach policy intentionally slows down instead of issuing an exact zero.
        if self.obstacle:points += [(.25+i*.004,(j-2)*.012,.3) for i in range(4) for j in range(5)]
        cloud=point_cloud2.create_cloud_xyz32(h,points);self.cloud.publish(cloud);self.collision.publish(cloud)
    def spin(self,seconds):
        end=time.monotonic()+seconds
        while time.monotonic()<end:rclpy.spin_once(self,timeout_sec=.02)
    def wait(self,future,timeout=15.):
        end=time.monotonic()+timeout
        while not future.done() and time.monotonic()<end:rclpy.spin_once(self,timeout_sec=.02)
        if not future.done():raise RuntimeError('ROS operation timed out')
        return future.result()
    def goal(self,x,y=0.):
        g=NavigateToPose.Goal();g.pose.header.frame_id='map';g.pose.header.stamp=self.get_clock().now().to_msg()
        g.pose.pose.position.x=x;g.pose.pose.position.y=y;g.pose.pose.orientation.w=1.
        handle=self.wait(self.nav.send_goal_async(g,feedback_callback=self.on_feedback))
        assert handle.accepted,'NavigateToPose rejected'
        return handle
    def on_feedback(self,msg):self.feedback+=1
    def stopped(self):
        recent=[c for c in self.commands if c[0]>time.monotonic()-.5]
        return bool(recent) and all(abs(c[1])<1e-6 and abs(c[2])<1e-6 for c in recent)

def main():
    ROOT.joinpath('verification').mkdir(exist_ok=True)
    log=ROOT/'verification/nav2-smoke.log'
    report={'domain':92,'physical_motion_commands_sent':False,'passed':False}
    proc=None;n=None;rclpy.init()
    try:
        n=Fixture()
        with log.open('w') as f:
            proc=subprocess.Popen(['ros2','launch',str(ROOT/'launch/navigation.launch.py')],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        clients={s:n.create_client(GetState,f'/nav2_baseline/{s}/get_state') for s in SERVERS}
        states={};end=time.monotonic()+60
        while time.monotonic()<end:
            n.spin(.3)
            if proc.poll() is not None:raise RuntimeError('Nav2 launch exited')
            for s,c in clients.items():
                if c.service_is_ready():states[s]=n.wait(c.call_async(GetState.Request()),3.).current_state.label
            if len(states)==len(SERVERS) and all(v=='active' for v in states.values()):break
        report['lifecycle']=states
        assert len(states)==len(SERVERS) and all(v=='active' for v in states.values()),states
        assert n.count_publishers('/cmd_vel')==0,'Physical command topic unexpectedly present'
        report['root_cmd_vel_publishers']=n.count_publishers('/cmd_vel')
        assert n.nav.server_is_ready()
        p=ComputePathToPose.Goal();p.goal.header.frame_id='map';p.goal.pose.position.x=1.;p.goal.pose.orientation.w=1.;p.planner_id='GridBased'
        h=n.wait(n.planner.send_goal_async(p));assert h.accepted
        result=n.wait(h.get_result_async());report['planned_poses']=len(result.result.path.poses)
        assert result.status==4 and report['planned_poses']>2
        goal=n.goal(.85)
        result=n.wait(goal.get_result_async(),40.)
        report.update(navigation_status=result.status,feedback_count=n.feedback,final_xy=[n.x,n.y])
        assert result.status==4 and n.x>.45,'Did not complete a closed-loop point goal'
        goal=n.goal(1.8);n.spin(2.)
        n.obstacle=True;n.spin(1.5)
        report['obstacle_stopped']=n.stopped();assert report['obstacle_stopped']
        n.obstacle=False;n.spin(2.)
        report['cancel_accepted']=bool(n.wait(goal.cancel_goal_async()).goals_canceling)
        result=n.wait(goal.get_result_async(),10.)
        report['cancel_status']=result.status;assert result.status==5
        goal=n.goal(1.8);n.spin(1.)
        n.cloud_on=False;n.spin(1.5)
        report['sensor_timeout_stopped']=n.stopped();assert report['sensor_timeout_stopped']
        # Sensor failure may already have aborted the action; cancellation is
        # tested separately above while all sensors are healthy.
        future=goal.get_result_async()
        n.wait(goal.cancel_goal_async())
        result=n.wait(future,10.)
        report['sensor_failure_goal_status']=result.status
        assert result.status in (5,6)
        report['max_linear_output']=max(abs(c[1]) for c in n.commands)
        report['max_angular_output']=max(abs(c[2]) for c in n.commands)
        assert report['max_linear_output']<=.1001 and report['max_angular_output']<=.2001
        report['passed']=True
    except Exception as e:
        report['error']=repr(e)
    finally:
        if proc and proc.poll() is None:
            os.killpg(proc.pid,signal.SIGINT)
            try:proc.wait(timeout=12)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=5)
        if n:n.destroy_node()
        rclpy.shutdown()
        (ROOT/'verification/pipeline.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2),flush=True)
    return 0 if report['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
