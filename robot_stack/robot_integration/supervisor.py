"""Read-only integration health service. Never publishes velocity or sends goals."""
import json
from pathlib import Path
import yaml
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection3DArray
from nav2_msgs.action import NavigateToPose, ComputePathToPose
from navigation_skill_interfaces.action import Grasp
from std_srvs.srv import Trigger
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from std_msgs.msg import String
from rclpy.executors import ExternalShutdownException

class Supervisor(Node):
    def __init__(self):
        super().__init__('integration_supervisor', namespace='/integration')
        self.cfg = yaml.safe_load((Path(__file__).parent/'config/interfaces.yaml').read_text())
        self.seen = {}; self.stopped_since = None; self.last_grasp_health = None
        self.upstream_status = {}
        for topic in ['/navigation/hybrid_status', '/navigation/input_status', '/navigation/base_control_status']:
            self.create_subscription(String, topic, lambda msg, key=topic: self.upstream_status.update({key:msg.data}), 5)
        for name, typ, topic in [('rgb', Image, '/camera/camera/color/image_raw'),
                                 ('depth', Image, '/camera/camera/aligned_depth_to_color/image_raw'),
                                 ('odom', Odometry, '/odom'),
                                 ('objects', Detection3DArray, self.cfg['perception']['objects'])]:
            self.create_subscription(typ, topic, lambda msg, key=name: self.observe(key,msg), qos_profile_sensor_data)
        self.nav = ActionClient(self, NavigateToPose, self.cfg['movement']['navigate_action'])
        self.plan = ActionClient(self, ComputePathToPose, self.cfg['movement']['plan_action'])
        self.grasp = ActionClient(self, Grasp, self.cfg['grasp']['action'])
        self.health_client = self.create_client(Trigger, self.cfg['grasp']['health_service'])
        self.pending = None
        self.create_service(Trigger, 'health', self.health)
        self.pub = self.create_publisher(DiagnosticArray, '/diagnostics', 10)
        self.create_timer(1.0, self.tick)

    def observe(self, key, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9
        now = self.get_clock().now().nanoseconds*1e-9
        previous = self.seen.get(key)
        self.seen[key] = stamp
        if key == 'odom':
            if previous is None or stamp-previous > 0.5 or stamp < previous:
                self.stopped_since=None
            t = msg.twist.twist; c = self.cfg['mission']
            stationary = abs(t.linear.x) < c['stopped_linear_mps'] and abs(t.linear.y) < c['stopped_linear_mps'] and abs(t.angular.z) < c['stopped_angular_rps']
            if stationary and -0.05 <= now-stamp < 0.5:
                if self.stopped_since is None: self.stopped_since=now
            else: self.stopped_since=None

    def report(self):
        now = self.get_clock().now().nanoseconds*1e-9
        ages = {k:now-v for k,v in self.seen.items()}
        missing = [f'{k}_stale_or_missing' for k in ['rgb','depth','odom','objects']
                   if k not in ages or not -0.05 <= ages[k] < 1.0]
        servers = {'navigation': self.nav.server_is_ready(), 'planning': self.plan.server_is_ready(), 'grasp': self.grasp.server_is_ready()}
        missing += [f'{k}_action_unavailable' for k,v in servers.items() if not v]
        blockers = [k for k,v in self.cfg['mission'].items() if isinstance(v,bool) and not v]
        blockers += [k for k in ['redetection_adapter_ready','full_grasp_validated'] if not self.cfg['grasp'][k]]
        if not self.cfg['movement']['hardware_velocity_verified_by_integration']: blockers.append('hardware_velocity_not_verified_by_integration')
        stopped = (self.stopped_since is not None and now-self.stopped_since >= self.cfg['mission']['stopped_hold_s']
                   and 'odom' in ages and -0.05 <= ages['odom'] < .5)
        return {'ready_for_autonomous_mission': False, 'mode':'integration_observe_only',
                'observation_age_s': ages, 'action_servers': servers, 'base_stationary': stopped,
                'runtime_missing': missing, 'commissioning_blockers': blockers, 'grasp_health': self.last_grasp_health,
                'upstream_status_last_received_unvalidated': self.upstream_status}

    def health(self, req, res):
        report=self.report(); res.success=not report['runtime_missing']; res.message=json.dumps(report)
        return res

    def tick(self):
        if self.pending is not None and self.pending.done():
            try:
                result=self.pending.result(); self.last_grasp_health={'success':result.success,'detail':json.loads(result.message)}
            except Exception as exc: self.last_grasp_health={'error':str(exc)}
            self.pending=None
        if self.pending is None and self.health_client.service_is_ready():
            self.pending=self.health_client.call_async(Trigger.Request())
        report=self.report(); msg=DiagnosticArray(); msg.header.stamp=self.get_clock().now().to_msg()
        d=DiagnosticStatus(); d.name='navigation/integration'; d.hardware_id='Thor'; d.level=DiagnosticStatus.WARN
        d.message='Integration observe-only; autonomous dispatch not commissioned'
        d.values=[KeyValue(key=k,value=json.dumps(v)) for k,v in report.items()]
        msg.status=[d]; self.pub.publish(msg)

def main():
    rclpy.init(); node=Supervisor()
    try: rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException): pass
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
if __name__=='__main__':main()
