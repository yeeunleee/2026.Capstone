"""Manual lease at the existing sole chassis publisher. No CAN transmitter here."""
import math
import time
from pathlib import Path
from geometry_msgs.msg import TwistStamped
from std_srvs.srv import SetBool, Trigger
from action_msgs.msg import GoalStatusArray
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy


class OperatorGate:
    def init_operator(self):
        self.manual = False
        self.manual_pause_since=None;self.manual_pause_reason=''
        self.operator_stopped = (Path(__file__).resolve().parents[1]/'control_center/runs/operator-stop').exists()
        self.manual_seen = 0.
        self.manual_safe_seen = 0.
        self.manual_velocity = (0., 0.)
        self.manual_stamp = 0
        self.arm_busy = {}
        self.manual_topology = False
        self.create_service(SetBool, '/navigation/manual_control', self.manual_control)
        self.create_service(Trigger, '/navigation/control_stop', self.control_stop)
        self.create_service(Trigger, '/navigation/control_reset', self.control_reset)
        self.create_subscription(TwistStamped, '/navigation/manual_cmd_vel', self.manual_raw, 1)
        self.create_subscription(TwistStamped, '/navigation/manual_cmd_vel_safe', self.manual_safe, 1)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
        for name in ('/arm/return_to_default', '/skills/grasp'):
            self.create_subscription(GoalStatusArray, name+'/_action/status',
                lambda m, n=name: self.arm_busy.update({n: any(x.status in (1, 2, 3) for x in m.status_list)}), qos)

    def manual_control(self, req, res):
        if not req.data:
            self.manual = False
            self.manual_velocity = (0., 0.)
            self.send((0., 0.))
            res.success = True
        else:
            reason = self.health(manual=True)
            if self.operator_stopped or self.goal or any(self.arm_busy.values()) or reason or not self.manual_topology:
                res.success = False
                res.message = reason or '정지 해제 / 자동 주행·팔 작업 종료 / 단독 수동 제어 연결 필요'
                return res
            self.manual = True
            self.manual_pause_since=None;self.manual_pause_reason=''
            self.manual_seen = time.monotonic()
            self.manual_safe_seen = 0.
            self.manual_velocity = (0., 0.)
            res.success = True
        res.message = '수동 제어 ON' if self.manual else '수동 제어 OFF'
        return res

    def control_stop(self, req, res):
        self.operator_stopped = True
        self.manual = False
        self.manual_velocity = (0., 0.)
        return self.stop(req, res)

    def control_reset(self, req, res):
        if self.goal or any(self.arm_busy.values()) or self.last_sent != (0., 0.):
            res.success = False
            res.message = '진행 중인 작업 종료와 정지 확인이 필요합니다.'
        else:
            self.operator_stopped = False
            res.success = True
            res.message = '정지 잠금 해제 · 이전 작업은 재개하지 않습니다.'
        return res

    def stamp(self, m):
        return m.header.stamp.sec*10**9+m.header.stamp.nanosec

    def fresh_command(self, m):
        age = (self.get_clock().now().nanoseconds-self.stamp(m))/1e9
        return -.05 <= age <= .25

    def manual_raw(self, m):
        if not self.manual or not self.fresh_command(m):
            return
        v = m.twist
        values = (v.linear.x, v.linear.y, v.linear.z, v.angular.x, v.angular.y, v.angular.z)
        if (not all(math.isfinite(x) for x in values) or
                any(abs(values[i]) > 1e-6 for i in (1, 2, 3, 4)) or
                not -.2501 <= values[0] <= .5001 or abs(values[5]) > .6001):
            self.manual = False
            self.send((0., 0.))
            return
        self.manual_seen = time.monotonic()
        self.manual_stamp = self.stamp(m)
        self.manual_velocity=(values[0],values[5])
        # Manual operation is observed directly by the operator; sensor output
        # cannot override its bounded raw command. Stop is sent immediately.
        if values[0] == 0. and values[5] == 0.:
            self.manual_velocity = (0., 0.)
            self.send((0., 0.))

    def manual_safe(self, m):
        # This topic belongs to the sensor-assisted path. Manual uses raw input.
        return

    def operator_topology(self):
        raw = self.get_publishers_info_by_topic('/navigation/manual_cmd_vel')
        output = self.get_publishers_info_by_topic('/scout_driver/cmd_vel')
        self.manual_topology = (len(raw) == 1 and raw[0].node_name == 'scout_dashboard_images'
            and len(output) == 1 and output[0].node_name == 'nav2_can_gate'
            and output[0].node_namespace == '/navigation')

    def operator_tick(self):
        if self.operator_stopped:
            if self.goal: self.trip('operator stop latched')
            self.send((0., 0.))
            return True
        if self.goal and any(self.arm_busy.values()):
            self.trip('arm action active')
            self.send((0., 0.))
            return True
        if not self.manual:
            return False
        now = time.monotonic()
        if self.goal:
            self.trip('manual / autonomous control conflict')
        reason=self.health(manual=True)
        if (self.goal or any(self.arm_busy.values()) or reason
                or not self.manual_topology or now-self.manual_seen > .35):
            self.manual = False
            self.manual_velocity = (0., 0.)
            self.send((0., 0.))
            return True
        # Soft starts under the higher speed caps; release, faults and stop
        # above always bypass the ramp and send zero immediately.
        dt=max(0.,min(.05,now-getattr(self,'manual_output_seen',now-.02)))
        self.manual_output_seen=now
        def ramp(current,target,step):
            if target==0 or current*target<0:return 0.
            return current+max(-step,min(step,target-current))
        v,w=self.manual_velocity
        self.send((ramp(self.last_sent[0],v,.3*dt),ramp(self.last_sent[1],w,.8*dt)))
        return True
