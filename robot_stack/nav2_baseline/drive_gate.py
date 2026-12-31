"""Headless final Nav2 command gate -> stock Scout ROS driver -> CAN.

No goals are created here. Idle, cancellation, stale inputs and faults output zero.
The vendor driver owns CAN transmission; this node only reads timestamped feedback.
"""
import fcntl,json,math,signal,socket,struct,threading,time
from pathlib import Path
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data,QoSProfile,DurabilityPolicy,ReliabilityPolicy
from action_msgs.msg import GoalStatusArray
from action_msgs.srv import CancelGoal
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String,Bool
from input_wait import InputWait
from std_srvs.srv import Trigger
from rcl_interfaces.msg import SetParametersResult
from rtabmap_msgs.msg import Info
from tf2_ros import Buffer,TransformListener

ROOT=Path(__file__).resolve().parent
import sys
sys.path.insert(0,str(ROOT.parent/'localization_runtime'))
from contract import CRICA, checked_backend, valid_status, retain_verified_status
from stop_diagnostics import capture as capture_stop


def checked_velocity(m, multiplier=1.):
    if type(multiplier) not in (int,float) or multiplier not in (1,1.5,2,3,4):raise ValueError("invalid navigation speed multiplier")
    values=[m.linear.x,m.linear.y,m.linear.z,m.angular.x,m.angular.y,m.angular.z]
    if not all(math.isfinite(x) for x in values):raise ValueError('nonfinite command')
    if any(abs(values[i])>1e-6 for i in (1,2,3,4)):raise ValueError('unsupported command axis')
    if not -.0001<=values[0]<=.1*multiplier+.0001 or abs(values[5])>.2*multiplier+.0001:
        raise ValueError('command outside selected forward-only navigation speed limits')
    return max(0.,values[0]),values[5]


FINE_MAX_UNMATCHED_MOTION_S=45.   # moving time since the last saved-map match (normal rule: 30 s)
FINE_MAX_HOLD_S=240.              # wall time since the last verified match
# Dead reckoning (2026-11-22): once the saved map has been matched in this session, keep driving on visual/wheel
# odometry when map matches stop, instead of stopping at 30 s; the pose is reported as dead reckoning so people are
# told. Backstop: this much moving time without any match (0 disables dead reckoning = the old 30 s rule).
DEAD_RECKONING_MAX_MOTION_S=60.   # 2026-11-27: was 300 s. Staged rule: 0-30 s since the last match = selected speed,
                                  # 30-60 s = dead reckoning at reduced speed (below), then stop.
# Dead reckoning drives slower (2026-11-27): forward speed min(selected, max(1x, factor x selected)), yaw likewise.
DEAD_RECKONING_SPEED_FACTOR=.5
# Wheel-only odometry (no visual correction) drifts faster: a shorter dead-reckoning backstop.
DEAD_RECKONING_WHEEL_ONLY_MAX_MOTION_S=60.
# Native moves without localization (2026-11-22, user: "turn 같은 native 동작들이 위치 인식을 못했다는 이유로 잠겨. 다 허가해"):
# a standalone Spin / DriveOnHeading behavior (never a navigation goal) is not blocked by ANY localization reason - saved
# map not matched, localizer status stale, map TF missing (behaviors track in odom). Every CAN, odometry, depth cloud,
# arm, collision-monitor and operator-stop check stays. Base speed. Optional budget per loss, reset by a map match
# (0 = no limit, the default); parameter behaviors_without_localization=false restores the old lock.
LOCALIZATION_REASONS=('saved-map localization not confirmed','localization status stale','map transform stale','map transform unavailable')
RECOVERY_MAX_DISTANCE_M=0.
RECOVERY_MAX_MOTION_S=0.
RECOVERY_SPEED=(.1,.2)   # m/s, rad/s: the 1x limits
# Brain gate override (2026-12-08, user: "안전만 남기고 무시"): while runs/gate_override.json holds a future "until"
# (wall time, at most OVERRIDE_MAX_S ahead), the LOCALIZATION_REASONS above do not stop navigation goals either, at 1x
# speed. CAN, odometry, depth cloud, guard/arm, command timeouts, operator stop / latch and Nav2's own costmap checks
# stay. Written by brain/skill_server.py (override_gates=true with a reason), refreshed while its task runs, removed after.
OVERRIDE_PATH=ROOT/'runs'/'gate_override.json'
OVERRIDE_MAX_S=120.


def fine_exemption(fine, fine_age, status, status_age, session, unmatched_motion_s, wall):
    """Look-down object approach: the wrist camera cannot see the saved map, relocalization pauses and holds the last
    verified map->odom. Only then may the saved-map localization checks be waived, and only for Spin/DriveOnHeading
    behaviors (tick() trips any NavigateToPose goal). CAN, odometry, depth cloud, arm and map TF checks stay."""
    try:
        if not (fine.get('active') is True and fine.get('camera') == 'look_down' and 0 <= fine_age < .6): return False
        if not (0 <= status_age < 1.5 and status.get('backend') == CRICA and bool(session) and status.get('session') == session
                and status.get('shadow') is False): return False
        if not (status.get('verified') is True or status.get('holding_map_odom') is True): return False
        last = float(status.get('last_verified_stamp') or 0.)
        return last > 0 and 0 <= wall - last < FINE_MAX_HOLD_S and unmatched_motion_s < FINE_MAX_UNMATCHED_MOTION_S
    except (TypeError, ValueError, AttributeError):
        return False


def alive_unverified(d, session, now):
    """CricaVPR status from this session with healthy inputs but no verified match right now (searching / confirming,
    e.g. past the 30 s window). Not a pose certificate: it only says the localizer is alive, so dead reckoning and
    recovery moves may continue instead of the 'localization status stale' hard stop."""
    try:
        age = now - float(d['stamp'])
        return (d['backend'] == CRICA and d['session'] == session and bool(session) and d.get('shadow') is False
                and d.get('input_healthy') is True and d.get('verified') is not True and math.isfinite(age) and -.1 <= age < 1.5)
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


from operator_gate import OperatorGate

class DriveGate(OperatorGate, Node):
    def __init__(self):
        super().__init__('nav2_can_gate',namespace='navigation')
        self.lockfile=(ROOT/'runs/can-control.lock').open('w')
        fcntl.flock(self.lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.declare_parameter('standalone_manual',False)
        self.standalone_manual=bool(self.get_parameter('standalone_manual').value)
        self.declare_parameter('localization_backend','rtabmap');self.declare_parameter('localization_session','')
        self.localization_backend=checked_backend(self.get_parameter('localization_backend').value)
        self.localization_session=self.get_parameter('localization_session').value
        self.localizer_seen=0.;self.verified_stamp=0.
        self.localizer_raw={};self.localizer_raw_seen=0.;self.fine={};self.fine_exempt=False;self.dead_reckoning=False   # report() reads it before the first full health() pass
        self.declare_parameter('can_interface','')
        interface=self.get_parameter('can_interface').value
        if not interface:raise RuntimeError('Resolved chassis CAN interface required')
        self.sock=socket.socket(socket.PF_CAN,socket.SOCK_RAW,socket.CAN_RAW)
        self.sock.setsockopt(socket.SOL_CAN_RAW,socket.CAN_RAW_FILTER,
            b''.join(struct.pack('=II',i,0xC00007FF) for i in (0x211,0x221)))
        self.sock.setsockopt(socket.SOL_SOCKET,35,1) # Linux SO_TIMESTAMPNS
        self.sock.bind((interface,));self.sock.settimeout(.1)
        self.interface=interface;self.can={};self.can_seen=0.;self.motion_seen=0.;self.running=True
        self.seen={};self.guard={};self.hybrid={};self.match_seen=0.;self.unmatched_motion_s=0.
        self.behavior_goal=None;self.behaviors={};self.odom_twist=(0.,0.)
        self.goal=None;self.goal_start=0.;self.nav_goal_stamp=0.;self.follow_path_goal=None;self.follow_path_start=0.;self.planning_since=0.;self.latch_phase=None;self.command=(0.,0.);self.command_seen=0.;self.command_received=False
        self.input_wait=InputWait();self.follow_after_stamp=0.
        self.latch=None;self.last_sent=(0.,0.);self.driver_connected=False
        self.buffer=Buffer();self.listener=TransformListener(self.buffer,self)
        self.output=self.create_publisher(Twist,'/scout_driver/cmd_vel',1)
        self.status=self.create_publisher(String,'/navigation/base_control_status',10)
        self.input_ready_pub=self.create_publisher(Bool,'/navigation/nav_inputs_ready',1)
        self.cancel_client=self.create_client(CancelGoal,'/nav2_baseline/navigate_to_pose/_action/cancel_goal')
        behavior_names=('spin','drive_on_heading','fine_drive_on_heading','fine_spin')
        self.behavior_cancel=[self.create_client(CancelGoal,f'/nav2_baseline/{b}/_action/cancel_goal') for b in behavior_names]
        self.create_service(Trigger,'/navigation/base_stop',self.stop)
        self.create_subscription(Twist,'/nav2_baseline/cmd_vel',self.on_command,1)
        self.create_subscription(String,'/navigation/input_status',lambda m:self.on_json('guard',m),10)
        self.create_subscription(String,'/navigation/hybrid_status',lambda m:self.on_json('hybrid',m),10)
        self.create_subscription(Odometry,'/odom',self.on_odom,qos_profile_sensor_data)
        self.create_subscription(PointCloud2,'/navigation/depth_cloud',lambda m:self.on_stamp('cloud',m),qos_profile_sensor_data)
        self.create_subscription(Info,'/navigation/info',self.on_info,10)
        self.create_subscription(String,'/navigation/localization_status',self.on_localizer,10)
        self.create_subscription(String,'/navigation/fine_approach',lambda m:self.on_json('fine',m),10)
        self.latency_snapshot={}
        self.create_subscription(String,'/navigation/latency_status',self.on_latency,2)
        qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(GoalStatusArray,'/nav2_baseline/navigate_to_pose/_action/status',self.on_goals,qos)
        self.create_subscription(GoalStatusArray,'/nav2_baseline/follow_path/_action/status',self.on_follow_path,qos)
        # object mission: behavior_server Spin / DriveOnHeading commands pass through the same checks as FollowPath
        for b in behavior_names:
            self.create_subscription(GoalStatusArray,f'/nav2_baseline/{b}/_action/status',lambda m,b=b:self.on_behavior(b,m),qos)
        self.create_timer(.02,self.tick);self.create_timer(.2,self.report);self.create_timer(.5,self.check_manual_connections)
        self.declare_parameter('point_speed_multiplier',1.)
        self.declare_parameter('dead_reckoning_max_motion_s',DEAD_RECKONING_MAX_MOTION_S)
        self.dead_reckoning_max_s=float(self.get_parameter('dead_reckoning_max_motion_s').value)
        self.declare_parameter('dead_reckoning_speed_factor',DEAD_RECKONING_SPEED_FACTOR)
        self.dead_reckoning_speed_factor=float(self.get_parameter('dead_reckoning_speed_factor').value)
        self.declare_parameter('dead_reckoning_wheel_only_max_motion_s',DEAD_RECKONING_WHEEL_ONLY_MAX_MOTION_S)
        self.dead_reckoning_wheel_only_max_s=float(self.get_parameter('dead_reckoning_wheel_only_max_motion_s').value)
        self.declare_parameter('recovery_max_distance_m',RECOVERY_MAX_DISTANCE_M);self.declare_parameter('recovery_max_motion_s',RECOVERY_MAX_MOTION_S)
        self.recovery_max_distance_m=float(self.get_parameter('recovery_max_distance_m').value)
        self.recovery_max_motion_s=float(self.get_parameter('recovery_max_motion_s').value)
        self.declare_parameter('behaviors_without_localization',True)
        self.behaviors_without_localization=bool(self.get_parameter('behaviors_without_localization').value)
        self.recovering=False;self.recovery_distance_m=0.;self.recovery_motion_s=0.;self.spin_seen=0.
        # breakaway: a stationary base ignores tiny commands; lift them only from rest (0 disables)
        self.declare_parameter('breakaway_linear',0.035);self.declare_parameter('breakaway_angular',0.09)
        # minimum in-place turn speed (2026-12-03): turning on the spot below ~0.1 rad/s the skid-steer base stalls and
        # jerks; any in-place yaw command is raised to this, also while already turning (0 disables)
        self.declare_parameter('min_turn_angular',0.12)
        self.raw_command=(0.,0.);self.motion_log=None;self.motion_log_n=0
        try:
            folder=Path(__file__).resolve().parent/'runs';folder.mkdir(exist_ok=True)
            self.motion_log_path=folder/time.strftime('motion-%Y%m%d-%H%M%S.jsonl');self.motion_log=open(self.motion_log_path,'a',buffering=1)
        except OSError:self.motion_log=None
        self.add_on_set_parameters_callback(self.check_point_speed)
        self.init_operator()
        threading.Thread(target=self.receive,daemon=True).start()

    def check_point_speed(self, params):
        for p in params:
            if p.name!='point_speed_multiplier':continue
            if type(p.value) not in (int,float) or p.value not in (1,1.5,2,3,4):
                return SetParametersResult(successful=False,reason='Choose 1, 1.5, 2, 3 or 4')
            if self.goal or self.follow_path_goal or self.behavior_goal or self.manual or self.last_sent!=(0.,0.) or not 0<=time.time()-self.motion_seen<.25 or not getattr(self,'motion_stationary',False):
                return SetParametersResult(successful=False,reason='Stop chassis and finish navigation/manual control before changing speed')
        return SetParametersResult(successful=True)

    def receive(self):
        while self.running:
            try:raw,anc,flags,_=self.sock.recvmsg(16,64)
            except socket.timeout:continue
            except OSError:return
            stamps=[struct.unpack('=qq',d[:16]) for level,kind,d in anc if level==socket.SOL_SOCKET and kind==35]
            if not stamps:continue
            sec,nsec=stamps[0];stamp=sec+nsec/1e9
            if not -.05<=time.time()-stamp<.2:continue
            cid,length,data=struct.unpack('=IB3x8s',raw)
            if length!=8:continue
            if cid==0x211:
                self.can=dict(vehicle_state=data[0],control_mode=data[1],error_code=int.from_bytes(data[4:6],'big'))
                self.can_seen=stamp
            elif cid==0x221:
                v,w=struct.unpack('>hh',data[:4])
                self.count_motion(v,w,stamp)

    def count_motion(self,v,w,stamp):
        """Chassis motion feedback (0x221: mm/s, 0.001 rad/s): unmatched moving time, and the recovery-move budget."""
        self.motion_stationary=abs(v)<10 and abs(w)<20
        if self.motion_seen and (abs(v)>=10 or abs(w)>=20):
            dt=max(0.,min(.25,stamp-self.motion_seen));self.unmatched_motion_s+=dt
            if getattr(self,'recovering',False):self.recovery_motion_s+=dt;self.recovery_distance_m+=abs(v)/1000.*dt
        self.motion_seen=stamp

    def on_json(self,name,m):
        try:setattr(self,name,json.loads(m.data));self.seen[name]=time.monotonic()
        except (ValueError,TypeError):pass
    def on_stamp(self,name,m):
        age=(self.get_clock().now().nanoseconds-m.header.stamp.sec*10**9-m.header.stamp.nanosec)/1e9
        limit=.5 if name=='cloud' else .3
        if -.1<=age<limit:self.seen[name]=time.monotonic()-max(0.,age)
    def on_odom(self,m):
        self.on_stamp('odom',m);self.odom_twist=(m.twist.twist.linear.x,m.twist.twist.angular.z)
    def lift(self,v,w):
        bl=float(self.get_parameter('breakaway_linear').value);ba=float(self.get_parameter('breakaway_angular').value)
        mv,mw=self.odom_twist
        if abs(mv)<.01 and .002<v<bl:v=bl
        if v<=.002 and abs(mw)<.03 and .002<abs(w)<ba:w=math.copysign(ba,w)
        try:mt=float(self.get_parameter('min_turn_angular').value)
        except Exception:mt=0.
        if v<=.002 and .01<=abs(w)<mt:w=math.copysign(mt,w)
        return v,w
    def on_latency(self,m):
        try:self.latency_snapshot=json.loads(m.data)
        except (ValueError,TypeError):pass
    def on_info(self,m):
        if self.localization_backend=='rtabmap' and (m.loop_closure_id>0 or m.proximity_detection_id>0):
            self.match_seen=time.monotonic();self.unmatched_motion_s=0.;self.recovery_distance_m=0.;self.recovery_motion_s=0.   # a match resets the recovery-move budget
    def on_localizer(self,m):
        if self.localization_backend!=CRICA:return
        try:d=json.loads(m.data)
        except ValueError:return
        if isinstance(d,dict):self.localizer_raw=d;self.localizer_raw_seen=time.monotonic()
        self.localizer_snapshot={k:d.get(k) for k in ('state','message','stamp','last_verified_stamp','verified','pose_verified','input_healthy','input_ages_s','candidates')}
        now=self.get_clock().now().nanoseconds/1e9
        if not valid_status(d,self.localization_session,now):
            if retain_verified_status(d,self.localization_session,now,self.verified_stamp):
                self.localizer_seen=time.monotonic();return
            if alive_unverified(d,self.localization_session,now):
                self.localizer_seen=time.monotonic();return   # searching: keep the earlier match for dead reckoning
            self.match_seen=0.;return
        self.localizer_seen=time.monotonic()
        if d['last_verified_stamp']>self.verified_stamp:
            self.verified_stamp=d['last_verified_stamp'];self.match_seen=time.monotonic();self.unmatched_motion_s=0.;self.recovery_distance_m=0.;self.recovery_motion_s=0.
    def on_goals(self,m):
        if self.standalone_manual:return
        active=[x for x in m.status_list if x.status==2]
        # Retargeting (object mission) briefly shows the replaced and the new goal EXECUTING: the newest wins.
        active.sort(key=lambda x:(x.goal_info.stamp.sec,x.goal_info.stamp.nanosec),reverse=True)
        if len(active)>1 and active[0].goal_info.stamp==active[1].goal_info.stamp:self.trip('ambiguous navigation goal status');return
        goal=bytes(active[0].goal_info.goal_id.uuid).hex() if active else None
        if goal!=self.goal:
            self.goal=goal;self.command_seen=0.;self.command=(0.,0.);self.command_received=False
            self.goal_start=time.monotonic();self.planning_since=self.goal_start
            self.nav_goal_stamp=(active[0].goal_info.stamp.sec+active[0].goal_info.stamp.nanosec/1e9) if active else 0.
            self.follow_path_goal=None;self.follow_path_start=0.;self.follow_after_stamp=self.nav_goal_stamp;self.input_wait.reset()
            if goal:self.latch=None;self.latch_phase=None;self.stop_context=None
    def on_follow_path(self,m):
        if self.standalone_manual:return
        if not self.goal:return
        active=[x for x in m.status_list if x.status==2 and x.goal_info.stamp.sec+x.goal_info.stamp.nanosec/1e9>=max(self.nav_goal_stamp,self.follow_after_stamp)-.001]
        # A single Nav2 SimpleActionServer briefly reports both current and
        # replacement handles EXECUTING during ordinary path preemption.
        # The newest accepted path belongs to this root navigation goal.
        active.sort(key=lambda x:(x.goal_info.stamp.sec,x.goal_info.stamp.nanosec),reverse=True)
        if len(active)>1 and active[0].goal_info.stamp==active[1].goal_info.stamp:
            self.trip('ambiguous path controller status');return
        goal=bytes(active[0].goal_info.goal_id.uuid).hex() if active else None
        if goal!=self.follow_path_goal:
            self.follow_path_goal=goal;self.command=(0.,0.);self.command_seen=0.;self.command_received=False
            if goal:self.follow_path_start=time.monotonic()
            else:self.planning_since=time.monotonic()
    def on_behavior(self,name,m):
        if self.standalone_manual:return
        active=[x for x in m.status_list if x.status==2]
        goal=bytes(active[0].goal_info.goal_id.uuid).hex() if active else None
        if goal!=self.behaviors.get(name):
            self.behaviors[name]=goal;self.command=(0.,0.);self.command_seen=0.;self.command_received=False
            if goal and not self.goal:self.latch=None;self.latch_phase=None;self.stop_context=None
        self.behavior_goal=next((g for g in self.behaviors.values() if g),None)
    def on_command(self,m):
        if self.standalone_manual:return
        if not (self.goal and self.follow_path_goal and not self.input_wait.active) and not self.behavior_goal:return
        try:self.raw_command=(m.linear.x,m.angular.z);self.command=self.lift(*checked_velocity(m,self.get_parameter('point_speed_multiplier').value))
        except ValueError as exc:self.trip(str(exc));return
        self.command_seen=time.monotonic();self.command_received=True
    def phase(self):
        if not self.goal:return 'idle'
        if self.latch:return 'stopped'
        if self.input_wait.active:return 'waiting_input'
        if not self.follow_path_goal:return 'planning'
        return 'tracking' if self.command_received else 'awaiting_command'
    def check_manual_connections(self):
        self.operator_topology()
        subscribers=self.get_subscriptions_info_by_topic('/scout_driver/cmd_vel')
        self.driver_connected=len(subscribers)==1 and subscribers[0].node_name=='scout_can_driver'
    def health(self,manual=False):
        self.dead_reckoning=False   # reset on every pass: early returns below must not leave an old True
        if self.standalone_manual and not manual:return 'manual-only transport: autonomous navigation disabled'
        now=time.monotonic();wall=time.time()
        if manual:
            if not self.driver_connected or not self.manual_topology:return 'driver / manual connection pending'
        if not 0<=wall-self.can_seen<.6 or not 0<=wall-self.motion_seen<.25:
            return 'CAN feedback stale'
        if self.can!={'vehicle_state':0,'control_mode':1,'error_code':0}:
            self.match_seen=0.;return 'chassis fault or CAN control lost'
        if manual:return None  # Directly observed manual operation: no sensor/localization gate.
        for name,limit in [('odom',.4),('cloud',.5),('guard',1.5),('hybrid',1.5)]:
            if now-self.seen.get(name,0.)>=limit:return name+' stale'
        # RGB-D keyframe pairing is separate from the fresh obstacle cloud above.
        # Older guard publishers fail closed through their original allowed flag.
        if not self.guard.get('arm_allowed',self.guard.get('allowed',False)):return 'arm feedback unavailable'
        if self.hybrid.get('wheel_valid') is not True:
            self.match_seen=0.;return 'wheel odometry invalid'
        self.fine_exempt=False;self.dead_reckoning=False
        loc=None
        if self.localization_backend==CRICA and now-self.localizer_seen>=1.5:loc='localization status stale'
        elif not self.match_seen or self.unmatched_motion_s>=30:loc='saved-map localization not confirmed'
        elif self.localization_backend==CRICA and (self.verified_stamp<=0 or wall-self.verified_stamp>=30):loc='saved-map localization not confirmed'
        if loc:
            if self.fine_ok(now,wall):
                self.fine_exempt=True   # look-down object approach: behaviors only (tick trips navigation goals)
            elif loc=='saved-map localization not confirmed' and self.dead_reckoning_ok():
                self.dead_reckoning=True   # keep driving on odometry; reported, not hidden
            else:return loc
        try:
            t=self.buffer.lookup_transform('map','base_link',Time())
            age=(self.get_clock().now().nanoseconds-t.header.stamp.sec*10**9-t.header.stamp.nanosec)/1e9
            if not -.1<=age<.5:return 'map transform stale'
        except Exception:return 'map transform unavailable'
        return None
    def dead_reckoning_ok(self):
        """Matched the saved map earlier in this session (match_seen is cleared by chassis faults and broken wheel
        odometry), odometry is producing output, and the moving time since the last match is under the backstop."""
        limit=getattr(self,'dead_reckoning_max_s',DEAD_RECKONING_MAX_MOTION_S);state=self.hybrid.get('state')
        if state=='wheel_only':limit=min(limit,getattr(self,'dead_reckoning_wheel_only_max_s',DEAD_RECKONING_WHEEL_ONLY_MAX_MOTION_S))
        return bool(limit>0 and self.match_seen and self.unmatched_motion_s<limit and state in ('visual_corrected','wheel_only'))
    def recovery_ok(self,reason):
        """Native moves without localization: health() failed ONLY on a localization reason (every CAN / sensor / arm
        check before it passed), no navigation goal, enabled, and the optional per-loss budget (0 = no limit) left."""
        if reason not in LOCALIZATION_REASONS or self.goal or not getattr(self,'behaviors_without_localization',True):return False
        dmax=getattr(self,'recovery_max_distance_m',RECOVERY_MAX_DISTANCE_M);tmax=getattr(self,'recovery_max_motion_s',RECOVERY_MAX_MOTION_S)
        return bool((dmax<=0 or getattr(self,'recovery_distance_m',0.)<dmax) and (tmax<=0 or getattr(self,'recovery_motion_s',0.)<tmax))
    def override_active(self):
        """The brain's gate override record if valid now (re-read at most every 0.5 s), else None."""
        now=time.monotonic()
        if now-getattr(self,'override_read',0.)>=.5:
            self.override_read=now
            try:
                d=json.loads(OVERRIDE_PATH.read_text());left=float(d.get('until',0))-time.time()
                self.override=dict(reason=str(d.get('reason',''))[:200],by=str(d.get('by',''))[:40],left_s=round(left,1)) if 0<left<=OVERRIDE_MAX_S else None
            except (OSError,ValueError,TypeError,AttributeError):self.override=None
        return getattr(self,'override',None)
    def overridden(self,reason):
        """(reason after the override, overridden reason or None)."""
        if reason in LOCALIZATION_REASONS and self.override_active():return None,reason
        return reason,None
    def localization_confirmed(self):
        return bool(self.match_seen and self.unmatched_motion_s<30 and (self.localization_backend!=CRICA or (time.monotonic()-self.localizer_seen<1.5 and 0<=time.time()-self.verified_stamp<30)))
    def fine_ok(self,now,wall):
        return fine_exemption(self.fine if isinstance(self.fine,dict) else {},now-self.seen.get('fine',-1e9),
                              self.localizer_raw,now-self.localizer_raw_seen,self.localization_session,self.unmatched_motion_s,wall)
    def trip(self,reason):
        if not self.latch:
            self.latch_phase=self.phase()
            try:
                self.stop_context=capture_stop(self,reason)
                self.get_logger().warning('NAV_SAFETY_STOP '+json.dumps(self.stop_context,ensure_ascii=False))
            except Exception:self.stop_context={'stamp':time.time(),'reason':reason,'phase':self.latch_phase}
            self.latch=reason
            if self.cancel_client.service_is_ready():self.cancel_client.call_async(CancelGoal.Request())
            for client in self.behavior_cancel:
                if self.behavior_goal and client.service_is_ready():client.call_async(CancelGoal.Request())
        self.command=(0.,0.)
    def stop(self,request,response):
        self.trip('stop requested');self.send((0.,0.))
        response.success=True;response.message='Zero command sent; current goal latched stopped';return response
    def send(self,velocity):
        m=Twist();m.linear.x=float(velocity[0]);m.angular.z=float(velocity[1]);self.output.publish(m);self.last_sent=velocity
    def tick(self):
        if self.operator_tick():
            self.input_ready_pub.publish(Bool(data=False));return
        now=time.monotonic();reason=self.health()
        self.recovering=bool(self.behavior_goal and not self.goal and self.recovery_ok(reason))
        if self.recovering:reason=None   # standalone Spin/DriveOnHeading while the saved map is lost: base speed below
        reason,self.overriding=self.overridden(reason)   # brain gate override: 1x speed below
        if self.overriding:self.fine_exempt=False
        if self.goal and self.fine_exempt and not self.latch:
            self.trip('navigation goal without saved-map localization (look-down approach allows Spin/DriveOnHeading only)')
        spin=self.spin_in_goal()
        if spin:self.spin_seen=now
        elif getattr(self,'spin_seen',0.) and self.goal and not self.follow_path_goal:
            self.spin_seen=0.;self.planning_since=now   # recovery Spin finished: the planning timeout starts again
        if self.goal and spin and not self.latch:
            # BT recovery Spin (navigate_safe.xml) between FollowPath attempts: every health check applies, rotation only.
            if reason:self.trip(reason)
            elif self.command_received and now-self.command_seen>1.:self.trip('behavior command timeout')
        elif self.goal and not self.latch:
            was_waiting=self.input_wait.active
            action=self.input_wait.update(reason,now)
            if action=='hard_stop':self.trip(reason)
            elif action=='timeout':self.trip('input wait timeout: '+str(self.input_wait.reason))
            elif action in ('waiting','stabilizing'):
                if not was_waiting:
                    self.follow_after_stamp=self.get_clock().now().nanoseconds/1e9
                    self.follow_path_goal=None;self.command=(0.,0.);self.command_seen=0.;self.command_received=False
            elif action=='recovered':
                self.follow_path_goal=None;self.command=(0.,0.);self.command_seen=0.;self.command_received=False;self.planning_since=now
            if not self.latch and not self.input_wait.active:
                if not self.follow_path_goal:
                    if now-self.planning_since>20.:self.trip('planning timeout')
                elif self.command_received:
                    if now-self.command_seen>.25:self.trip('Nav2 command timeout')
                elif now-self.follow_path_start>1.:self.trip('first controller command timeout')
        elif self.behavior_goal and not self.latch:
            if reason:self.trip(reason)
            elif self.command_received and now-self.command_seen>1.:self.trip('behavior command timeout')  # behaviors stop publishing just before their status ends
        ready=not reason and not self.input_wait.active and not self.latch
        self.input_ready_pub.publish(Bool(data=bool(ready)))
        allowed=(self.goal and self.follow_path_goal or self.behavior_goal and not self.goal or spin) and ready and self.command_received and now-self.command_seen<=.25
        v,w=self.command if allowed else (0.,0.)
        if self.behaviors.get('fine_drive_on_heading') and not self.goal:v=min(v,.08)
        if self.behaviors.get('fine_spin') and not self.goal:v,w=0.,max(-.12,min(.12,w))
        if self.recovering or self.overriding:v,w=min(v,RECOVERY_SPEED[0]),max(-RECOVERY_SPEED[1],min(RECOVERY_SPEED[1],w))
        if spin:v=0.   # rotation in place only
        if getattr(self,'dead_reckoning',False):
            vmax,wmax=self.dead_reckoning_limits();v,w=min(v,vmax),max(-wmax,min(wmax,w))
        self.send((v,w))
        self.log_motion(now,reason)
    def log_motion(self,now,reason):
        """10 Hz while a goal/behavior runs or the base is commanded: Nav2 command, sent command, wheel odometry."""
        self.motion_log_n=getattr(self,'motion_log_n',0)+1
        if getattr(self,'motion_log',None) is None or self.motion_log_n%5 or not (self.goal or self.behavior_goal or self.last_sent!=(0.,0.)):return
        try:
            if self.motion_log.tell()>20_000_000:
                self.motion_log.close();self.motion_log_path.replace(self.motion_log_path.with_suffix('.jsonl.1'));self.motion_log=open(self.motion_log_path,'a',buffering=1)
            self.motion_log.write(json.dumps({'t':round(time.time(),3),'phase':self.phase(),'reason':reason,'wait':self.input_wait.reason if self.input_wait.active else None,
                'nav':[round(x,4) for x in getattr(self,'raw_command',(0.,0.))],'sent':[round(x,4) for x in self.last_sent],'odom':[round(x,4) for x in self.odom_twist],
                'spin':bool(self.spin_in_goal()),'dr':bool(getattr(self,'dead_reckoning',False)),'ov':getattr(self,'overriding',None),'cmd_age':round(now-self.command_seen,3) if self.command_seen else None})+'\n')
        except (OSError,ValueError,TypeError):pass
    def spin_in_goal(self):
        """A behavior_server Spin started by the navigation BT itself (no FollowPath running). DriveOnHeading inside a
        goal stays blocked; standalone behaviors keep their own path (behavior_goal and not goal)."""
        return bool(self.goal and self.behaviors.get('spin') and not self.follow_path_goal and not self.input_wait.active)
    def dead_reckoning_limits(self):
        m=float(self.get_parameter('point_speed_multiplier').value);f=getattr(self,'dead_reckoning_speed_factor',DEAD_RECKONING_SPEED_FACTOR)
        return min(.1*m,max(.1,f*.1*m)),min(.2*m,max(.2,f*.2*m))
    def report(self):
        reason,overridden_reason=self.overridden(self.health())
        msg=String();msg.data=json.dumps(dict(gate_override=self.override_active(),overridden_reason=overridden_reason,driver_connected=self.driver_connected,ready=reason is None and not self.input_wait.active,input_wait=self.input_wait.status(time.monotonic()),
            standalone_manual=self.standalone_manual,manual_active=self.manual,manual_sensor_checks=False,manual_safety_mode='direct_observation',manual_limits={'forward_m_s':.5,'reverse_m_s':.25,'yaw_rad_s':.6},manual_pause_reason='',operator_stopped=self.operator_stopped,
            manual_ready=self.health(manual=True) is None and self.manual_topology and not self.operator_stopped and not self.goal and not self.behavior_goal and not any(self.arm_busy.values()),
            manual_reason=self.health(manual=True),control_mode='CAN',interface=self.interface,chassis=self.can,reason=reason,latch=self.latch,stop_context=getattr(self,'stop_context',None),
            active_goal=self.goal,behavior_goal=self.behavior_goal,phase=self.phase(),stop_phase=self.latch_phase,planning_wait_s=max(0.,time.monotonic()-self.planning_since) if self.goal and not self.follow_path_goal else 0.,planning_wait_limit_s=20.,follow_path_goal=self.follow_path_goal,sent_v=self.last_sent[0],sent_w=self.last_sent[1],
            localization_backend=self.localization_backend,
            # dead reckoning counts as usable for the control center (missions continue); dead_reckoning tells it apart
            # brain gate override: also counts as usable so the control center starts / keeps the brain's goal
            localization_confirmed=self.localization_confirmed() or self.dead_reckoning or bool(overridden_reason),
            dead_reckoning=self.dead_reckoning,map_localization_confirmed=self.localization_confirmed(),
            dead_reckoning_limits=dict(zip(('forward_m_s','yaw_rad_s'),self.dead_reckoning_limits())),recovery_spin_active=self.spin_in_goal(),
            odometry_state=self.hybrid.get('state'),dead_reckoning_max_motion_s=getattr(self,'dead_reckoning_max_s',DEAD_RECKONING_MAX_MOTION_S),
            last_map_match_age_s=time.monotonic()-self.match_seen if self.match_seen else None,
            fine_exempt=self.fine_exempt,fine_exempt_ok=bool(self.fine_ok(time.monotonic(),time.time())),
            unmatched_motion_s=self.unmatched_motion_s,
            # recovery moves: standalone Spin/DriveOnHeading allowed now without saved-map localization (base speed, budget)
            recovery_move_ready=self.recovery_ok(reason),recovery_move_active=bool(getattr(self,'recovering',False)),
            recovery_distance_m=round(getattr(self,'recovery_distance_m',0.),2),recovery_motion_s=round(getattr(self,'recovery_motion_s',0.),1),
            recovery_limits={'distance_m':getattr(self,'recovery_max_distance_m',RECOVERY_MAX_DISTANCE_M),'motion_s':getattr(self,'recovery_max_motion_s',RECOVERY_MAX_MOTION_S),
                             'forward_m_s':RECOVERY_SPEED[0],'yaw_rad_s':RECOVERY_SPEED[1]},
            limits={'forward_m_s':.1*self.get_parameter('point_speed_multiplier').value,'yaw_rad_s':.2*self.get_parameter('point_speed_multiplier').value,'multiplier':self.get_parameter('point_speed_multiplier').value,'reverse_enabled':False}))
        self.status.publish(msg)
    def close(self):
        self.running=False
        for _ in range(5):self.send((0.,0.));time.sleep(.02)
        self.sock.close();self.lockfile.close()


if __name__=='__main__':
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO);node=DriveGate()
    def interrupt(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGINT,interrupt);signal.signal(signal.SIGTERM,interrupt)
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        if rclpy.ok():node.close()
        else:node.running=False;node.sock.close();node.lockfile.close()
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
