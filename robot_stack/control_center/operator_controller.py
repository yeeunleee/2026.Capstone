"""Authenticated operator console; uses the existing ROS owners, never writes CAN."""
import json
import math
import secrets
import threading
import time
from pathlib import Path
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from action_msgs.srv import CancelGoal
from action_msgs.msg import GoalStatusArray
from std_srvs.srv import SetBool, Trigger
from geometry_msgs.msg import TwistStamped
from vision_msgs.msg import Detection3DArray, Detection3D
from std_msgs.msg import String
from sensor_msgs.msg import CameraInfo
from rcl_interfaces.msg import Log
from safety_display import SafetyDisplay
from rclpy.qos import qos_profile_sensor_data
from object_display import project_position, observation_key
from missions.point_navigation import PointMission
from delivery_motion import read_pose
from navigation_arm_interfaces.action import ReturnToDefault
import default_profiles
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

ROOT = Path(__file__).resolve().parent
MANUAL_INPUT_TIMEOUT=.35
MANUAL_SESSION_TIMEOUT=2.0

def manual_velocity(data):
    linear=data.get('linear_speed',.1);angular=data.get('angular_speed',.2)
    if type(linear) not in (int,float) or type(angular) not in (int,float) or not math.isfinite(linear) or not math.isfinite(angular) or not .01<=linear<=.5 or not .02<=angular<=.6:
        raise ValueError('직선 속도 0.01–0.50m/s, 회전 속도 0.02–0.60rad/s 범위가 필요합니다.')
    keys=data.get('key','')
    if not isinstance(keys,str) or len(keys)>4 or len(set(keys))!=len(keys) or any(k not in 'wasd' for k in keys):
        raise ValueError('잘못된 조종 명령')
    forward=int('w' in keys)-int('s' in keys)
    turn=int('a' in keys)-int('d' in keys)
    return linear*forward*(.5 if forward<0 else 1.),angular*turn


def wait(future, seconds=3):
    event = threading.Event()
    future.add_done_callback(lambda _: event.set())
    if not event.wait(seconds):
        raise ValueError('응답 시간 초과 · 연결 상태를 확인하세요.')
    return future.result()



def chassis_reason(drive):
    """2026-12-03: explain chassis-side blocks (remote-controller mode, CAN fault) instead of a generic or empty reason."""
    c = (drive or {}).get('chassis') or {}
    if not c: return ''
    if c.get('control_mode') == 3: return '차체가 리모컨 모드입니다(CAN 제어 아님). 리모컨 모드 스위치를 명령(CAN) 모드로 바꾸거나 리모컨을 끄세요.'
    if c.get('control_mode') != 1: return f"차체가 CAN 제어 모드가 아닙니다(control_mode={c.get('control_mode')})."
    if c.get('vehicle_state') or c.get('error_code'): return f"차체 오류 상태입니다(vehicle_state={c.get('vehicle_state')}, error_code={c.get('error_code')})."
    return ''

class OperatorController:
    def __init__(self, node, nav, arm, physical, returning, base_state, camera_age):
        self.node, self.nav, self.arm = node, nav, arm
        self.physical, self.returning, self.base_state = physical, returning, base_state
        self.camera_age = camera_age
        from object_mapping import ObjectMapping
        self.object_mapping=ObjectMapping(nav,ROOT)
        self.lock = threading.RLock()
        from manual_transport import ManualTransport
        self.manual_transport=ManualTransport(nav)
        from memory_monitor import MemoryMonitor
        self.memory_monitor=MemoryMonitor()
        from gpu_cap import GpuCap
        self.gpu_cap=GpuCap()
        from model_runtime import ModelRuntime
        self.model_runtime = ModelRuntime(self.gpu_cap)
        self.owner = None
        self.deadline = 0.
        self.velocity = (0., 0.)
        self.sequence = -1
        self.stop_file = ROOT/'runs/operator-stop'
        self.stopped = self.stop_file.exists()
        self.task = {'busy': False, 'message': '기본 자세로 돌아갈 준비가 되면 눌러 주세요.'}
        self.delivery_state = {'busy': False, 'message': '배달 팔 동작 대기'}
        self.delivery_stop = threading.Event()
        self.delivery_thread = None
        self.stop_results = {}
        self.stop_revision=0
        self.reset_pending=False
        self.detections = []
        self.map_objects = []; self.map_objects_seen = 0.
        self.camera_info = None
        self.detect_seen = 0.
        self.detect_enabled = None
        self._grasp_action_busy = False
        self.return_handle = None
        self.group = ReentrantCallbackGroup()
        self.pub = node.create_publisher(TwistStamped, '/navigation/manual_cmd_vel', 1)
        self.safety = SafetyDisplay()
        node.create_subscription(TwistStamped, '/navigation/manual_cmd_vel', self.safety.raw, 10)
        node.create_subscription(TwistStamped, '/navigation/manual_cmd_vel_safe', self.safety.safe, 10)
        node.create_subscription(Log, '/rosout', self.safety.ros_log, qos_profile_sensor_data)
        self.clients = {}
        for name, kind, topic in [
            ('manual', SetBool, '/navigation/manual_control'),
            ('stop', Trigger, '/navigation/control_stop'),
            ('reset', Trigger, '/navigation/control_reset'),
            ('detect', SetBool, '/perception/input/enable'),
            ('grasp_cancel', CancelGoal, '/skills/grasp/_action/cancel_goal'),
            ('nav_cancel', CancelGoal, '/nav2_baseline/navigate_to_pose/_action/cancel_goal')]:
            self.clients[name] = node.create_client(kind, topic, callback_group=self.group)
        from detection_view import DetectionView
        self.detection_view=DetectionView(node,enabled=lambda:bool(getattr(self,'connections',None) and self.connections.selected['camera'] and self.detect_enabled is not False))
        from detection_targets import DetectionTargets
        self.detection_targets=DetectionTargets(ready=lambda:self.clients['detect'].service_is_ready(),
                                                enable=self.set_detection_input,guard=self.detection_edit_guard,
                                                fresh=self.detection_view.fresh)
        self.return_client = ActionClient(node, ReturnToDefault, '/arm/return_to_default', callback_group=self.group)
        node.create_subscription(Detection3DArray, '/perception/objects_camera', self.objects, 1)
        node.create_subscription(CameraInfo, '/camera/camera/color/camera_info', lambda m:setattr(self,'camera_info',m), qos_profile_sensor_data)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
        node.create_subscription(GoalStatusArray, '/skills/grasp/_action/status', self.grasp_status, qos)
        node.create_timer(.05, self.tick)
        self.last_stop_refresh = 0.
        config_path = ROOT/'operator_mission.json'
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        self.mission_status = node.create_publisher(String, '/mission/state', 10)
        self.target_hint = node.create_publisher(Detection3D, '/mission/target_hint', 1)
        nav.recovery_interlock=self.mission_interlock
        hint = lambda msg: self.target_hint.publish(msg) if msg is not None else None
        self.arm_camera = None
        try:
            from calibration import Calibration
            self.calibration = Calibration(self)
        except Exception as exc:   # the calibration page is optional; the operator page must still start
            self.calibration = None; node.get_logger().error('calibration unavailable: ' + str(exc))
        try:
            from gripper_control import GripperControl
            self.gripper = GripperControl(busy=self.gripper_busy_reason)
        except Exception as exc:   # optional like calibration: the page must still start without it
            self.gripper = None; node.get_logger().error('gripper control unavailable: ' + str(exc))
        # [2026-12-09 no plan mode] was 'plan' (preview only). Plan mode is retired: missions always really collect.
        # Backup: robot_stack/backups/no-plan-mode-20261209/orig/operator_view.py
        self.mission_grasp = {'mode': 'execute', 'override': False}
        try:
            from grasp_jobs import GraspJobs
            self.grasp_jobs = GraspJobs(self)
        except Exception as exc:
            self.grasp_jobs = None; node.get_logger().error('grasp jobs unavailable: ' + str(exc))
        from thor_uploader import ThorUploader
        self.uploader = ThorUploader()
        self.uploader.start_retry_worker(interval=15.0)
        from missions.target_collection import CollectionJobs
        self.collection_jobs = CollectionJobs(self, uploader=self.uploader)
        from missions.stationary_sort import SortJobs
        self.sort_jobs = SortJobs(self, detection=self.detection_targets, uploader=self.uploader)
        if config.get('mission', 'point') == 'object':   # automatic approach without stopping (missions/object_approach.py)
            from missions.object_approach import ObjectMission
            from arm_camera import ArmCamera
            self.arm_camera = ArmCamera(self)

            def arm_stationary():
                feedback = self.arm.snapshot()
                return feedback['connected'] and feedback['stationary']

            self.mission = ObjectMission(nav, base_state, self.mission_interlock, hint, config, log=node.get_logger().info,
                                         camera=self.arm_camera.move, camera_state=self.arm_camera.state, on_floor=nav.on_floor,
                                         grasp=self.mission_grasp_hooks(), collection=self.collection_hooks(), stop_camera=self.arm_camera.cancel,
                                         sort=self.sort_jobs, sort_mode=lambda: self.mission_grasp['mode'],
                                         intermediate_camera=lambda: default_profiles.active() == 'camera_up',
                                         camera_error=lambda: self.arm_camera.error, arm_stationary=arm_stationary)
            from detector_rate import DetectorRate
            self.detector_rate = DetectorRate(node, config.get('drive_detect_hz', 1.0), config.get('look_down_detect_hz', 4.0))
        else:
            self.mission = PointMission(nav, base_state, self.mission_interlock, hint, config)
        node.create_subscription(Detection3DArray, '/perception/objects', self.mission_objects, 1)
        if getattr(self.mission, 'depth_stop', False):
            from depth_mission_input import DepthMissionInput
            depth_poses = ('drive', 'look_down') if self.mission.depth_fine_stop else ('drive',)

            def depth_camera_connected():
                return bool(getattr(self, 'connections', None) and self.connections.selected['camera'])

            self.depth_input = DepthMissionInput(node, nav.buffer, self.mission.observe,
                                                 lambda: depth_camera_connected()
                                                 and not self.mission.depth_detection_paused()
                                                 and self.arm_camera.state() in depth_poses,
                                                 inspect_camera=lambda: depth_camera_connected()
                                                 and (not self.mission.state['active']
                                                      or self.mission.state['phase'] in self.mission.DIRECT_PREVIEW_PHASES),
                                                 arm_feedback=self.arm.snapshot,
                                                 approach_target=self.mission.depth_preview_target,
                                                 observe_approach=self.mission.observe_direct_depth,
                                                 stationary_window=self.mission.stationary_depth_window)
            self.mission.depth_input_reason = lambda: self.depth_input.failure_reason
        else:
            node.create_subscription(Detection3DArray, '/perception/floor_objects',
                                     lambda msg: self.mission_objects(msg, True), 1)
        node.create_timer(.1, self.mission_tick)

    @property
    def grasp_busy(self):
        """ROS grasp skill action active, or a navigation grasp job (grasp_jobs.py) running."""
        jobs = getattr(self, 'grasp_jobs', None)
        collection = getattr(self, 'collection_jobs', None)
        sort = getattr(self, 'sort_jobs', None)
        return bool(getattr(self, '_grasp_action_busy', False) or (jobs is not None and jobs.busy())
                    or (collection is not None and collection.busy()) or (sort is not None and sort.arm_busy()))

    def collection_hooks(self):
        view = self
        class Hooks:
            def begin(self, target):
                from missions.target_collection import target_seed
                if view.grasp_jobs is None: raise ValueError('파지 촬영 기능이 없습니다.')
                now = time.monotonic()
                if now - view.detect_seen > .75 or now - view.map_objects_seen > .75:
                    raise ValueError('최신 동일 대상 관측을 기다려 주세요.')
                seed = target_seed(target, view.map_objects, view.detections)
                return view.collection_jobs.begin(target, seed, view.mission_grasp['mode'])
            def snapshot(self): return view.collection_jobs.snapshot()
            def busy(self): return view.collection_jobs.busy()
            def stop(self): return view.collection_jobs.stop()
        return Hooks()

    def mission_grasp_hooks(self):
        """For ObjectMission: try a grasp at 'handoff_ready' when the operator enabled it."""
        view = self
        class Hooks:
            def enabled(self): return view.grasp_jobs is not None
            def begin(self, label):
                try:
                    view.grasp_jobs.request({'mode': view.mission_grasp['mode'], 'override': view.mission_grasp['override']}, source='mission:' + str(label))
                    return None
                except Exception as exc: return str(exc)
            def busy(self): return view.grasp_jobs.busy()
            def result(self): return view.grasp_jobs.snapshot()
            def stop(self): view.grasp_jobs.stop()
        return Hooks()

    def gripper_busy_reason(self):
        """Why a gripper command must wait (None = may run). Arm workers also hold the adapter lock."""
        if self.stopped: return '전체 정지 상태입니다. 정지 잠금을 해제한 뒤 다시 시도하세요.'
        if not self.connections.selected.get('piper'): return 'PiPER 연결 버튼을 먼저 누르세요.'
        own_collection = getattr(self, 'collection_jobs', None) and self.collection_jobs.owns_thread()
        other_task = self.task['busy'] and threading.current_thread() is not self.delivery_thread
        if other_task or self.returning.active or self.physical.busy() or (self.grasp_busy and not own_collection): return '팔 작업이 진행 중입니다. 끝난 뒤 다시 시도하세요.'
        return None

    def mission_interlock(self):
        if self.stopped: return '전체 정지로 미션을 중단했습니다.'
        if self.owner: return '수동 조종 중에는 미션을 실행할 수 없습니다.'
        if self.mission.state['phase'] == 'direct_sorting':
            return None  # This stopped mission owns the sorter and its detector/camera handover.
        targets=getattr(self,'detection_targets',None)
        if targets and targets.snapshot()['busy']:return '탐지 대상 설정이 끝난 뒤 미션을 시작하세요.'
        sort = getattr(self, 'sort_jobs', None)
        if sort and sort.busy(): return '분류·수거가 끝난 뒤 주행하세요.'
        own_arm = self.arm_camera is not None and self.arm_camera.busy()   # the mission's own camera move
        from missions.target_collection import WAIT_PHASES
        own_collection = (getattr(self, 'collection_jobs', None) is not None
                          and self.mission.state.get('phase') in WAIT_PHASES)
        other_grasp = bool(self._grasp_action_busy or (self.grasp_jobs is not None and self.grasp_jobs.busy()))
        if not own_arm and (self.task['busy'] or self.returning.active or self.physical.busy()
                            or other_grasp or (self.grasp_busy and not own_collection)):
            return '팔 작업 중에는 차체 미션을 실행할 수 없습니다.'
        return None

    def mission_objects(self, msg, validated_floor=False):
        if msg.header.frame_id != 'map': return
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        age = (self.node.get_clock().now().nanoseconds-stamp[0]*10**9-stamp[1])/1e9
        rows = []
        for index,detection in enumerate(msg.detections):
            if detection.header.frame_id != 'map' or not detection.results: continue
            result = max(detection.results, key=lambda x: x.hypothesis.score)
            p = detection.bbox.center.position
            rows.append(dict(uid=observation_key(detection.id,stamp[0]+stamp[1]/1e9,index), stamp=stamp[0]+stamp[1]/1e9, id=detection.id, label=result.hypothesis.class_id, score=result.hypothesis.score,
                             x=p.x, y=p.y, z=p.z, covariance_xy=[[result.pose.covariance[0],result.pose.covariance[1]],[result.pose.covariance[6],result.pose.covariance[7]]], message=detection))
        if not validated_floor and -.05<=age<=.75:
            with self.lock:
                self.map_objects=[{k:v for k,v in row.items() if k!='message'} for row in rows]
                self.map_objects_seen=time.monotonic()-max(0.,age)
        # looking down the map->odom is only held (no saved-map check): keep those detections out of the object memory
        looking_down = self.arm_camera is not None and self.arm_camera.state() != 'drive'
        if not validated_floor and not looking_down:
            try:self.object_mapping.observe(msg,rows,self.camera_info)
            except Exception as exc:self.node.get_logger().error('Object memory: '+str(exc))
        self.mission.observe(rows, stamp, age, validated_floor)

    def mission_tick(self):
        try:
            if self.arm_camera is not None:
                try:self.detector_rate.update(self.arm_camera.state())
                except Exception as exc:self.node.get_logger().warning('Detector rate: '+str(exc))
            self.mission.step()
            msg = String(); msg.data = json.dumps(self.mission.snapshot(), ensure_ascii=False)
            self.mission_status.publish(msg)
        except Exception as exc:
            self.node.get_logger().error('Point mission: '+str(exc))
            self.mission.cancel('미션 오류 · 정지 요청: '+str(exc))

    def ensure_arm_drivers(self, owner='operator-default-hold'):
        """Activate the arm by holding its current pose (same steps as the default-pose button)."""
        if self.arm.snapshot().get('drivers_ready'): return
        with self.lock:
            if self.stopped: raise ValueError('전체 정지 상태입니다.')
            self.physical.hold_permission(owner, True); self.physical.start_hold(owner)
        deadline = time.monotonic()+20.
        while self.physical.busy():
            if self.stopped or time.monotonic() > deadline: self.physical.stop(reason='팔 활성화 취소')
            else: self.physical.heartbeat(owner)
            time.sleep(.1)
        if not self.arm.snapshot().get('drivers_ready'):
            raise ValueError('팔 활성화 실패: '+self.physical.snapshot().get('message', '상태 확인 필요'))

    def grasp_status(self, m):
        self._grasp_action_busy = any(x.status in (1, 2, 3) for x in m.status_list)

    def objects(self, msg):
        age = (self.node.get_clock().now().nanoseconds-msg.header.stamp.sec*10**9-msg.header.stamp.nanosec)/1e9
        if not -.1 <= age <= 1.: return
        rows = []
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
        for index,detection in enumerate(msg.detections[:20]):
            if not detection.results: continue
            result = max(detection.results, key=lambda x: x.hypothesis.score)
            p = detection.bbox.center.position
            rows.append({'uid':observation_key(detection.id,stamp,index),'id':detection.id,'stamp':stamp,
                         'camera_frame':msg.header.frame_id,'uv':project_position(p,self.camera_info,msg.header.frame_id),
                         'label': result.hypothesis.class_id, 'score': result.hypothesis.score,
                         'distance': round(math.sqrt(p.x*p.x+p.y*p.y+p.z*p.z), 2),
                         'box': self.image_box(detection.bbox.size, p, msg.header.frame_id)})
        with self.lock:
            self.detections = rows
            self.detect_seen = time.monotonic()-max(0., age)

    def image_box(self, size, center, frame_id):
        """Approximate on-image box (fraction of width/height) from the 3D box size and depth; display only."""
        info = self.camera_info
        if info is None or info.header.frame_id != frame_id or info.width <= 0 or info.height <= 0: return None
        if not (center.z > .05 and size.x > 0 and size.y > 0 and math.isfinite(size.x) and math.isfinite(size.y)): return None
        return {'w': round(min(1., info.k[0]*size.x/center.z/info.width), 4),
                'h': round(min(1., info.k[4]*size.y/center.z/info.height), 4)}

    def call(self, name, request):
        client = self.clients[name]
        if not client.service_is_ready(): raise ValueError('기능 연결 대기: '+name)
        result = wait(client.call_async(request))
        if hasattr(result, 'success') and not result.success: raise ValueError(result.message)
        return result

    def publish(self, velocity):
        msg = TwistStamped()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x, msg.twist.angular.z = velocity
        self.pub.publish(msg)

    def release(self):
        self.owner = None
        self.deadline = 0.
        self.velocity = (0., 0.)
        self.publish((0., 0.))
        if self.clients['manual'].service_is_ready():
            self.clients['manual'].call_async(SetBool.Request(data=False))

    def tick(self):
        with self.lock:
            if self.stopped and not self.reset_pending and time.monotonic()-self.last_stop_refresh > 1.:
                self.last_stop_refresh = time.monotonic()
                if self.clients['stop'].service_is_ready():
                    self.clients['stop'].call_async(Trigger.Request())
            if self.owner:
                drive = self.nav.drive
                if (time.monotonic() > self.deadline or self.stopped or self.task['busy'] or
                        self.returning.active or self.physical.busy() or self.grasp_busy or
                        drive.get('active_goal') or (time.monotonic()-getattr(self,'manual_started',0)>.6 and not drive.get('manual_active')) or time.monotonic()-self.nav.drive_seen > 1.):
                    self.release()
                else:
                    if time.monotonic()>getattr(self,'command_deadline',0.):self.velocity=(0.,0.)
                    self.publish(self.velocity)

    def snapshot(self, sid):
        with self.lock:
            base = self.base_state()
            arm = self.arm.snapshot()
            fresh = time.monotonic()-self.nav.drive_seen < 1.
            drive = self.nav.drive if fresh else {}
            detect_fresh = time.monotonic()-self.detect_seen < 1.5
            mission = self.mission.snapshot()
            mapped=list(self.map_objects) if time.monotonic()-self.map_objects_seen<1. else []
            return {'memory':self.memory_monitor.snapshot() if hasattr(self,'memory_monitor') else None,'gpu_cap':self.gpu_cap.snapshot() if hasattr(self,'gpu_cap') else None,'detection_visual_fresh':self.detection_view.fresh() if hasattr(self,'detection_view') else False,'detection_targets':self.detection_targets.snapshot() if hasattr(self,'detection_targets') else None,'default_profile':default_profiles.snapshot(),'connections':self.connections.snapshot(),'safety':self.safety.snapshot(drive,fresh),'mapped_objects':mapped,'object_memory':self.object_mapping.snapshot(),'mission': mission, 'stopped': self.stopped or drive.get('operator_stopped', False),
                    'manual_transport':self.manual_transport.snapshot(),
                    'manual_owned': self.owner == sid, 'manual_other': bool(self.owner and self.owner != sid),
                    'manual_active': bool(fresh and drive.get('manual_active')),
                    'manual_sensor_checks':drive.get('manual_sensor_checks',True),
                    'manual_pause_reason':drive.get('manual_pause_reason','') if fresh else '주행 상태 수신 지연',
                    'manual_limits':{'linear_min':.01,'linear_max':.5,'reverse_max':.25,'angular_min':.02,'angular_max':.6,'input_timeout_s':MANUAL_INPUT_TIMEOUT,'session_timeout_s':MANUAL_SESSION_TIMEOUT},
                    'manual_ready': bool(self.connections.selected['scout'] and fresh and drive.get('manual_ready') and not self.task['busy'] and
                                         not self.returning.active and not self.physical.busy() and not self.grasp_busy and not mission['active']),
                    'manual_reason': (chassis_reason(drive) or drive.get('manual_reason') or '') if fresh else '수동 조종 연결을 켜세요. 지도·주행 파이프라인 없이 연결할 수 있습니다.',
                    'base_stopped': bool(base['fresh'] and not base['moving']),
                    'arm_stopped': bool(arm.get('connected') and arm.get('stationary') and
                                        not self.physical.busy() and not self.returning.active and not self.grasp_busy),
                    'camera_age': self.camera_age(), 'arm_connected': bool(arm.get('connected')), 'task': dict(self.task),
                    'reset_pending':self.reset_pending,'stop_results': dict(self.stop_results),
                    'detect_available': self.clients['detect'].service_is_ready(),
                    'detect_enabled': self.detect_enabled,
                    'detect_fresh': detect_fresh, 'objects': list(self.detections) if detect_fresh else [],
                    'grasp_busy': self.grasp_busy, 'grasp_execution_ready': False,
                    'collection': self.collection_jobs.snapshot(),
                    'sort': self.sort_jobs.snapshot(),
                     'model_runtime': self.model_runtime.snapshot(),
                    'gripper': dict(control=self.gripper.snapshot() if self.gripper else None, feedback=arm.get('gripper'),
                                    feedback_age=arm.get('gripper_age'), available=self.gripper is not None),
                    'grasp': dict(job=self.grasp_jobs.snapshot() if self.grasp_jobs else None, available=self.grasp_jobs is not None,
                                  mission=dict(self.mission_grasp))}

    def stop_all(self):
        pending = {}
        results = {}
        with self.lock:
            self.stopped = True
            self.stop_revision+=1
            revision=self.stop_revision
            # Best effort for every independent stop path, even when another path fails.
            operations = {
                'manual_release': self.release,
                'arm_return': lambda: self.returning.stop_requested.set(),
                'arm_worker': lambda: self.physical.stop(reason='통합 화면 전체 정지'),
                'mission': lambda: self.mission.cancel('전체 정지로 미션 종료'),
                'gripper': lambda: self.gripper and self.gripper.stop(),
                'grasp': lambda: self.grasp_jobs and self.grasp_jobs.stop(),
                'collection': lambda: self.collection_jobs.stop(),
                'sort': lambda: self.sort_jobs.stop(),
            }
            if self.return_handle:
                operations['arm_cancel'] = self.return_handle.cancel_goal_async
            for name, operation in operations.items():
                try:
                    operation(); results[name] = '정지 요청 전송'
                except Exception as exc:
                    results[name] = str(exc)
            try:
                self.stop_file.parent.mkdir(exist_ok=True)
                self.stop_file.touch()
            except OSError as exc:
                results['persistence'] = str(exc)
        # Dispatch all ROS requests before waiting for any acknowledgement.
        for name, req in [('stop', Trigger.Request()), ('nav_cancel', CancelGoal.Request()),
                          ('grasp_cancel', CancelGoal.Request())]:
            try:
                client = self.clients[name]
                if not client.service_is_ready(): raise ValueError('연결 없음 · 정지 미확인')
                pending[name] = client.call_async(req)
            except Exception as exc: results[name] = str(exc)
        with self.lock:
            self.stop_results={**results,**{name:'정지 응답 확인 중' for name in pending}}
        def collect_stop_replies():
            # One shared deadline rather than waiting 2 seconds per service.
            deadline=time.monotonic()+2.
            for name,future in pending.items():
                try:
                    result=wait(future,max(.001,deadline-time.monotonic()))
                    results[name]=getattr(result,'message','취소 응답 수신')
                except Exception as exc:results[name]=str(exc)
            with self.lock:
                if self.stop_revision==revision:self.stop_results=dict(results)
        if pending:threading.Thread(target=collect_stop_replies,daemon=True).start()
        return {'ok':True,'pending':bool(pending),'results':dict(self.stop_results)}

    def reset_stop(self,sid):
        def verify():
            state=self.snapshot(sid)
            if self.task['busy'] or not state['base_stopped'] or not state['arm_stopped']:
                raise ValueError('팔과 차체의 최신 정지 피드백을 확인한 뒤 해제할 수 있습니다.')
            if self.returning.active or self.physical.busy() or self.grasp_busy or self.mission.snapshot()['active'] or self.owner or self.base_state().get('other_control'):
                raise ValueError('진행 중인 작업·다른 제어를 종료한 뒤 해제하세요.')
        with self.lock:
            if self.reset_pending:raise ValueError('정지 해제 응답 확인 중입니다.')
            verify();revision=self.stop_revision;self.reset_pending=True
            ready=self.clients['reset'].service_is_ready()
            if not ready and (self.nav.physical_active() or self.nav.drive.get('active_goal') or self.nav.handle is not None or self.nav.execution.get('state') in ('requesting','running','canceling')):
                self.reset_pending=False;raise ValueError('주행 작업이 남아 있으나 제어기 응답이 없습니다.')
        try:
            if ready:
                # Never hold the operator lock while waiting on ROS callbacks.
                response=wait(self.clients['reset'].call_async(Trigger.Request()),2.)
                if not response.success:raise ValueError(response.message)
            with self.lock:
                if revision!=self.stop_revision:raise ValueError('새 전체 정지가 요청돼 잠금을 유지합니다.')
                verify()
                self.stop_file.unlink(missing_ok=True);self.stopped=False
            return {'ok':True,'message':'정지 잠금 해제 · 이동은 별도 시작'}
        finally:
            with self.lock:self.reset_pending=False

    def joint_goal(self, data):
        """Operator-set joint pose from the 3D joint editor: 6 finite angles (deg) inside the arm's joint limits."""
        q = data.get('joints_deg')
        if not isinstance(q, list) or len(q) != 6 or any(type(v) not in (int, float) or not math.isfinite(v) for v in q):
            raise ValueError('관절 목표 형식 오류 (6개 각도, 도 단위)')
        limits = self.arm.snapshot().get('limits_deg') or []
        for i, (v, lim) in enumerate(zip(q, limits)):
            if not lim[0] <= v <= lim[1]: raise ValueError(f'J{i+1} 목표 {v:.1f}°가 관절 한계 {lim[0]:.1f}~{lim[1]:.1f}° 밖입니다.')
        return [float(v) for v in q]

    def joint_options(self, data):
        """Speed multiplier (0.25..3, 1 = default slow profile) and the operator's force flag."""
        speed = data.get('speed_factor', 1.0)
        if type(speed) not in (int, float) or not math.isfinite(speed) or not .25 <= speed <= 3.: raise ValueError('속도 배율은 0.25~3배입니다.')
        force = data.get('force', False)
        if type(force) is not bool: raise ValueError('강제 실행 형식 오류')
        return float(speed), force

    def check_delivery_motion(self, *, open_gripper=False):
        base = self.base_state()
        if self.stopped or self.delivery_stop.is_set() or self.returning.stop_requested.is_set():
            raise ValueError('배달 팔 동작이 취소됐습니다.')
        if not base['fresh'] or base['moving'] or base['other_control']:
            raise ValueError('차체 정지 또는 제어권 확인 실패')
        arm = self.arm.snapshot()
        if not arm.get('connected'):
            raise ValueError('PiPER 피드백이 끊겼습니다.')
        if open_gripper:
            from gripper_control import OPEN_MM
            grip = arm.get('gripper') or {}
            age = arm.get('gripper_age')
            if (age is None or not 0 <= age < .25 or not grip.get('position_valid')
                    or not grip.get('driver_enabled') or abs(grip['value'] * 1000 - OPEN_MM) > 1.5):
                raise ValueError('그리퍼 개방 상태를 확인할 수 없습니다.')
        return arm

    def start_delivery_motion(self, taught_path=False):
        if type(taught_path) is not bool:
            raise ValueError('교시 경로 옵션 형식 오류')
        drop_arm, drop = read_pose('drop')
        retreat_arm, retreat = read_pose('retreat')
        with self.returning.lock, self.lock, self.physical.lock:
            if self.delivery_state['busy'] or self.task['busy'] or self.returning.active or self.physical.busy() or self.grasp_busy:
                raise ValueError('진행 중인 팔 작업이 있습니다.')
            if self.owner or self.mission.snapshot()['active'] or self.nav.physical_active():
                raise ValueError('주행과 수동 조종을 종료한 뒤 배달 팔 동작을 시작하세요.')
            if self.arm_camera and self.arm_camera.busy():
                raise ValueError('카메라 자세 이동이 진행 중입니다.')
            if self.physical.owner and self.physical.deadline > self.physical.clock():
                raise ValueError('실제 팔 실행 허용을 OFF로 바꾸세요.')
            if not self.gripper or self.gripper.snapshot()['busy'] or not self.connections.selected['piper']:
                raise ValueError('PiPER와 그리퍼 연결을 확인하세요.')
            self.delivery_stop.clear()
            self.returning.stop_requested.clear()
            arm = self.check_delivery_motion()
            if drop_arm != retreat_arm or drop_arm['adapter_serial'] != arm.get('usb_serial'):
                raise ValueError('교시 자세의 PiPER 장치가 현재 연결과 일치하지 않습니다.')
            if not self.return_client.server_is_ready():
                raise ValueError('팔 이동 기능 연결 대기')
            camera = default_profiles.pose('camera_up')['joints_deg']
            stages = [('카메라 +10° 시작 자세', camera, False), ('내려놓기 자세', drop, taught_path),
                      ('후퇴 자세', retreat, taught_path), ('카메라 +10° 복귀', camera, False)]
            stages = [(label, self.joint_goal({'joints_deg': joints}), force) for label, joints, force in stages]
            state = {'id': secrets.token_hex(8), 'busy': True, 'message': '배달 팔 동작 준비', 'progress': 0.}
            self.task = self.delivery_state = state
            self.returning.reserved_plan = ''
            self.delivery_thread = threading.Thread(target=self.delivery_worker, args=(stages,), daemon=True)
            try:
                self.delivery_thread.start()
            except RuntimeError:
                self.returning.reserved_plan = None
                state.update(busy=False, success=False, message='배달 팔 작업을 시작하지 못했습니다.')
                raise
            return {'id': state['id']}

    def cancel_delivery_motion(self, job_id):
        with self.lock:
            if self.delivery_state.get('id') != job_id:
                raise ValueError('배달 팔 작업 ID가 일치하지 않습니다.')
            if self.delivery_state['busy']:
                self.delivery_stop.set()
                self.physical.stop(reason='배달 팔 동작 취소')
                self.returning.stop_requested.set()
                if self.return_handle:
                    self.return_handle.cancel_goal_async()
                self.gripper.stop()
            return {'ok': True}

    def delivery_worker(self, stages):
        def check():
            return self.check_delivery_motion(open_gripper=True)

        try:
            self.ensure_arm_drivers(owner='delivery-motion-hold')
            with self.lock:
                self.check_delivery_motion()
                self.task.update(message='그리퍼를 열고 폭을 확인합니다.')
                self.gripper.request({'command': 'open'})
            deadline = time.monotonic() + 10.
            while self.gripper.snapshot()['busy']:
                self.check_delivery_motion()
                if time.monotonic() >= deadline:
                    raise ValueError('그리퍼 열림 확인 시간 초과')
                time.sleep(.1)
            grip = self.gripper.snapshot()
            if grip.get('result') != 'reached':
                raise ValueError(grip['message'])
            for label, joints, force in stages:
                self.task.update(stage=label, message=f'{label} 경로 계산 중', progress=0.)
                deadline = time.monotonic() + 5.
                while not (a := check()).get('capture_ready'):
                    if time.monotonic() >= deadline:
                        raise ValueError(a.get('capture_reason') or '팔 정지 피드백 확인 실패')
                    time.sleep(.1)
                if max(abs(q - g) for q, g in zip(a['joints_deg'], joints, strict=True)) <= .17:
                    continue
                plan_id = self.plan_return_joints(joints, label, free=True, speed=.5, force=force,
                                                  check=check, keep_gripper_open=True)
                self.task.update(message=f'{label} 이동 중')
                result = self.execute_return_plan(plan_id, check=check, delivery=True)
                if not result.success:
                    raise ValueError(result.message or result.code)
                check()
            self.task.update(success=True, message='배달 팔 동작 완료 · 카메라 +10° 복귀', progress=1.)
        except Exception as exc:
            failure = f"{self.task.get('stage', '배달 준비')} · {exc}"
            self.task.update(success=False, message=failure)
            self.node.get_logger().warning(f"배달 팔 동작 {self.task['id']}: {failure}")
            if self.return_handle:
                self.return_handle.cancel_goal_async()
                self.returning.stop_requested.set()
            if self.gripper.snapshot()['busy']:
                self.gripper.stop()
            self.physical.stop(reason='배달 팔 동작 중단')
            deadline = time.monotonic() + 8.
            while self.returning.active or self.physical.busy() or self.gripper.snapshot()['busy']:
                if time.monotonic() >= deadline:
                    self.stop_all()
                    self.task['message'] += ' · 정지 확인 시간 초과로 전체 정지 요청'
                    break
                time.sleep(.1)
        finally:
            with self.returning.lock, self.lock:
                self.return_handle = None
                self.returning.reserved_plan = None
                self.delivery_state['busy'] = False

    def plan_return_joints(self, goal, label, *, free, speed, force, check, keep_gripper_open=False):
        jobs = self.physical.jobs
        deadline = time.monotonic() + 60.
        while jobs.snapshot().get('state') == 'running':
            check()
            if time.monotonic() >= deadline:
                raise ValueError('이전 경로 계산이 아직 끝나지 않았습니다.')
            time.sleep(.1)
        check()
        job = jobs.start(self.arm.snapshot(), joints=goal, free=free, speed=speed, force=force,
                         keep_gripper_open=keep_gripper_open)
        deadline = time.monotonic() + 120.
        while True:
            check()
            current = jobs.snapshot()
            if current.get('state') != 'running':
                break
            if time.monotonic() >= deadline:
                raise ValueError(f'{label} 경로 계산 시간 초과')
            time.sleep(.1)
        if current.get('state') != 'completed' or current.get('id') != job['id']:
            raise ValueError(current.get('message') or f'{label} 경로 계산 실패')
        return job['id']

    def execute_return_plan(self, plan_id, *, check, delivery=False):
        feedback_done = threading.Event()

        def feedback(message):
            with self.lock:
                if not feedback_done.is_set():
                    self.return_feedback(message)

        with self.returning.lock, self.lock:
            check()
            if not self.return_client.server_is_ready():
                raise ValueError('기본 자세 복귀 기능 연결 대기')
            if delivery:
                self.returning.reserved_plan = plan_id
            goal = ReturnToDefault.Goal(execute=True, operator_confirmed=True, plan_id=plan_id)
            future = self.return_client.send_goal_async(goal, feedback_callback=feedback)
        try:
            try:
                handle = wait(future, 5.)
            except Exception:
                future.add_done_callback(lambda f: f.result().cancel_goal_async() if f.result().accepted else None)
                raise
            self.return_handle = handle
            if not handle.accepted:
                raise ValueError('복귀 요청이 거절됐습니다. 다른 팔 작업을 확인하세요.')
            result = handle.get_result_async()
            if not delivery:
                if self.stopped:
                    handle.cancel_goal_async()
                return wait(result, 240.).result
            # The execution worker monitors the live aperture and the chassis lease.
            deadline = time.monotonic() + 240.
            while not result.done():
                if self.stopped or self.delivery_stop.is_set():
                    raise ValueError('배달 팔 동작이 취소됐습니다.')
                if time.monotonic() >= deadline:
                    raise ValueError('팔 이동 응답 시간 초과')
                time.sleep(.1)
            self.return_handle = None
            with self.returning.lock:
                self.returning.reserved_plan = ''
            return result.result().result
        finally:
            with self.lock:
                feedback_done.set()

    def start_return(self, pose=None, joints=None, speed=1., force=False):
        """pose: None/active profile = the default return; the other profile = plan to that joint pose first.
        joints: an operator-set joint pose (3D joint editor), planned with the same collision-checked planner."""
        if pose is not None and pose not in default_profiles.NAMES: raise ValueError('복귀 자세 종류 오류')
        target = ({'joints': joints, 'label': '지정한 관절 자세' + (' (강제)' if force else ''), 'speed': speed, 'force': force}
                  if joints is not None else None if pose in (None, default_profiles.active()) else pose)
        with self.lock:
            if self.stopped: raise ValueError('전체 정지 잠금을 먼저 해제하세요.')
            if self.task['busy'] or self.returning.active or self.physical.busy() or self.grasp_busy:
                raise ValueError('진행 중인 팔 작업이 있습니다.')
            self.release()
            self.mission.cancel('팔 이동을 위해 미션 종료' if joints is not None else '기본 자세 복귀를 위해 미션 종료')
            self.task = {'busy': True, 'message': '차체 정지를 확인하고 팔 이동을 준비합니다.' if joints is not None else '차체 정지를 확인하고 복귀를 준비합니다.', 'progress': 0.}
        threading.Thread(target=self.return_worker, args=(target,), daemon=True).start()
        return {'ok': True}

    def cancel_navigation_for_return(self):
        # Nav2 is optional for arm preparation. Its absence is not proof of base stop;
        # return_worker still requires fresh stationary base feedback afterwards.
        nav_busy = (self.nav.physical_active() or bool(self.nav.drive.get('active_goal')) or
                    self.nav.handle is not None or
                    self.nav.execution.get('state') in ('requesting', 'running', 'canceling'))
        if self.clients['nav_cancel'].service_is_ready():
            self.call('nav_cancel', CancelGoal.Request())
        elif nav_busy:
            raise ValueError('진행 중인 주행이 있지만 취소 서버가 없습니다. 주행 종료와 차체 정지를 확인하세요.')
        self.nav.cancel()

    def return_worker(self, target=None):
        hold_owner = 'operator-default-hold'; held = False   # True once the hold permission below is ours to renew
        def check():
            if self.stopped: raise ValueError('전체 정지로 취소했습니다.')
            if held and self.physical.busy(): self.physical.heartbeat(hold_owner)
        try:
            self.cancel_navigation_for_return()
            until = time.monotonic()+5.
            while True:
                if self.stopped: raise ValueError('전체 정지로 취소했습니다.')
                base = self.base_state()
                if base['fresh'] and not base['moving'] and not base['other_control']: break
                if time.monotonic() > until: raise ValueError('차체 정지 피드백을 확인할 수 없습니다.')
                time.sleep(.1)
            if not self.arm.snapshot().get('drivers_ready'):
                self.task.update(message='현재 자세를 유지하며 팔을 활성화합니다.')
                with self.lock:
                    if self.stopped: raise ValueError('전체 정지로 취소했습니다.')
                    self.physical.hold_permission(hold_owner, True)
                    self.physical.start_hold(hold_owner); held = True
                deadline = time.monotonic()+20.
                while self.physical.busy():
                    if self.stopped or time.monotonic() > deadline:
                        self.physical.stop(reason='기본 자세 준비 취소')
                    else: self.physical.heartbeat(hold_owner)
                    time.sleep(.1)
                if not self.arm.snapshot().get('drivers_ready'):
                    raise ValueError('팔 활성화 실패: '+self.physical.snapshot().get('message', '상태 확인 필요'))
            with self.lock:
                if self.stopped: raise ValueError('전체 정지로 취소했습니다.')
                if not self.return_client.server_is_ready(): raise ValueError('기본 자세 복귀 기능 연결 대기')
            plan_id = ''      # empty: the action plans the default return itself
            if target is not None:   # the non-default profile or an operator-set pose: same offline planner as the camera look-down
                speed, force = (target.get('speed', 1.), target.get('force', False)) if isinstance(target, dict) else (1., False)
                if isinstance(target, dict): goal_q, label, free = target['joints'], target['label'], True
                else: goal_q, label, free = default_profiles.pose(target)['joints_deg'], default_profiles.LABELS[target], False
                self.task.update(message=f'{label} 경로를 계산합니다 (실제 구동 없음).')
                plan_id = self.plan_return_joints(goal_q, label, free=free, speed=speed, force=force, check=check)
                self.task.update(message=f'{label}(으)로 이동합니다.')
            result = self.execute_return_plan(plan_id, check=check)
            self.task.update(message=result.message or result.code, success=result.success)
        except Exception as exc:
            self.task.update(message=str(exc), success=False)
            if self.return_handle: self.return_handle.cancel_goal_async()
            self.physical.stop(hold_owner, '기본 자세 준비 종료')
        finally:
            self.return_handle = None
            self.task['busy'] = False

    def return_feedback(self, message):
        f = message.feedback
        self.task.update(message=f.message, progress=f.progress, phase=f.phase)

    def detection_edit_guard(self):
        with self.lock:
            if self.owner or self.task['busy'] or self.returning.active or self.physical.busy() or self.grasp_busy or self.mission.snapshot()['active'] or self.nav.physical_active():
                raise ValueError('수동 조종·미션·팔 작업을 종료한 뒤 탐지 설정을 변경하세요.')
            if self.physical.owner and self.physical.deadline>self.physical.clock():raise ValueError('실제 팔 실행 허용을 OFF로 바꾸세요.')
            base=self.base_state()
            if base.get('moving') or base.get('other_control'):raise ValueError('차체 이동 또는 다른 제어 중에는 탐지 설정을 변경할 수 없습니다.')

    def clear_detection_observations(self):
        with self.lock:
            self.detections=[];self.map_objects=[];self.detect_seen=0.;self.map_objects_seen=0.
            self.detection_view.clear()

    def set_detection_input(self,enabled):
        self.call('detect',SetBool.Request(data=enabled))
        with self.lock:
            self.detect_enabled=enabled
            if not enabled:self.detection_view.clear()

    def post(self, sid, path, data):
        action = path.rsplit('/', 1)[-1]
        if action == 'delivery-motion-cancel':
            return self.cancel_delivery_motion(data.get('id'))
        if action == 'delivery-motion':
            return self.start_delivery_motion(data.get('taught_path', False))
        if self.delivery_state['busy'] and action != 'stop':
            raise ValueError('배달 팔 동작 진행 중입니다.')
        if action == 'gpu-cap':
            if self.model_runtime.busy():
                raise ValueError('모델 준비 중에는 GPU 상한을 변경할 수 없습니다.')
            return self.gpu_cap.request(data.get('preset'), sid)
        if action == 'model-runtime-start':
            with self.lock:
                if self.sort_jobs.busy() or self.grasp_busy or self.mission.snapshot()['active']:
                    raise ValueError('분류·파지 또는 미션이 끝난 뒤 모델을 준비하세요.')
                return self.model_runtime.request(sid)
        targets=getattr(self,'detection_targets',None)
        if targets and action in ('manual','manual-connection','default','joint-move','joint-plan','mission-start','mission-resume','device','detect','sort'):
            detection_status = targets.snapshot()
            if detection_status['busy']:
                if action == 'mission-start' and detection_status['phase'] == 'sort_restoring':
                    raise ValueError(targets.SORT_RESTORE_WAIT)
                raise ValueError('탐지 설정을 적용하고 있습니다. 완료 후 조작하세요.')
        if action in ('manual','manual-connection','detect') and self.sort_jobs.busy():
            raise ValueError('분류·수거가 끝난 뒤 조작하세요.')
        if action in ('manual','manual-connection','default','joint-move','mission-start','mission-resume','device') and self.nav.recovery.phase in ('resetting','starting','verifying'):
            raise ValueError('Nav2 자동 복구 중입니다. 완료 후 조작하세요.')
        if action=='manual-connection':
            with self.lock:
                if self.owner or self.mission.snapshot()['active'] or self.task['busy'] or self.returning.active or self.physical.busy() or self.grasp_busy or self.nav.physical_active():
                    raise ValueError('조종·미션·팔 작업을 먼저 종료하세요.')
                base=self.base_state()
                if not base.get('fresh') or base.get('moving') or base.get('other_control'):raise ValueError('최신 차체 정지 확인 후 연결하세요.')
                if data.get('enabled'):
                    if self.stopped:raise ValueError('전체 정지 잠금을 먼저 해제하세요.')
                    if not self.connections.selected['scout']:raise ValueError('Scout CAN 수신 연결을 먼저 켜세요.')
            return self.manual_transport.request(data.get('enabled'))
        if action=='detection-targets':
            with self.lock:
                result=targets.request(data.get('text'))
                if result['busy']:
                    self.detections=[];self.map_objects=[];self.detect_seen=0.;self.map_objects_seen=0.;self.detect_enabled=False
                return result
        if action == 'default-capture':   # measured joints -> default of the active profile (files only)
            with self.lock:
                if self.task['busy'] or self.returning.active or self.physical.busy() or self.grasp_busy or (self.arm_camera is not None and self.arm_camera.busy()):
                    raise ValueError('팔 작업이 끝난 뒤 기본 자세를 저장하세요.')
                a = self.arm.snapshot()
                if not a.get('capture_ready'): raise ValueError('지금 자세를 저장할 수 없습니다: ' + str(a.get('capture_reason', '팔 피드백 확인 필요')))
                pose = default_profiles.save_current(a['joints_deg'])
                with self.arm.lock: self.arm.reference = pose
                return {'ok': True, 'joints_deg': pose['joints_deg'], **default_profiles.snapshot()}
        if action == 'default-profile':
            if type(data.get('camera_up')) is not bool:raise ValueError('기본 자세 설정 형식 오류')
            with self.lock:
                if self.task['busy'] or self.returning.active or self.physical.busy() or self.grasp_busy or (self.arm_camera is not None and self.arm_camera.busy()):
                    raise ValueError('팔 작업이 끝난 뒤 기본 자세 설정을 바꾸세요.')
                pose = default_profiles.set_active('camera_up' if data['camera_up'] else 'base')
                with self.arm.lock:self.arm.reference = pose   # arm_feedback.py reads the file only at start
                return {'ok': True, **default_profiles.snapshot()}
        if action == 'device':
            with self.returning.lock,self.lock,self.physical.lock:
                if self.owner or self.task['busy'] or self.returning.active or self.physical.busy() or self.grasp_busy or self.mission.snapshot()['active']:
                    raise ValueError('수동 조종·미션·팔 작업 종료 후 연결을 변경하세요.')
                if self.physical.owner and self.physical.deadline>self.physical.clock():raise ValueError('실제 팔 실행 허용을 OFF로 바꾸세요.')
                b=self.base_state()
                if b.get('moving') or b.get('other_control'):raise ValueError('차체 이동/다른 제어 확인: 연결 변경 차단')
                return self.connections.change(data.get('device'),data.get('enabled'))
        if action in ('manual','mission-start') and not self.connections.selected['scout']:raise ValueError('Scout CAN 연결 버튼을 먼저 누르세요.')
        if action in ('default','joint-move','joint-plan') and not self.connections.selected['piper']:raise ValueError('PiPER 연결 버튼을 먼저 누르세요.')
        if action == 'object-decision':
            with self.mission.lock:
                if not self.mission.state['active'] or self.mission.state['phase'] not in ('awaiting_decision', 'collecting', 'collection_preview'):
                    raise ValueError('현재 판단 대기 중인 미션이 없습니다.')
                if not self.mission.is_stopped(): raise ValueError('차체 정지 확인이 필요합니다.')
                reason = self.mission_interlock()
                if reason: raise ValueError(reason)
                return self.collection_jobs.resolve(data.get('request_id'), data.get('observation_id'), data.get('category'), data.get('reason'))
        if action == 'sort':
            with self.lock:
                return self.sort_jobs.request(data, source=str(data.get('source') or 'operator'))
        if action == 'sort-stop':
            self.sort_jobs.stop(); return {'ok': True}
        if action == 'camera-pose': return self.sort_jobs.camera_pose(data.get('pose'))
        if action == 'grasp':
            if self.grasp_jobs is None: raise ValueError('파지 기능을 불러오지 못했습니다.')
            if self.mission.snapshot()['active'] and not str(data.get('source', '')).startswith('mission'): raise ValueError('미션 중에는 미션이 파지를 관리합니다.')
            if data.get('mode') == 'execute' and data.get('confirmed') is not True: raise ValueError('실제 파지 실행은 확인(confirmed)이 필요합니다.')
            return self.grasp_jobs.request(data, source=str(data.get('source') or 'operator'))
        if action == 'grasp-stop':
            if self.grasp_jobs: self.grasp_jobs.stop()
            return {'ok': True}
        if action == 'mission-grasp':
            if self.collection_jobs.busy(): raise ValueError('진행 중인 판단·수거를 먼저 종료하세요.')
            mode = data.get('mode')
            if mode not in ('plan', 'execute'): raise ValueError('미션 파지 모드는 plan/execute 중 하나입니다.')
            # [2026-12-09 no plan mode] 'plan' is no longer selectable; any request keeps the mission in execute.
            self.mission_grasp.update(mode='execute', override=data.get('override') is True)
            return {'ok': True, **self.mission_grasp}
        if action == 'gripper':
            if self.gripper is None: raise ValueError('그리퍼 제어 기능을 불러오지 못했습니다.')
            return self.gripper.request(data)
        if action.startswith('calib-'):
            if self.calibration is None: raise ValueError('캘리브레이션 기능을 불러오지 못했습니다.')
            handlers = {'calib-new': self.calibration.new_run, 'calib-poses': self.calibration.set_poses, 'calib-capture': self.calibration.capture,
                        'calib-delete': self.calibration.delete_capture, 'calib-analyze': self.calibration.analyze}
            if action not in handlers: raise ValueError('알 수 없는 캘리브레이션 요청')
            return handlers[action](data)
        if action == 'joint-plan':
            q = self.joint_goal(data)
            with self.lock:
                if self.task['busy'] or self.returning.active or self.physical.busy() or self.grasp_busy:raise ValueError('진행 중인 팔 작업이 있습니다.')
            speed, force = self.joint_options(data)
            job = self.physical.jobs.start(self.arm.snapshot(), joints=q, free=True, speed=speed, force=force)
            return {'ok': True, 'job': job.get('id')}
        if action == 'joint-move':
            speed, force = self.joint_options(data)
            return self.start_return(joints=self.joint_goal(data), speed=speed, force=force)
        if action=='detect' and data.get('enabled') and not self.connections.selected['camera']:raise ValueError('카메라 연결 버튼을 먼저 누르세요.')
        if action == 'stop': return self.stop_all()
        if action == 'reset': return self.reset_stop(sid)
        if action == 'release':
            with self.lock:
                if self.owner == sid: self.release()
            return {'ok': True}
        if action == 'objects-clear':
            self.object_mapping.clear(); return {'ok': True}
        if action == 'mission-cancel': return self.mission.cancel()
        if action == 'mission-forget-retry':
            if getattr(self.mission, 'depth_direct_approach', False):
                self.mission.suppress_depth_retry()
            return {'ok': True}
        if action == 'mission-resume':
            with self.lock: return self.mission.resume()
        if action == 'mission-start':
            if not all(k in data for k in ('x', 'y', 'yaw')): raise ValueError('목표 좌표가 필요합니다.')
            with self.lock:
                if targets and targets.sort_restore_pending():
                    reason = self.mission_interlock()
                    if reason: raise ValueError(reason)
                    if self.arm_camera is not None and self.arm_camera.state() != 'drive':
                        raise ValueError('카메라를 주행 자세로 올린 뒤 시작하세요.')
                    if not self.connections.selected['camera']:
                        raise ValueError('카메라 연결을 확인한 뒤 주행 탐지를 복구하세요.')
                    targets.request_sort_restore(self.detect_enabled)
            if (self.grasp_jobs is not None and getattr(self.mission, 'collection', None) is None
                    and self.connections.selected.get('camera') and self.connections.selected.get('piper')):
                self.grasp_jobs.prewarm()   # GPU set-up while driving, so the grasp at the object is fast
            auto = data.get('auto_switch', True)
            if auto:
                if getattr(self.mission, 'depth_stop', False):
                    if not self.connections.selected['camera']:
                        raise ValueError('Depth 물체 탐지를 시작하려면 카메라를 연결하세요.')
                elif not self.clients['detect'].service_is_ready() or self.detect_enabled is False:
                    raise ValueError('물체 발견 시 전환하려면 탐지를 먼저 켜 주세요.')
            with self.lock:
                result = self.mission.start(data, auto)
                self.object_mapping.clear()   # accumulate objects from this drive only
                return result
        if action == 'detect':
            if type(data.get('enabled')) is not bool: raise ValueError('잘못된 토글 값')
            if not data['enabled'] and self.mission.snapshot()['active']:
                raise ValueError('물체 탐지 미션을 먼저 종료하세요.')
            if data['enabled'] and not self.clients['detect'].service_is_ready():
                with self.lock:return self.detection_targets.request(start=True)
            if not data['enabled'] and not self.clients['detect'].service_is_ready():
                self.detect_enabled=False;return {'ok':True}
            self.set_detection_input(data['enabled'])
            return {'ok': True}
        if action == 'default':
            result = self.start_return(data.get('pose'))
            if self.arm_camera is not None and not self.arm_camera.busy(): self.arm_camera.error = None
            return result
        with self.lock:
            if self.stopped or self.task['busy'] or self.returning.active or self.physical.busy() or self.grasp_busy:
                raise ValueError('정지 잠금 또는 팔 작업 중입니다.')
            if action == 'manual':
                if self.mission.snapshot()['active']: raise ValueError('현재 미션을 먼저 종료하세요.')
                if self.owner and self.owner != sid: raise ValueError('다른 화면에서 조종 중입니다.')
                if not self.snapshot(sid)['manual_ready']: raise ValueError(self.snapshot(sid)['manual_reason'] or '수동 제어 준비 중')
                self.call('manual', SetBool.Request(data=True))
                self.manual_started = time.monotonic()
                self.owner = sid; self.deadline = time.monotonic()+MANUAL_SESSION_TIMEOUT
                self.command_deadline=0.
                self.velocity = (0., 0.); self.sequence = -1
            elif action == 'drive':
                if self.owner != sid or time.monotonic() > self.deadline: raise ValueError('수동 조종을 먼저 켜세요.')
                seq = data.get('sequence')
                if type(seq) is not int:raise ValueError('잘못된 조종 순서')
                if seq<=self.sequence:return {'ok':True,'ignored':'superseded'}
                velocity=manual_velocity(data)
                window=data.get('valid_until')
                if data.get('key','') and (type(window) not in (int,float) or not math.isfinite(window) or not 0<window-time.monotonic()<=MANUAL_INPUT_TIMEOUT):
                    self.sequence=seq;self.velocity=(0.,0.);self.command_deadline=0.;self.publish((0.,0.))
                    return {'ok':True,'ignored':'expired','drive_valid_until':time.monotonic()+MANUAL_INPUT_TIMEOUT}
                self.sequence = seq; self.velocity = velocity
                self.command_deadline=time.monotonic()+MANUAL_INPUT_TIMEOUT
                self.deadline=time.monotonic()+MANUAL_SESSION_TIMEOUT
                self.publish(self.velocity)
            else: raise ValueError('알 수 없는 기능')
        return {'ok': True,'drive_valid_until':time.monotonic()+MANUAL_INPUT_TIMEOUT}
