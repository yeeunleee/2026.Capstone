#!/usr/bin/env python3
import hashlib, json, os, secrets, threading, time, signal, subprocess, shutil, struct, sys
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from http.cookies import SimpleCookie
import base64
import message_filters
import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from scout_msgs.msg import ScoutStatus
from safety import ControlGate
from arm_feedback import ArmMonitor
from operator_api import route_operator_get
from return_default import ReturnDefault
from preview_jobs import PreviewJobs
import capture_tap

ROOT=Path(__file__).resolve().parent
lock=threading.RLock()
sessions={}
codepath=ROOT/'.access-code'
if not codepath.exists():
    fd=os.open(codepath,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,'w') as f: f.write(secrets.token_urlsafe(12))
CODE=codepath.read_text().strip()
devices=None
SETUP_ONLY=os.environ.get('SCOUT_SETUP_ONLY')=='1'
sys.path.insert(0,str(ROOT.parent/'arm_default'))
from web import App as DefaultPoseWeb, dashboard_get, dashboard_post
from physical_return import PhysicalReturn
default_web=DefaultPoseWeb(code=CODE)
preview_jobs=PreviewJobs(ROOT.parent/"arm_default")
gate=ControlGate()
arm=ArmMonitor(os.environ.get("PIPER_CAN_INTERFACE","can4"))
state={'robot':None,'odom':None}
seen={}
images={}
pair_meta={}
frames={'color':0,'depth':0}
started=time.monotonic()
other_publishers=[]
wheel_feedback=None
publish_until=0.
def nav_goal_active():
    view=globals().get('nav_view')
    return bool(view and (view.physical_active() or (time.monotonic()-view.drive_seen<1 and view.drive.get('manual_active'))))

def base_stopped():
    b=physical_base_state()
    return bool(b['fresh'] and not b['moving'] and not b['other_control'])
mount=json.loads((ROOT/'planning/mount.json').read_text())
returning=ReturnDefault(arm,base_stopped,mounting_mode=mount['mode'])

def physical_base_state():
    from base_feedback import select_feedback
    receiver=globals().get('scout_feedback')
    # Do not depend on an executor round-trip for safety feedback from this receiver.
    passive=receiver.snapshot() if receiver is not None and devices and devices.selected['scout'] else None
    with lock:
        now=time.monotonic()
        wheel=None
        if wheel_feedback is not None:
            stamp, received, linear, angular=wheel_feedback
            capture_age=time.time()-stamp
            if capture_age >= 0.:
                wheel={'age_s':max(capture_age, now-received),'linear_velocity':linear,'angular_velocity':angular}
        b=select_feedback(state['robot'],seen.get('robot',0),now,passive,wheel)
        control={'manual_owner':bool(gate.owner),'other_publishers':list(other_publishers),
                 'legacy_arm_return':returning.busy(),'navigation_active':nav_goal_active()}
        b['other_control']=any(control.values())
        b['control']=control
        if passive is not None:b['can_frame_age_s']=passive['frame_age_s']
        return b

physical=PhysicalReturn(ROOT.parent/'arm_default',arm,preview_jobs,physical_base_state)

class Bridge:
    def __init__(self):
        self.node=rclpy.create_node('scout_control_center')
        self.pub=self.node.create_publisher(Twist,'/cmd_vel',10)
        self.subs=[self.node.create_subscription(ScoutStatus,'/scout_status',self.status,10),
                   self.node.create_subscription(Odometry,'/odom',self.odom,10),
                   self.node.create_subscription(Odometry,'/navigation/wheel_odom',self.wheel_odom,qos_profile_sensor_data)]
        self.rgb_sub=message_filters.Subscriber(self.node,Image,'/camera/camera/color/image_raw',qos_profile=qos_profile_sensor_data)
        self.depth_sub=message_filters.Subscriber(self.node,Image,'/camera/camera/aligned_depth_to_color/image_raw',qos_profile=qos_profile_sensor_data)
        self.sync=message_filters.TimeSynchronizer([self.rgb_sub,self.depth_sub],10)
        self.sync.registerCallback(self.image_pair)
        self.node.create_timer(.05,self.tick)
        self.node.create_timer(1,self.graph)
        returning.bind(self.node)
        from sensor_msgs.msg import JointState
        self.joint_pub=self.node.create_publisher(JointState,'/joint_states',10)
        self.node.create_timer(.1,self.arm_joints)
    def arm_joints(self):
        from sensor_msgs.msg import JointState
        a=arm.snapshot()
        if a['connected']:
            m=JointState();m.header.stamp=self.node.get_clock().now().to_msg()
            m.name=[f'joint{i}' for i in range(1,7)];m.position=np.radians(a['joints_deg']).tolist();self.joint_pub.publish(m)
    def status(self,m):
        if devices is None or not devices.selected['scout']:return
        with lock:
            state['robot']={k:getattr(m,k) for k in ['battery_voltage','error_code','vehicle_state','control_mode','linear_velocity','angular_velocity']}
            state['robot']['motors']=[{'rpm':a.rpm,'current':a.current,'temperature':a.motor_temperature} for a in m.actuator_states]
            seen['robot']=time.monotonic()
    def odom(self,m):
        with lock:
            state['odom']={'x':m.pose.pose.position.x,'y':m.pose.pose.position.y,'linear':m.twist.twist.linear.x,'angular':m.twist.twist.angular.z}
    def wheel_odom(self,msg):
        global wheel_feedback
        if msg.header.frame_id!='wheel_odom' or msg.child_frame_id!='base_link':return
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        with lock:
            if wheel_feedback is None or stamp>wheel_feedback[0]:
                wheel_feedback=(stamp,time.monotonic(),msg.twist.twist.linear.x,msg.twist.twist.angular.z)
    def image_pair(self,rgb,depth):
        if devices is None or not devices.selected['camera']:return
        now=time.monotonic()
        with lock:
            if now-seen.get('color',0)<.1:return
        try:
            if rgb.header.frame_id!=depth.header.frame_id or (rgb.width,rgb.height)!=(depth.width,depth.height):
                raise ValueError('RGB/depth frame or resolution mismatch')
            raw=np.frombuffer(rgb.data,dtype=np.uint8).reshape(rgb.height,rgb.step)
            color=raw[:,:rgb.width*3].reshape(rgb.height,rgb.width,3)
            if rgb.encoding=='rgb8':color=cv2.cvtColor(color,cv2.COLOR_RGB2BGR)
            elif rgb.encoding!='bgr8':return
            dt=np.dtype('>u2' if depth.is_bigendian else '<u2')
            d=np.frombuffer(depth.data,dtype=dt).reshape(depth.height,depth.step//2)[:,:depth.width]
            scale=np.clip(d.astype(np.float32)/5000*255,0,255).astype(np.uint8)
            colored=cv2.applyColorMap(255-scale,cv2.COLORMAP_TURBO)
            colored[d==0]=0
            overlay=cv2.addWeighted(color,.6,colored,.4,0)
            overlay[d==0]=color[d==0]
            encoded={}
            for key,img in [('color',color),('depth',colored),('overlay',overlay)]:
                ok,j=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,80])
                if not ok:return
                encoded[key]=j.tobytes()
            stamp=rgb.header.stamp
            if capture_tap.listener is not None:   # calibration capture waiting for one raw frame
                try:capture_tap.listener(color,d,rgb.header)
                except Exception as exc:self.node.get_logger().warning('capture tap: '+str(exc))
            with lock:
                if devices is None or not devices.selected['camera']:return
                images.update(encoded)
                for key in ('color','depth'):seen[key]=now;frames[key]+=1
                pair_meta.update({'sequence':frames['color'],'stamp':f'{stamp.sec}.{stamp.nanosec:09d}',
                    'frame_id':rgb.header.frame_id,'width':rgb.width,'height':rgb.height,
                    'valid_depth_percent':round(float(np.count_nonzero(d))/d.size*100,1),'sync':'exact'})
        except Exception as e:self.node.get_logger().warning(str(e))
    def graph(self):
        returning.refresh()
        global other_publishers
        peers=self.node.get_publishers_info_by_topic('/cmd_vel')
        with lock:other_publishers=[p.node_name for p in peers if p.node_name!=self.node.get_name()]
    def tick(self):
        global publish_until
        with lock:
            was=gate.owner is not None
            v,w=gate.tick(healthy())
            if was and not gate.owner:publish_until=time.monotonic()+.6
            if gate.owner or time.monotonic()<publish_until or (returning.mounting_mode=='mobile' and returning.busy()):
                m=Twist();m.linear.x=float(v);m.angular.z=float(w);self.pub.publish(m)

class ImageBridge:
    """Passive camera and chassis subscriptions; no motion publisher."""
    def __init__(self):
        self.node=rclpy.create_node('scout_dashboard_images')
        self.rgb_sub=message_filters.Subscriber(self.node,Image,'/camera/camera/color/image_raw',qos_profile=qos_profile_sensor_data)
        self.depth_sub=message_filters.Subscriber(self.node,Image,'/camera/camera/aligned_depth_to_color/image_raw',qos_profile=qos_profile_sensor_data)
        self.sync=message_filters.TimeSynchronizer([self.rgb_sub,self.depth_sub],10)
        self.sync.registerCallback(self.image_pair)
        self.status_sub=self.node.create_subscription(ScoutStatus,'/scout_status',self.status,10)
        self.passive_status_sub=self.node.create_subscription(ScoutStatus,'/navigation/scout_status_passive',self.passive_status,10)
        self.node.create_timer(.5,self.graph)
    def passive_status(self,msg):
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
        age=self.node.get_clock().now().nanoseconds/1e9-stamp
        if not 0<=age<.25 or not scout_feedback.snapshot()['fresh']:return
        self.status(msg)
        with lock:
            if devices and devices.selected['scout'] and state['robot'] is not None:
                state['robot']['motors']=[]  # Not measured by this minimal receiver.
                state['robot']['source']='passive_can_v2'
    image_pair=Bridge.image_pair
    status=Bridge.status
    def graph(self):
        global other_publishers
        peers=self.node.get_publishers_info_by_topic('/cmd_vel')
        with lock:other_publishers=[p.node_name for p in peers]

# Only normal chassis state with no reported faults permits browser control.
def healthy():
    r=state['robot']
    return bool(r and time.monotonic()-seen.get('robot',0)<1 and r['error_code']==0 and r['vehicle_state']==0 and r['control_mode']==1 and not other_publishers and not (returning.mounting_mode=='mobile' and returning.busy()))

def snapshot():
    now=time.monotonic()
    with lock:
        age=lambda k:round(now-seen[k],2) if k in seen else None
        return {**state,'base_feedback':physical_base_state(),'setup_only':SETUP_ONLY,'arm':arm.snapshot(),'return_default':returning.snapshot(),'age':{k:age(k) for k in ['robot','color','depth']},'frames':dict(frames),
                'control':{'armed':bool(gate.owner),'reason':gate.reason,'healthy':healthy(),'other_publishers':list(other_publishers),'linear_limit':.2,'angular_limit':.4},
                'system':{'hostname':os.uname().nodename,'uptime':round(now-started),'load':os.getloadavg()[0],'disk_free_gb':round(shutil.disk_usage(ROOT).free/1e9,1)}}

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def reply(self,status,data,ctype='application/json',headers=None):
        body=json.dumps(data,ensure_ascii=False).encode() if ctype=='application/json' else data
        self.send_response(status);self.send_header('Content-Type',ctype);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('X-Frame-Options','DENY')
        for k,v in (headers or {}).items():self.send_header(k,v)
        self.end_headers()
        try:self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError):pass
    def session(self):
        try:
            c=SimpleCookie(self.headers.get('Cookie',''));sid=c['session'].value
            with lock:
                if sessions.get(sid,0)>time.monotonic():return sid
        except (KeyError,ValueError):pass
        return None
    def do_GET(self):
        path=self.path.split('?')[0]
        if route_operator_get(operator_controller, self, path): return
        if nav_view.route(self,path):return
        if slam_view.route(self,path):return
        if path=='/default' or path.startswith('/default/'):
            dashboard_get(self,default_web,path);return
        if path in ('/','/app.js','/arm.js','/style.css'):
            name={'/':'index.html','/app.js':'app.js','/arm.js':'arm.js','/style.css':'style.css'}[path]
            self.reply(200,(ROOT/'static'/name).read_bytes(),{'/':'text/html; charset=utf-8','/app.js':'text/javascript','/arm.js':'text/javascript','/style.css':'text/css'}[path]);return
        assembly_static={'/collision-view.js':('collision-view.js','text/javascript'),'/collision-math.js':('collision-math.js','text/javascript'),'/assembly.js':('assembly.js','text/javascript'),'/assembly.css':('assembly.css','text/css'),'/three.module.js':('three.module.js','text/javascript')}
        if path in assembly_static:
            name,kind=assembly_static[path]
            self.reply(200,(ROOT.parent/'arm_default/assembly'/name).read_bytes(),kind);return
        if not self.session():self.reply(401,{'error':'접속 코드가 필요합니다.'});return
        if path=='/api/scout-model':
            self.reply(200,json.loads((ROOT.parent/'arm_default/assembly/scout-mini/scout-model.json').read_text()));return
        if path=='/scout-mesh.bin':
            self.reply(200,(ROOT.parent/'arm_default/assembly/scout-mini/scout-mesh.bin').read_bytes(),'application/octet-stream');return
        if path=='/api/assembly-collision':
            collision_root=ROOT.parent/'arm_default'
            try:
                data=json.loads((collision_root/'assembly/collision-model.json').read_text())
                for relative,digest in data['source_hashes'].items():
                    source=(collision_root/relative).resolve()
                    # 2026-12-03: the 11/25 urdf_old model lists sources under grasp_pipeline/models (absolute paths); allow that root too, hash check unchanged.
                    roots=(collision_root.resolve(),(ROOT.parent.parent/'grasp_pipeline/models').resolve())
                    if not any(source.is_relative_to(r) for r in roots) or hashlib.sha256(source.read_bytes()).hexdigest()!=digest:
                        self.reply(409,{'error':'충돌 형상 원본 변경 · 표시 데이터 재생성 필요'});return
            except (OSError,ValueError,KeyError):
                self.reply(503,{'error':'충돌 형상 데이터 확인 불가'});return
            self.reply(200,data);return
        if path=='/api/assembly':
            self.reply(200,json.loads((ROOT.parent/'arm_default/assembly/scene.json').read_text()));return
        if path=='/assembly-mesh.bin':
            self.reply(200,(ROOT.parent/'arm_default/assembly/meshes.bin').read_bytes(),'application/octet-stream');return
        if path=='/api/physical-return':self.reply(200,physical.snapshot(self.session()));return
        if path=='/api/assembly-preview':self.reply(200,preview_jobs.snapshot());return
        if path=='/api/state':self.reply(200,snapshot());return
        if path=='/api/frames':
            with lock:
                payload={'meta':dict(pair_meta),'images':{k:base64.b64encode(v).decode() for k,v in images.items()}}
            if not payload['meta']:self.reply(503,{'error':'동기 프레임 대기 중'});return
            self.reply(200,payload);return
        if path in ('/frame/color','/frame/depth'):
            k=path.rsplit('/',1)[1]
            with lock:data=images.get(k)
            self.reply(200,data,'image/jpeg') if data else self.reply(503,{'error':'영상 대기 중'});return
        self.reply(404,{'error':'Not found'})
    def do_POST(self):
        global publish_until
        # JSON-only requests + same-origin check prevent cross-site form controls.
        if self.headers.get('Origin') and self.headers['Origin']!='http://'+self.headers.get('Host',''):
            self.reply(403,{'error':'Origin mismatch'});return
        if self.headers.get('Content-Type','').split(';')[0]!='application/json':self.reply(415,{});return
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=2048:raise ValueError('Invalid request size')
            d=json.loads(self.rfile.read(length))
            if not isinstance(d,dict):raise ValueError('Invalid payload')
            if self.path=='/api/login':
                if not secrets.compare_digest(str(d.get('code','')),CODE):
                    time.sleep(.3);self.reply(403,{'error':'접속 코드가 다릅니다.'});return
                sid=secrets.token_urlsafe(24)
                with lock:sessions[sid]=time.monotonic()+43200
                self.reply(200,{'ok':True},headers={'Set-Cookie':f'session={sid}; HttpOnly; SameSite=Strict; Path=/; Max-Age=43200'});return
            sid=self.session()
            if not sid:self.reply(401,{'error':'로그인 필요'});return
            if self.path.startswith('/api/operator/'):
                self.reply(200,operator_controller.post(sid,self.path,d));return
            if operator_controller.stopped and self.path not in ('/api/stop','/api/physical-return/stop'):
                raise ValueError('통합 화면의 전체 정지 잠금을 먼저 해제하세요.')
            if operator_controller.mission.snapshot()['active'] and self.path not in ('/api/stop','/api/physical-return/stop'):
                raise ValueError('통합 화면의 미션을 먼저 종료하세요.')
            if operator_controller.owner and self.path not in ('/api/stop','/api/physical-return/stop'):
                raise ValueError('수동 조종을 먼저 꺼 주세요.')
            if self.path=='/api/stop':
                self.reply(200,operator_controller.stop_all());return
            with return_action.lock:
                return_action.guard_web(self.path)
                return self.authorized_post(sid,d)
        except (ValueError,TypeError,json.JSONDecodeError) as e:self.reply(400,{'error':str(e)})

    def authorized_post(self,sid,d):
        try:
            if self.path == '/api/nav2/execute' and operator_controller.sort_jobs.busy():
                raise ValueError('분류·수거가 끝난 뒤 주행하세요.')
            if nav_view.post(self,self.path,d):return
            if self.path=='/api/slam/new' and nav_view.manager.snapshot().get('state') in ('active','activating'):
                raise ValueError('Nav2 파이프라인을 먼저 중단하세요.')
            if slam_view.post(self,self.path,d):return
            if self.path.startswith('/api/physical-return/'):
                action=self.path.rsplit('/',1)[1]
                if action=='hold-permission':result=physical.hold_permission(sid,d.get('confirmed') is True)
                elif action=='hold-start':result=physical.start_hold(sid)
                elif action=='permission':
                    if type(d.get('enabled')) is not bool:raise ValueError('실행 토글 형식 오류')
                    result=physical.arm_permission(sid,d['enabled'],d.get('confirmed') is True,d.get('allow_initial_overlap') is True,d.get('plan_id'))
                elif action=='heartbeat':result=physical.heartbeat(sid)
                elif action=='start':result=physical.start(sid,d.get('plan_id'))
                elif action=='stop':result=physical.stop(sid)
                else:self.reply(404,{});return
                self.reply(200,result);return
            if self.path=='/api/stop':
                nav_view.cancel()
                physical.stop(sid,'전체 정지 버튼')
                if SETUP_ONLY:self.reply(200,{'ok':True});return
            if self.path.startswith('/default/'):
                if physical.busy():raise ValueError('실제 복귀 중에는 설정을 변경할 수 없습니다.')
                dashboard_post(self,default_web,self.path,d);return
            if self.path=='/api/assembly-preview':
                if physical.busy():raise ValueError('실제 복귀 중에는 재계산할 수 없습니다.')
                if physical.owner is not None and physical.deadline>physical.clock():raise ValueError('실행 허용을 OFF로 바꾼 뒤 새 경로를 계산하세요.')
                self.reply(200,preview_jobs.start(arm.snapshot(),d.get('target_tcp_m')));return
            if SETUP_ONLY:
                self.reply(403,{'error':'설정 전용 모드입니다. 이동 명령은 비활성화되어 있습니다. 카메라 영상은 수신만 합니다.'});return
            if physical.busy() and self.path!='/api/stop':raise ValueError('실제 복귀 중에는 다른 조작을 할 수 없습니다.')
            if self.path.startswith('/api/return/'):
                action=self.path.rsplit('/',1)[1]
                if action=='preview':result=returning.preview(sid)
                elif action=='execute':returning.execute(sid,d.get('plan_id'));result={'ok':True}
                elif action=='heartbeat':returning.heartbeat(sid);result={'ok':True}
                elif action=='cancel':returning.cancel();result={'ok':True}
                else:self.reply(404,{});return
                self.reply(200,result);return
            with lock:
                if self.path=='/api/arm/default':
                    if returning.busy():raise ValueError('복귀 진행 중에는 default를 변경할 수 없습니다.')
                    arm.capture()
                elif self.path=='/api/arm':gate.arm(sid,healthy())
                elif self.path=='/api/drive':
                    if not healthy():gate.stop('로봇 상태 이상');publish_until=time.monotonic()+.6;raise ValueError('조종 조건 미충족')
                    gate.command(sid,d.get('linear'),d.get('angular'))
                elif self.path=='/api/stop':
                    returning.cancel('전체 정지');gate.stop('사용자 정지');publish_until=time.monotonic()+.6
                else:self.reply(404,{});return
            self.reply(200,{'ok':True})
        except (ValueError,TypeError,json.JSONDecodeError) as e:self.reply(400,{'error':str(e)})

if __name__=='__main__':
    # ArmMonitor is a raw SocketCAN receiver with no transmit API.
    threading.Thread(target=arm.run,daemon=True).start()
    rclpy.init();bridge=ImageBridge() if SETUP_ONLY else Bridge()
    from slam_view import SlamView
    slam_view = SlamView(bridge.node)
    from nav_view import NavView
    nav_view = NavView(bridge.node)
    from return_action import ReturnAction
    from cooperative_executor import CooperativeExecutor as MultiThreadedExecutor
    return_action=ReturnAction(bridge.node,arm,preview_jobs,physical)
    from device_connections import DeviceConnections
    def clear_device(role):
        global wheel_feedback
        with lock:
            if role=='camera':
                images.clear()
                for key in ('color','depth'):seen.pop(key,None)
            elif role=='scout':state['robot']=None;seen.pop('robot',None);wheel_feedback=None
    devices=DeviceConnections(arm,clear_device)
    from operator_controller import OperatorController
    operator_controller=OperatorController(bridge.node,nav_view,arm,physical,return_action,physical_base_state,lambda:time.monotonic()-seen.get('color',0))
    from scout_feedback import ScoutFeedback
    scout_feedback=ScoutFeedback(bridge.node,lambda:devices.selected['scout'])
    devices.scout_feedback=scout_feedback
    threading.Thread(target=scout_feedback.run,daemon=True).start()
    operator_controller.connections=devices
    from shared_localization import SharedLocalization
    def localization_control_guard():
        with operator_controller.lock:
            if (operator_controller.owner or operator_controller.task['busy'] or return_action.active or physical.busy()
                    or operator_controller.grasp_busy or operator_controller.mission.snapshot()['active']):
                raise ValueError('주행 미션·수동 조종·팔 작업 종료 후 위치추정 연결을 변경하세요.')
    slam_view.shared_localization=SharedLocalization(nav_view,localization_control_guard)
    slam_view.object_mapping=operator_controller.object_mapping

    executor=MultiThreadedExecutor(num_threads=4);executor.add_node(bridge.node)
    ros_thread=threading.Thread(target=executor.spin,daemon=True)
    ros_thread.start()
    server=ThreadingHTTPServer(('0.0.0.0',8080),Handler)
    def shutdown(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    if not SETUP_ONLY:
        try:
            operator_controller.model_runtime.request('dashboard-startup')
        except ValueError as exc:
            bridge.node.get_logger().error('모델 자동 준비 실패: ' + str(exc))
    print('Control center listening on :8080',flush=True)
    try:server.serve_forever()
    finally:
        if hasattr(operator_controller,'depth_input'):operator_controller.depth_input.close()
        scout_feedback.stop.set()
        operator_controller.release()
        return_action.stop_requested.set()
        physical.shutdown()
        if not SETUP_ONLY:
            returning.cancel('서버 종료')
            with lock:gate.stop('서버 종료')
            m=Twist()
            for _ in range(5):bridge.pub.publish(m);time.sleep(.05)
        rclpy.shutdown()
        ros_thread.join(timeout=3)
        bridge.node.destroy_node()
        server.server_close()
