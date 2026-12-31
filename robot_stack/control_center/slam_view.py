"""Authenticated read-only SLAM dashboard. No ROS publishers or robot commands."""
import json, math, threading, time
from pathlib import Path
import cv2
import numpy as np
from nav_msgs.msg import OccupancyGrid, Odometry
from rtabmap_msgs.msg import Info
from std_msgs.msg import String
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

ROOT = Path(__file__).resolve().parent

def yaw(q):
    return math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))

class SlamView:
    def __init__(self, node):
        self.node=node
        self.shared_localization=None
        self.object_mapping=None
        from map_control import MapControl
        self.control=MapControl(ROOT.parent/'slam_stack')
        from appearance_sessions import AppearanceSessions
        self.appearance=AppearanceSessions(self.control)
        self.session_key=None
        self.localized=False
        self.lock=threading.RLock()
        self.guard=None; self.guard_seen=None
        self.map_meta=None; self.map_png=None; self.map_seq=0
        self.odom=None; self.odom_seen=None
        self.hybrid=None;self.hybrid_seen=None;self.wheel_status=None;self.wheel_seen=None
        self.buffer=Buffer(); self.listener=TransformListener(self.buffer,node)
        map_qos=QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.subs=[node.create_subscription(OccupancyGrid,'/map',self.on_map,map_qos),
                   node.create_subscription(String,'/navigation/input_status',self.on_guard,10),
                   node.create_subscription(Odometry,'/navigation/visual_odom',self.on_odom,qos_profile_sensor_data),
                   node.create_subscription(Odometry,'/odom',self.on_odom,qos_profile_sensor_data),
                   node.create_subscription(String,'/navigation/hybrid_status',self.on_hybrid,10),
                   node.create_subscription(String,'/navigation/wheel_odom_status',self.on_wheel,10),
                   node.create_subscription(Info,'/navigation/info',self.on_info,10)]

    def on_hybrid(self,msg):
        try:data=json.loads(msg.data)
        except (ValueError,TypeError):return
        if not isinstance(data,dict):return
        with self.lock:self.hybrid=data;self.hybrid_seen=time.monotonic()

    def on_wheel(self,msg):
        try:data=json.loads(msg.data)
        except (ValueError,TypeError):return
        if not isinstance(data,dict):return
        with self.lock:self.wheel_status=data;self.wheel_seen=time.monotonic()

    def on_info(self,msg):
        if msg.loop_closure_id>0 or msg.proximity_detection_id>0:
            with self.lock:self.localized=True

    def on_guard(self,msg):
        try:
            data=json.loads(msg.data)
            if not isinstance(data,dict):return
        except (ValueError,TypeError):return
        with self.lock:self.guard=data; self.guard_seen=time.monotonic()

    def on_odom(self,msg):
        p=msg.pose.pose
        with self.lock:
            self.odom={'x':p.position.x,'y':p.position.y,'yaw':yaw(p.orientation),'frame':msg.header.frame_id}
            self.odom_seen=time.monotonic()

    def on_map(self,msg):
        w,h=msg.info.width,msg.info.height
        if not w or not h or w*h>16_000_000 or len(msg.data)!=w*h or msg.info.resolution<=0:return
        grid=np.asarray(msg.data,dtype=np.int16).reshape(h,w)
        pixels=np.full((h,w,3),[55,47,37],dtype=np.uint8)
        known=grid>=0
        shade=np.clip(244-grid*2.18,26,244).astype(np.uint8)
        pixels[known]=np.repeat(shade[:,:,None],3,axis=2)[known]
        ok,png=cv2.imencode('.png',pixels[::-1])
        if not ok:return
        p=msg.info.origin
        with self.lock:
            self.map_seq+=1;self.map_png=png.tobytes()
            self.map_meta={'version':self.map_seq,'width':w,'height':h,'resolution':msg.info.resolution,
                'frame':msg.header.frame_id,'origin':{'x':p.position.x,'y':p.position.y,'yaw':yaw(p.orientation)},
                'received_at':time.monotonic(),'known_percent':round(float(known.mean())*100,1)}

    def snapshot(self):
        control=self.control.snapshot()
        control['appearance']=self.appearance.snapshot()
        if self.shared_localization:
            shared=self.shared_localization.view(control)
            if shared is not None:
                shared['object_memory']=self.object_mapping.snapshot() if self.object_mapping else None
                return shared
        active=control['active']
        key=(active['map_id'],active['pid']) if active else None
        if key!=self.session_key:
            with self.lock:
                self.session_key=key;self.localized=False;self.guard=None;self.guard_seen=None;self.odom=None;self.odom_seen=None;self.hybrid=None;self.hybrid_seen=None;self.wheel_status=None;self.wheel_seen=None
                if key is not None:self.map_meta=None;self.map_png=None;self.buffer.clear()
        now=time.monotonic();pose=None
        try:
            t=self.buffer.lookup_transform('map','base_link',Time())
            age=(self.node.get_clock().now().nanoseconds-(t.header.stamp.sec*10**9+t.header.stamp.nanosec))/1e9
            p=t.transform.translation
            pose={'x':p.x,'y':p.y,'yaw':yaw(t.transform.rotation),'frame':'map','age_s':max(0.,age),'fresh':-.5<=age<1.0}
        except Exception:pass
        with self.lock:
            guard_age=None if self.guard_seen is None else now-self.guard_seen
            guard_fresh=guard_age is not None and guard_age<3.5
            meta=None if self.map_meta is None else {k:v for k,v in self.map_meta.items() if k!='received_at'}
            if meta:meta['age_s']=now-self.map_meta['received_at']
            reason='SLAM 입력 상태가 없습니다. SLAM 프로세스 실행 또는 연결을 확인하세요.'
            if self.guard is not None:
                reason=self.guard.get('reason','상태 확인 중') if guard_fresh else 'SLAM 상태 수신이 끊겼습니다. 마지막 상태를 현재 상태로 사용하지 않습니다.'
                if guard_fresh and (self.guard.get('camera_age_s') is None or self.guard['camera_age_s']>1):
                    reason='RGB-D 동기 입력이 없습니다. 카메라 연결·스트림을 확인하세요. '+str(self.guard.get('reason',''))
            pose_valid=bool(active and not control['busy'] and pose and pose['fresh'] and guard_fresh and self.guard.get('allowed',False) and self.guard.get('camera_age_s') is not None and self.guard['camera_age_s']<1)
            tracking={'mode':control.get('odometry'),'state':'waiting','reason':'위치 추정 대기'}
            odom_fresh=self.odom_seen is not None and now-self.odom_seen<.35
            if active and control.get('odometry')=='hybrid':
                elapsed=None if self.hybrid_seen is None else now-self.hybrid_seen
                tracking={**(self.hybrid or {}),'mode':'hybrid','status_age_s':elapsed}
                fresh=elapsed is not None and elapsed<1.0
                wa=tracking.get('wheel_age_s')
                wheel_valid=fresh and tracking.get('wheel_valid',False) and wa is not None and wa+elapsed<.35
                if not wheel_valid:tracking.update(state='unavailable',reason=tracking.get('fault') or '바퀴·혼합 추정 상태 수신 대기')
                elif tracking.get('visual_age_s') is not None:
                    tracking['visual_age_s']+=elapsed
                    if tracking['visual_age_s']>=.8:tracking['state']='wheel_only'
                pose_valid=bool(not control['busy'] and pose and pose['fresh'] and wheel_valid and odom_fresh)
            elif active and control.get('odometry')=='wheel':
                elapsed=None if self.wheel_seen is None else now-self.wheel_seen
                w=self.wheel_status or {};wa=w.get('age_s')
                valid=elapsed is not None and elapsed<2 and w.get('valid',False) and wa is not None and wa+elapsed<1.3 and odom_fresh
                tracking={'mode':'wheel','state':'wheel_only' if valid else 'unavailable','reason':w.get('fault') or '바퀴 오도메트리 사용 중 · 영상 이동 보정 없음'}
                pose_valid=bool(not control['busy'] and pose and pose['fresh'] and valid)
            elif active:tracking={'mode':'visual','state':'visual_only','reason':'기존 영상 오도메트리 사용 중'}
            if control['mode']=='localization' and not self.localized:pose_valid=False
            if not active:reason='지도 작업 대기 · 새 지도 만들기 또는 저장된 지도로 위치 추정을 시작하세요.'
            return {'object_memory':self.object_mapping.snapshot() if self.object_mapping else None,'read_only':True,'control':control,'localization_confirmed':self.localized,'reason':reason,'guard':self.guard,'guard_age_s':guard_age,'guard_fresh':guard_fresh,
                'map':meta,'pose':pose,'pose_valid':pose_valid,'odom':self.odom,
                'odom_age_s':None if self.odom_seen is None else now-self.odom_seen,'tracking':tracking}

    def post(self,handler,path,data):
        actions={'/api/slam/new':'new','/api/slam/stop':'stop','/api/slam/localize':'localize'}
        if path.startswith('/api/slam/appearance/'):
            if not handler.session():handler.reply(401,{'error':'로그인 필요'});return True
            handler.reply(200,self.appearance.request(path.rsplit('/',1)[1],data));return True
        if path not in actions:return False
        if not handler.session():handler.reply(401,{'error':'로그인 필요'});return True
        action=actions[path];control=self.control.snapshot()
        shared=self.shared_localization.view(control) if self.shared_localization else None
        if self.shared_localization and (action=='localize' or (action=='stop' and shared)):
            self.shared_localization.request(action,data,control)
            handler.reply(202,self.snapshot()['control']);return True
        if action=='new' and shared:raise ValueError('Operator와 공유 중인 위치추정을 먼저 중단한 뒤 새 지도를 만드세요.')
        handler.reply(202,self.control.request(action,data));return True

    def route(self,handler,path):
        assets={'/slam/':('slam.html','text/html; charset=utf-8'),'/slam/slam.js':('slam.js','text/javascript'),'/slam/slam.css':('slam.css','text/css')}
        if path=='/slam':handler.reply(302,b'','text/plain',{'Location':'/slam/'});return True
        if path in assets:
            name,typ=assets[path];handler.reply(200,(ROOT/'static'/name).read_bytes(),typ);return True
        if path not in ('/api/slam/state','/api/slam/map'):return False
        if not handler.session():handler.reply(401,{'error':'로그인 필요'});return True
        if path=='/api/slam/state':handler.reply(200,self.snapshot());return True
        if self.shared_localization and self.shared_localization.view(self.control.snapshot()) is not None:
            with self.shared_localization.nav.lock:data=self.shared_localization.nav.png
        else:
            with self.lock:data=self.map_png
        if data:handler.reply(200,data,'image/png')
        else:handler.reply(503,{'error':'아직 수신한 지도가 없습니다.'})
        return True
