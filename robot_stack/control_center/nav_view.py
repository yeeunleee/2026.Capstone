"""Authenticated diagnostic adapter for standard Nav2 ROS actions. No velocity publisher; a headless gate owns physical output."""
import json,math,sys,threading,time,uuid
from pathlib import Path
import cv2
import numpy as np
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy,qos_profile_sensor_data
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.time import Time
from lifecycle_msgs.srv import GetState
from nav2_msgs.srv import ManageLifecycleNodes
from rcl_interfaces.msg import Log
from nav_recovery import Recovery
from point_speed import PointSpeed, multiplier as speed_multiplier
from nav2_msgs.action import ComputePathToPose,NavigateToPose,Spin,DriveOnHeading
from geometry_msgs.msg import Point32,PolygonStamped
from nav_msgs.msg import OccupancyGrid,Odometry,Path as RosPath
from rtabmap_msgs.msg import Info
from nav_diagnostics import explain,execution_error
from execution_log import query as query_execution_log,cause as execution_log_cause,format_result as format_execution_log
from collision_overlay import overlay as make_collision_overlay
from plan_diagnostic import describe as describe_plan_diagnostic
from std_msgs.msg import String
import incident_store
from std_srvs.srv import Trigger
from nav2_msgs.srv import ClearEntireCostmap
from tf2_ros import Buffer,TransformListener

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'localization_runtime'))
import base64,re

ODOM_SPIN_MAX_RAD = math.radians(20.)


def costmap_rgba(cost,static_lethal):
    """nav_msgs costmap values (-1 unknown, 0 free, 1-98 inflation, 99 inscribed, 100 lethal) -> RGBA for the NAV2 VIEW.
    static_lethal: same shape, True where the static map (/map_nav) itself is a wall; other lethal cells are live obstacles."""
    c=cost.astype(np.int16);img=np.zeros(c.shape+(4,),np.uint8);img[...,3]=255
    img[c<0]=(64,72,76,255);img[c==0]=(23,37,42,255)
    infl=(c>0)&(c<99);t=(c[infl]/98.).astype(np.float32)[:,None]
    img[infl,:3]=(np.array([23,37,42])*(1-t)+np.array([214,160,60])*t).astype(np.uint8)
    img[c==99]=(232,120,43,255)
    lethal=c>=100;img[lethal&static_lethal]=(205,212,212,255);img[lethal&~static_lethal]=(240,64,84,255)
    return img


def read_footprint(yaml_path):
    """global costmap footprint polygon and padding from nav2_baseline/config/scout.yaml (cached by mtime)."""
    st=yaml_path.stat().st_mtime;cache=getattr(read_footprint,'cache',None)
    if cache and cache[0]==st:return cache[1]
    text=yaml_path.read_text();sec=text[text.index('global_costmap:'):] if 'global_costmap:' in text else text
    m=re.search(r"footprint:\s*'(\[\[.*?\]\])'",sec);pad=re.search(r'footprint_padding:\s*([0-9.]+)',sec)
    out=dict(polygon=json.loads(m.group(1)) if m else None,padding=float(pad.group(1)) if pad else 0.)
    read_footprint.cache=(st,out);return out
from contract import CRICA, valid_status
def yaw(q):return math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
def target(data):
    try:out={k:float(data[k]) for k in ('x','y','yaw')}
    except (KeyError,TypeError,ValueError):raise ValueError('X, Y, 방향에 유효한 숫자가 필요합니다.')
    if not all(math.isfinite(v) for v in out.values()) or max(abs(out['x']),abs(out['y']))>10000:raise ValueError('유효한 목표 좌표가 필요합니다.')
    out['yaw']=math.atan2(math.sin(out['yaw']),math.cos(out['yaw']))
    return out
def cell(meta,p):
    o=meta['origin'];dx=p['x']-o['x'];dy=p['y']-o['y'];c=math.cos(o['yaw']);s=math.sin(o['yaw'])
    return math.floor((c*dx+s*dy)/meta['resolution']),math.floor((-s*dx+c*dy)/meta['resolution'])

class NavView:
    def __init__(self,node,manager=None):
        self.node=node;self.lock=threading.RLock();self.group=ReentrantCallbackGroup()
        self.point_speed=PointSpeed(node,self.group)
        self.speed_lock=threading.Lock();self.cancel_revision=0
        if manager is None:
            sys.path.insert(0,str(ROOT.parent/'nav2_baseline'))
            from manage import PipelineManager
            manager=PipelineManager(ROOT.parent/'nav2_baseline')
        self.manager=manager;self.buffer=Buffer();self.listener=TransformListener(self.buffer,node)
        self.meta=None;self.png=None;self.grid=None;self.version=0;self.map_stamp=None;self.map_session=None
        self.cost=None;self.cost_info=None;self.cost_seen=0.   # global costmap for the NAV2 VIEW (2026-12-03)
        self.drive={};self.drive_seen=0.;self.execution_stop_reason=None;self.match_info={};self.match_info_seen=0.;self.base_stop=node.create_client(Trigger,'/navigation/base_stop')
        self.localizer={};self.localizer_seen=0.
        self.hybrid={};self.hybrid_seen=0.;self.guard={};self.guard_seen=0.;self.odom_seen=0.;self.match_seen=0.
        self.lifecycle={};self.pending={};self.identity=None
        self.preview={'state':'idle'};self.execution={'state':'idle'};self.handle=None;self.cancel_pending=False
        self.plan_token=None;self.plan_epoch=0;self.active_path=[];self.feedback={};self.collision_pending=[];self.last_plan_diagnostic=None;self.plan_requested_at=0.
        self.planner=ActionClient(node,ComputePathToPose,'/nav2_baseline/compute_path_to_pose',callback_group=self.group)
        self.navigator=ActionClient(node,NavigateToPose,'/nav2_baseline/navigate_to_pose',callback_group=self.group)
        # object mission: in-place turn and slow straight approach (behavior_server, gated by drive_gate like FollowPath)
        self.spinner=ActionClient(node,Spin,'/nav2_baseline/spin',callback_group=self.group)
        self.fine_spinner=ActionClient(node,Spin,'/nav2_baseline/fine_spin',callback_group=self.group)
        self.driver=ActionClient(node,DriveOnHeading,'/nav2_baseline/drive_on_heading',callback_group=self.group)
        self.fine_driver=ActionClient(node,DriveOnHeading,'/nav2_baseline/fine_drive_on_heading',callback_group=self.group)
        self.behavior_state={'state':'idle'};self.bhandle=None;self.nav_epoch=0
        self.clear_global=node.create_client(ClearEntireCostmap,'/nav2_baseline/global_costmap/clear_entirely_global_costmap',callback_group=self.group)
        # look-down fine approach: object-relative, saved-map check paused (drive_gate allows behaviors only)
        self.clear_local_client=node.create_client(ClearEntireCostmap,'/nav2_baseline/local_costmap/clear_entirely_local_costmap',callback_group=self.group)
        self.fine={'active':False,'camera':'drive','target':None};self.fine_set=0.
        self.fine_pub=node.create_publisher(String,'/navigation/fine_approach',10)
        self.fine_region=None
        self.fine_region_pub=node.create_publisher(PolygonStamped,'/navigation/fine_collision_region',1)
        node.create_timer(.2,self.publish_fine,callback_group=self.group)
        names=['planner_server','controller_server','bt_navigator','smoother_server','behavior_server','velocity_smoother','collision_monitor','route_server','waypoint_follower','docking_server']
        self.clients={s:node.create_client(GetState,f'/nav2_baseline/{s}/get_state',callback_group=self.group) for s in names}
        qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE)
        self.subs=[node.create_subscription(String,'/navigation/base_control_status',self.on_drive,10),
                   node.create_subscription(OccupancyGrid,'/map_nav',self.on_map,qos),  # 2026-12-03: same grid Nav2 plans on (LiDAR navgrid or speckle-filtered /map)
                   node.create_subscription(Odometry,'/odom',self.on_odom,qos_profile_sensor_data),
                   node.create_subscription(Info,'/navigation/info',self.on_info,10),
                   node.create_subscription(String,'/navigation/localization_status',self.on_localizer,10),
                   node.create_subscription(String,'/navigation/hybrid_status',self.on_hybrid,10),
                   node.create_subscription(String,'/navigation/input_status',self.on_guard,10),
                   node.create_subscription(RosPath,'/nav2_baseline/plan',self.on_path,10),
                   node.create_subscription(String,'/nav2_baseline/collision_event',self.on_collision,10),
                   node.create_subscription(String,'/nav2_baseline/plan_diagnostic',self.on_plan_diagnostic,10),
                   node.create_subscription(String,'/navigation/nav2_startup_status',self.on_startup,10),
                   node.create_subscription(OccupancyGrid,'/nav2_baseline/global_costmap/costmap',self.on_costmap,
                                            QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE))]
        self.startup={};self.startup_seen=0.
        self.recovery_client=node.create_client(ManageLifecycleNodes,'/nav2_baseline/lifecycle_manager_navigation/manage_nodes',callback_group=self.group)
        self.recovery_interlock=lambda:'운영 작업 상태 연결 대기'
        self.motion_seen=0.;self.stationary=False
        self.recovery=Recovery(self.recovery_send,self.recovery_record)
        self.recovery_log=node.create_subscription(Log,'/rosout',self.recovery_log_received,qos_profile_sensor_data)
        self.recovery_timer=node.create_timer(1.,self.recovery_tick,callback_group=self.group)
        self.timer=node.create_timer(1.,self.poll,callback_group=self.group)
        self.collision_timer=node.create_timer(.05,self.process_collisions,callback_group=self.group)
    def recovery_record(self,row):
        try:
            path=ROOT/'runs/nav2-recovery.jsonl';path.parent.mkdir(exist_ok=True)
            with path.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        except OSError:pass
    def recovery_send(self,stage):
        if not self.recovery_client.service_is_ready():raise RuntimeError('Nav2 lifecycle 관리 서비스 연결 대기')
        return self.recovery_client.call_async(ManageLifecycleNodes.Request(command=3 if stage=='reset' else 0))
    def recovery_log_received(self,m):
        with self.lock:
            if 'nav2_baseline' not in m.name:return
            age=self.node.get_clock().now().nanoseconds/1e9-m.stamp.sec-m.stamp.nanosec/1e9
            if not -.5<=age<=3:return
            self.recovery.witness(m.name,m.msg)
            if m.level>=40 and self.recovery.phase not in ('idle','ready'):
                self.recovery.event(m.name+': '+m.msg[:1500])
    def recovery_tick(self):
        with self.lock:
            control=self.manager.snapshot();r=self.readiness()
            session=control.get('invocation') if control.get('state')=='active' else None
            reason=self.recovery_interlock()
            if not reason and (self.handle or self.bhandle or self.physical_active() or self.execution.get('state') in ('requesting','running','canceling') or self.preview.get('state')=='planning'):reason='주행·경로 계산 작업 진행 중'
            if not reason and (time.monotonic()-self.drive_seen>1 or self.drive.get('manual_active') or self.drive.get('operator_stopped')):reason='차체 상태 수신 / 수동 조종 / 정지 잠금 확인 필요'
            if not reason and (not self.stationary or time.monotonic()-self.motion_seen>.4):reason='차체 정지 확인 대기'
            if not reason and (time.monotonic()-self.guard_seen>1.5 or not self.guard.get('arm_allowed',self.guard.get('allowed')) or not self.guard.get('obstacle_allowed')):reason='장애물 깊이·팔 상태 준비 대기'
            if not reason and (not r['localized'] or not r['drive_ready']):reason='지도 위치·차체·센서 준비 대기'
            self.recovery.tick(session,len(r['lifecycle'])==len(self.clients) and all(v=='active' for v in r['lifecycle'].values()),reason)
    def on_drive(self,m):
        try:data=json.loads(m.data)
        except (ValueError,TypeError):return
        with self.lock:
            self.drive=data;self.drive_seen=time.monotonic()
            latch=data.get('latch')
            running=self.execution.get('state') in ('requesting','running','canceling')
            just_finished=time.time()-self.execution.get('completed_at',0)<3
            if latch and (running or just_finished):
                self.execution_stop_reason=self.execution_stop_reason or latch
                context=data.get('stop_context')
                if context and context.get('stamp',0)>=self.execution.get('started_at',float('inf'))-.1 and context!=self.execution.get('stop_context'):
                    self.execution['stop_context']=context
                    if just_finished:self.save_execution()
                if just_finished and self.execution.get('error_source')=='unknown':
                    self.execution['stop_reason']=latch
                    self.execution['error'],self.execution['error_source']=execution_error(self.execution.get('status'),'',0,latch)
                    self.save_execution()
    def save_execution(self):
        try:
            folder=ROOT/'runs';folder.mkdir(exist_ok=True)
            self.execution['recent_log']=format_execution_log(self.execution,self.execution.get('technical_log',''))
            event={**self.execution,'recorded_at':time.time()}
            temp=folder/'navigation-last-result.tmp';temp.write_text(json.dumps(event,ensure_ascii=False));temp.replace(folder/'navigation-last-result.json')
            with (folder/'navigation-events.jsonl').open('a') as f:f.write(json.dumps(event,ensure_ascii=False)+'\n')
        except OSError:pass
    def physical_active(self):
        return time.monotonic()-self.drive_seen<1. and bool(self.drive.get('active_goal'))
    def on_odom(self,m):
        self.odom_seen=time.monotonic();self.motion_seen=self.odom_seen
        self.stationary=abs(m.twist.twist.linear.x)<.01 and abs(m.twist.twist.angular.z)<.02
    def on_info(self,m):
        self.match_info={'ref_id':m.ref_id,'loop_closure_id':m.loop_closure_id,'proximity_detection_id':m.proximity_detection_id,
            'stats':{k:float(v) for k,v in zip(m.stats_keys,m.stats_values) if k.startswith('Loop/')}}
        self.match_info_seen=time.monotonic()
        if m.loop_closure_id>0 or m.proximity_detection_id>0:self.match_seen=time.monotonic()
    def on_localizer(self,m):
        try:
            data=json.loads(m.data)
            if isinstance(data,dict):self.localizer=data;self.localizer_seen=time.monotonic()
        except ValueError:pass
    def on_hybrid(self,m):
        try:self.hybrid=json.loads(m.data);self.hybrid_seen=time.monotonic()
        except ValueError:pass
    def on_guard(self,m):
        try:self.guard=json.loads(m.data);self.guard_seen=time.monotonic()
        except ValueError:pass
    def on_path(self,m):
        if m.header.frame_id=='map':
            with self.lock:self.active_path=self.points(m)
    def on_plan_diagnostic(self,msg):
        try:
            d=json.loads(msg.data);stamp=float(d['stamp']);goal=d['goal']
            if not math.isfinite(stamp) or len(goal)!=2:return
            with self.lock:
                target=self.preview.get('goal') or {}
                if stamp<self.plan_requested_at-.1 or stamp>self.plan_requested_at+12:return
                if abs(float(goal[0])-target.get('x',1e9))>.001 or abs(float(goal[1])-target.get('y',1e9))>.001:return
                self.last_plan_diagnostic=d
                self.preview['diagnostic']=d
                if self.preview.get('state')=='failed' and d.get('reason')!='ready':self.preview['error']=describe_plan_diagnostic(d)
        except (ValueError,TypeError,KeyError):return
    def on_collision(self,msg):
        try:
            e=json.loads(msg.data);stamp=float(e['stamp'])
            if not math.isfinite(stamp):return
            with self.lock:
                started=self.execution.get('started_at')
                if not started or stamp<started-.1:return
                if self.execution.get('completed_at') and stamp>self.execution['completed_at']+.2:return
                if self.execution.get('state') not in ('requesting','running','canceling','failed','canceled'):return
                self.collision_pending.append((e,started,time.monotonic()))
                self.collision_pending=self.collision_pending[-10:]
        except (ValueError,TypeError,KeyError):return
    def process_collisions(self):
        with self.lock:
            work=self.collision_pending;self.collision_pending=[]
        pending=[]
        for e,started,received in work:
            try:
                if e['frame']=='map':tx=ty=angle=0.
                else:
                    t=self.buffer.lookup_transform('map',e['frame'],Time(nanoseconds=int(e['event_id']) if str(e.get('event_id','')).isdigit() else int(float(e['stamp'])*1e9))).transform
                    tx,ty,angle=t.translation.x,t.translation.y,yaw(t.rotation)
                map_id=(self.manager.snapshot().get('session') or {}).get('map_id')
                mapped=make_collision_overlay(e,tx,ty,angle,map_id)
                with self.lock:
                    if self.execution.get('started_at')!=started:continue
                    self.execution['collision_overlay']=mapped
                    if self.execution.get('state') in ('failed','canceled'):self.save_execution()
            except Exception:
                if time.monotonic()-received<1.5:pending.append((e,started,received))
                else:
                    with self.lock:
                        if self.execution.get('started_at')==started:
                            self.execution['collision_overlay_unavailable']='충돌 시각의 지도 좌표 변환을 확보하지 못했습니다.'
        with self.lock:self.collision_pending=(pending+self.collision_pending)[-10:]
    def on_map(self,m):
        w,h=m.info.width,m.info.height
        if not w or not h or w*h>16000000 or len(m.data)!=w*h or m.info.resolution<=0 or m.header.frame_id!='map':return
        grid=np.asarray(m.data,dtype=np.int16).reshape(h,w)
        gray=np.where(grid<0,55,np.clip(244-grid*2.18,26,244)).astype(np.uint8)
        ok,png=cv2.imencode('.png',gray[::-1])
        if not ok:return
        with self.lock:
            stamp=(m.header.stamp.sec,m.header.stamp.nanosec)
            changed=self.grid is None or self.grid.shape!=grid.shape or not np.array_equal(self.grid,grid)
            self.version+=1 if changed else 0;self.grid=grid;self.png=png.tobytes();self.map_stamp=stamp
            self.map_session=self.manager.snapshot().get('invocation')
            self.meta={'version':self.version,'width':w,'height':h,'resolution':m.info.resolution,'frame':'map',
                       'origin':{'x':m.info.origin.position.x,'y':m.info.origin.position.y,'yaw':yaw(m.info.origin.orientation)}}
    def on_costmap(self,m):
        w,h=m.info.width,m.info.height
        if not w or not h or w*h>16000000 or len(m.data)!=w*h or m.info.resolution<=0 or m.header.frame_id!='map':return
        grid=np.frombuffer(bytes(m.data) if not isinstance(m.data,np.ndarray) else m.data.tobytes(),np.int8).reshape(h,w).copy()
        with self.lock:
            self.cost=grid;self.cost_seen=time.monotonic()
            self.cost_info=dict(x0=m.info.origin.position.x,y0=m.info.origin.position.y,res=m.info.resolution,w=w,h=h)
    def costmap_view(self,radius):
        """Crop of the global costmap around the robot (map frame, north up) as a PNG, plus placement and footprint."""
        with self.lock:cost,ci,seen,grid,meta=self.cost,self.cost_info,self.cost_seen,self.grid,self.meta
        if cost is None:return 503,{'error':'Nav2 costmap 대기 중 (주행 연결 후 표시)'}
        try:
            t=self.buffer.lookup_transform('map','base_link',Time()).transform;rx,ry,ryaw=t.translation.x,t.translation.y,yaw(t.rotation);posed=True
        except Exception:
            rx,ry,ryaw,posed=ci['x0']+ci['w']*ci['res']/2,ci['y0']+ci['h']*ci['res']/2,0.,False
        res=ci['res'];n=int(round(radius/res))
        c0=int(math.floor((rx-ci['x0'])/res))-n;r0=int(math.floor((ry-ci['y0'])/res))-n;size=2*n+1
        crop=np.full((size,size),-1,np.int8)
        a0,a1=max(0,r0),min(ci['h'],r0+size);b0,b1=max(0,c0),min(ci['w'],c0+size)
        if a0<a1 and b0<b1:crop[a0-r0:a1-r0,b0-c0:b1-c0]=cost[a0:a1,b0:b1]
        static=np.zeros(crop.shape,bool)
        if grid is not None and meta:   # static wall test in /map_nav coordinates (shapes/origins may differ)
            ys,xs=np.mgrid[0:size,0:size];wx=ci['x0']+(c0+xs+.5)*res;wy=ci['y0']+(r0+ys+.5)*res
            o=meta['origin'];mi=np.floor((wx-o['x'])/meta['resolution']).astype(int);mj=np.floor((wy-o['y'])/meta['resolution']).astype(int)
            ok=(mi>=0)&(mi<grid.shape[1])&(mj>=0)&(mj<grid.shape[0])
            static[ok]=grid[mj[ok],mi[ok]]>=65
        rgba=costmap_rgba(crop,static)
        okp,png=cv2.imencode('.png',cv2.cvtColor(rgba[::-1],cv2.COLOR_RGBA2BGRA))
        if not okp:return 500,{'error':'PNG 변환 실패'}
        live=int(((crop>=100)&~static).sum())
        try:fp=read_footprint(ROOT.parent/'nav2_baseline/config/scout.yaml')
        except Exception:fp=dict(polygon=None,padding=0.)
        return 200,dict(x0=ci['x0']+c0*res,y0=ci['y0']+r0*res,res=res,size=size,png=base64.b64encode(png.tobytes()).decode(),
                        age_s=round(time.monotonic()-seen,1),robot=dict(x=rx,y=ry,yaw=ryaw,from_tf=posed),live_obstacle_cells=live,footprint=fp)
    def poll(self):
        control=self.manager.snapshot();identity=control.get('invocation') if control.get('state')=='active' else None
        with self.lock:
            if identity!=self.identity:
                self.identity=identity;self.match_seen=0.;self.match_info={};self.match_info_seen=0.;self.plan_token=None;self.plan_epoch+=1
                self.preview={'state':'idle'};self.active_path=[]
                self.cancel_pending=True
                self.clear_fine_region()
                if self.handle:self.handle.cancel_goal_async()
                if self.bhandle:self.bhandle.cancel_goal_async()
            if self.preview.get('state')=='planning' and time.monotonic()-self.preview.get('started',0)>15:
                self.plan_epoch+=1;self.preview={'state':'failed','error':'경로 계산 응답 시간 초과'}
            born=self.__dict__.setdefault('lifecycle_born',{});answered=self.__dict__.setdefault('lifecycle_answered',{});now_l=time.monotonic()
            for name,client in list(self.clients.items()):
                if name in self.lifecycle:answered[name]=self.lifecycle[name]['seen']
                # 2026-12-04: after two quick Nav2 restarts one get_state client got no answers any more although the server
                # was active ("behavior_server=응답 없음" until the dashboard restart). Silent for 12 s while another server
                # answers -> make a new client. Nothing is recreated while Nav2 as a whole is down.
                if (now_l-max(answered.get(name,0.),born.setdefault(name,now_l))>12
                        and any(k!=name and now_l-v['seen']<4 for k,v in self.lifecycle.items())):
                    try:self.node.destroy_client(client)
                    except Exception:pass
                    client=self.clients[name]=self.node.create_client(GetState,f'/nav2_baseline/{name}/get_state',callback_group=self.group)
                    born[name]=now_l;self.pending.pop(name,None);self.lifecycle.pop(name,None)
                    try:self.node.get_logger().warning(f'Nav2 {name} get_state: no answer for 12 s, client recreated')
                    except Exception:pass
                    continue
                if not client.service_is_ready():self.lifecycle.pop(name,None);continue
                if name in self.pending and time.monotonic()-self.pending[name]<4:continue
                self.pending[name]=time.monotonic()
                future=client.call_async(GetState.Request())
                future.add_done_callback(lambda f,n=name:self.on_lifecycle(n,f))
    def on_lifecycle(self,name,f):
        with self.lock:
            self.pending.pop(name,None)
            try:self.lifecycle[name]={'state':f.result().current_state.label,'seen':time.monotonic()}
            except Exception:self.lifecycle.pop(name,None)
    def readiness(self):
        now=time.monotonic();pose=None
        try:
            t=self.buffer.lookup_transform('map','base_link',Time())
            age=(self.node.get_clock().now().nanoseconds-(t.header.stamp.sec*10**9+t.header.stamp.nanosec))/1e9
            if -.5<=age<1:pose={'x':t.transform.translation.x,'y':t.transform.translation.y,'yaw':yaw(t.transform.rotation),'age_s':max(0.,age)}
        except Exception:pass
        lifecycle={k:v['state'] for k,v in self.lifecycle.items() if now-v['seen']<4}
        all_active=len(lifecycle)==len(self.clients) and all(v=='active' for v in lifecycle.values())
        match_age=now-self.match_seen if self.match_seen else None
        fresh=now-self.odom_seen<.4 and now-self.hybrid_seen<1.5 and self.hybrid.get('wheel_valid') is True
        guard=now-self.guard_seen<1.5 and self.guard.get('arm_allowed',self.guard.get('allowed',False)) is True and self.guard.get('obstacle_allowed',False) is True
        session=self.manager.snapshot().get('session') or {}
        backend=session.get('localization_backend','rtabmap')
        if backend==CRICA:
            verified=now-self.localizer_seen<1.5 and valid_status(self.localizer,session.get('localization_session'),self.node.get_clock().now().nanoseconds/1e9)
            match_age=self.node.get_clock().now().nanoseconds/1e9-self.localizer.get('last_verified_stamp',0) if verified else None
            localized=bool(pose and fresh and verified)
        else:localized=bool(pose and fresh and match_age is not None and match_age<30)
        loc_ok=bool(verified) if backend==CRICA else bool(match_age is not None and match_age<30)   # localizer's own verdict (2026-12-03)
        consumers=[p.node_name for p in self.node.get_subscriptions_info_by_topic('/nav2_baseline/cmd_vel')]
        isolated=not consumers
        drive_fresh=now-self.drive_seen<1.
        physical=bool(drive_fresh and self.drive.get('chassis') and not self.drive.get('standalone_manual'))
        drive_ready=bool(physical and self.drive.get('ready'))
        if physical:
            match_age=self.drive.get('last_map_match_age_s')
            localized=bool(pose and fresh and self.drive.get('localization_confirmed') and
                (backend!=CRICA or self.drive.get('localization_backend')==backend))
        unconfirmed=pose if (pose and not localized and loc_ok) else None;unconfirmed_reason=None   # shown as an orange arrow
        if unconfirmed:
            chassis=(self.drive.get('chassis') or {}) if drive_fresh else {}
            if chassis and chassis.get('control_mode')!=1:unconfirmed_reason='위치는 확인됐지만 차체가 CAN 제어 모드가 아닙니다(리모컨 모드). 리모컨을 명령 모드로 바꾸거나 끄세요.'
            elif drive_fresh and self.drive.get('reason'):unconfirmed_reason='위치는 확인됐지만 주행 게이트가 아직 인정하지 않습니다: '+str(self.drive.get('reason'))
            else:unconfirmed_reason='위치는 확인됐지만 주행 게이트 확정 대기 중입니다.'
        reason='목표를 선택해 경로를 계산하세요.'
        startup=self.startup if now-self.startup_seen<2. else {}
        if self.manager.snapshot().get('state')!='active':reason='파이프라인을 먼저 시작하세요.'
        elif not all_active and startup.get('state') in ('waiting_for_map_pose','starting','needs_reset','failed'):
            reason=startup.get('message','')+('' if startup.get('state')=='failed' else ' · 수동 조종으로 이동하면 위치를 더 빨리 찾을 수 있습니다.')
        elif not all_active:reason='Nav2 서버 준비 대기: '+', '.join(k+'='+lifecycle.get(k,'응답 없음') for k in self.clients if lifecycle.get(k)!='active')
        elif not self.meta:reason='지도 수신 대기'
        elif not localized:reason=unconfirmed_reason or '저장 지도에서 현재 위치 확인 대기'
        elif not guard:reason='장애물 깊이 입력 또는 팔 좌표 피드백 확인 필요'
        ready_base=bool(self.recovery.phase not in ('resetting','starting','verifying') and all_active and self.meta and self.map_session==self.identity and guard and self.manager.snapshot().get('state')=='active')
        ready=bool(ready_base and localized)
        odom_drive_ready=bool(ready_base and fresh and physical and (drive_ready or self.drive.get('recovery_move_ready'))
                              and not any(self.drive.get(k) for k in ('operator_stopped','manual_active','active_goal','behavior_goal'))
                              and not (self.drive.get('input_wait') or {}).get('active'))
        # [2026-12-08 test mode] odom_pose (odom->base_link, no map needed): brain test-mode guard rails. Backup: robot_stack/backups/test-mode-20261208/orig/nav_view.py
        return dict(ready=ready,ready_unlocalized=bool(ready_base and pose),reason=reason,nav2_startup=startup,pose=pose if localized else None,raw_pose=pose,odom_pose=self.odom_pose(),pose_unconfirmed=unconfirmed,pose_unconfirmed_reason=unconfirmed_reason,localized=localized,
                    last_map_match_age_s=match_age,lifecycle=lifecycle,command_consumers=consumers,output_isolated=isolated,physical_drive_enabled=physical,drive_ready=drive_ready,odom_drive_ready=odom_drive_ready,drive=self.drive if drive_fresh else {})
    def snapshot(self):
        with self.lock:
            r=self.readiness()
            age=time.monotonic()-self.preview.get('created',0)
            execution_ready=r['ready'] and r['drive_ready'] and self.preview.get('state')=='ready' and age<30 and self.handle is None and self.execution.get('state') not in ('requesting','running','canceling')
            result=dict(recovery=self.recovery.snapshot(),control=self.manager.snapshot(),**r,map=self.meta if self.identity and self.map_session==self.identity else None,preview=self.preview,execution=self.execution,
                behavior=dict(self.behavior_state),map_odom=self.map_odom(),
                feedback=self.feedback,active_path=self.active_path,execution_ready=execution_ready,
                hybrid=self.hybrid,guard=self.guard,command_topic='/nav2_baseline/cmd_vel')
            backend=(result['control'].get('session') or {}).get('localization_backend','rtabmap')
            result['localization_backend']=backend
            result['localization']=({**self.localizer,'age_s':time.monotonic()-self.localizer_seen if self.localizer_seen else None} if backend==CRICA else {**self.match_info,'age_s':time.monotonic()-self.match_info_seen if self.match_info_seen else None})
            try:
                result['last_execution']=json.loads((ROOT/'runs/navigation-last-result.json').read_text())
                old=result['last_execution'];old['recent_log']=format_execution_log(old,old.get('technical_log',''))
            except (OSError,ValueError):result['last_execution']=None
            map_id=(result['control'].get('session') or {}).get('map_id')
            for key in ('execution','last_execution'):
                if result.get(key):result[key]=dict(result[key],incident=incident_store.find(result[key],map_id))
            result['diagnostics']=explain(result)
            st=r.get('nav2_startup') or {}
            if not result['localized'] and st.get('state') in ('waiting_for_map_pose','starting','needs_reset','failed'):
                result['diagnostics']['next_action']=st.get('message','')+('' if st.get('state')=='failed' else ' · 수동 조종으로 이동하면 위치를 더 빨리 찾을 수 있습니다.')
            result['reason']=result['diagnostics']['reason']
            return result
    @staticmethod
    def points(path):
        p=path.poses;stride=max(1,len(p)//2000)
        return [[x.pose.position.x,x.pose.position.y] for x in p[::stride]]+([[p[-1].pose.position.x,p[-1].pose.position.y]] if p and len(p)%stride else [])
    def check_goal(self,p):
        if self.meta is None or self.grid is None:raise ValueError('지도 수신 대기')
        x,y=cell(self.meta,p)
        if not (0<=x<self.meta['width'] and 0<=y<self.meta['height']):raise ValueError('지도 밖 목표입니다.')
        if self.grid[y,x]<0 or self.grid[y,x]>=65:raise ValueError('미관측 영역 또는 장애물에는 목표를 지정할 수 없습니다.')
    def pose_msg(self,p):
        from geometry_msgs.msg import PoseStamped
        m=PoseStamped();m.header.frame_id='map';m.header.stamp=self.node.get_clock().now().to_msg()
        m.pose.position.x=p['x'];m.pose.position.y=p['y'];m.pose.orientation.z=math.sin(p['yaw']/2);m.pose.orientation.w=math.cos(p['yaw']/2)
        return m
    def on_floor(self,x,y,margin=1):
        """True when (x, y) and its neighbours are known free cells of the saved map (objects stand on the floor)."""
        with self.lock:
            if self.meta is None or self.grid is None:return True
            cx,cy=cell(self.meta,{'x':x,'y':y})
            w=self.grid[max(0,cy-margin):cy+margin+1,max(0,cx-margin):cx+margin+1]
            return bool(w.size and (w>=0).all() and (w<65).all())
    def map_odom(self):
        try:t=self.buffer.lookup_transform('map','odom',Time()).transform;return [t.translation.x,t.translation.y,yaw(t.rotation)]
        except Exception:return None
    def odom_pose(self):
        try:t=self.buffer.lookup_transform('odom','base_link',Time())
        except Exception:return None
        age=(self.node.get_clock().now().nanoseconds-(t.header.stamp.sec*10**9+t.header.stamp.nanosec))/1e9
        if -.1<=age<.4:
            return dict(x=t.transform.translation.x,y=t.transform.translation.y,yaw=yaw(t.transform.rotation))
    def plan(self,data,allow_running=False):
        # allow_running: the object mission plans a standoff pose while the point goal keeps running (then retarget)
        p=target(data)
        with self.lock:
            ready=self.readiness()
            if not ready['ready']:raise ValueError(ready['reason'])
            if not allow_running and self.execution.get('state') in ('requesting','running','canceling'):raise ValueError('실행 중인 목표를 먼저 취소하세요.')
            self.check_goal(p)
            if not self.planner.server_is_ready():raise ValueError('경로 계획 action 연결 대기')
            self.plan_epoch+=1;epoch=self.plan_epoch;self.plan_token=None
            self.plan_requested_at=time.time();self.last_plan_diagnostic=None
            self.preview={'state':'planning','goal':p,'started':time.monotonic()}
            self.send_plan(p,epoch)
        return self.snapshot()
    def send_plan(self,p,epoch,retried=False):
        g=ComputePathToPose.Goal();g.goal=self.pose_msg(p);g.planner_id='GridBased'
        self.planner.send_goal_async(g).add_done_callback(lambda f:self.plan_ack(f,epoch,p,retried))
    def retry_after_clear(self,p,epoch):
        """Stale obstacle marks (people, moved objects) can block every path: clear the global costmap once, wait for
        one costmap update to re-mark what is really there, then plan again."""
        def again(_):
            def go():
                with self.lock:
                    if epoch==self.plan_epoch:self.send_plan(p,epoch,True)
            threading.Timer(1.5,go).start()
        self.clear_global.call_async(ClearEntireCostmap.Request()).add_done_callback(again)
    def plan_ack(self,f,epoch,p,retried=False):
        try:
            h=f.result()
            if not h.accepted:raise RuntimeError('Nav2가 경로 계산을 거절했습니다.')
            h.get_result_async().add_done_callback(lambda f:self.plan_result(f,epoch,p,retried))
        except Exception as e:
            with self.lock:
                if epoch==self.plan_epoch:self.preview={'state':'failed','error':str(e),'goal':p}
    def plan_result(self,f,epoch,p,retried=False):
        with self.lock:
            if epoch!=self.plan_epoch:return
            try:
                r=f.result();path=self.points(r.result.path)
                if (r.status!=4 or not path) and not retried and r.result.error_code not in (203,204) and self.clear_global.service_is_ready():
                    self.preview['message']='경로 없음 · 글로벌 코스트맵을 비우고 다시 계산합니다.';self.retry_after_clear(p,epoch);return
                if r.status!=4 or not path:
                    messages={203:'현재 위치가 지도 밖입니다.',204:'목표가 지도 밖입니다.',205:'출발 자세의 차체 외곽이 장애물과 겹칩니다. 위치 추정과 주변 공간을 확인하세요.',206:'목표 자세에서 차체 외곽이 장애물과 겹칩니다. 더 넓은 빈 공간을 선택하세요.',207:'경로 계산 시간이 초과됐습니다.',208:'제한된 탐색에서 경로를 찾지 못했습니다. 상세 진단과 출발·목표 주변을 확인하세요.'}
                    raise RuntimeError(messages.get(r.result.error_code) or getattr(r.result,'error_msg','') or f'경로 생성 실패 (status {r.status}, code {r.result.error_code})')
                self.plan_token=uuid.uuid4().hex
                length=sum(math.hypot(b[0]-a[0],b[1]-a[1]) for a,b in zip(path,path[1:]))
                self.preview={'state':'ready','plan_id':self.plan_token,'goal':p,'path':path,'poses_se2':[[v.pose.position.x,v.pose.position.y,yaw(v.pose.orientation)] for v in r.result.path.poses],'length_m':length,'created':time.monotonic()}
            except Exception as e:self.preview={'state':'failed','error':str(e),'goal':p}
            if self.last_plan_diagnostic:
                self.preview['diagnostic']=self.last_plan_diagnostic
                if self.preview['state']=='failed' and self.last_plan_diagnostic.get('reason')!='ready':self.preview['error']=describe_plan_diagnostic(self.last_plan_diagnostic)
    def execute(self,data):
        if not self.speed_lock.acquire(blocking=False):raise ValueError('주행 속도 적용 중입니다.')
        try:return self.execute_with_speed(data)
        finally:self.speed_lock.release()
    def execute_with_speed(self,data):
        with self.lock:
            if not self.snapshot()['execution_ready']:raise ValueError('위치·CAN 차체 연결·센서 상태와 경로 유효시간(30초)을 확인하세요.')
            if not self.plan_token or data.get('plan_id')!=self.plan_token:raise ValueError('최신 경로를 다시 계산하세요.')
            speed=speed_multiplier(data.get('speed_multiplier',2))   # default 2x, 2026-11-27
            if self.handle or self.physical_active() or self.drive.get('manual_active') or abs(self.drive.get('sent_v',0))>.001 or abs(self.drive.get('sent_w',0))>.001:
                raise ValueError('차체 정지 후 새 주행 속도를 적용하세요.')
            revision=self.cancel_revision
        applied_speed=self.point_speed.apply(speed)
        with self.lock:
            if revision!=self.cancel_revision:raise ValueError('속도 적용 중 주행이 취소됐습니다.')
            if not self.snapshot()['execution_ready'] or data.get('plan_id')!=self.plan_token or self.handle or self.physical_active() or self.drive.get('manual_active'):
                raise ValueError('주행 준비 상태가 바뀌었습니다. 다시 확인하세요.')
            g=NavigateToPose.Goal();g.pose=self.pose_msg(self.preview['goal'])
            self.execution_stop_reason=None;self.execution={'state':'requesting','goal':self.preview['goal'],'started_at':time.time(),'speed':applied_speed};self.feedback={};self.cancel_pending=False
            self.nav_epoch+=1;epoch=self.nav_epoch
            self.navigator.send_goal_async(g,feedback_callback=self.on_feedback).add_done_callback(lambda f:self.nav_ack(f,epoch))
        return self.snapshot()
    def retarget(self,data):
        """Replace the running NavigateToPose goal without stopping (bt_navigator preempts it; drive_gate keeps the newest goal).
        The applied speed stays: the gate refuses speed changes while a goal is active."""
        with self.lock:
            if self.execution.get('state')!='running' or not self.handle:raise ValueError('교체할 주행 목표가 없습니다.')
            if not self.plan_token or data.get('plan_id')!=self.plan_token:raise ValueError('최신 경로를 다시 계산하세요.')
            r=self.readiness()
            if not r['ready'] or not r['drive_ready']:raise ValueError(r['reason'])
            g=NavigateToPose.Goal();g.pose=self.pose_msg(self.preview['goal'])
            self.execution['goal']=self.preview['goal'];self.execution['retargeted_at']=time.time()
            self.nav_epoch+=1;epoch=self.nav_epoch
            self.navigator.send_goal_async(g,feedback_callback=self.on_feedback).add_done_callback(lambda f:self.nav_ack(f,epoch))
        return self.snapshot()
    def behavior(self,kind,value,speed=.08,*,allow_unlocalized=False,fine=False,fine_region=None):
        """'spin': turn value rad in place. 'drive': value m straight ahead at speed (forward only)."""
        if kind not in ('spin','drive') or (kind=='drive' and not 0<value<=1.5):raise ValueError('지원하지 않는 동작: '+str(kind))
        with self.lock:
            r=self.readiness()
            # look-down fine approach: saved-map check may be paused (map->odom held); the drive gate must confirm
            fine_ok=bool(self.fine_active() and r.get('ready_unlocalized') and r.get('drive',{}).get('fine_exempt_ok'))
            odom_ok=allow_unlocalized and r['odom_drive_ready']
            if kind=='spin' and allow_unlocalized and not (r['ready'] and r['drive_ready']):
                if not math.isfinite(value) or abs(value)>ODOM_SPIN_MAX_RAD:
                    raise ValueError('지도 위치 미확정 상태의 오도메트리 보정 회전은 20° 이하여야 합니다.')
                if not odom_ok or self.odom_pose() is None:
                    raise ValueError('보정 회전에 필요한 최신 오도메트리 또는 주행 준비 상태를 확인할 수 없습니다.')
            if not (odom_ok or (r['drive_ready'] and (r['ready'] or fine_ok))):raise ValueError(r['reason'])
            if (self.handle or self.bhandle or self.behavior_state.get('state')=='requesting'
                    or self.execution.get('state') in ('requesting','running','canceling')):
                raise ValueError('주행을 마친 뒤 회전하세요.')
            client=self.spinner if kind=='spin' else self.driver
            if fine and self.fine_active():
                scoped_client=self.fine_spinner if kind=='spin' else self.fine_driver
                if scoped_client.server_is_ready():client=scoped_client
            if fine_region is not None and client not in (self.fine_driver,self.fine_spinner):
                raise ValueError('근접 충돌 예외를 적용할 Nav2 동작 연결 대기')
            if not client.server_is_ready():raise ValueError(kind+' action 연결 대기')
            if kind=='spin':g=Spin.Goal();g.target_yaw=float(value);g.time_allowance.sec=20
            else:g=DriveOnHeading.Goal();g.target.x=float(value);g.speed=float(speed);g.time_allowance.sec=30
            self.cancel_pending=False;self.behavior_state={'state':'requesting','kind':kind,'value':float(value)}
            if client in (self.fine_driver,self.fine_spinner):self.behavior_state['fine_collision_check']=True
            if fine_region is not None:
                x,y,radius=fine_region
                self.fine_region=[Point32(x=x+radius*math.cos(angle),y=y+radius*math.sin(angle))
                                  for angle in (math.tau*i/32 for i in range(32))]
                self.publish_fine_region(self.fine_region)
            try:
                client.send_goal_async(g).add_done_callback(self.behavior_ack)
            except Exception:
                self.clear_fine_region()
                self.behavior_state['state']='failed'
                raise
        return self.snapshot()
    def on_startup(self,m):
        try:d=json.loads(m.data)
        except ValueError:return
        if isinstance(d,dict):
            with self.lock:self.startup=d;self.startup_seen=time.monotonic()
    def set_fine(self,active,camera,target=None):
        """Called by the object mission every step (10 Hz). Stale (>1 s) means inactive."""
        with self.lock:
            self.fine={'active':bool(active),'camera':str(camera),'target':[float(target[0]),float(target[1])] if target else None}
            self.fine_set=time.monotonic()
            if not self.fine_active():self.clear_fine_region()
    def fine_active(self):
        return bool(self.fine.get('active') and self.fine.get('camera')=='look_down' and time.monotonic()-self.fine_set<1.)
    def publish_fine(self):
        with self.lock:
            fresh=time.monotonic()-self.fine_set<1.
            d={'active':self.fine_active(),'camera':self.fine.get('camera') if fresh else 'unknown',
               'target_map':self.fine.get('target') if fresh else None,'stamp':time.time()}
            if self.fine_region is not None:
                if d['active'] and time.monotonic()-self.fine_set<.4:
                    self.publish_fine_region(self.fine_region)
                else:
                    self.clear_fine_region()
        m=String();m.data=json.dumps(d);self.fine_pub.publish(m)
    def publish_fine_region(self,points):
        msg=PolygonStamped();msg.header.frame_id='odom';msg.header.stamp=self.node.get_clock().now().to_msg()
        msg.polygon.points=points
        self.fine_region_pub.publish(msg)
    def clear_fine_region(self):
        if self.fine_region is not None:
            self.fine_region=None
            self.publish_fine_region([])
    def clear_local(self):
        """Drop marks left in the local costmap (e.g. points taken while the wrist camera moved)."""
        if not self.clear_local_client.service_is_ready():return False
        self.clear_local_client.call_async(ClearEntireCostmap.Request());return True
    def behavior_ack(self,f):
        with self.lock:
            try:
                h=f.result()
                if not h.accepted:raise RuntimeError('동작 요청 거절')
                self.bhandle=h;self.behavior_state['state']='running'
                h.get_result_async().add_done_callback(self.behavior_result)
                if self.cancel_pending:h.cancel_goal_async()
            except Exception as e:
                self.clear_fine_region()
                self.behavior_state.update(state='failed',error=str(e))
    def behavior_result(self,f):
        with self.lock:
            try:
                r=f.result()
                self.behavior_state.update(state='succeeded' if r.status==4 else 'failed',status=r.status,error='동작 오류 코드 '+str(getattr(r.result,'error_code',0)))
            except Exception as e:self.behavior_state.update(state='failed',error=str(e))
            self.bhandle=None
            self.clear_fine_region()
    def nav_ack(self,f,epoch=None):
        with self.lock:
            if epoch is not None and epoch!=self.nav_epoch:return   # superseded by a retarget
            try:
                self.handle=f.result()
                if not self.handle.accepted:self.handle=None;raise RuntimeError('Nav2 목표 거절')
                self.execution['state']='running';self.handle.get_result_async().add_done_callback(lambda f,e=epoch:self.nav_result(f,e))
                if self.cancel_pending:self.handle.cancel_goal_async();self.execution['state']='canceling'
            except Exception as e:self.execution={'state':'failed','error':str(e)}
    def on_feedback(self,msg):
        f=msg.feedback
        with self.lock:self.feedback={'distance_remaining':f.distance_remaining,'recoveries':f.number_of_recoveries,
            'navigation_time_s':f.navigation_time.sec+f.navigation_time.nanosec/1e9}
    def nav_result(self,f,epoch=None):
        with self.lock:
            if epoch is not None and epoch!=self.nav_epoch:return   # the goal a retarget replaced
            try:
                r=f.result()
                error,source=execution_error(r.status,getattr(r.result,'error_msg',''),getattr(r.result,'error_code',0),
                    self.execution_stop_reason or self.drive.get('latch'),self.cancel_pending)
                self.execution.update(state={4:'succeeded',5:'canceled',6:'failed'}.get(r.status,'failed'),
                    status=r.status,error=error,error_source=source,error_code=getattr(r.result,'error_code',0),completed_at=time.time(),
                    stop_reason=self.execution_stop_reason or self.drive.get('latch'),technical_log='')
            except Exception as e:self.execution={'state':'failed','error':str(e),'completed_at':time.time(),'error_source':'exception'}
            self.save_execution()
            started=self.execution.get('started_at')
            if started:
                threading.Thread(target=self.enrich_execution,args=(started,self.execution.get('completed_at',time.time()),self.manager.snapshot().get('invocation')),daemon=True).start()
            self.handle=None;self.plan_token=None
    def enrich_execution(self,started,completed,invocation):
        try:
            log=query_execution_log(started,completed,invocation)
            log=log if log.strip()!='-- No entries --' else ''
            with self.lock:
                if self.execution.get('started_at')!=started:return
                self.execution['technical_log']=log
                context=execution_log_cause(log)
                primary=self.execution.get('error','')
                self.execution['root_cause']=(primary+' 그 전 실행 기록: '+context) if self.execution.get('error_source') in ('safety','cancel') and primary and context and primary!=context else context
                self.save_execution()
        except (OSError,RuntimeError):pass
    def cancel(self):
        with self.lock:
            self.cancel_revision+=1
            self.cancel_pending=True
            self.clear_fine_region()
            if self.base_stop.service_is_ready():self.base_stop.call_async(Trigger.Request())
            if self.handle:self.handle.cancel_goal_async();self.execution['state']='canceling'
            if self.bhandle:self.bhandle.cancel_goal_async()
        return self.snapshot()
    def route(self,h,path):
        if incident_store.route(h,path):return True
        assets={'/nav2/':('nav2.html','text/html; charset=utf-8'),'/nav2/nav2.js':('nav2.js','text/javascript'),'/nav2/nav2.css':('nav2.css','text/css')}
        if path=='/nav2':h.reply(302,b'','text/plain',{'Location':'/nav2/'});return True
        if path in assets:
            name,kind=assets[path];h.reply(200,(ROOT/'static'/name).read_bytes(),kind);return True
        if path not in ('/api/nav2/state','/api/nav2/map','/api/nav2/costmap'):return False
        if not h.session():h.reply(401,{'error':'로그인 필요'});return True
        if path.endswith('/costmap'):
            q=h.path.split('?',1)[1] if '?' in h.path else '';m=re.search(r'(?:^|&)r=([0-9.]+)',q)
            code,body=self.costmap_view(min(10.,max(1.,float(m.group(1)) if m else 4.)));h.reply(code,body);return True
        if path.endswith('/state'):h.reply(200,self.snapshot())
        elif self.png:h.reply(200,self.png,'image/png')
        else:h.reply(503,{'error':'파이프라인 시작 후 지도를 수신합니다.'})
        return True
    def post(self,h,path,data):
        if not path.startswith('/api/nav2/'):return False
        action=path.rsplit('/',1)[1]
        if action=='start':result=self.manager.request('start',data.get('map_id'),data.get('localization_backend','rtabmap'))
        elif action=='stop':self.cancel();result=self.manager.request('stop')
        elif action=='plan':result=self.plan(data)
        elif action=='execute':result=self.execute(data)
        elif action=='cancel':result=self.cancel()
        else:raise ValueError('지원하지 않는 Nav2 작업')
        h.reply(202,result);return True
