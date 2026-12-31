"""RGB-D relocalization; publishes map->odom and status only. No motion APIs."""
import argparse,collections,json,math,os,threading,time
from pathlib import Path
import numpy as np
import message_filters,rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data,QoSProfile,DurabilityPolicy,ReliabilityPolicy
from sensor_msgs.msg import Image,CameraInfo
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from std_msgs.msg import String
from tf2_ros import Buffer,TransformListener,TransformBroadcaster
from contract import CRICA,Confirmation,correction,planar
from observation_store import CaptureWriter,PROTOCOL
import fixes   # 2026-12-08 switchable fixes, fixes.json next to this file; all off = previous behaviour

# Saved-map keyframes were all taken in the arm's drive pose. With the wrist camera lowered (object fine approach)
# a query cannot match and only costs GPU, so queries pause; map->odom is then held at the last verified value
# (odometry carries the robot) for a bounded time. Holding never certifies a pose: 'verified' still expires 30 s
# after the last match, and the drive gate allows only short behaviors in that state (nav2_baseline/drive_gate.py).
CAMERA_POSE_TOL_DEG=12.;CAMERA_POSE_TOL_M=.08
HOLD_MAX_S=240.          # map->odom hold limit counted from the start of the camera pause
HOLD_AFTER_RESUME_S=60.  # keep holding while relocalization reconfirms after the camera is back up

def drive_camera_reference():
    """base_link -> colour optical frame in the saved default (drive) arm pose, from the accepted mount model."""
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'slam_stack'))
    from mount import Mount
    m=Mount();return m.optical(m.reference['joints_deg'])

DEFAULT_POSE=Path(__file__).resolve().parents[1]/'arm_default/config/default_pose.json'

def default_pose_mtime():
    """The operator can switch the default pose (control_center/default_profiles.py); the reference follows the file."""
    try:return DEFAULT_POSE.stat().st_mtime_ns
    except OSError:return None

def camera_pose_deviation(base_camera,reference):
    """(angle between optical axes in degrees, camera position offset in metres)."""
    a,b=base_camera[:3,2],reference[:3,2]
    cos=float(np.clip(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)),-1.,1.))
    return math.degrees(math.acos(cos)),float(np.linalg.norm(base_camera[:3,3]-reference[:3,3]))

# Dead reckoning (2026-11-22): past the 30 s verified window, keep broadcasting the last confirmed map->odom while the
# inputs are healthy, so odometry carries the pose and Nav2 keeps a map frame. Never certifies a pose (verified stays
# False, state stays searching); drive_gate bounds how far the robot may move on it.
DEAD_RECKONING_HOLD_S=600.

# Odometry prior (2026-11-27): while a confirmed map->odom exists, search only keyframes near the predicted base
# position (radius grows with the time since the last match). After PRIOR_GLOBAL_AFTER failed prior queries in a row,
# every PRIOR_GLOBAL_EVERY-th query searches the whole map again, so a wrong lock cannot persist.
PRIOR_MAX_AGE_S=120.;PRIOR_MIN_RADIUS_M=2.;PRIOR_GROWTH_M_S=.1;PRIOR_MAX_RADIUS_M=5.
PRIOR_GLOBAL_AFTER=6;PRIOR_GLOBAL_EVERY=3

def prior_for(transform,last_verified,odom_base,now,failures):
    """Predicted map->base_link (planar) and search radius, or None for a whole-map search."""
    if transform is None or last_verified<=0 or not 0<=now-last_verified<PRIOR_MAX_AGE_S:return None
    if failures>=PRIOR_GLOBAL_AFTER and (failures-PRIOR_GLOBAL_AFTER)%PRIOR_GLOBAL_EVERY==0:return None
    try:base=planar(odom_base)
    except ValueError:return None   # implausible odometry pose: fall back to the whole map
    return {'map_base':np.asarray(transform)@base,
            'radius':min(PRIOR_MAX_RADIUS_M,PRIOR_MIN_RADIUS_M+PRIOR_GROWTH_M_S*(now-last_verified))}

def dead_reckoning_allowed(transform,last_verified,now,hold_s=DEAD_RECKONING_HOLD_S):
    return bool(transform is not None and last_verified>0 and hold_s>0 and 30.<=now-last_verified<hold_s)

def hold_allowed(transform,last_verified,pause_started,resumed_at,now):
    """Hold the last verified map->odom only if localization was valid when the camera left the drive pose."""
    if transform is None or pause_started is None or last_verified<=0:return False
    if pause_started-last_verified>=90. or not 0<=now-pause_started<HOLD_MAX_S:return False   # 30 -> 90 s (2026-12-03): verification is sparse while approaching an object
    return resumed_at is None or 0<=now-resumed_at<HOLD_AFTER_RESUME_S

def stamp(header): return header.stamp.sec+header.stamp.nanosec/1e9

class QueryLog:
    """2026-12-03: one JSON line per relocalization query, for offline review (which mode, which candidates, why they
    failed, where a match put the robot vs. where the estimate was). Never raises into the localizer; stops at 300 MB."""
    MAX_BYTES=300*1024*1024
    def __init__(self,folder,tag):
        self.path=Path(folder)/f"queries-{time.strftime('%Y%m%d-%H%M%S')}-{tag}.jsonl";self.f=None;self.bytes=0;self.dead=False
    def write(self,rec):
        if self.dead:return
        try:
            if self.f is None:self.path.parent.mkdir(exist_ok=True);self.f=open(self.path,'a',encoding='utf-8',buffering=1)
            line=json.dumps(rec,ensure_ascii=False,default=lambda o:o.tolist() if hasattr(o,'tolist') else str(o))+'\n'
            if self.bytes+len(line)>self.MAX_BYTES:
                self.f.write('{"note":"size cap reached; query logging stopped"}\n');self.f.close();self.dead=True;return
            self.f.write(line);self.bytes+=len(line)
        except Exception:self.dead=True

def pose2(M):
    """Planar (x, y, yaw) of a 4x4 transform, rounded; None if unavailable."""
    try:M=np.asarray(M,dtype=float);return [round(float(M[0,3]),3),round(float(M[1,3]),3),round(math.atan2(M[1,0],M[0,0]),4)]
    except Exception:return None

def matrix(transform):
    q=transform.rotation; t=transform.translation
    x,y,z,w=q.x,q.y,q.z,q.w;n=x*x+y*y+z*z+w*w
    if not .9<n<1.1: raise ValueError('invalid TF quaternion')
    x,y,z,w=np.array([x,y,z,w])/math.sqrt(n)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),t.x],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),t.y],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y),t.z],[0,0,0,1.]])

def arrays(rgb,depth):
    if (rgb.width,rgb.height)!=(640,480) or (depth.width,depth.height)!=(640,480): raise ValueError('640×480 입력 필요')
    if rgb.encoding not in ('rgb8','bgr8'): raise ValueError('RGB encoding')
    image=np.ndarray((480,640,3),np.uint8,buffer=rgb.data,strides=(rgb.step,3,1)).copy()
    if rgb.encoding=='rgb8': image=image[:,:,::-1].copy()
    dtype={'16UC1':np.dtype('>u2' if depth.is_bigendian else '<u2'),'32FC1':np.dtype('>f4' if depth.is_bigendian else '<f4')}.get(depth.encoding)
    if dtype is None: raise ValueError('depth encoding')
    dep=np.ndarray((480,640),dtype,buffer=depth.data,strides=(depth.step,dtype.itemsize))
    if depth.encoding=='32FC1': dep=np.nan_to_num(dep,nan=0.,posinf=0.,neginf=0.)*1000.
    return image,np.clip(dep,0,65535).astype(np.uint16)

class Localizer(Node):
    def __init__(self,args):
        super().__init__('crica_efficient_localization',namespace='navigation')
        self.capture=None
        self.args=args;self.lock=threading.RLock();self.closed=threading.Event();self.latest=None
        self.flags,self.fixes_note=fixes.load();self.any_fix=any(v not in (False,'off') for v in self.flags.values())
        self.mode_gate=fixes.CameraModeGate(self.flags['camera_mode_gate'],self.flags['unknown_means_pause'])
        self.confirm=Confirmation(self.flags['close_at_robot']);self.last_input=0.;self.last_queued=0.;self.guard={};self.guard_seen=0.;self.hybrid={};self.hybrid_seen=0.;self.odom_seen=0.;self.last_odom=None;self.reset_epoch=0
        self.state={'state':'loading_models','message':'위치 인식 모델을 준비합니다.'};self.pairs=[]
        self.camera_paused=False;self.pause_started=None;self.resumed_at=None;self.camera_deviation=None
        self.prior_failures=0
        self.buffer=Buffer();self.listener=TransformListener(self.buffer,self)
        self.tf=None if args.shadow else TransformBroadcaster(self)
        topic='/navigation/localization_shadow_status' if args.shadow else '/navigation/localization_status'
        self.status_pub=self.create_publisher(String,topic,10)
        self.create_subscription(String,'/navigation/input_status',lambda m:self.on_status('guard',m),10)
        self.create_subscription(String,'/navigation/hybrid_status',lambda m:self.on_status('hybrid',m),10)
        self.create_subscription(Odometry,'/odom',self.on_odom,qos_profile_sensor_data)
        if self.flags['camera_mode_gate']:   # F1a: latched mode set by whoever moves the arm off the drive pose
            latched=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE)
            self.create_subscription(String,fixes.CAMERA_MODE_TOPIC,self.on_camera_mode,latched)
        if self.fixes_note!='ok':self.get_logger().warning(self.fixes_note)
        elif self.any_fix:self.get_logger().info('fixes: '+json.dumps(self.flags))
        topics=[(Image,'/navigation/input/rgb'),(Image,'/navigation/input/depth'),(CameraInfo,'/navigation/input/camera_info')]
        self.inputs=[message_filters.Subscriber(self,typ,topic,qos_profile=qos_profile_sensor_data) for typ,topic in topics]
        self.sync=message_filters.ApproximateTimeSynchronizer(self.inputs,6,.03);self.sync.registerCallback(self.receive)
        self.create_timer(.05,self.broadcast);self.create_timer(.5,self.report)
        self.worker=threading.Thread(target=self.work,daemon=True);self.worker.start()

    def now_s(self): return self.get_clock().now().nanoseconds/1e9
    def progress(self,**kw):
        with self.lock: self.state=kw

    def on_status(self,name,msg):
        try:
            d=json.loads(msg.data)
            if not isinstance(d,dict):return
        except ValueError:return
        with self.lock:
            setattr(self,name,d);setattr(self,name+'_seen',time.monotonic())
            if name=='hybrid' and d.get('wheel_valid') is not True:
                self.confirm.clear();self.reset_epoch+=1

    def on_camera_mode(self,msg):
        parsed=fixes.parse_mode(msg.data)
        with self.lock:self.mode_gate.update(parsed)

    def on_odom(self,msg):
        now=self.now_s(); age=now-stamp(msg.header)
        if msg.header.frame_id!='odom' or msg.child_frame_id!='base_link' or not -.1<=age<.4:return
        p=msg.pose.pose
        current=(p.position.x,p.position.y,math.atan2(2*(p.orientation.w*p.orientation.z+p.orientation.x*p.orientation.y),1-2*(p.orientation.y**2+p.orientation.z**2)),stamp(msg.header))
        with self.lock:
            if self.last_odom:
                x,y,a,t=self.last_odom; dt=current[3]-t
                delta=abs(math.atan2(math.sin(current[2]-a),math.cos(current[2]-a)))
                if dt<0 or (0<dt<1 and (math.hypot(current[0]-x,current[1]-y)>.4 or delta>.5)):
                    self.confirm.clear();self.reset_epoch+=1
            self.last_odom=current;self.odom_seen=time.monotonic()-max(0.,age)

    def healthy(self):
        now=time.monotonic()
        return (now-self.odom_seen<.4 and now-self.hybrid_seen<1.5 and self.hybrid.get('wheel_valid') is True
                and now-self.guard_seen<1.5 and self.guard.get('arm_allowed',self.guard.get('allowed')) is True
                and now-self.last_input<1.5)

    def health_problems(self):
        """Which healthy() condition fails (detailed log only)."""
        now=time.monotonic();bad=[]
        if now-self.odom_seen>=.4:bad.append('odom_stale')
        if now-self.hybrid_seen>=1.5:bad.append('hybrid_stale')
        elif self.hybrid.get('wheel_valid') is not True:bad.append('wheel_invalid')
        if now-self.guard_seen>=1.5:bad.append('guard_stale')
        elif self.guard.get('arm_allowed',self.guard.get('allowed')) is not True:bad.append('guard_not_allowed')
        if now-self.last_input>=1.5:bad.append('rgbd_stale')
        return bad

    def receive(self,rgb,dep,info):
        t=stamp(rgb.header);age=self.now_s()-t
        if not -.1<=age<.6 or abs(t-stamp(dep.header))>.003:return
        if rgb.header.frame_id!=dep.header.frame_id or rgb.header.frame_id!=info.header.frame_id:return
        if (info.width,info.height)!=(640,480) or info.k[0]<=0 or info.k[4]<=0:return
        with self.lock:
            self.last_input=time.monotonic()-max(0.,age)
            if t<=self.last_queued or t-self.last_queued<.45:return
            self.last_queued=t;self.latest=(rgb,dep,info,self.reset_epoch)

    def work(self):
        try:
            from engine import Engine
            engine=Engine(self.args.map_id,self.progress,self.flags)
            self.qlog=QueryLog(Path(__file__).resolve().parent/'runs',('shadow-' if self.args.shadow else '')+str(os.getpid()))
            self.qlog.write({'event':'start','wall':round(time.time(),3),'map_id':self.args.map_id,'session':self.args.session,
                             'keyframes':len(engine.rows),'map_keyframes':getattr(engine,'n_base',None),'no_prior':bool(self.args.no_prior),
                             **({'fixes':self.flags,'fixes_note':self.fixes_note} if self.any_fix or self.fixes_note!='ok' else {})})
            if not self.args.shadow:
                self.capture=CaptureWriter(Path(__file__).resolve().parents[1]/'slam_stack/maps',self.args.map_id,engine.sha256,self.args.session)
            reference_mtime=default_pose_mtime()
            try:reference=drive_camera_reference()
            except Exception as exc:
                reference=None;self.get_logger().error('drive camera reference unavailable, camera pause disabled: '+str(exc)[:200])
            self.progress(state='waiting_for_input',message='동기 RGB-D 입력을 기다립니다.',keyframes=len(engine.rows))
            log=self.flags['log_extra'];skips=collections.Counter();skips_since=time.monotonic()
            def skip(reason):
                nonlocal skips_since
                if not log:return
                skips[reason]+=1
                if time.monotonic()-skips_since>=10.:   # detailed log: why frames did not become queries, every 10 s
                    self.qlog.write({'event':'skips','wall':round(time.time(),3),'window_s':round(time.monotonic()-skips_since,1),'counts':dict(skips)})
                    skips.clear();skips_since=time.monotonic()
            while not self.closed.wait(.01):
                with self.lock: item=self.latest;self.latest=None
                if item is None:continue
                rgb,dep,info,epoch=item;t=stamp(rgb.header)
                with self.lock:
                    if not self.healthy() or self.now_s()-t>.7:
                        for reason in (self.health_problems() or ['frame_too_old']):skip(reason)
                        continue
                skip('queried_or_paused')
                try:
                    # Exact observation-time transforms; never substitute latest wrist pose.
                    when=Time.from_msg(rgb.header.stamp)
                    base_camera=matrix(self.buffer.lookup_transform('base_link',rgb.header.frame_id,when).transform)
                    odom_base=matrix(self.buffer.lookup_transform('odom','base_link',when).transform)
                    if default_pose_mtime()!=reference_mtime:
                        reference_mtime=default_pose_mtime()
                        try:reference=drive_camera_reference();self.get_logger().info('drive camera reference reloaded: default pose changed')
                        except Exception as exc:self.get_logger().error('drive camera reference reload failed: '+str(exc)[:200])
                    angle=offset=None
                    if reference is not None:angle,offset=camera_pose_deviation(base_camera,reference)
                    with self.lock:
                        if angle is not None:self.camera_deviation=(round(angle,1),round(offset,3))
                        mode_pause,mode_reason=self.mode_gate.pause(angle,t)   # F1a; never pauses while the flag is off
                        angle_pause=angle is not None and (angle>CAMERA_POSE_TOL_DEG or offset>CAMERA_POSE_TOL_M)
                        if angle_pause or mode_pause:
                            if not self.camera_paused:
                                self.camera_paused=True;self.pause_started=t;self.resumed_at=None
                                if log:self.qlog.write({'event':'camera_pause','t':round(t,3),'wall':round(time.time(),3),'by':'angle' if angle_pause else 'mode',
                                                        'reason':mode_reason,'camera_deviation':self.camera_deviation,'camera_mode':self.mode_gate.snapshot()})
                            self.state={'state':'camera_paused','message':'카메라가 주행 자세가 아니라 저장 지도 비교를 쉽니다.' if angle_pause
                                        else f'{mode_reason}라 저장 지도 비교를 쉽니다.',
                                        'camera_deviation_deg':None if angle is None else round(angle,1),
                                        'camera_offset_m':None if offset is None else round(offset,3),'keyframes':len(engine.rows)}
                            if mode_pause and not angle_pause:self.state['pause_reason']=mode_reason
                            continue
                        if self.camera_paused:
                            self.camera_paused=False;self.resumed_at=t
                            if log:self.qlog.write({'event':'camera_resume','t':round(t,3),'wall':round(time.time(),3),'paused_s':round(t-(self.pause_started or t),1),
                                                    'camera_deviation':self.camera_deviation})
                    image,depth=arrays(rgb,dep);began=time.perf_counter()
                    with self.lock:
                        prior=None if self.args.no_prior else prior_for(self.confirm.transform,self.confirm.last_stamp,odom_base,t,self.prior_failures)
                    map_camera,pairs=engine.query(image,depth,np.asarray(info.k).reshape(3,3),prior)
                    elapsed=1000*(time.perf_counter()-began)
                    cams=[c.pop('_map_camera',None) for c in pairs]   # engine adds it only with log_extra; never published
                    with self.lock:
                        self.pairs=pairs
                        if epoch!=self.reset_epoch or not self.healthy() or self.now_s()-t>1.5:
                            self.state={'state':'stale_result','message':'오래되거나 odometry 초기화 전 관측은 사용하지 않습니다.'}
                            if log:self.qlog.write({'event':'stale_result','t':round(t,3),'wall':round(time.time(),3),'age_s':round(self.now_s()-t,2),
                                                    'epoch_changed':epoch!=self.reset_epoch,'health':self.health_problems(),'matched':map_camera is not None})
                            continue
                        accepted=False;est=None if self.confirm.transform is None else np.asarray(self.confirm.transform)@odom_base
                        check=None
                        if map_camera is not None:
                            fix=correction(map_camera,odom_base,base_camera)
                            accepted=self.confirm.offer(fix,t,odom_base)   # F2 compares at the robot when close_at_robot
                            if self.flags['log_extra'] and self.confirm.last_check and self.confirm.last_check[1] is not None:
                                kind,ref=self.confirm.last_check
                                try:check={'kind':kind,'origin':fixes.delta_planar(ref,fix),'robot':fixes.delta_planar(ref,fix,planar(odom_base))}
                                except Exception:check={'kind':kind,'origin':fixes.delta_planar(ref,fix)}
                        if prior is not None:self.prior_failures=0 if accepted else self.prior_failures+1
                        elif accepted:self.prior_failures=0
                        elif self.prior_failures>=PRIOR_GLOBAL_AFTER:self.prior_failures+=1
                        if accepted:self.pause_started=None;self.resumed_at=None   # relocalized: the hold is over
                        self.state={'state':'tracking' if accepted else ('confirming' if map_camera is not None else 'searching'),
                                    'message':'위치 검증 완료' if accepted else ('일관된 추가 관측 확인 중' if map_camera is not None else '저장 지도 후보의 기하 검증 중'),
                                    'inference_ms':elapsed,'observation_stamp':t,'candidates':pairs,'keyframes':len(engine.rows),
                                    'query_mode':'global' if prior is None else 'prior','prior_radius_m':None if prior is None else round(prior['radius'],2)}
                        rec={'t':round(t,3),'wall':round(time.time(),3),'mode':'global' if prior is None else 'prior',
                             'prior_radius_m':None if prior is None else round(prior['radius'],2),'prior_pose':None if prior is None else pose2(prior['map_base']),
                             'prior_failures':self.prior_failures,'inference_ms':round(elapsed,1),'result':self.state['state'],'accepted':bool(accepted),
                             'match_pose':None if map_camera is None else pose2(np.asarray(map_camera)@np.linalg.inv(base_camera)),
                             'est_pose':None if est is None else pose2(est),'candidates':pairs}
                        if self.flags['log_extra']:   # F0 + detailed log
                            if check is not None:check['reason']=self.confirm.last_reason
                            elif map_camera is not None:check={'reason':self.confirm.last_reason}
                            inv=np.linalg.inv(base_camera);e=pose2(est) if est is not None else None
                            for c,M in zip(pairs,cams):
                                if M is None:continue
                                cp=pose2(np.asarray(M)@inv);c['cand_pose']=cp
                                if e and cp:c['cand_err_m']=round(math.hypot(cp[0]-e[0],cp[1]-e[1]),2);c['cand_err_deg']=round(abs(math.degrees(math.atan2(math.sin(cp[2]-e[2]),math.cos(cp[2]-e[2])))),1)
                            rec.update(camera_deviation=self.camera_deviation,camera_mode=self.mode_gate.snapshot(),confirm_check=check,
                                       fixes_on=[k for k,v in self.flags.items() if v not in (False,'off')],
                                       odom_pose=pose2(odom_base),last_match_age_s=None if self.confirm.last_stamp<=0 else round(t-self.confirm.last_stamp,1),
                                       pending_age_s=None if self.confirm.pending is None else round(t-self.confirm.pending_stamp,2),
                                       vpr_top=getattr(engine,'last_vpr',None),f6_dropped=getattr(engine,'last_dropped',None) or None,
                                       odom_state=self.hybrid.get('state'))
                            # 2026-12-10 VPR quantitative log: retrieval-only time and image sharpness (motion blur at 2x)
                            try:
                                g=image[:352:2,::2].mean(axis=2,dtype=np.float32)
                                lap=g[1:-1,1:-1]*4-g[:-2,1:-1]-g[2:,1:-1]-g[1:-1,:-2]-g[1:-1,2:]
                                rec.update(vpr_ms=getattr(engine,'last_vpr_ms',None),sharpness=round(float(lap.var()),1),
                                           query_age_s=round(self.now_s()-t,3))
                            except Exception:pass
                    self.qlog.write(rec)
                    if accepted and self.capture:
                        try:self.capture.offer(image,depth,np.asarray(info.k).reshape(3,3),map_camera,base_camera,t)
                        except Exception as exc:self.capture.note='누적 오류: '+str(exc)[:160]
                except Exception as exc:
                    self.progress(state='input_or_geometry_error',message=str(exc)[:250])
                    skip('error: '+type(exc).__name__+': '+str(exc)[:60])
        except Exception as exc:
            self.progress(state='error',message='위치 인식 시작 실패: '+str(exc)[:250]);self.get_logger().error(str(exc))

    def tracking(self):
        return bool(self.confirm.transform is not None and 0<=self.now_s()-self.confirm.last_stamp<30 and self.healthy())

    def holding(self):
        return bool(not self.tracking() and self.healthy() and
                    hold_allowed(self.confirm.transform,self.confirm.last_stamp,self.pause_started,self.resumed_at,self.now_s()))

    def dead_reckoning(self):
        return bool(not self.tracking() and not self.holding() and self.healthy() and
                    dead_reckoning_allowed(self.confirm.transform,self.confirm.last_stamp,self.now_s(),getattr(self.args,'dead_reckoning_hold_s',DEAD_RECKONING_HOLD_S)))

    def broadcast(self):
        with self.lock:
            if self.tf is None or not (self.tracking() or self.holding() or self.dead_reckoning()):return
            transform=self.confirm.transform.copy()
        a=math.atan2(transform[1,0],transform[0,0]);m=TransformStamped()
        m.header.stamp=self.get_clock().now().to_msg();m.header.frame_id='map';m.child_frame_id='odom'
        m.transform.translation.x=float(transform[0,3]);m.transform.translation.y=float(transform[1,3])
        m.transform.rotation.z=math.sin(a/2);m.transform.rotation.w=math.cos(a/2);self.tf.sendTransform(m)

    def report(self):
        with self.lock:
            valid=self.tracking();pose_verified=bool(self.confirm.transform is not None and 0<=self.now_s()-self.confirm.last_stamp<30);input_healthy=self.healthy();d={**self.state,'state':'tracking' if valid else self.state['state'],
                'verified':valid,'pose_verified':pose_verified,'input_healthy':input_healthy,'input_ages_s':{'odom':time.monotonic()-self.odom_seen,'hybrid':time.monotonic()-self.hybrid_seen,'guard':time.monotonic()-self.guard_seen,'rgbd':time.monotonic()-self.last_input},'backend':CRICA,'session':self.args.session,'map_id':self.args.map_id,'stamp':self.now_s(),
                'last_verified_stamp':self.confirm.last_stamp,'shadow':self.args.shadow,
                'camera_paused':self.camera_paused,'pause_started_stamp':self.pause_started,'resumed_stamp':self.resumed_at,
                'holding_map_odom':self.holding(),'dead_reckoning_hold':self.dead_reckoning(),'camera_deviation':self.camera_deviation,
                'capture_protocol':PROTOCOL if self.capture else None,'capture_note':self.capture.note if self.capture else '누적 준비 중'}
            if self.any_fix:d.update(fixes=self.flags,camera_mode=self.mode_gate.snapshot())
            if not valid and (d['state']=='tracking' or (pose_verified and not input_healthy)):d.update(state='waiting_for_fresh_input',message='최신 입력 또는 추가 지도 검증 대기')
        msg=String();msg.data=json.dumps(d,ensure_ascii=False);self.status_pub.publish(msg)
        folder=Path(__file__).resolve().parent/'runs';folder.mkdir(exist_ok=True)
        target=folder/('isolated-status.json' if self.args.session.startswith('isolated-') else ('shadow-status.json' if self.args.shadow else 'status.json'));temp=target.with_suffix('.tmp')
        temp.write_text(msg.data);temp.replace(target)

def main():
    p=argparse.ArgumentParser();p.add_argument('--map-id',required=True);p.add_argument('--session',required=True);p.add_argument('--shadow',action='store_true');p.add_argument('--seconds',type=float,default=0)
    p.add_argument('--dead-reckoning-hold-s',type=float,default=DEAD_RECKONING_HOLD_S)
    p.add_argument('--no-prior',action='store_true',help='always search the whole saved map (pre-2026-11-27 behaviour)')
    args,ros=p.parse_known_args();rclpy.init(args=ros);node=Localizer(args);start=time.monotonic()
    try:
        while rclpy.ok() and (not args.seconds or time.monotonic()-start<args.seconds):rclpy.spin_once(node,timeout_sec=.1)
    finally:
        node.closed.set();node.worker.join(timeout=2)
        if node.capture:node.capture.close()
        node.destroy_node();rclpy.shutdown()

if __name__=='__main__':main()
