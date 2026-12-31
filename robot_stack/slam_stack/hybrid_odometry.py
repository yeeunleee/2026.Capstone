"""Wheel odometry with optional verified SuperPoint/LightGlue corrections.

Publishes poses/status only. No cmd_vel, action clients, or CAN transmission.
Wheel owns the time base; missing/stale wheels stop output. Visual loss keeps
wheel propagation. Re-seeding from wheels is local tracking, not map relocalization.
"""
import copy, json, math, os, threading, time
from collections import deque
from pathlib import Path
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image,CameraInfo
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from std_msgs.msg import String
from tf2_ros import Buffer,TransformListener,TransformBroadcaster
from tf2_msgs.msg import TFMessage
from message_filters import Subscriber,ApproximateTimeSynchronizer
from hybrid_core import Correction,delta,interpolate,matrix,pose,visual_base_pose

def stamp(msg):return msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
def quaternion_matrix(q):
    x,y,z,w=q.x,q.y,q.z,q.w
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)], [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)], [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def wheel_pose(m):
    p=m.pose.pose;q=p.orientation
    return np.array([p.position.x,p.position.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))])

class Hybrid(Node):
    def __init__(self):
        super().__init__('hybrid_odometry',namespace='navigation')
        defaults={'wheel_topic':'/navigation/wheel_odom','output_topic':'/odom','output_frame':'odom','publish_tf':True,'status_topic':'/navigation/hybrid_status','keypoints':2048,'max_visual_hz':10.0,'synthetic':False}
        for k,v in defaults.items():self.declare_parameter(k,v)
        self.p={k:self.get_parameter(k).value for k in defaults}
        if self.p['synthetic'] and os.environ.get('ROS_DOMAIN_ID')!='91':raise RuntimeError('Synthetic mode requires ROS_DOMAIN_ID=91')
        conflicts=[]
        probe=self.create_subscription(TFMessage,'/tf',lambda m:conflicts.extend(t for t in m.transforms if t.header.frame_id==self.p['output_frame'] and t.child_frame_id=='base_link'),10)
        deadline=time.monotonic()+1.2
        while time.monotonic()<deadline:rclpy.spin_once(self,timeout_sec=.05)
        self.destroy_subscription(probe)
        if self.count_publishers(self.p['output_topic']) or (self.p['publish_tf'] and conflicts):raise RuntimeError('Existing output odometry/TF owner detected')
        self.lock=threading.RLock();self.history=deque(maxlen=600);self.correction=Correction()
        self.latest=None;self.wheel_stamp=None;self.fault=None;self.last_image_stamp=None;self.last_good=None
        self.model_ready=False;self.model_error=None;self.shutdown_event=threading.Event();self.image_event=threading.Event()
        self.stats={'visual_checked':0,'visual_accepted':0,'visual_rejected':0,'keyframes':0,'inliers':0,'latency_ms':None,'reason':'모델 준비 중','consecutive':0,'reseeds':0,'outputs':0}
        self.buffer=Buffer();self.listener=TransformListener(self.buffer,self)
        self.pub=self.create_publisher(Odometry,self.p['output_topic'],10)
        self.status_pub=self.create_publisher(String,self.p['status_topic'],10)
        self.tf=TransformBroadcaster(self) if self.p['publish_tf'] else None
        self.create_subscription(Odometry,self.p['wheel_topic'],self.wheel,qos_profile_sensor_data)
        self.create_subscription(String,'/navigation/wheel_odom_status',self.wheel_health,10)
        self.subs=[Subscriber(self,t,n,qos_profile=qos_profile_sensor_data) for t,n in [(Image,'/navigation/input/rgb'),(Image,'/navigation/input/depth'),(CameraInfo,'/navigation/input/camera_info')]]
        self.sync=ApproximateTimeSynchronizer(self.subs,10,.03);self.sync.registerCallback(self.image)
        self.worker=threading.Thread(target=self.visual,daemon=True);self.worker.start()
        self.create_timer(.25,self.report)

    def wheel_health(self,msg):
        try:data=json.loads(msg.data)
        except (ValueError,TypeError):return
        if data.get('fault'):
            with self.lock:self.fault='바퀴 입력 오류: '+str(data['fault'])

    def now(self):return self.get_clock().now().nanoseconds*1e-9
    def wheel(self,msg):
        t=stamp(msg);p=wheel_pose(msg);age=self.now()-t
        with self.lock:
            if self.fault:return
            if not -.05<=age<=.25 or not np.all(np.isfinite(p)):return
            if self.wheel_stamp is not None:
                dt=t-self.wheel_stamp
                if dt<=0:self.fault='바퀴 시각 역전 · 지도 세션을 다시 시작하세요';return
                # Wheel poses already integrate every kernel-timestamped CAN sample.
                # DDS callback delay alone is not lost physical motion; upstream faults
                # are latched separately by wheel_health, never filled by extrapolation.
                change=delta(p,self.history[-1][1])
                if np.linalg.norm(change[:2])>max(.15,6*dt) or abs(change[2])>max(.15,6*dt):self.fault='바퀴 위치 불연속';return
            self.history.append((t,p));self.wheel_stamp=t
            corrected=self.correction.step(t,p);self.stats['outputs']+=1
            last_good=self.last_good
        out=copy.deepcopy(msg);out.header.frame_id=self.p['output_frame'];out.child_frame_id='base_link'
        out.pose.pose.position.x=float(corrected[0]);out.pose.pose.position.y=float(corrected[1]);out.pose.pose.position.z=0.
        q=out.pose.pose.orientation;q.x=q.y=0.;q.z=math.sin(corrected[2]/2);q.w=math.cos(corrected[2]/2)
        # Keep conservative wheel covariance; never invent certainty after a correction.
        visual_age=30. if last_good is None else min(30.,max(0,t-last_good))
        for i in [0,7,35]:out.pose.covariance[i]+=visual_age*.002
        self.pub.publish(out)
        if self.tf:
            tf=TransformStamped();tf.header=out.header;tf.child_frame_id='base_link'
            tf.transform.translation.x=float(corrected[0]);tf.transform.translation.y=float(corrected[1]);tf.transform.rotation=q
            self.tf.sendTransform(tf)

    def image(self,rgb,depth,info):
        t=stamp(rgb)
        if rgb.encoding not in ('rgb8','bgr8') or depth.encoding not in ('16UC1','mono16'):return
        if (rgb.width,rgb.height)!=(640,480) or (depth.width,depth.height)!=(640,480) or info.k[0]<=0:return
        if rgb.header.frame_id!=depth.header.frame_id or rgb.header.frame_id!=info.header.frame_id:return
        if abs(t-stamp(depth))>.03 or not -.05<=self.now()-t<=.4:return
        with self.lock:
            if self.last_image_stamp is not None and t<=self.last_image_stamp:return
            self.last_image_stamp=t;self.latest=(rgb,depth,info);self.image_event.set()

    def mount(self,frame,t):
        tr=self.buffer.lookup_transform('base_link',frame,Time(seconds=t)).transform
        T=np.eye(4);T[:3,:3]=quaternion_matrix(tr.rotation);T[:3,3]=[tr.translation.x,tr.translation.y,tr.translation.z];return T

    def visual(self):
        try:
            os.environ.setdefault('TORCH_HOME',str(Path(__file__).resolve().parents[1]/'slam_benchmark/models'))
            from learned_frontend import Learned,geometry
            cv2.setNumThreads(2);model=Learned(self.p['keypoints'])
            # Warm-up outside the wheel callback so CAN timing is unaffected.
            warm=np.zeros((360,640),np.uint8);model.extract(warm);model.sync()
            with self.lock:self.model_ready=True
            keys=deque(maxlen=8);last_processed=-1.;last_reseed=-1.
            while not self.shutdown_event.is_set():
                self.image_event.wait(.2);self.image_event.clear()
                with self.lock:
                    item=self.latest;self.latest=None;hist=list(self.history);fault=self.fault
                if item is None or fault:continue
                rgb,dep,info=item;t=stamp(rgb)
                if t-last_processed<1/self.p['max_visual_hz']-.002:continue
                last_processed=t;W=interpolate(hist,t)
                if W is None or self.now()-t>.45:continue
                try:B=self.mount(rgb.header.frame_id,t)
                except Exception:
                    with self.lock:self.stats['reason']='이미지 시각의 팔·카메라 변환 대기'
                    continue
                start=time.perf_counter()
                image=np.ndarray((480,640,3),np.uint8,buffer=rgb.data,strides=(rgb.step,3,1))
                gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY if rgb.encoding=='rgb8' else cv2.COLOR_BGR2GRAY)[:360]
                depth=np.ndarray((480,640),dtype='>u2' if dep.is_bigendian else '<u2',buffer=dep.data,strides=(dep.step,2)).astype(np.uint16)
                K=np.array(info.k).reshape(3,3);feat=model.extract(gray,depth);model.sync();n=int(feat['keypoints'].shape[1])
                with self.lock:H=self.correction.corrected(W)
                current={'stamp':t,'W':W,'H':H,'B':B,'feat':feat,'depth':depth,'K':K}
                if not keys:
                    if n>=40:keys.append(current);last_reseed=t
                    with self.lock:self.stats['reason']='영상 기준 관측 준비 · 바퀴 추정';self.stats['keyframes']=len(keys)
                    continue
                # Prefer the most recent reference, then up to two wheel-near references.
                candidates=[keys[-1]]+sorted(list(keys)[:-1],key=lambda k:np.linalg.norm(delta(W,k['W'])[:2])+abs(delta(W,k['W'])[2]))
                accepted=False;reason='영상 대응점 부족';inliers=0;best=None
                for key in candidates[:3]:
                    dt=t-key['stamp']
                    if dt<=.02 or dt>12 or np.linalg.norm(delta(W,key['W'])[:2])>2.5 or abs(delta(W,key['W'])[2])>1.2:continue
                    if not np.allclose(key['K'],K,atol=.01):continue
                    p0,p1=model.match(key['feat'],feat)
                    g=geometry(p0,p1,key['depth'],depth,K,dt);inliers=max(inliers,g.get('inliers',0))
                    if not g['accepted'] or g.get('inliers',0)<30:reason='영상 기하 검증 실패: '+g['reason'];continue
                    V=visual_base_pose(key['H'],key['B'],B,np.array(g['R']),np.array(g['t']))
                    if V is None:reason='영상 이동의 높이·기울기 불일치';continue
                    innovation=delta(V,H)
                    if np.linalg.norm(innovation[:2])>.20 or abs(innovation[2])>.18:reason='영상·바퀴 이동 불일치';continue
                    if self.now()-t>.5:reason='영상 처리 지연';break
                    accepted=True;best=V;break
                with self.lock:
                    s=self.stats;s['visual_checked']+=1;s['inliers']=inliers
                    if accepted:
                        s['consecutive']+=1
                        # Require two consecutive verified observations after a loss.
                        if s['consecutive']>=2 and self.correction.observe(best,W):
                            self.last_good=t;s['visual_accepted']+=1;s['reason']='영상 보정 정상'
                        else:s['reason']='영상 재검증 중 · 바퀴 추정'
                    else:s['consecutive']=0;s['visual_rejected']+=1;s['reason']=reason
                    s['latency_ms']=round((time.perf_counter()-start)*1000,1)
                    current['H']=self.correction.corrected(W)
                movement=delta(W,keys[-1]['W'])
                if accepted and (t-keys[-1]['stamp']>.4 or np.linalg.norm(movement[:2])>.12 or abs(movement[2])>.12):keys.append(current)
                elif not accepted and n>=40 and t-last_reseed>2.:
                    # Anchor a new local reference to measured wheel pose; no map reset.
                    keys.append(current);last_reseed=t
                    with self.lock:self.stats['reseeds']+=1
                with self.lock:self.stats['keyframes']=len(keys)
        except Exception as e:
            self.get_logger().error('Visual worker unavailable: '+str(e))
            with self.lock:self.model_error=str(e)[:250];self.stats['reason']='영상 처리 오류 · 바퀴 추정 유지'

    def report(self):
        now=self.now()
        with self.lock:
            wa=None if self.wheel_stamp is None else now-self.wheel_stamp
            va=None if self.last_good is None else max(0,now-self.last_good)
            valid=wa is not None and -.05<=wa<=.25 and not self.fault
            visual=valid and self.model_error is None and va is not None and va<.8 and self.stats['consecutive']>=2
            state='unavailable' if not valid else 'visual_corrected' if visual else 'wheel_only'
            data={'mode':'hybrid','state':state,'wheel_valid':valid,'wheel_age_s':wa,'visual_age_s':va,'model_ready':self.model_ready,'model_error':self.model_error,'fault':self.fault,'stamp':now,'source':'SuperPoint + LightGlue + Scout wheel feedback','method':'bounded planar complementary correction; no IMU fusion; local re-seeding is not map relocalization','motion_commands_sent':False,**self.stats}
        msg=String();msg.data=json.dumps(data);self.status_pub.publish(msg)

def main():
    rclpy.init();node=None
    try:
        node=Hybrid();rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        if node:node.shutdown_event.set();node.image_event.set();node.worker.join(timeout=3);node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
if __name__=='__main__':main()
