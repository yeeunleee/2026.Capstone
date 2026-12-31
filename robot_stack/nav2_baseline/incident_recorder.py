"""Receive-only collision evidence recorder. No velocity, actions, CAN or robot TF output."""
import copy,json,time,threading,os,fcntl,concurrent.futures
from pathlib import Path
from collections import deque,OrderedDict
from datetime import datetime
import cv2,numpy as np,rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from message_filters import Subscriber,ApproximateTimeSynchronizer
from sensor_msgs.msg import Image,CameraInfo
from std_msgs.msg import String
from tf2_ros import Buffer,TransformListener
from scipy.spatial.transform import Rotation
from incident_geometry import depth_array,corresponding_pixels
ROOT=Path(__file__).resolve().parents[1]
RUNS=Path(os.environ.get('NAV_INCIDENT_RUNS',str(ROOT/'control_center/runs/incidents')))
def stamp(m):return m.header.stamp.sec+m.header.stamp.nanosec/1e9
class Recorder(Node):
 def __init__(self):
  super().__init__('collision_evidence_recorder',namespace='navigation');RUNS.mkdir(parents=True,exist_ok=True)
  self.lockfile=(RUNS/'recorder.lock').open('w');fcntl.flock(self.lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
  self.frames=deque(maxlen=60);self.used=OrderedDict();self.goal=None;self.seen=set();self.jobs=0;self.saved=0;self.last_error=None;self.data_lock=threading.RLock();self.pool=concurrent.futures.ThreadPoolExecutor(max_workers=1)
  self.buffer=Buffer();self.listener=TransformListener(self.buffer,self)
  self.subs=[Subscriber(self,t,p,qos_profile=qos_profile_sensor_data) for t,p in [(Image,'/navigation/input/rgb'),(Image,'/navigation/input/depth'),(CameraInfo,'/navigation/input/camera_info')]]
  self.sync=ApproximateTimeSynchronizer(self.subs,8,.03);self.sync.registerCallback(self.frame)
  self.create_subscription(Image,'/navigation/obstacle_input/depth',self.on_used,10)
  self.create_subscription(String,'/navigation/base_control_status',self.on_drive,10)
  self.create_subscription(String,'/nav2_baseline/collision_event',self.event,10)
  self.status=self.create_publisher(String,'collision_evidence_status',10);self.create_timer(1,self.report)
 def frame(self,rgb,depth,info):
  with self.data_lock:self.frames.append((stamp(rgb),rgb,depth,info))
 def on_used(self,m):
  with self.data_lock:
   self.used[round(stamp(m),6)]=m
   while len(self.used)>90:self.used.popitem(last=False)
 def on_drive(self,m):
  try:self.goal=json.loads(m.data).get('active_goal')
  except ValueError:pass
 def event(self,m):
  try:
   e=json.loads(m.data);when=float(e['stamp']);ident=str(e['event_id']);cells=e['cells']
   if not ident.isdigit() or not np.isfinite(when) or not cells:return
   key=str(self.goal or 'idle')+':'+str(int(when)//2)
   with self.data_lock:
    if key in self.seen or self.jobs>=2:return
    self.seen.add(key);self.jobs+=1
    if len(self.seen)>200:self.seen={key}
    choices=[f for f in self.frames if -.03<=when-f[0]<=.35]
    f=min(choices,key=lambda f:abs(when-f[0])) if choices else None
    used=self.used.get(round(stamp(f[2]),6)) if f else None
   T=None;tf_error=None
   if f:
    try:
     t=self.buffer.lookup_transform(e['frame'],f[1].header.frame_id,Time.from_msg(f[1].header.stamp)).transform;T=np.eye(4);q=t.rotation;T[:3,:3]=Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix();T[:3,3]=[t.translation.x,t.translation.y,t.translation.z]
    except Exception as ex:tf_error=str(ex)[:250]
   self.pool.submit(self.save,e,self.goal,f,used,T,tf_error)
  except Exception as ex:self.last_error=str(ex)[:200]
 def save(self,event,goal,frame,used,T,tf_error):
  try:
   ident=event['event_id'];folder=RUNS/ident;folder.mkdir(exist_ok=False)
   try:session=json.loads((ROOT/'nav2_baseline/runs/session.json').read_text())
   except (OSError,ValueError):session={}
   meta={'id':ident,'event_time_iso':datetime.fromtimestamp(event['stamp']).astimezone().isoformat(),'event_stamp':event['stamp'],'event':event,'goal_id':goal,'map_id':session.get('map_id'),'image_available':frame is not None,'tf_error':tf_error,'projection_meaning':'충돌 격자 XY에 들어오는 관측 깊이 픽셀입니다. 누적 비용지도의 실제 생성 원인을 확정하는 표시는 아닙니다.','motion_commands_sent':False}
   if frame:
    _,rgb,depth,info=frame;im=np.ndarray((rgb.height,rgb.width,3),np.uint8,buffer=rgb.data,strides=(rgb.step,3,1)).copy()
    if rgb.encoding=='rgb8':im=cv2.cvtColor(im,cv2.COLOR_RGB2BGR)
    raw=depth_array(depth);filtered=depth_array(used) if used is not None else None;K=np.array(info.k).reshape(3,3)
    cv2.imwrite(str(folder/'rgb.jpg'),im);cv2.imwrite(str(folder/'depth_raw.png'),raw)
    if filtered is not None:cv2.imwrite(str(folder/'depth_used.png'),filtered)
    preview=cv2.applyColorMap((np.clip(raw.astype(float)*.001-.25,0,3.25)/3.25*255).astype(np.uint8),cv2.COLORMAP_TURBO);preview[(raw==0)|(raw>=4000)]=0;cv2.imwrite(str(folder/'depth_preview.jpg'),preview)
    meta.update(rgb_stamp=stamp(rgb),depth_stamp=stamp(depth),event_image_delta_s=event['stamp']-stamp(rgb),depth_used_available=filtered is not None,K=K.tolist(),T_event_camera=T.tolist() if T is not None else None)
    if T is not None:
     raw_hit=corresponding_pixels(raw,K,T,event['cells'],event['resolution']);hit=corresponding_pixels(filtered,K,T,event['cells'],event['resolution']) if filtered is not None else None
     meta.update(matching_raw_pixels=int(raw_hit.sum()),matching_used_pixels=int(hit.sum()) if hit is not None else None)
     annotated=im.copy();show=hit if hit is not None else raw_hit
     if show.any():
      show=cv2.dilate(show.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool);annotated[show]=(.3*annotated[show]+.7*np.array([20,20,255])).astype(np.uint8)
     cv2.imwrite(str(folder/'collision_pixels.jpg'),annotated)
    else:meta['projection_unavailable']='촬영 시각의 좌표 변환을 확보하지 못했습니다.'
   else:meta['image_unavailable']='충돌 시각 ±허용 범위에 촬영된 RGB-D가 없습니다. 현재 영상으로 대체하지 않았습니다.'
   (folder/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
   index=RUNS/'index.json'
   try:rows=json.loads(index.read_text())
   except (OSError,ValueError):rows=[]
   rows.append({'id':ident,'event_stamp':event['stamp'],'map_id':meta['map_id'],'goal_id':goal,'image_available':meta['image_available']});tmp=index.with_suffix('.tmp');tmp.write_text(json.dumps(rows[-200:]));tmp.replace(index);self.saved+=1;self.last_error=None
  except Exception as ex:self.last_error=str(ex)[:200];self.get_logger().error(self.last_error)
  finally:
   with self.data_lock:self.jobs-=1
 def report(self):
  m=String();m.data=json.dumps({'ready':True,'buffered_frames':len(self.frames),'saved':self.saved,'pending':self.jobs,'error':self.last_error,'motion_commands_sent':False});self.status.publish(m)
 def close(self):self.pool.shutdown(wait=True);self.lockfile.close()
def main():
 rclpy.init();n=Recorder()
 try:rclpy.spin(n)
 except KeyboardInterrupt:pass
 finally:
  n.close();n.destroy_node()
  if rclpy.ok():rclpy.shutdown()
if __name__=='__main__':main()
