"""Exact-time obstacle cloud conversion to odom. Publishes no robot commands."""
import argparse,copy,json,time
from collections import deque
import numpy as np

FINE_REGION_MAX_AGE_S = .4


def xyz_view(cloud, raw):
    if cloud.width<=0 or cloud.height<=0 or cloud.width*cloud.height>200000:raise ValueError('cloud size')
    if cloud.row_step<cloud.width*cloud.point_step or len(raw)<cloud.row_step*cloud.height:raise ValueError('cloud layout')
    fields={f.name:f for f in cloud.fields};formats=[];offsets=[]
    for name in ('x','y','z'):
        f=fields.get(name)
        if f is None or f.count!=1 or f.datatype not in (7,8):raise ValueError('XYZ float fields required')
        fmt=('>' if cloud.is_bigendian else '<')+('f4' if f.datatype==7 else 'f8')
        if f.offset<0 or f.offset+np.dtype(fmt).itemsize>cloud.point_step:raise ValueError('XYZ field offset')
        formats.append(fmt);offsets.append(f.offset)
    dtype=np.dtype({'names':['x','y','z'],'formats':formats,'offsets':offsets,'itemsize':cloud.point_step})
    return np.ndarray((cloud.height,cloud.width),dtype=dtype,buffer=raw,strides=(cloud.row_step,cloud.point_step))


def transform_xyz(cloud,rotation,translation):
    """Preserve layout/extra fields/invalid points, transform actual XYZ values."""
    raw=bytearray(cloud.data)
    points=xyz_view(cloud, raw)
    xyz=np.stack([points[n] for n in ('x','y','z')],axis=-1);valid=np.isfinite(xyz).all(axis=-1)
    R=np.asarray(rotation,dtype=float);t=np.asarray(translation,dtype=float)
    if R.shape!=(3,3) or t.shape!=(3,) or not np.isfinite(R).all() or not np.isfinite(t).all():raise ValueError('transform values')
    transformed=xyz[valid]@R.T+t
    for axis,name in enumerate(('x','y','z')):points[name][valid]=transformed[:,axis]
    return raw


def mask_fine_region(cloud, raw, vertices):
    """Invalidate points inside the counterclockwise polygon, keeping the cloud layout."""
    points = xyz_view(cloud, raw)
    x, y = points['x'].astype(float), points['y'].astype(float)
    inside = np.isfinite(x) & np.isfinite(y) & np.isfinite(points['z'])
    with np.errstate(invalid='ignore'):
        for (x0, y0), (x1, y1) in zip(vertices, np.roll(vertices, -1, axis=0)):
            inside &= (x1 - x0) * (y - y0) >= (y1 - y0) * (x - x0)
    removed = int(np.count_nonzero(inside))
    if removed:
        for axis in ('x', 'y', 'z'):
            points[axis][inside] = np.nan
    return removed


def valid_fine_region(vertices):
    if vertices.shape != (32, 2) or not np.isfinite(vertices).all():
        return False
    x, y = (np.roll(vertices, -1, axis=0) - vertices).T
    return bool(np.all(x * np.roll(y, -1) > y * np.roll(x, -1)))


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.time import Time
    from rclpy.qos import qos_profile_sensor_data,QoSProfile,ReliabilityPolicy
    from geometry_msgs.msg import PolygonStamped
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import String
    from tf2_ros import Buffer,TransformListener
    from scipy.spatial.transform import Rotation
    p=argparse.ArgumentParser();p.add_argument('--output',default='/navigation/collision_cloud');p.add_argument('--seconds',type=float,default=0)
    args,ros=p.parse_known_args()
    class Bridge(Node):
        def __init__(self):
            super().__init__('collision_cloud_transform',namespace='navigation')
            self.buffer=Buffer();self.listener=TransformListener(self.buffer,self);self.pending=deque(maxlen=6)
            self.stats={'received':0,'published':0,'waiting_cycles':0,'stale_dropped':0,'queue_dropped':0,'transform_errors':0};self.last_output=None;self.last_reason='waiting_for_cloud'
            self.region = None
            self.last_unmasked = None
            self.masked_points = 0
            self.output=self.create_publisher(PointCloud2,args.output,QoSProfile(depth=2,reliability=ReliabilityPolicy.RELIABLE))
            self.status=self.create_publisher(String,args.output+'_status',10)
            self.create_subscription(PointCloud2,'/navigation/depth_cloud',self.receive,qos_profile_sensor_data)
            self.create_subscription(PolygonStamped, '/navigation/fine_collision_region', self.set_region, 1)
            self.create_timer(.01,self.flush);self.create_timer(.5,self.report)
        def age(self,header):return (self.get_clock().now().nanoseconds-Time.from_msg(header.stamp).nanoseconds)/1e9
        def set_region(self, msg):
            points = msg.polygon.points
            if msg.header.frame_id == 'odom' and len(points) == 32 and 0. <= self.age(msg.header) <= FINE_REGION_MAX_AGE_S:
                vertices = np.asarray([(p.x, p.y) for p in points])
                if valid_fine_region(vertices):
                    self.region = msg.header, vertices
                    return
            self.region = None
            if self.last_unmasked is not None and -.1 <= self.age(self.last_unmasked.header) < .3:
                self.output.publish(self.last_unmasked)
            self.last_unmasked = None
            self.masked_points = 0

        def receive(self,msg):
            self.stats['received']+=1
            if not msg.header.frame_id or not -.1<=self.age(msg.header)<.3:self.stats['stale_dropped']+=1;return
            if len(self.pending)==self.pending.maxlen:self.stats['queue_dropped']+=1
            self.pending.append(msg);self.flush()
        def flush(self):
            while self.pending:
                msg=self.pending[0];age=self.age(msg.header)
                if not -.1<=age<.3:
                    self.pending.popleft();self.stats['stale_dropped']+=1;self.last_reason='observation_tf_timeout';continue
                when=Time.from_msg(msg.header.stamp)
                if not self.buffer.can_transform('odom',msg.header.frame_id,when):
                    self.stats['waiting_cycles']+=1;self.last_reason='waiting_for_exact_observation_tf';break
                self.pending.popleft()
                try:
                    tf=self.buffer.lookup_transform('odom',msg.header.frame_id,when).transform
                    rotation=Rotation.from_quat([tf.rotation.x,tf.rotation.y,tf.rotation.z,tf.rotation.w]).as_matrix()
                    started=time.perf_counter();raw=transform_xyz(msg,rotation,[tf.translation.x,tf.translation.y,tf.translation.z])
                    if self.age(msg.header)>=.3:self.stats['stale_dropped']+=1;continue
                    out=copy.deepcopy(msg);out.header.frame_id='odom'
                    self.last_unmasked = None
                    self.masked_points = 0
                    if self.region is not None and 0. <= self.age(self.region[0]) <= FINE_REGION_MAX_AGE_S:
                        masked = raw.copy()
                        self.masked_points = mask_fine_region(out, masked, self.region[1])
                        if self.masked_points:
                            out.data = raw
                            self.last_unmasked = copy.deepcopy(out)
                            raw = masked
                            out.is_dense = False
                    out.data = raw
                    # Retain exposure timestamp: conversion must not refresh old input.
                    self.output.publish(out);self.stats['published']+=1;self.last_output=time.monotonic()-max(0.,self.age(msg.header));self.last_reason='exact_time_cloud_ready'
                    self.processing_ms=(time.perf_counter()-started)*1000
                except Exception as exc:self.stats['transform_errors']+=1;self.last_reason=str(exc)[:160]
        def report(self):
            d={**self.stats,'reason':self.last_reason,'frame':'odom','preserves_observation_stamp':True,'queue':len(self.pending),'output_age_s':time.monotonic()-self.last_output if self.last_output is not None else None,'processing_ms':getattr(self,'processing_ms',None),'fine_region_masked_points':self.masked_points,'motion_commands_sent':False}
            msg=String();msg.data=json.dumps(d);self.status.publish(msg)
    rclpy.init(args=ros);node=Bridge();started=time.monotonic()
    try:
        while rclpy.ok() and (not args.seconds or time.monotonic()-started<args.seconds):rclpy.spin_once(node,timeout_sec=.01)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
    finally:
        print(json.dumps(node.stats),flush=True);node.destroy_node()
        if rclpy.ok():rclpy.shutdown()

if __name__=='__main__':main()
