"""Compare YOLO and floor-depth candidates on the same RGB exposure."""
import copy
import json
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,ReliabilityPolicy
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, CompressedImage
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from yolo_msgs.msg import DetectionArray
from cv_bridge import CvBridge, CvBridgeError
from message_filters import ApproximateTimeSynchronizer, Subscriber, TimeSynchronizer
from depth_candidates import find_depth_candidates
from detection_overlay import annotate


class DetectionVisualizer(Node):
    def __init__(self):
        super().__init__('detection_rgb_view',namespace='perception')
        self.bridge=CvBridge();self.sequence=0;self.last_emit=0.;self.last_error=0.
        self.image_pub=self.create_publisher(CompressedImage,'annotated_rgb/compressed',1)
        self.meta_pub=self.create_publisher(String,'annotated_rgb/meta',1)
        qos=QoSProfile(depth=10,reliability=ReliabilityPolicy.RELIABLE)
        self.rgb=Subscriber(self,Image,'/perception/input/rgb',qos_profile=qos)
        self.boxes=Subscriber(self,DetectionArray,'/perception/yolo/detections',qos_profile=qos)
        self.depth = Subscriber(self, Image, '/perception/input/depth', qos_profile=qos)
        self.info = Subscriber(self, CameraInfo, '/perception/input/camera_info', qos_profile=qos)
        self.depth_frames = deque(maxlen=8)
        self.depth_sync = ApproximateTimeSynchronizer([self.rgb, self.depth, self.info], 8, 0.025)
        self.depth_sync.registerCallback(self.save_depth)
        self.sync=TimeSynchronizer([self.rgb,self.boxes],10);self.sync.registerCallback(self.receive)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)

    def save_depth(self, rgb, depth, info):
        if rgb.header.frame_id == depth.header.frame_id == info.header.frame_id:
            self.depth_frames.append((rgb.header.stamp, rgb.header.frame_id, depth, info))

    def depth_overlay(self, image, header):
        for stamp, frame_id, depth, info in reversed(self.depth_frames):
            if stamp == header.stamp and frame_id == header.frame_id:
                break
        else:
            return {'status': 'waiting_frame', 'count': 0}
        if depth.encoding != '16UC1' or (depth.height, depth.width) != image.shape[:2]:
            return {'status': 'invalid_depth', 'count': 0}
        try:
            tf = self.tf.lookup_transform('base_link', frame_id, Time.from_msg(depth.header.stamp)).transform
        except TransformException:
            return {'status': 'waiting_transform', 'count': 0}

        q, t = tf.rotation, tf.translation
        transform = np.eye(4, dtype=np.float32)
        transform[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        transform[:3, 3] = [t.x, t.y, t.z]
        depth_m = self.bridge.imgmsg_to_cv2(depth, desired_encoding='passthrough').astype(np.float32) * 0.001
        intrinsics = np.asarray(info.k, dtype=np.float32).reshape(3, 3)
        candidates = find_depth_candidates(depth_m, intrinsics, transform)
        if candidates is None:
            return {'status': 'floor_not_found', 'count': 0}
        color = (255, 219, 35)
        for number, row in enumerate(candidates, 1):
            x, y, w, h = row['box']
            cv2.rectangle(image, (x, y), (x + w - 1, y + h - 1), color, 1, cv2.LINE_AA)
            text = f'D{number} {row["distance_m"]:.2f}m'
            anchor = (max(0, min(x, image.shape[1] - 84)), min(y + h + 14, image.shape[0] - 4))
            cv2.putText(image, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.43, (10, 20, 25), 3, cv2.LINE_AA)
            cv2.putText(image, text, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)
        return {'status': 'ok', 'count': len(candidates)}

    def receive(self,rgb,detections):
        if rgb.header.frame_id!=detections.header.frame_id or rgb.header.stamp!=detections.header.stamp:return
        stamp=rgb.header.stamp;age=(self.get_clock().now().nanoseconds-stamp.sec*10**9-stamp.nanosec)/1e9
        now=time.monotonic()
        if not -.1<=age<=1.5 or now-self.last_emit<.08:return
        try:
            image=self.bridge.imgmsg_to_cv2(rgb,desired_encoding='bgr8');out,rows=annotate(image,detections.detections)
            try:
                depth_status = self.depth_overlay(out, rgb.header)
            except (ValueError, CvBridgeError, cv2.error) as exc:
                depth_status = {'status': 'error', 'count': 0}
                if now - self.last_error > 5:
                    self.get_logger().warning(f'Depth preview: {exc}')
                    self.last_error = now
            ok,jpeg=cv2.imencode('.jpg',out,[cv2.IMWRITE_JPEG_QUALITY,88])
            if not ok:return
            self.sequence+=1;self.last_emit=now
            msg=CompressedImage();msg.header=copy.deepcopy(rgb.header);msg.format='jpeg';msg.data=jpeg.tobytes()
            meta=String();meta.data=json.dumps({'stamp':f'{stamp.sec}.{stamp.nanosec:09d}','frame_id':rgb.header.frame_id,'sequence':self.sequence,'count':len(rows),'objects':rows,'width':rgb.width,'height':rgb.height,'synchronization':'exact_rgb_detection','depth':depth_status},allow_nan=False)
            self.image_pub.publish(msg);self.meta_pub.publish(meta)
        except Exception as exc:
            if now-self.last_error>5:self.get_logger().warning('Detection RGB view: '+str(exc));self.last_error=now

def main():
    rclpy.init();node=DetectionVisualizer()
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
if __name__=='__main__':main()
