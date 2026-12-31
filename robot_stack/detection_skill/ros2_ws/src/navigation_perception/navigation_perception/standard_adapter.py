"""Publish standard detections; map projection uses observation-time TF only."""
import copy
import math
import uuid
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener, TransformException
from tf2_geometry_msgs import do_transform_pose
from yolo_msgs.msg import DetectionArray
from vision_msgs.msg import Detection3DArray, Detection3D, ObjectHypothesisWithPose
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue

class StandardAdapter(Node):
    def __init__(self):
        super().__init__('standard_adapter')
        self.declare_parameter('max_age_s', 0.75)
        self.declare_parameter('map_frame', 'map')
        self.max_age = float(self.get_parameter('max_age_s').value)
        self.map_frame = self.get_parameter('map_frame').value
        self.session = uuid.uuid4().hex[:8]
        self.buffer = Buffer(); self.listener = TransformListener(self.buffer, self)
        self.camera_pub = self.create_publisher(Detection3DArray, '/perception/objects_camera', 1)
        self.map_pub = self.create_publisher(Detection3DArray, '/perception/objects', 1)
        self.diag = self.create_publisher(DiagnosticArray, '/diagnostics', 10)
        self.create_subscription(DetectionArray, '/perception/yolo/detections_3d', self.receive, 1)
        self.received = 0; self.last = None; self.note = 'waiting for RGB-D detections'
        self.create_timer(1.0, self.status)

    def receive(self, msg):
        now = self.get_clock().now()
        age = (now - Time.from_msg(msg.header.stamp)).nanoseconds * 1e-9
        if age < -0.05 or age > self.max_age:
            self.note = f'stale observation: {age:.3f}s'; return
        out = Detection3DArray(); out.header = copy.deepcopy(msg.header)
        for src in msg.detections:
            box = src.bbox3d
            vals = [box.center.position.x, box.center.position.y, box.center.position.z,
                    box.size.x, box.size.y, box.size.z, src.score]
            if not all(math.isfinite(v) for v in vals) or min(vals[3:6]) <= 0: continue
            if box.frame_id != msg.header.frame_id: continue
            det = Detection3D(); det.header = copy.deepcopy(out.header)
            det.id = f'{self.session}:{src.id}' if src.id else ''
            det.bbox.center = copy.deepcopy(box.center); det.bbox.size = copy.deepcopy(box.size)
            hyp = ObjectHypothesisWithPose(); hyp.hypothesis.class_id = src.class_name
            hyp.hypothesis.score = src.score; hyp.pose.pose = copy.deepcopy(box.center)
            # Conservative configured measurement variance, NOT model-calibrated uncertainty.
            hyp.pose.covariance[0] = hyp.pose.covariance[7] = hyp.pose.covariance[14] = 0.01
            hyp.pose.covariance[21] = hyp.pose.covariance[28] = hyp.pose.covariance[35] = 1e6
            det.results = [hyp]; out.detections.append(det)
        self.camera_pub.publish(out)
        self.received += 1; self.last = now
        try:
            tf = self.buffer.lookup_transform(self.map_frame, out.header.frame_id, Time.from_msg(out.header.stamp))
            mapped = copy.deepcopy(out); mapped.header.frame_id = self.map_frame
            for det in mapped.detections:
                det.header.frame_id = self.map_frame
                det.bbox.center = do_transform_pose(det.bbox.center, tf)
                for hyp in det.results: hyp.pose.pose = copy.deepcopy(det.bbox.center)
            self.map_pub.publish(mapped); self.note = 'OK (observations only; no floor/approach validation)'
        except TransformException as exc:
            self.note = f'map TF unavailable at observation time: {exc}'

    def status(self):
        msg = DiagnosticArray(); msg.header.stamp = self.get_clock().now().to_msg()
        status = DiagnosticStatus(); status.name = 'navigation/perception'; status.hardware_id = 'Thor'
        age = None if self.last is None else (self.get_clock().now() - self.last).nanoseconds * 1e-9
        status.level = DiagnosticStatus.OK if age is not None and age < 2 and self.note.startswith('OK') else DiagnosticStatus.WARN
        status.message = self.note if age is not None and age < 2 else 'waiting/stale detection stream'
        status.values = [KeyValue(key='frames', value=str(self.received)), KeyValue(key='session', value=self.session),
                         KeyValue(key='floor_validated', value='false'), KeyValue(key='pose_covariance', value='configured 0.01 m^2; not calibrated')]
        msg.status = [status]; self.diag.publish(msg)

def main():
    rclpy.init(); node = StandardAdapter()
    try: rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException): pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
