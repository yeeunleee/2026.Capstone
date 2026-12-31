"""Keep upstream geometry, reject mismatched RGB/depth pairs, use optical frame."""
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from yolo_ros.detect_3d_node import Detect3DNode

def seconds(stamp): return stamp.sec + stamp.nanosec * 1e-9

class StrictDepth(Detect3DNode):
    def on_activate(self, state):
        result = super().on_activate(state)
        self._synchronizer.slop = Duration(seconds=0.03)
        return result

    def on_detections(self, depth, info, detections):
        stamps = [seconds(x.header.stamp) for x in (depth, info, detections)]
        if max(stamps) - min(stamps) > 0.03: return
        if depth.encoding != '16UC1':
            self.get_logger().error('Upstream 4.7.1 configuration requires 16UC1 millimetres', throttle_duration_sec=5.0)
            return
        if info.header.frame_id != self.target_frame or detections.header.frame_id != self.target_frame: return
        super().on_detections(depth, info, detections)

def main():
    rclpy.init(); node = StrictDepth()
    try:
        node.trigger_configure(); node.trigger_activate(); rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException): pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
