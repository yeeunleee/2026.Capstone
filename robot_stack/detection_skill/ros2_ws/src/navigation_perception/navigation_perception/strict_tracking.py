"""Use exact image timestamps for tracking, rather than upstream 0.5 s slop."""
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from yolo_ros.tracking_node import TrackingNode

class StrictTracking(TrackingNode):
    def on_activate(self, state):
        result = super().on_activate(state)
        self._synchronizer.slop = Duration(seconds=0.001)
        return result

    def detections_cb(self, image, detections):
        if image.header.stamp != detections.header.stamp: return
        super().detections_cb(image, detections)

def main():
    rclpy.init(); node = StrictTracking()
    try:
        node.trigger_configure(); node.trigger_activate(); rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException): pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
