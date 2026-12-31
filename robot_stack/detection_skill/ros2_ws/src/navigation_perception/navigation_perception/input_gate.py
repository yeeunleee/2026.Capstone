"""Throttle synchronized triplets without changing sensor timestamps."""
import time
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile
from sensor_msgs.msg import Image, CameraInfo
from std_srvs.srv import SetBool
from rcl_interfaces.msg import SetParametersResult
import message_filters

class InputGate(Node):
    def __init__(self):
        super().__init__('input_gate')
        self.declare_parameter('max_hz', 5.0)
        self.declare_parameter('enabled', True)
        self.hz = float(self.get_parameter('max_hz').value)
        if self.hz <= 0: raise ValueError('max_hz must be positive')
        self.enabled = self.get_parameter('enabled').value
        self.last = 0.0
        self.pubs = [self.create_publisher(t, name, QoSProfile(depth=1))
                     for t, name in [(Image, 'rgb'), (Image, 'depth'), (CameraInfo, 'camera_info')]]
        self.subs = [message_filters.Subscriber(self, t, name, qos_profile=qos_profile_sensor_data)
                     for t, name in [(Image, '/camera/camera/color/image_raw'),
                                     (Image, '/camera/camera/aligned_depth_to_color/image_raw'),
                                     (CameraInfo, '/camera/camera/aligned_depth_to_color/camera_info')]]
        self.sync = message_filters.ApproximateTimeSynchronizer(self.subs, 10, 0.025)
        self.sync.registerCallback(self.receive)
        self.create_service(SetBool, 'enable', self.enable)
        # The operator console raises the rate while the wrist camera looks down (relocalization paused) and lowers it
        # again for driving. Only the forwarding rate changes: the detector model stays loaded, no restart.
        self.add_on_set_parameters_callback(self.on_parameters)

    def on_parameters(self, params):
        for p in params:
            if p.name == 'max_hz':
                if type(p.value) not in (int, float) or not 0 < float(p.value) <= 10.:
                    return SetParametersResult(successful=False, reason='max_hz must be in (0, 10]')
                self.hz = float(p.value)
        return SetParametersResult(successful=True)

    def enable(self, req, res):
        self.enabled = req.data
        res.success = True
        res.message = 'input enabled' if self.enabled else 'input paused'
        return res

    def receive(self, rgb, depth, info):
        now = time.monotonic()
        if not self.enabled or now - self.last < 1 / self.hz: return
        if (rgb.width, rgb.height) != (depth.width, depth.height): return
        if (info.width, info.height) != (depth.width, depth.height): return
        if rgb.header.frame_id != info.header.frame_id or depth.header.frame_id != info.header.frame_id: return
        self.last = now
        for pub, msg in zip(self.pubs, (rgb, depth, info)): pub.publish(msg)

def main():
    rclpy.init(); node = InputGate()
    try: rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException): pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()
