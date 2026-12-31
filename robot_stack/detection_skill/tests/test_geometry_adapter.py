"""Synthetic geometry and clock/frame contracts, in an isolated ROS domain."""
import copy, math, unittest
import numpy as np
import rclpy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo
from geometry_msgs.msg import TransformStamped
from yolo_msgs.msg import Detection, DetectionArray
from navigation_perception.strict_depth import StrictDepth
from navigation_perception.standard_adapter import StandardAdapter

class Collector:
    def __init__(self): self.messages=[]
    def publish(self,msg): self.messages.append(copy.deepcopy(msg))

class GeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls): rclpy.init()
    @classmethod
    def tearDownClass(cls): rclpy.shutdown()

    def test_depth_reprojection_and_invalid(self):
        node=StrictDepth(); node.trigger_configure()
        try:
            info=CameraInfo(); info.width=100; info.height=100
            info.k=[100.,0.,50.,0.,100.,50.,0.,0.,1.]
            det=Detection(); det.bbox.center.position.x=50.; det.bbox.center.position.y=50.
            det.bbox.size.x=20.; det.bbox.size.y=20.
            depth=np.full((100,100),2000,dtype=np.uint16)
            box=node.convert_bb_to_3d(depth,info,det)
            self.assertIsNotNone(box)
            self.assertAlmostEqual(box.center.position.z,2.,places=2)
            self.assertLess(abs(box.center.position.x),.03)
            self.assertLess(abs(box.center.position.y),.03)
            self.assertIsNone(node.convert_bb_to_3d(np.zeros_like(depth),info,det))
        finally: node.destroy_node()

    def test_map_stamp_id_and_stale_filter(self):
        node=StandardAdapter(); camera=Collector(); mapped=Collector()
        node.camera_pub=camera; node.map_pub=mapped
        try:
            tf=TransformStamped(); tf.header.frame_id='map'; tf.child_frame_id='test_optical'
            tf.transform.translation.x=3.; tf.transform.rotation.w=1.
            node.buffer.set_transform_static(tf,'test')
            msg=DetectionArray(); msg.header.frame_id='test_optical'; msg.header.stamp=node.get_clock().now().to_msg()
            det=Detection(); det.id='7'; det.class_name='bottle'; det.score=.9
            det.bbox3d.frame_id='test_optical'; det.bbox3d.center.position.x=1.
            det.bbox3d.center.position.z=2.; det.bbox3d.center.orientation.w=1.
            det.bbox3d.size.x=det.bbox3d.size.y=det.bbox3d.size.z=.2
            msg.detections=[det]; node.receive(msg)
            self.assertEqual(len(mapped.messages),1)
            out=mapped.messages[-1]
            self.assertEqual(out.header.frame_id,'map'); self.assertEqual(out.header.stamp,msg.header.stamp)
            self.assertAlmostEqual(out.detections[0].bbox.center.position.x,4.)
            self.assertTrue(out.detections[0].id.endswith(':7'))
            msg.header.stamp.sec-=3; node.receive(msg)
            self.assertEqual(len(mapped.messages),1)
            msg.header.stamp=node.get_clock().now().to_msg(); msg.detections[0].bbox3d.center.position.x=float('nan')
            node.receive(msg); self.assertEqual(len(mapped.messages[-1].detections),0)
        finally: node.destroy_node()

    def test_missing_tf_keeps_camera_only(self):
        node=StandardAdapter(); camera=Collector(); mapped=Collector()
        node.camera_pub=camera; node.map_pub=mapped
        try:
            msg=DetectionArray(); msg.header.frame_id='unknown_camera'; msg.header.stamp=node.get_clock().now().to_msg()
            node.receive(msg)
            self.assertEqual(len(camera.messages),1); self.assertEqual(len(mapped.messages),0)
        finally: node.destroy_node()

if __name__=='__main__': unittest.main()
