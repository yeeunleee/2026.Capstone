"""Readiness must not authorize motion or mistake stale odom for a stopped base."""
import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import rclpy
from nav_msgs.msg import Odometry
from supervisor import Supervisor

class ReadinessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):rclpy.init()
    @classmethod
    def tearDownClass(cls):rclpy.shutdown()
    def test_missing_and_stationary_freshness(self):
        node=Supervisor()
        try:
            r=node.report()
            self.assertFalse(r['ready_for_autonomous_mission'])
            self.assertIn('odom_stale_or_missing',r['runtime_missing'])
            self.assertFalse(r['base_stationary'])
            msg=Odometry(); msg.header.stamp=node.get_clock().now().to_msg(); node.observe('odom',msg)
            node.stopped_since-=2
            self.assertTrue(node.report()['base_stationary'])
            node.seen['odom']-=2
            self.assertFalse(node.report()['base_stationary'])
            msg.header.stamp=node.get_clock().now().to_msg(); node.observe('odom',msg)
            self.assertFalse(node.report()['base_stationary'])
            msg.twist.twist.linear.x=.1; node.observe('odom',msg)
            self.assertIsNone(node.stopped_since)
            self.assertFalse(node.report()['ready_for_autonomous_mission'])
        finally:node.destroy_node()

if __name__=='__main__':unittest.main()
