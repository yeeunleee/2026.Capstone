"""Read-only live timing probe. Writes summary; never publishes motion."""
import json, sys, time, statistics
from pathlib import Path
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from yolo_msgs.msg import DetectionArray
from vision_msgs.msg import Detection3DArray

def main():
    rclpy.init(); node = Node('perception_timing_probe')
    samples = {}; subscriptions = []
    topics = [('/camera/camera/color/image_raw', Image), ('/odom', Odometry),
              ('/navigation/visual_odom', Odometry), ('/perception/input/rgb', Image),
              ('/perception/yolo/detections', DetectionArray), ('/perception/yolo/detections_3d', DetectionArray),
              ('/perception/objects_camera', Detection3DArray), ('/perception/objects', Detection3DArray)]
    for topic, typ in topics:
        samples[topic] = []
        def cb(msg, topic=topic):
            now = node.get_clock().now().nanoseconds / 1e9
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
            dets = getattr(msg, 'detections', [])
            samples[topic].append({'receive': time.monotonic(), 'age_s': now-stamp, 'count': len(dets)})
        qos = QoSProfile(depth=5) if topic.startswith('/perception/') else qos_profile_sensor_data
        subscriptions.append(node.create_subscription(typ, topic, cb, qos))
    duration = float(sys.argv[1]) if len(sys.argv)>1 else 20
    start = time.monotonic()
    while time.monotonic()-start < duration: rclpy.spin_once(node, timeout_sec=0.1)
    report = {}
    for topic, vals in samples.items():
        ages = sorted(v['age_s'] for v in vals)
        report[topic] = {'messages': len(vals), 'hz': (len(vals)-1)/(vals[-1]['receive']-vals[0]['receive']) if len(vals)>1 else 0,
                         'age_median_s': statistics.median(ages) if ages else None,
                         'age_p95_s': ages[min(len(ages)-1, int(.95*len(ages)))] if ages else None,
                         'total_detections': sum(v['count'] for v in vals)}
    path = Path('runs') / f'probe-{int(time.time())}.json'; path.write_text(json.dumps(report, indent=2))
    print(json.dumps({'path': str(path), 'metrics': report}, indent=2))
    node.destroy_node(); rclpy.shutdown()
if __name__ == '__main__': main()
