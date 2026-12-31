"""Online loop-closure assist for RTAB-Map mapping (RTAB-Map itself unchanged).

For each new RTAB-Map node it caches the RGB-D frame, asks loop_core.LoopCore for verified loop links
(mode "crica": CricaVPR retrieval + graph-near candidates, "proximity": graph-near only; both verified with
EfficientLoFTR + planar depth registration) and sends them to RTAB-Map through the add_link service.
Started by stack.launch.py with loop_closure:=crica. Receive-only otherwise: no motion topics, no TF.
Status (JSON) on /navigation/loop_assist_status once per second.
"""
import json, sys, threading, time, queue
from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String
from rtabmap_msgs.msg import Info, MapGraph, Link
from rtabmap_msgs.srv import AddLink
from tf2_ros import Buffer, TransformListener
from message_filters import Subscriber, ApproximateTimeSynchronizer
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from loop_core import LoopCore, DEFAULTS


def stamp_of(h): return h.stamp.sec + h.stamp.nanosec * 1e-9


def to_mat(t):
    m = np.eye(4); m[:3, :3] = Rotation.from_quat([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w]).as_matrix()
    m[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]; return m


def img_arrays(rgb, depth):
    im = np.frombuffer(bytes(rgb.data), np.uint8).reshape(rgb.height, rgb.step)[:, :rgb.width * 3].reshape(rgb.height, rgb.width, 3)
    if rgb.encoding == "rgb8": im = im[:, :, ::-1]
    if depth.encoding == "16UC1":
        d = np.frombuffer(bytes(depth.data), np.uint16).reshape(depth.height, depth.step // 2)[:, :depth.width]
    else:
        d = np.nan_to_num(np.frombuffer(bytes(depth.data), np.float32).reshape(depth.height, depth.step // 4)[:, :depth.width]) * 1000
        d = np.clip(d, 0, 65535).astype(np.uint16)
    return np.ascontiguousarray(im), np.ascontiguousarray(d)


class LoopAssist(Node):
    def __init__(self):
        super().__init__("loop_assist", namespace="navigation")
        for k, v in {**DEFAULTS, "max_backlog": 10}.items(): self.declare_parameter(k, v)
        p = {k: self.get_parameter(k).value for k in {**DEFAULTS, "max_backlog": 10}}
        self.max_backlog = int(p.pop("max_backlog"))
        self.recent = []; self.graph = {}; self.lock = threading.Lock(); self.work = queue.Queue()
        self.state = dict(ready=False, sent=0, last=None, error=None)
        self.tf = Buffer(); TransformListener(self.tf, self)
        subs = [Subscriber(self, Image, "/navigation/input/rgb", qos_profile=qos_profile_sensor_data),
                Subscriber(self, Image, "/navigation/input/depth", qos_profile=qos_profile_sensor_data),
                Subscriber(self, CameraInfo, "/navigation/input/camera_info", qos_profile=qos_profile_sensor_data)]
        self.sync = ApproximateTimeSynchronizer(subs, 6, 0.01); self.sync.registerCallback(self.on_frame)
        self.create_subscription(Info, "/navigation/info", self.on_info, 10)
        self.create_subscription(MapGraph, "/navigation/mapGraph", self.on_graph, 10)
        self.client = self.create_client(AddLink, "/navigation/add_link")
        self.status = self.create_publisher(String, "loop_assist_status", 10)
        self.create_timer(1.0, self.report)
        self.core = None
        threading.Thread(target=self.worker, args=(p,), daemon=True).start()

    def on_frame(self, rgb, depth, info):
        with self.lock:
            self.recent.append((stamp_of(rgb.header), rgb, depth, info)); self.recent = self.recent[-60:]

    def on_info(self, msg):
        nid = msg.ref_id; t = stamp_of(msg.header)
        if nid <= 0: return
        with self.lock: best = min(self.recent, key=lambda x: abs(x[0] - t), default=None)
        if best is None or abs(best[0] - t) > 0.05: return
        _, rgb, depth, info = best
        try:
            B = to_mat(self.tf.lookup_transform("base_link", rgb.header.frame_id, rgb.header.stamp).transform)
        except Exception:
            return
        im, d = img_arrays(rgb, depth)
        self.work.put((nid, t, im, d, np.array(info.k).reshape(3, 3), B))

    def on_graph(self, msg):
        g = {}
        for i, pose in zip(msg.poses_id, msg.poses):
            m = np.eye(4); q = pose.orientation
            m[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix(); m[:3, 3] = [pose.position.x, pose.position.y, pose.position.z]
            g[int(i)] = m
        with self.lock: self.graph = g

    def worker(self, params):
        try:
            self.core = LoopCore(**params); self.state["ready"] = True
        except Exception as e:                       # mapping keeps running with RTAB-Map's own loop detection
            self.state["error"] = f"{type(e).__name__}: {e}"; self.get_logger().error("loop assist disabled: " + self.state["error"]); return
        while rclpy.ok():
            nid, t, im, d, K, B = self.work.get()
            self.core.add_keyframe(nid, t, im, d, K, B)
            for _ in range(50):                       # wait until the node appears in the graph
                with self.lock: graph = dict(self.graph)
                if nid in graph: break
                time.sleep(0.1)
            else:
                continue
            for x in self.core.propose(nid, graph, skip_matching=self.work.qsize() > self.max_backlog):
                self.send(x)

    def send(self, x):
        if not self.client.service_is_ready(): return
        m = Link(); m.from_id = int(x["j"]); m.to_id = int(x["k"]); m.type = 1; L = x["link"]
        q = Rotation.from_matrix(L[:3, :3]).as_quat()
        m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = map(float, L[:3, 3])
        m.transform.rotation.x, m.transform.rotation.y, m.transform.rotation.z, m.transform.rotation.w = map(float, q)
        m.information = list(np.diag([1 / x["s_xy"]**2, 1 / x["s_xy"]**2, 1e4, 1e4, 1e4, 1 / x["s_yaw"]**2]).astype(float).ravel())
        req = AddLink.Request(); req.link = m
        self.client.call_async(req); self.state["sent"] += 1
        self.state["last"] = dict(from_id=int(x["j"]), to_id=int(x["k"]), source=x["source"], inliers=x["inliers"], ratio=x["ratio"], t=time.time())

    def report(self):
        stats = self.core.stats if self.core else {}
        out = String(); out.data = json.dumps({**stats, **self.state, "backlog": self.work.qsize(), "service_ready": self.client.service_is_ready()})
        self.status.publish(out)


def main():
    rclpy.init(); node = LoopAssist()
    try: rclpy.spin(node)
    finally: node.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
