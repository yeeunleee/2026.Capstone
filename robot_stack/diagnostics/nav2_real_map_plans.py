"""Real Nav2 planner on the real saved map (isolated domain 88, synthetic TF only, no chassis, no motion).

Plans between every pair of named places (brain/places.sim.json) with ComputePathToPose(use_start): starts and goals
at the brain's stand points (must all succeed - a stand point Nav2 cannot leave is a bug), plus goals at the raw
marked positions (reported only). usage: ROS_DOMAIN_ID=88 python3 diagnostics/nav2_real_map_plans.py [true|false]
(map_filter on/off). Needs nav2_baseline's environment (see run_offline_checks.sh)."""
import json, math, os, signal, subprocess, sys, time
from pathlib import Path
assert os.environ.get("ROS_DOMAIN_ID") == "88", "isolated domain 88 only"
N = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(N / "brain"))
import numpy as np, observe as obs
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from geometry_msgs.msg import TransformStamped, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from nav2_msgs.action import ComputePathToPose
from lifecycle_msgs.srv import GetState
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster
FILTER = sys.argv[1] if len(sys.argv) > 1 else "true"
OUT = Path(os.environ.get("VRUN_LOGS", "/tmp/vrun")); OUT.mkdir(parents=True, exist_ok=True)
mid = list(json.loads((N / "brain/places.sim.json").read_text()))[0]
places = json.loads((N / "brain/places.sim.json").read_text())[mid]
grid, xmin, ymin, res, _ = obs.saved_map(mid)

class F(Node):
    def __init__(s):
        super().__init__("real_map_fixture"); s.tf = TransformBroadcaster(s); s.st = StaticTransformBroadcaster(s)
        t = TransformStamped(); t.header.frame_id = "map"; t.child_frame_id = "odom"; t.transform.rotation.w = 1.; s.st.sendTransform(t)
        q = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        s.mp = s.create_publisher(OccupancyGrid, "/map", q)
        m = OccupancyGrid(); m.header.frame_id = "map"; m.info.resolution = float(res); m.info.width = grid.shape[1]; m.info.height = grid.shape[0]
        m.info.origin.position.x = float(xmin); m.info.origin.position.y = float(ymin); m.info.origin.orientation.w = 1.; m.data = grid.ravel().tolist(); s.mp.publish(m)
        s.odom = s.create_publisher(Odometry, "/odom", 10); s.cloud = s.create_publisher(PointCloud2, "/navigation/depth_cloud", 10)
        s.coll = s.create_publisher(PointCloud2, "/navigation/collision_cloud", 10)
        p = obs.stand_point(mid, places["출발점"]["x"], places["출발점"]["y"]); s.x, s.y = p[0], p[1]
        s.create_timer(.02, s.tick); s.create_timer(.1, s.sensor)
        s.plan = ActionClient(s, ComputePathToPose, "/nav2_baseline/compute_path_to_pose")
    def tick(s):
        st = s.get_clock().now().to_msg(); t = TransformStamped(); t.header.stamp = st; t.header.frame_id = "odom"; t.child_frame_id = "base_link"
        t.transform.translation.x = s.x; t.transform.translation.y = s.y; t.transform.rotation.w = 1.; s.tf.sendTransform(t)
        o = Odometry(); o.header = t.header; o.child_frame_id = "base_link"; o.pose.pose.position.x = s.x; o.pose.pose.position.y = s.y; o.pose.pose.orientation.w = 1.; s.odom.publish(o)
    def sensor(s):
        h = Header(); h.frame_id = "base_link"; h.stamp = s.get_clock().now().to_msg()
        c = point_cloud2.create_cloud_xyz32(h, [(30., 0., -2.)]); s.cloud.publish(c); s.coll.publish(c)   # valid, empty of obstacles
    def wait(s, fut, t=20.):
        end = time.monotonic() + t
        while not fut.done() and time.monotonic() < end: rclpy.spin_once(s, timeout_sec=.02)
        if not fut.done(): raise RuntimeError("timeout")
        return fut.result()

def pose(x, y):
    p = PoseStamped(); p.header.frame_id = "map"; p.pose.position.x = float(x); p.pose.position.y = float(y); p.pose.orientation.w = 1.; return p

rclpy.init(); n = F(); log = open(str(OUT / f"nav2_real_map_{FILTER}.log"), "w")
proc = subprocess.Popen(["ros2", "launch", str(N / "nav2_baseline/launch/navigation.launch.py"), f"map_filter:={FILTER}"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
out = dict(filter=FILTER, pairs={})
try:
    c = n.create_client(GetState, "/nav2_baseline/planner_server/get_state"); end = time.monotonic() + 90; state = None
    while time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=.2)
        if c.service_is_ready():
            state = n.wait(c.call_async(GetState.Request()), 3).current_state.label
            if state == "active": break
    assert state == "active", state
    assert n.plan.wait_for_server(timeout_sec=20)
    time.sleep(3); [rclpy.spin_once(n, timeout_sec=.05) for _ in range(40)]
    targets = {}
    for k, p in places.items():
        sp = obs.stand_point(mid, p["x"], p["y"]); targets[k + "(표시)"] = (p["x"], p["y"]); targets[k] = sp[:2]
    for a, b in [(a, b) for a in places for b in list(places) + [x + "(표시)" for x in places] if a != b.replace("(표시)", "")]:
        g = ComputePathToPose.Goal(); g.start = pose(*targets[a]); g.goal = pose(*targets[b]); g.use_start = True; g.planner_id = "GridBased"
        h = n.wait(n.plan.send_goal_async(g)); r = n.wait(h.get_result_async(), 30)
        path = r.result.path.poses; L = sum(math.hypot(q.pose.position.x - p.pose.position.x, q.pose.position.y - p.pose.position.y) for p, q in zip(path, path[1:]))
        out["pairs"][f"{a}->{b}"] = dict(ok=r.status == 4 and len(path) > 1, err=r.result.error_code, length_m=round(L, 2), ms=round(r.result.planning_time.nanosec / 1e6))
    filt = [l for l in open(str(OUT / f"nav2_real_map_{FILTER}.log")) if "removed" in l and "map_filter" in l]
    out["filter_log"] = filt[-1].strip()[-80:] if filt else None
finally:
    os.killpg(proc.pid, signal.SIGINT)
    try: proc.wait(timeout=20)
    except subprocess.TimeoutExpired: os.killpg(proc.pid, signal.SIGKILL)
(OUT / f"nav2_real_map_{FILTER}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
snap = {k: v for k, v in out["pairs"].items() if "(표시)" not in k}; raw = {k: v for k, v in out["pairs"].items() if "(표시)" in k}
bad = [k for k, v in snap.items() if not v["ok"]]
print(json.dumps(dict(passed=not bad, filter=FILTER, stand_point_plans=f"{len(snap) - len(bad)}/{len(snap)}",
                      raw_marked_goal_plans=f"{sum(v['ok'] for v in raw.values())}/{len(raw)}", failed=bad, map_filter=out["filter_log"]), ensure_ascii=False))
sys.exit(1 if bad else 0)
