"""Start the Nav2 lifecycle once saved-map relocalization publishes map->base_link. Sends no motion, no goals.

With the CricaVPR backend there is no map pose until a camera view matches the saved map. Started immediately, the
global costmap waits 60 s for that TF and the lifecycle bringup aborts. Instead the pipeline comes up with Nav2
unconfigured (autostart false); manual driving (drive_gate operator path) works meanwhile, so the operator can drive
until relocalization finds the pose. When map->base_link has been fresh for STABLE_S, this node asks the lifecycle
manager for STARTUP. A failed bringup is reset and retried (bounded). Status: /navigation/nav2_startup_status.
"""
import json, time
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String
from nav2_msgs.srv import ManageLifecycleNodes
from tf2_ros import Buffer, TransformListener

STABLE_S = 2.0; RETRY_S = 10.0; CALL_TIMEOUT_S = 150.0; MAX_ATTEMPTS = 3
SERVICE = '/nav2_baseline/lifecycle_manager_navigation/manage_nodes'


class Starter:
    """Pure state machine (tested without ROS): feed map_pose / service readiness / call results."""
    def __init__(self, call, clock=time.monotonic):
        self.call, self.clock = call, clock
        self.state = 'waiting_for_map_pose'; self.pose_since = None; self.future = None; self.sent = 0.
        self.next_try = 0.; self.attempts = 0; self.pending = None; self.message = '저장 지도 위치 확인 대기 · 확인되면 Nav2를 시작합니다.'

    def tick(self, map_pose, service_ready):
        now = self.clock()
        if not map_pose: self.pose_since = None
        elif self.pose_since is None: self.pose_since = now
        if self.future is not None:
            if not self.future.done():
                if now - self.sent > CALL_TIMEOUT_S: self.future = None; self.fail('Nav2 lifecycle 응답 시간 초과', now)
                return
            try: ok = bool(self.future.result().success)
            except Exception: ok = False
            kind, self.future = self.pending, None
            if kind == 'reset': self.state = 'waiting_for_map_pose'; self.next_try = now + RETRY_S; return
            if ok: self.state = 'started'; self.message = 'Nav2 시작 완료'
            else: self.fail('Nav2 bringup 실패', now)
            return
        if self.state in ('started', 'failed') or now < self.next_try: return
        if self.state == 'needs_reset':
            if service_ready: self.send('reset', ManageLifecycleNodes.Request.RESET, now)
            return
        if self.pose_since is not None and now - self.pose_since >= STABLE_S and service_ready:
            self.attempts += 1; self.state = 'starting'; self.message = f'저장 지도 위치 확인 · Nav2 시작 중 ({self.attempts}/{MAX_ATTEMPTS})'
            self.send('startup', ManageLifecycleNodes.Request.STARTUP, now)

    def send(self, kind, command, now):
        self.pending = kind; self.sent = now; self.future = self.call(command)

    def fail(self, why, now):
        if self.attempts >= MAX_ATTEMPTS: self.state = 'failed'; self.message = why + ' · 자동 시작 중단 (파이프라인을 다시 시작하세요)'; return
        self.state = 'needs_reset'; self.message = why + ' · 초기화 후 다시 시도합니다.'; self.next_try = now + 1.

    def snapshot(self):
        return {'state': self.state, 'attempts': self.attempts, 'max_attempts': MAX_ATTEMPTS, 'message': self.message,
                'map_pose_stable_s': round(self.clock() - self.pose_since, 1) if self.pose_since is not None else 0.}


class DeferredStartup(Node):
    def __init__(self):
        super().__init__('nav2_deferred_startup', namespace='navigation')
        self.buffer = Buffer(); self.listener = TransformListener(self.buffer, self)
        self.client = self.create_client(ManageLifecycleNodes, SERVICE)
        self.status = self.create_publisher(String, '/navigation/nav2_startup_status', 10)
        self.starter = Starter(lambda command: self.client.call_async(ManageLifecycleNodes.Request(command=command)))
        self.create_timer(.5, self.tick)

    def map_pose(self):
        try:
            t = self.buffer.lookup_transform('map', 'base_link', Time())
            age = (self.get_clock().now().nanoseconds - (t.header.stamp.sec * 10**9 + t.header.stamp.nanosec)) / 1e9
            return -.5 <= age < 1.
        except Exception:
            return False

    def tick(self):
        before = self.starter.state
        self.starter.tick(self.map_pose(), self.client.service_is_ready())
        if self.starter.state != before: self.get_logger().info(f'[nav2 startup] {before} -> {self.starter.state}: {self.starter.message}')
        m = String(); m.data = json.dumps(self.starter.snapshot(), ensure_ascii=False); self.status.publish(m)


def main():
    rclpy.init(); node = DeferredStartup()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


if __name__ == '__main__':
    main()
