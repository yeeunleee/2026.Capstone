"""Relay /map -> /map_nav for Nav2 with obstacle speckles removed (see map_speckle.py).

RTAB-Map's /map (saved map in localization) keeps every depth-noise dot as an obstacle; Nav2's static layer can't clear
them from live sensing, so the global planner treats them as walls (+0.7 m inflation). Only Nav2 reads /map_nav;
the control center keeps the raw /map (display, goal checks). -p enabled:=false relays the map unchanged.
"""
import json
import time
from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import String
import map_speckle


class MapFilter(Node):
    def __init__(self):
        super().__init__('map_filter')
        self.enabled = self.declare_parameter('enabled', True).value
        self.max_cells = int(self.declare_parameter('max_cells', map_speckle.MAX_CELLS).value)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST)
        self.pub = self.create_publisher(OccupancyGrid, '/map_nav', qos)
        self.info = self.create_publisher(String, '/map_nav/info', qos)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, qos)
        self.get_logger().info(f'map filter: /map -> /map_nav, speckle removal {"on" if self.enabled else "off"} (max {self.max_cells} cells)')

    def navgrid(self, m):
        """Static grid built offline from LiDAR (slam_stack/maps/<map_id>.navgrid.npz, same map frame), if the running map has one.
        RTAB-Map's /map is rebuilt from depth-camera local grids, which smear floor/glass noise into walls; live obstacles still come
        from the costmaps' depth layers, so only the static layer changes."""
        try:
            here = Path(__file__).resolve().parent
            ident = json.loads((here / 'runs/session.json').read_text())['map_id']
            p = here.parent / 'slam_stack/maps' / f'{ident}.navgrid.npz'
            if not p.is_file(): return None
            z = np.load(p); g = z['grid'].astype(np.int8)
            out = OccupancyGrid(header=m.header); out.info.resolution = float(z['res'])
            out.info.width, out.info.height = int(g.shape[1]), int(g.shape[0]); out.info.map_load_time = m.info.map_load_time
            out.info.origin.position.x, out.info.origin.position.y = float(z['x0']), float(z['y0']); out.info.origin.orientation.w = 1.0
            out.data = g.ravel().tolist(); return out, p.name
        except Exception as e:
            self.get_logger().error(f'navgrid ignored: {e}'); return None

    def on_map(self, m):
        t0 = time.monotonic(); removed = 0
        lidar = self.navgrid(m)
        if lidar:
            self.pub.publish(lidar[0]); msg = f'LiDAR navgrid {lidar[1]} {lidar[0].info.width}x{lidar[0].info.height} (depth /map not used)'
            self.info.publish(String(data=msg)); self.get_logger().info(msg); return
        if self.enabled and m.info.width and m.info.height:
            grid = np.asarray(m.data, np.int8).reshape(m.info.height, m.info.width)
            grid, removed = map_speckle.clean(grid, max_cells=self.max_cells)
            out = OccupancyGrid(header=m.header, info=m.info); out.data = grid.ravel().tolist()
        else:
            out = m
        self.pub.publish(out)
        msg = f'{m.info.width}x{m.info.height} removed {removed} speckle cells in {time.monotonic() - t0:.2f}s'
        self.info.publish(String(data=msg)); self.get_logger().info(msg)


def main():
    rclpy.init(); node = MapFilter()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


if __name__ == '__main__':
    main()
