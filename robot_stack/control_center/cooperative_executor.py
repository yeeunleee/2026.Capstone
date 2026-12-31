"""Keep ROS action callbacks concurrent without starving HTTP/CAN threads.

The installed Jazzy executor lacks the GIL yield now present upstream.
Apply the scheduling workaround only to this application, not system ROS.
"""
import time
from rclpy.executors import MultiThreadedExecutor


class CooperativeExecutor(MultiThreadedExecutor):
    def _spin_once_impl(self, *args, **kwargs):
        try:
            return super()._spin_once_impl(*args, **kwargs)
        finally:
            # Release the GIL after dispatch; preserve the worker pool and
            # callback groups required for action feedback and cancellation.
            time.sleep(0)
