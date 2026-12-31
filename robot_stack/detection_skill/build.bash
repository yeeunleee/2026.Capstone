#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
# Do not let upstream setup.py invoke uv and replace the Thor CUDA environment.
export PATH=/usr/bin:/bin:/usr/sbin:/sbin
cd "$ROOT/ros2_ws"
colcon build --symlink-install --packages-up-to yolo_bringup navigation_perception
