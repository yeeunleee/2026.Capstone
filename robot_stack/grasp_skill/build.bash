#!/usr/bin/env bash
set -eo pipefail
GRASP_SKILL_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
cd "$GRASP_SKILL_ROOT/ros2_ws"
export PYTHONDONTWRITEBYTECODE=1
/usr/bin/python3 -m colcon build --symlink-install --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3 -DPYTHON_EXECUTABLE=/usr/bin/python3
