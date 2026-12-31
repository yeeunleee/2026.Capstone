#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../activate.bash"
cd "$SCOUT_ROOT/ros2_ws"
export CMAKE_BUILD_PARALLEL_LEVEL=4
colcon build --symlink-install --parallel-workers 2 --cmake-args -DBUILD_TESTING=OFF -DPython3_EXECUTABLE="$SCOUT_ROOT/.venv/bin/python"
