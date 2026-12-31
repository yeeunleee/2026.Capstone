#!/usr/bin/env bash
set -eo pipefail
NAV_INTEGRATION_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export NAV_INTEGRATION_ROOT PYTHONDONTWRITEBYTECODE=1
source /opt/ros/jazzy/setup.bash
source "$NAV_INTEGRATION_ROOT/../grasp_skill/ros2_ws/install/setup.bash"
mkdir -p "$NAV_INTEGRATION_ROOT/runs"
export ROS_LOG_DIR="$NAV_INTEGRATION_ROOT/runs/ros"
case "${1:-monitor}" in
 monitor) exec flock -n -F "$NAV_INTEGRATION_ROOT/runs/supervisor.lock" python3 "$NAV_INTEGRATION_ROOT/supervisor.py" ;;
 bringup) shift; exec flock -n -F "$NAV_INTEGRATION_ROOT/runs/supervisor.lock" ros2 launch "$NAV_INTEGRATION_ROOT/bringup.launch.py" "$@" ;;
 health) exec ros2 service call /integration/health std_srvs/srv/Trigger '{}' ;;
 *) echo 'Usage: run.bash {monitor|bringup [start_perception:=true start_navigation:=false start_grasp:=false]|health}' >&2;exit 2 ;;
esac
