#!/usr/bin/env bash
set -eo pipefail
GRASP_SKILL_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export NAV_GRASP_ROOT="$GRASP_SKILL_ROOT"
export PYTHONDONTWRITEBYTECODE=1
export ROS_LOG_DIR="$GRASP_SKILL_ROOT/runs/ros"
source /opt/ros/jazzy/setup.bash
source "$GRASP_SKILL_ROOT/ros2_ws/install/setup.bash"
case "${1:-server}" in
  server) shift || true;exec ros2 launch navigation_grasp_skill grasp.launch.py "$@" ;;
  client) shift;exec ros2 run navigation_grasp_skill grasp_client "$@" ;;
  health) exec ros2 service call /skills/grasp/health std_srvs/srv/Trigger '{}' ;;
  *) echo 'Usage: run.bash {server [allow_motion:=true]|client goal.json|health}' >&2;exit 2 ;;
esac
