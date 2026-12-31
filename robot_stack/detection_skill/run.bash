#!/usr/bin/env bash
set -eo pipefail
NAV_DETECTION_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export NAV_DETECTION_ROOT
export PYTHONDONTWRITEBYTECODE=1
export YOLO_CONFIG_DIR="$NAV_DETECTION_ROOT/.cache/ultralytics"
export TORCH_HOME="$NAV_DETECTION_ROOT/.cache/torch"
export XDG_CACHE_HOME="$NAV_DETECTION_ROOT/.cache"
export ROS_LOG_DIR="$NAV_DETECTION_ROOT/runs/ros"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
source /opt/ros/jazzy/setup.bash
source "$NAV_DETECTION_ROOT/ros2_ws/install/setup.bash"
cd "$NAV_DETECTION_ROOT"
case "${1:-start}" in
 start) exec flock -n -F "$NAV_DETECTION_ROOT/runs/perception.lock" "$NAV_DETECTION_ROOT/.venv/bin/python" /opt/ros/jazzy/bin/ros2 launch "$NAV_DETECTION_ROOT/detection.launch.py" ;;
 pause) exec ros2 service call /perception/input/enable std_srvs/srv/SetBool '{data: false}' ;;
 resume) exec ros2 service call /perception/input/enable std_srvs/srv/SetBool '{data: true}' ;;
 probe) exec "$NAV_DETECTION_ROOT/.venv/bin/python" "$NAV_DETECTION_ROOT/probe.py" "${@:2}" ;;
 *) echo 'Usage: run.bash {start|pause|resume|probe [seconds]}' >&2; exit 2 ;;
esac
