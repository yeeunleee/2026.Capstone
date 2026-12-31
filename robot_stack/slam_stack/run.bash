#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/../scout/activate.bash"
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$ROOT/../nav2_baseline/config/dds_large_images.xml}"
export PYTHONDONTWRITEBYTECODE=1
export ROS_HOME="$ROOT/.ros"
export ROS_LOG_DIR="$ROOT/runs/ros"
export TMPDIR="$ROOT/runs/tmp"
mkdir -p "$ROS_HOME" "$ROS_LOG_DIR" "$TMPDIR" "$ROOT/maps"
case "${1:-}" in
  camera)
    shift
    : "${RS_SERIAL:?Set RS_SERIAL to the RealSense serial before starting the camera}"
    exec ros2 launch realsense2_camera rs_launch.py serial_no:=_"$RS_SERIAL" enable_color:=true enable_depth:=true align_depth.enable:=true enable_sync:=true rgb_camera.color_profile:=640x480x15 depth_module.depth_profile:=640x480x15 pointcloud.enable:=false "$@" ;;
  mapping)
    shift
    exec ros2 launch "$ROOT/launch/stack.launch.py" "$@" ;;
  localization)
    shift
    exec ros2 launch "$ROOT/launch/stack.launch.py" localization:=true "$@" ;;
  preflight)
    shift;exec python -B "$ROOT/preflight.py" "$@" ;;
  smoke)
    shift;export ROS_DOMAIN_ID=91
    exec python -B "$ROOT/smoke.py" "$@" ;;
  *) echo 'Usage: run.bash {camera|mapping|localization|preflight|smoke}' >&2;exit 2 ;;
esac
