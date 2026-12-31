#!/usr/bin/env bash
set -eo pipefail
NAV_BASE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$NAV_BASE_ROOT/../scout/activate.bash"
source "$NAV_BASE_ROOT/debug_ws/install-v2/setup.bash"
source "$NAV_BASE_ROOT/debug_ws/install-input-wait/setup.bash"
export PYTHONDONTWRITEBYTECODE=1
# Scope large-image SHM transport to this navigation process tree only.
export FASTRTPS_DEFAULT_PROFILES_FILE="$NAV_BASE_ROOT/config/dds_large_images.xml"
export ROS_HOME="$NAV_BASE_ROOT/.ros"
export ROS_LOG_DIR="$NAV_BASE_ROOT/runs/ros"
mkdir -p "$ROS_HOME" "$ROS_LOG_DIR" "$NAV_BASE_ROOT/verification"
case "${1:-}" in
  manual)
    shift
    exec python -B "$NAV_BASE_ROOT/manual_start.py" "$@" ;;
  navigation)
    shift
    cd "$NAV_BASE_ROOT"
    exec ros2 launch "$NAV_BASE_ROOT/launch/navigation.launch.py" "$@" ;;
  localization)
    shift
    exec python -B "$NAV_BASE_ROOT/localize.py" "$@" ;;
  verify)
    shift
    export ROS_DOMAIN_ID=92
    exec python -B "$NAV_BASE_ROOT/verify_pipeline.py" "$@" ;;
  status)
    exec python -B "$NAV_BASE_ROOT/status.py" ;;
  *) echo 'Usage: run.bash navigation | localization MAP_ID/--list | status | verify' >&2; exit 2 ;;
esac
