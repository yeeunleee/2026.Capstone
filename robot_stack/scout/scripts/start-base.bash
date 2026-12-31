#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../activate.bash"
exec ros2 launch scout_base scout_mini_base.launch.py port_name:="${SCOUT_CAN_INTERFACE:-can5}" is_scout_mini:=true is_omni_wheel:=false "$@"
