#!/usr/bin/env bash
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
source ../../scout/activate.bash
python -c 'import moveit_msgs' || { echo 'MoveIt is missing. Run install-dependencies.bash first.'; exit 1; }
exec ros2 launch ./move_group.launch.py
