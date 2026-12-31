# Usage: source ~/capstone_ws/robot_stack/scout/activate.bash
SCOUT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
source "$SCOUT_ROOT/.venv/bin/activate"
export CPLUS_INCLUDE_PATH="$SCOUT_ROOT/deps/local/usr/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
if [ -f "$SCOUT_ROOT/ros2_ws/install/setup.bash" ]; then
  source "$SCOUT_ROOT/ros2_ws/install/setup.bash"
fi
