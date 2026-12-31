#!/usr/bin/env bash
# Grasp action transport test: start the grasp server (motion disabled, isolated domain), run the test, always stop it.
N="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"; export ROS_DOMAIN_ID=93 ROS_LOCALHOST_ONLY=1
cd $N/grasp_skill
setsid bash run.bash server > ${VRUN_LOGS:-/tmp/vrun}/grasp_server.log 2>&1 < /dev/null & pid=$!
trap 'kill -TERM -- -$pid 2>/dev/null; sleep 2; kill -KILL -- -$pid 2>/dev/null' EXIT
source /opt/ros/jazzy/setup.bash; source ros2_ws/install/setup.bash
sleep 10
timeout 120 python3 -B tests/ros_action_test.py $N/grasp_skill
