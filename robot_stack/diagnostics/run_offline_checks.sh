#!/usr/bin/env bash
# Every hardware-free check in its own environment: no CAN, camera, chassis or arm I/O; ROS checks use isolated DDS domains.
# usage: bash diagnostics/run_offline_checks.sh [name,name,...]     logs: /tmp/vrun/<name>.log, summary at the end
# Not covered (need the robot): nav2_baseline/verify_can_live.py, slam_stack/check_live.py.
N="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"; L=${VRUN_LOGS:-/tmp/vrun}; mkdir -p $L; : > $L/summary.txt
export ROS_LOCALHOST_ONLY=1 PYTHONDONTWRITEBYTECODE=1
run() {  # name timeout cmd...
  local name=$1 t=$2; shift 2; local t0=$(date +%s)
  ( eval "$@" ) > $L/$name.log 2>&1 < /dev/null; local rc=$?
  printf "%-26s rc=%-4s %4ss  %s\n" "$name" "$rc" "$(( $(date +%s) - t0 ))" "$(grep -E "^(FAILED|OK|Ran |=+ .* (passed|failed))|passed|\"passed\"" $L/$name.log | tail -1 | cut -c1-90)" | tee -a $L/summary.txt
}
ONLY=${1:-all}
want() { [ "$ONLY" = all ] || [[ ",$ONLY," == *",$1,"* ]]; }
NAVENV="cd $N/nav2_baseline && source ../scout/activate.bash && source debug_ws/install-v2/setup.bash && source debug_ws/install-input-wait/setup.bash"
want drive_gate        && run drive_gate 120 "$NAVENV && timeout 110 python -B verify_drive_gate.py"
want pipeline          && run pipeline 300 "$NAVENV && export ROS_DOMAIN_ID=92 && timeout 290 python -B verify_pipeline.py"
want nav2_real_map      && run nav2_real_map 400 "$NAVENV && export ROS_DOMAIN_ID=88 && timeout 390 python -B $N/diagnostics/nav2_real_map_plans.py true"
want slam_smoke        && run slam_smoke 300 "cd $N/slam_stack && timeout 290 bash run.bash smoke"
want slam_tests        && run slam_tests 120 "cd $N/slam_stack && source ../scout/activate.bash && timeout 110 python -B -m pytest -q tests"
want control_center    && run control_center 300 "cd $N/control_center && source ../scout/activate.bash && export ROS_DOMAIN_ID=95 && timeout 290 python -B -m pytest -q tests"
want loc_contract      && run loc_contract 120 "cd $N/localization_runtime && source ../scout/activate.bash && export PYTHONPATH=$N/relocalization_benchmark/deps:$N/localization_runtime && timeout 110 $N/slam_benchmark/.venv/bin/python -B -m unittest -v test_contract"
want loc_replay        && run loc_replay 400 "cd $N/localization_runtime && export ROS_DOMAIN_ID=94 && timeout 390 bash run.bash test-ros-replay"
want detection         && run detection 200 "cd $N/detection_skill && source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash && export ROS_DOMAIN_ID=96 && timeout 190 python3 -B -m pytest -q tests"
want readiness         && run readiness 120 "cd $N/robot_integration && source ../scout/activate.bash && source ../grasp_skill/ros2_ws/install/setup.bash && export ROS_DOMAIN_ID=97 && timeout 110 python -B -m pytest -q tests"
want deferred_startup  && run deferred_startup 120 "cd $N && source /opt/ros/jazzy/setup.bash && export ROS_DOMAIN_ID=98 && timeout 110 python3 -B diagnostics/check_deferred_startup.py"
want lookdown          && run lookdown 120 "cd $N && source /opt/ros/jazzy/setup.bash && export ROS_DOMAIN_ID=99 && timeout 110 python3 -B diagnostics/check_lookdown.py"
want arm_default       && run arm_default 600 "cd $N/arm_default && timeout 590 bash run.bash test"
want arm_return_action && run arm_return_action 120 "cd $N/arm_default/tests && source /opt/ros/jazzy/setup.bash && source $N/arm_action_ws/install/setup.bash && export ROS_DOMAIN_ID=89 && timeout 110 python3 -B -m pytest -q test_return_action.py"
want grasp_contract    && run grasp_contract 120 "cd $N/grasp_skill && source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash && timeout 110 python3 -B -m pytest -q tests/test_contract.py"
want grasp_ros_action  && run grasp_ros_action 200 "VRUN_LOGS=$L timeout 190 bash $N/diagnostics/grasp_action_check.sh"
want brain_selftest    && run brain_selftest 200 "cd $N/brain && timeout 190 .venv/bin/python -B selftest.py"
echo; cat $L/summary.txt
! grep -qv "rc=0 " $L/summary.txt
