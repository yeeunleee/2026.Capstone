#!/usr/bin/env bash
set -eo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$TASK_ROOT/../scout/activate.bash"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$TASK_ROOT/../relocalization_benchmark/deps:$TASK_ROOT:${PYTHONPATH:-}"
export TORCH_HOME="$TASK_ROOT/../relocalization_benchmark/models/torch"
export CUDA_CACHE_PATH="$TASK_ROOT/../relocalization_benchmark/.cache/cuda"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
TASK_PYTHON="$TASK_ROOT/../slam_benchmark/.venv/bin/python"
case "${1:-}" in
  prepare) shift;exec nice -n 10 "$TASK_PYTHON" -u -B "$TASK_ROOT/engine.py" "$@" ;;
  probe-saved) shift;exec nice -n 10 "$TASK_PYTHON" -u -B "$TASK_ROOT/probe_saved.py" "$@" ;;
  test-ros-replay) shift;exec nice -n 10 "$TASK_PYTHON" -u -B "$TASK_ROOT/test_ros_replay.py" "$@" ;;
  shadow) shift;exec nice -n 10 "$TASK_PYTHON" -u -B "$TASK_ROOT/ros_node.py" --shadow "$@" ;;
  *) echo 'Use prepare MAP_ID | probe-saved | shadow --map-id MAP_ID --session TOKEN --seconds N' >&2;exit 2 ;;
esac
