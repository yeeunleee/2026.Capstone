#!/usr/bin/env bash
# Same environment as the ROS grasp skill server (ros2_ws/.../server.py environment()), for nav_grasp.py.
set -eo pipefail
SKILL="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CORE="$SKILL/upstream/grasp_pipeline"
CACHE="$SKILL/.cache"; mkdir -p "$CACHE"
export PYTHONPATH="$CORE/src:$SKILL/upstream/rgbd_capture/src:$SKILL/upstream/piper_realsense/src:$CORE/vendor/curobo:$CORE/vendor/GraspGenX:$SKILL/upstream/piper_realsense/vendor/pyAgxArm"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export CUROBO_GRASP_ROOT="$CORE" CAPSTONE_MOBILE_ROOT="$SKILL/upstream/piper_realsense"
export CAPSTONE_MOBILE_CONFIG="$CORE/calibration/mobile_nav.toml"
export XDG_CACHE_HOME="$CACHE" WARP_CACHE_PATH="$CACHE/warp" TRITON_CACHE_DIR="$CACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE/torchinductor" TORCH_EXTENSIONS_DIR="$CACHE/torch_extensions"
export HF_HOME="$CACHE/huggingface" MPLCONFIGDIR="$CACHE/matplotlib"
export GRASPGENX_CHECKPOINT_DIR="$CORE/assets/checkpoints" GRASPGENX_GRIPPER_CFG_DIR="$CORE/assets"
export GRASPGENX_CPP_RUNTIME_LIBRARY="$CORE/build/lib/libgraspgenx_runtime.so" GRASPGENX_CPP_RUNTIME_ARTIFACTS="$CORE/assets/native/thor-sm110"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
exec nice -n 10 "$CORE/.venv/bin/python" -B "$SKILL/nav_grasp.py" "$@"
