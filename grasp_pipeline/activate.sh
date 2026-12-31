#!/usr/bin/env bash
CUROBO_GRASP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CUROBO_GRASP_ROOT
export PYTHONUNBUFFERED=1
source "$CUROBO_GRASP_ROOT/.venv/bin/activate"
export PATH="/usr/local/cuda/bin:$PATH"
export XDG_CACHE_HOME="$CUROBO_GRASP_ROOT/.cache"
export UV_CACHE_DIR="$CUROBO_GRASP_ROOT/.cache/uv"
export WARP_CACHE_PATH="$CUROBO_GRASP_ROOT/.cache/warp"
export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
export TRITON_CACHE_DIR="$CUROBO_GRASP_ROOT/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$CUROBO_GRASP_ROOT/.cache/torchinductor"
export GRASPGENX_CHECKPOINT_DIR="$CUROBO_GRASP_ROOT/assets/checkpoints"
export GRASPGENX_GRIPPER_CFG_DIR="$CUROBO_GRASP_ROOT/assets"
export GRASPGENX_CPP_RUNTIME_LIBRARY="$CUROBO_GRASP_ROOT/build/lib/libgraspgenx_runtime.so"
export GRASPGENX_CPP_RUNTIME_ARTIFACTS="$CUROBO_GRASP_ROOT/assets/native/thor-sm110-d200"
