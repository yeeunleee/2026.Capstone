#!/usr/bin/env bash
set -euo pipefail
NAV_ARM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
NAV_WORKSPACE="$(dirname -- "$(dirname -- "$NAV_ARM_ROOT")")"
NAV_PYTHON="$NAV_WORKSPACE/grasp_pipeline/.venv/bin/python"
test -x "$NAV_PYTHON" || { echo "Missing grasp-team Python environment: $NAV_PYTHON" >&2; exit 1; }
# The installed runtime is read-only. All generated caches belong to navigation.
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$NAV_ARM_ROOT/vendor:$NAV_ARM_ROOT"
export XDG_CACHE_HOME="$NAV_ARM_ROOT/.cache"
export WARP_CACHE_PATH="$NAV_ARM_ROOT/.cache/warp"
export TRITON_CACHE_DIR="$NAV_ARM_ROOT/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$NAV_ARM_ROOT/.cache/torchinductor"
export TORCH_EXTENSIONS_DIR="$NAV_ARM_ROOT/.cache/torch_extensions"
export CUDA_CACHE_PATH="$NAV_ARM_ROOT/.cache/cuda"
export MPLCONFIGDIR="$NAV_ARM_ROOT/.cache/matplotlib"
export TMPDIR="$NAV_ARM_ROOT/.cache/tmp"
export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
export PATH="/usr/local/cuda/bin:$PATH"
mkdir -p "$TMPDIR"
cd "$NAV_ARM_ROOT"
if [[ "${1:-}" == web ]]; then
    shift
    exec "$NAV_PYTHON" -B "$NAV_ARM_ROOT/web.py" "$@"
fi
if [[ "${1:-}" == test ]]; then
    shift
    exec "$NAV_PYTHON" -B -m unittest discover -s tests -v "$@"
fi
exec "$NAV_PYTHON" -B "$NAV_ARM_ROOT/default_pose.py" "$@"
