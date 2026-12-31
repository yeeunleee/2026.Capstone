#!/usr/bin/env bash
# PiPER + RealSense only. Never starts or calls Scout/Nav2/control-center.
set -eo pipefail
NAV="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CORE="$(cd "$NAV/../grasp_pipeline" && pwd)"
unset PYTHONPATH CAPSTONE_MOBILE_CONFIG CAPSTONE_SAM3_PYTHON CAPSTONE_SAM3_CHECKPOINT
export CAPSTONE_MOBILE_ROOT="$CORE/../piper_realsense" PYTHONDONTWRITEBYTECODE=1
source "$CORE/activate.sh"
exec "$CORE/.venv/bin/python" -B "$NAV/grasp_skill/fixed_base_sort.py" "$@"
