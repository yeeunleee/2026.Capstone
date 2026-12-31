#!/usr/bin/env bash
# Original (not the historical navigation copy) owns SAM3, model and drop poses.
set -eo pipefail
SKILL="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CORE="$(cd "$SKILL/../../grasp_pipeline" && pwd)"
unset PYTHONPATH CAPSTONE_MOBILE_CONFIG CAPSTONE_SAM3_PYTHON CAPSTONE_SAM3_CHECKPOINT
export CAPSTONE_MOBILE_ROOT="$CORE/../piper_realsense" PYTHONDONTWRITEBYTECODE=1
source "$CORE/activate.sh"
exec "$CORE/.venv/bin/python" -B "$SKILL/collection_worker.py" "$@"
