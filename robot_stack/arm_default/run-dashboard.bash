#!/usr/bin/env bash
# Start 8080 in normal mode (driving, missions, arm actions allowed; operator locks still apply). Same environment as run-dashboard-setup.bash, without SCOUT_SETUP_ONLY.
set -euo pipefail
NAV_ARM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
set +u
source "$NAV_ARM_ROOT/../scout/activate.bash"
source "$NAV_ARM_ROOT/../arm_action_ws/install/setup.bash"
set -u
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$NAV_ARM_ROOT/.cache"
export TMPDIR="$NAV_ARM_ROOT/.cache/tmp"
mkdir -p "$TMPDIR"
cd "$NAV_ARM_ROOT/../control_center"
exec python -B server.py
