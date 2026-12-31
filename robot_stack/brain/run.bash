#!/usr/bin/env bash
# Robot skill server (MCP) for the LLM brain. Add --dry-run to simulate movement.
# ROS 2 (Jazzy) is sourced so the server can call the Nav2 spin / drive_on_heading behaviours.
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
export ROS_LOG_DIR="$ROOT/runs/ros"; mkdir -p "$ROS_LOG_DIR"
exec "$ROOT/.venv/bin/python" -u -B "$ROOT/skill_server.py" "$@"
