#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CAPSTONE_WORKSPACE="$(dirname -- "$PROJECT_ROOT")"
export CAPSTONE_UID="${SUDO_UID:-$(id -u)}"
export CAPSTONE_GID="${SUDO_GID:-$(id -g)}"
cd "$PROJECT_ROOT"
export CAPSTONE_ARM_SPEED_SCALE="${CAPSTONE_ARM_SPEED_SCALE:-$(.venv/bin/python -c 'from capstone_curobo.motion_settings import default_pick_speed_scale; print(default_pick_speed_scale())')}"
docker_command=(docker)
if ! docker info >/dev/null 2>&1; then docker_command=(sudo docker); fi
compose=("${docker_command[@]}" compose -f "$PROJECT_ROOT/compose.yaml")
case "${1:-status}" in
  config) "${compose[@]}" config ;;
  up)
    # A reviewable native service must be stopped before claiming its socket.
    .venv/bin/curobo-grasp runtime-service stop
    "${compose[@]}" build grasp
    "${compose[@]}" build sam3
    "${compose[@]}" up -d --no-build --wait
    CAPSTONE_RUNTIME_EXTERNAL=1 .venv/bin/curobo-grasp runtime-service start --speed-scale "$CAPSTONE_ARM_SPEED_SCALE"
    ;;
  down)
    .venv/bin/curobo-grasp runtime-service stop
    "${compose[@]}" down
    ;;
  status) "${compose[@]}" ps ;;
  logs) "${compose[@]}" logs --tail 100 ;;
  *) echo 'Usage: bash tools/runtime_containers.sh [config|up|down|status|logs]' >&2; exit 2 ;;
esac
