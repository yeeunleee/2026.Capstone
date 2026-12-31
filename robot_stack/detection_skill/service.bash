#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-status}" in
 start)
  mkdir -p "$ROOT/runs"
  exec systemd-run --user --unit=navigation-perception --collect \
    --property=KillMode=mixed --property=KillSignal=SIGINT --property=TimeoutStopSec=15 \
    --property="StandardOutput=append:$ROOT/runs/service.log" \
    --property="StandardError=append:$ROOT/runs/service.log" \
    /bin/bash "$ROOT/run.bash" start ;;
 stop) exec systemctl --user stop navigation-perception.service ;;
 status) exec systemctl --user status navigation-perception.service --no-pager ;;
 *) echo 'Usage: service.bash {start|stop|status}';exit 2 ;;
esac
