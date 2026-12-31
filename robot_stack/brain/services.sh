#!/usr/bin/env bash
# Brain services on Thor, each kept alive by a small supervisor (restarts it if it exits).
#   ./services.sh start        real robot: skill server (needs the control center on :8080), hub (:8768), places editor (:8766)
#   ./services.sh start --sim  virtual robot instead (sim robot :8090, skill server --sim, hub, places editor, sim viewer :8767)
#   ./services.sh stop | status | logs NAME
# Logs: brain/runs/svc/NAME.log   Web: hub http://127.0.0.1:8768 (operator access code)
# At boot the real-robot set starts with the 8080 dashboard: systemd user unit robot-brain.service (brain/systemd/),
# PartOf scout-dashboard.service - it starts, restarts and stops together with :8080.
set -u
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"; cd "$ROOT"
D="$ROOT/runs/svc"; mkdir -p "$D"
PY="$ROOT/.venv/bin/python -u -B"

ours() {  # name -> true if its pid file points at OUR supervisor (after a reboot an old pid can belong to anything)
  local f="$D/$1.pid" p; [ -f "$f" ] || return 1; p=$(cat "$f")
  kill -0 "$p" 2>/dev/null && [ "$(readlink "/proc/$p/cwd")" = "$ROOT" ] && tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q "while true; do"
}
up() {  # name command...
  local name=$1; shift
  if ours "$name"; then echo "  $name: already running"; return; fi
  setsid bash -c "while true; do $*; echo \"[\$(date +%T)] exited (\$?) - restarting in 3 s\"; sleep 3; done" >> "$D/$name.log" 2>&1 < /dev/null &
  echo $! > "$D/$name.pid"; echo "  $name: started (log runs/svc/$name.log)"
}
down() {
  local name=$1
  if ours "$name"; then kill -- -"$(cat "$D/$name.pid")" 2>/dev/null && echo "  $name: stopped"; fi
  rm -f "$D/$name.pid"
}
status() {
  for f in "$D"/*.pid; do [ -e "$f" ] || { echo "  (nothing running)"; return; }; n=$(basename "$f" .pid)
    if ours "$n"; then echo "  $n: running"; else echo "  $n: dead"; fi; done
  echo "  mode: $(cat "$D/mode" 2>/dev/null || echo '?')"
}
case "${1:-status}" in
  start)
    if [ "${2:-}" = "--sim" ]; then
      echo sim > "$D/mode"
      up sim_robot "$PY sim/virtual_robot.py"; sleep 6
      up skill "./run.bash --sim"
      up viewer "$PY sim_viewer.py"
    else
      echo real > "$D/mode"
      curl -s -m2 -o /dev/null http://127.0.0.1:8080/ || echo "  주의: 제어 센터(:8080)가 응답하지 않습니다. 로봇 스택을 먼저 켜세요 (스킬 서버는 계속 다시 시도합니다)."
      up skill "./run.bash"
    fi
    CCARG=""; [ "$(cat "$D/mode")" = sim ] && CCARG="--cc http://127.0.0.1:8090"
    sleep 3; up hub "$PY hub.py $CCARG"; up editor "$PY places_editor.py"
    [ -f "$D/agent.want" ] && "$0" agent-start
    echo "  hub: http://127.0.0.1:8768  (운영 화면 접속 코드로 로그인)";;
  stop) for n in agent hub editor viewer skill sim_robot; do down $n; done;;
  agent-start)   # brain agent on Thor (Claude Code here), chat only; the hub page switches it (2026-12-03)
    touch "$D/agent.want"
    ( umask 077; $PY -c 'import json,sys;t=open(".token").read().strip();json.dump({"mcpServers":{"robot":{"type":"http","url":"http://127.0.0.1:8765/mcp","headers":{"Authorization":"Bearer "+t}}}},open("mac/.mcp.json","w"),indent=2)' )
    up agent "env PATH=$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin $PY mac/voice/agent.py --brain-only --no-mic --no-speak --hub http://127.0.0.1:8768";;
  agent-stop) rm -f "$D/agent.want"; down agent;;
  restart) "$0" stop; sleep 2; shift; "$0" start "$@";;
  status) status;;
  logs) tail -n 40 "$D/${2:-hub}.log";;
  *) echo "usage: $0 start [--sim] | stop | restart [--sim] | status | logs NAME | agent-start | agent-stop";;
esac
