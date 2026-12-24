# Source me from the experiment folder. Shared by the RAM guard (memwatch.sh) and the disk guard (diskguard.sh).

# pkill -f pattern for this experiment's own python steps ($PY [options] scripts/NAME.py). The interpreter is part of
# the pattern because other experiments on the same machine also run scripts/NAME.py. PY comes from env.sh.
LAB_PY=${PY:-${OPENPI_DIR:-openpi}/.venv/bin/python}
LAB_PAT="$(printf '%s' "$LAB_PY" | sed 's/[][\.*^$+?(){}|]/\\&/g')( -[^ ]+)* scripts/[a-z_0-9]+\.py"

stop_previous() {  # PIDFILE SCRIPT: stop the guard recorded in PIDFILE, unless that PID now belongs to something else
  local pid
  pid=$(cat "$1" 2>/dev/null) || return 0
  if [ -n "$pid" ] && ps -p "$pid" -o args= 2>/dev/null | grep -qF "$2"; then kill "$pid"; fi
  return 0
}
