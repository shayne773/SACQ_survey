#!/bin/bash
# memwatch.sh LOG [interval] [kill_threshold_used_gb]
# Logs used/available RAM and per-process RSS of the lab's python processes; terminates this experiment's python steps
# (LAB_PAT in guard_lib.sh) if used RAM exceeds the threshold (guard against the WSL OOM killer).
source "$(dirname "$0")/guard_lib.sh"
LOG=$1; INT=${2:-5}; LIMIT=${3:-22}
PAT="openpi/.venv/bin/python"
while true; do
  read -r used avail <<<"$(free -m | awk '/Mem:/{print $3, $7}')"
  n=$(pgrep -fc "$PAT")
  rss=$(ps -eo rss,args | grep "[o]penpi/.venv/bin/python" | awk '{s+=$1} END{print int(s/1024)}')
  top=$(ps -eo rss,args --sort=-rss | grep "[o]penpi/.venv/bin/python" | head -4 | awk '{printf "%dMB ", $1/1024}')
  echo "$(date +%H:%M:%S) used=${used}MB avail=${avail}MB py_procs=$n py_rss_sum=${rss}MB top=$top" >> "$LOG"
  if [ "$used" -gt $((LIMIT*1024)) ]; then
    echo "$(date +%H:%M:%S) GUARD: used ${used}MB > ${LIMIT}GB, terminating python runs" >> "$LOG"
    pkill -TERM -f "$LAB_PAT" ; sleep 5
    pkill -KILL -f "$LAB_PAT"
  fi
  sleep "$INT"
done
