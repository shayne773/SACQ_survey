#!/bin/bash
# diskguard.sh LOG [interval_s] [stop_below_gb] [resume_above_gb]
# The WSL ext4.vhdx lives on C:, so lab writes grow it; WSL crashed 2026-11-24 21:16Z with C: full. This guard logs
# free space on /mnt/c and / and, when C: free drops below the stop threshold, SIGSTOPs this experiment's python
# steps (their simulator workers then wait for them; a stopped process loses nothing) and appends one blocked: line
# to the status file; it SIGCONTs them and appends resolved: once C: free is back above the resume threshold.
# LOG with the suffix .stopped exists while the steps are stopped, so that a restarted guard still resumes them.
source "$(dirname "$0")/guard_lib.sh"
LOG=$1; INT=${2:-30}; STOP=${3:-20}; RESUME=${4:-25}
STATUS=${SACQ_STATUS_FILE:-/dev/null}  # optional status file for the blocked:/resolved: lines
MARK=${LOG%.log}.stopped
stopped=0; [ -f "$MARK" ] && stopped=1
while true; do
  c=$(df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9)
  r=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
  echo "$(date -u +%FT%TZ) c_free=${c}G root_free=${r}G stopped=$stopped" >> "$LOG"
  if [ "$stopped" = 0 ] && [ "$c" -lt "$STOP" ]; then
    touch "$MARK"; pkill -STOP -f "$LAB_PAT"; stopped=1
    echo "$(date -u +%FT%TZ) GUARD: C: free ${c}G < ${STOP}G, SIGSTOPped lab python" >> "$LOG"
    echo "blocked: [key=sacq-pi05-cdrive] C: free space ${c} GB < ${STOP} GB (WSL vhdx grows on C:); pipeline paused (SIGSTOP), resumes by itself once C: free > ${RESUME} GB" >> "$STATUS"
  elif [ "$stopped" = 1 ] && [ "$c" -gt "$RESUME" ]; then
    pkill -CONT -f "$LAB_PAT"; stopped=0; rm -f "$MARK"
    echo "$(date -u +%FT%TZ) GUARD: C: free ${c}G > ${RESUME}G, SIGCONT lab python" >> "$LOG"
    echo "resolved: [key=sacq-pi05-cdrive] C: free space back to ${c} GB; pipeline resumed" >> "$STATUS"
  elif [ "$stopped" = 1 ]; then
    pkill -STOP -f "$LAB_PAT"   # also catch processes started after the first stop
  fi
  sleep "$INT"
done
