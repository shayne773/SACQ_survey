#!/bin/bash
# (Re)start the RAM guard; pidfile avoids pkill -f matching the caller's own command line.
cd "$(dirname "$0")/.."
source tools/guard_lib.sh
stop_previous logs/memwatch.pid tools/memwatch.sh
nohup tools/memwatch.sh logs/memwatch.log "${1:-5}" "${2:-22}" >/dev/null 2>&1 &
echo $! > logs/memwatch.pid
echo "guard pid $(cat logs/memwatch.pid)"
