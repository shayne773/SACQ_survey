#!/bin/bash
cd "$(dirname "$0")/.."
source tools/guard_lib.sh
stop_previous logs/diskguard.pid tools/diskguard.sh
nohup tools/diskguard.sh logs/diskguard.log "${1:-30}" "${2:-20}" "${3:-25}" >/dev/null 2>&1 &
echo $! > logs/diskguard.pid
echo "diskguard pid $(cat logs/diskguard.pid)"
