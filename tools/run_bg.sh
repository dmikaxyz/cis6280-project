#!/usr/bin/env bash
# Run any command in the background, detached from SSH, appending to a log (never overwriting); prints its PID.
# Usage: bash tools/run_bg.sh LOG command args...
cd "$(dirname "$0")/.."
log=$1; shift
echo "# $(date -Is) $*" >> "$log"
setsid nohup "$@" >> "$log" 2>&1 < /dev/null &
echo "started pid $! -> $log"
