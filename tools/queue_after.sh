#!/usr/bin/env bash
# Run a command in the background once process PID has exited, detached from the SSH session.
# Usage: bash tools/queue_after.sh PID LOGFILE command args...
pid=$1; log=$2; shift 2
setsid nohup bash -c 'while kill -0 "$0" 2>/dev/null; do sleep 10; done; "${@}"' "$pid" "$@" >> "$log" 2>&1 < /dev/null &   # append: never overwrite an existing log
echo "queued after $pid: $* -> $log"
