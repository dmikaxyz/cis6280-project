#!/usr/bin/env bash
# Stop an evaluate.py run early once it has saved COUNT reports (later configs in its list are skipped).
# Usage: bash tools/stop_when.sh RUN_DIR COUNT EVAL_PID   (runs in the background, appends to results/logs/stop_when.log)
dir=$1; count=$2; pid=$3
log=results/logs/stop_when.log
setsid nohup bash -c "
  until [ \$(ls '$dir'/*.json 2>/dev/null | grep -vc params.json) -ge $count ]; do
    kill -0 $pid 2>/dev/null || { echo \"\$(date -Is) $pid ended on its own\"; exit 0; }
    sleep 10
  done
  sleep 5
  echo \"\$(date -Is) $dir has $count reports: stopping evaluate $pid and its workers\"
  pkill -P $pid; kill $pid
  sleep 5
  .venv/bin/python tools/tidy_results.py '$dir'
" >> "$log" 2>&1 < /dev/null &
echo "watching $dir for $count reports, then stopping $pid -> $log"
