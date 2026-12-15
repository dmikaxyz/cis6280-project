#!/usr/bin/env bash
# Run tools/render.py in the background, detached from SSH, appending to a log (never overwriting).
# Usage: bash tools/render_bg.sh LOG render.py-args...
cd "$(dirname "$0")/.."
log=$1; shift
echo "# $(date -Is) render.py $*" >> "$log"
MUJOCO_GL=egl setsid nohup .venv/bin/python tools/render.py "$@" >> "$log" 2>&1 < /dev/null &
echo "started pid $! -> $log"
