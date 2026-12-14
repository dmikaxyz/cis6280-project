#!/usr/bin/env bash
# Commit finished results on the VM (run there, from the repo root): every file under results/ except
#  - files of runs still in progress (their run folder, run log and the queue logs still being appended), so that
#    tracked files do not change under the VM checkout afterwards (that would block `git push vm`);
#  - *.mp4 / *.npz (ignored; published as release assets).
# Usage: bash tools/commit_results.sh "message"
set -euo pipefail
cd "$(dirname "$0")/.."
msg=${1:-"results: add finished runs"}
active=()
# run folders whose evaluate.py is still running: newest folder of each live eval.sh
for pid in $(pgrep -f '^bash tools/eval.sh' || true); do
  args=$(tr '\0' ' ' < /proc/$pid/cmdline)
  names=$(echo "$args" | awk '{for (i=4; i<=NF; i++) printf "%s%s", $i, (i<NF ? "_" : "")}')
  mode=$(echo "$args" | awk '{print $3}')
  d=$(ls -dt results/$mode*/*_"$names" 2>/dev/null | head -1 || true)
  [ -n "$d" ] && active+=("$d" "results/logs/runs/$(basename "$d")_$mode.log")
  out=$(readlink /proc/$pid/fd/1 2>/dev/null || true)   # a queued eval.sh writes into its queue log
  [ -f "$out" ] && active+=("$(realpath --relative-to=. "$out")")
done
# queue logs of waiters that have not finished (their command is pending or running)
for pid in $(pgrep -f 'while kill -0' || true); do
  log=$(readlink /proc/$pid/fd/1 2>/dev/null || true)
  [ -n "$log" ] && active+=("$(realpath --relative-to=. "$log")")
done
printf 'skipping (in progress): %s\n' "${active[@]:-none}"
git add results
for f in "${active[@]:-}"; do [ -n "$f" ] && git reset -q -- "$f" 2>/dev/null || true; done
git -c user.name=dmikaxyz -c user.email=dmikaxyz@users.noreply.github.com commit -q -m "$msg" && git log --oneline -1
git show --stat --oneline HEAD | tail -3
