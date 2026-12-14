#!/usr/bin/env bash
# Dry-run the output-filename check of tools/eval.sh for the given configs (default: all), dev and official mode.
cd "$(dirname "$0")/.."
source .venv/bin/activate
names=${*:-$(grep -oE '^\s+\[[A-Za-z0-9_]+\]' tools/eval.sh | tr -d ' []') $(python -c 'import planners.presets as p; print(" ".join(p.PRESETS))')}
for c in $names; do
  for mode in dev official; do
    printf '%-8s %-9s ' "$c" "$mode"
    DRYRUN=1 bash tools/eval.sh "$mode" "$c" 2>&1 | grep -E 'dry run|TOO LONG|aborting' | head -1
  done
done
