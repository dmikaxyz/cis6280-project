#!/usr/bin/env bash
# Run the official evaluate.py for one or more planner configs. Usage (from the repo root):
#   bash tools/eval.sh dev  baseline DR           # first 24 val scenes, sample seed 0
#   bash tools/eval.sh official DR                # 300 scenes, sample seeds 0 2 3
#   SEEDS="2" bash tools/eval.sh official DR      # one sample seed only (each writes its own report)
#   START=100222 bash tools/eval.sh dev baseline  # the next 24 val scenes (dev scenes 25-48)
#   DRYRUN=1 bash tools/eval.sh official DR       # only check the config / output names
# Each run writes into its own folder results/<dev|official>[-fromSTART]/<YYYYmmdd-HHMMSS>_<names>/ (never
# overwritten) together with params.json (every planner parameter of every config) and run.log.
# Planner names: the presets in planners/presets.py (python planners/presets.py lists them with their parameters),
# plus the special configs below. WORKERS defaults to 12 (on the 32-CPU L4 VM the GPU is the bottleneck).
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export MUJOCO_GL=egl

mode=$1; shift
run='"candidates":16,"generate":16,"execute":1'
declare -A CFG=(
  # the course baseline exactly as provided (GoalPlanningAgent, no agent override)
  [baseline]="{$run,\"tau\":0.25}"
  # score vs compute: N candidates
  [n8]='{"candidates":8,"generate":16,"execute":1,"tau":0.25}'
  [n32]='{"candidates":32,"generate":16,"execute":1,"tau":0.25}'
  [n48]='{"candidates":48,"generate":16,"execute":1,"tau":0.25}'
  [DR8]='{"agent":"planners.presets:DR","candidates":8,"generate":16,"execute":1}'
  [DR32]='{"agent":"planners.presets:DR","candidates":32,"generate":16,"execute":1}'
  [DR48]='{"agent":"planners.presets:DR","candidates":48,"generate":16,"execute":1}'
  [F8]='{"agent":"planners.presets:F","candidates":8,"generate":16,"execute":1}'
  [F32]='{"agent":"planners.presets:F","candidates":32,"generate":16,"execute":1}'
  [F48]='{"agent":"planners.presets:F","candidates":48,"generate":16,"execute":1}'
  [GF32]='{"agent":"planners.presets:GF","candidates":32,"generate":16,"execute":1}'
  [GF48]='{"agent":"planners.presets:GF","candidates":48,"generate":16,"execute":1}'
  [K32]='{"agent":"planners.presets:K","candidates":32,"generate":16,"execute":1}'
  [K48]='{"agent":"planners.presets:K","candidates":48,"generate":16,"execute":1}'
)
presets=" $(python -c 'import planners.presets as p; print(" ".join(p.PRESETS))') "
configs=()
for name in "$@"; do
  if [[ -n "${CFG[$name]:-}" ]]; then configs+=("${CFG[$name]}")
  elif [[ "$presets" == *" $name "* ]]; then configs+=("{\"agent\":\"planners.presets:$name\",$run}")
  else echo "unknown planner $name (presets:$presets)" >&2; exit 2; fi
done

case $mode in
  dev)      scenes=${SCENES:-24};  seeds=${SEEDS:-0};     base=results/dev${START:+-from$START} ;;
  official) scenes=300;            seeds=${SEEDS:-0 2 3}; base=results/official ;;
  *) echo "mode must be dev or official" >&2; exit 2 ;;
esac
goals=dataset/goals/scripted-val300-every80/goals.npz

# Fail now, not after hours of GPU time, if evaluate.py could not save a report (filename > 255 bytes).
python tools/check_names.py --start-seed "${START:-100000}" --scenes "$scenes" --sample-seeds $seeds \
  --goals "$goals" --configs "${configs[@]}"
if [ -n "${DRYRUN:-}" ]; then echo "dry run: names OK"; printf '%s\n' "${configs[@]}"; exit 0; fi

out="$base/$(date +%Y%m%d-%H%M%S)_$(IFS=_; echo "$*")"
mkdir -p "$out" results/logs/runs
log="$out/run.log"
exec > >(tee -a "$log" "results/logs/runs/$(basename "$out")_$mode.log") 2>&1
echo "# $(date -Is) eval.sh $mode $* START=${START:-100000} SCENES=$scenes SEEDS=$seeds WORKERS=${WORKERS:-12} commit=$(git rev-parse --short HEAD 2>/dev/null || echo ?)"
python - "$out/params.json" "$mode" "$scenes" "$seeds" "${START:-100000}" "$@" <<'EOF'
import json, subprocess, sys
import planners.presets as p
path, mode, scenes, seeds, start, *names = sys.argv[1:]
info = dict(mode=mode, scenes=int(scenes), sample_seeds=[int(s) for s in seeds.split()], start_seed=int(start),
            commit=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            planners={n: (p.params(n) if n in p.PRESETS else "see tools/eval.sh") for n in names})
open(path, "w").write(json.dumps(info, indent=1))
EOF

python -m assignment.training.planning.evaluate \
  checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt \
  --kind goal --goals "$goals" --start-seed "${START:-100000}" \
  --scenes "$scenes" --target-count 4 --horizon 1795 --sample-seeds $seeds \
  --workers "${WORKERS:-12}" --out-dir "$out" \
  --configs "${configs[@]}"
python tools/tidy_results.py "$out"   # <name>.s<seed>.json; contents unchanged
