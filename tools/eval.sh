#!/usr/bin/env bash
# Run the official evaluate.py for one or more planner configs. Usage (from the repo root):
#   bash tools/eval.sh dev  baseline C            # first 24 val scenes, sample seed 0 -> results/dev/
#   bash tools/eval.sh official C                 # 300 scenes, sample seeds 0 2 3   -> results/official/
#   SEEDS="2" bash tools/eval.sh official C       # one sample seed only (each writes its own report)
#   START=100222 bash tools/eval.sh dev baseline  # the next 24 val scenes (dev scenes 25-48) -> results/dev-from100222/
# Planner names map to --configs JSON below. WORKERS defaults to 12: on the 32-CPU L4 VM the GPU is the bottleneck and 12/16/24 workers all give ~80 steps/s (tools/bench_workers.py).
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export MUJOCO_GL=egl

mode=$1; shift
common='"candidates":16,"generate":16,"execute":1,"tau":0.25'
declare -A CFG=(
  [baseline]="{$common}"
  [A]="{\"agent\":\"planners.traj_cost:TrajCostPlanner\",$common}"
  [B]="{\"agent\":\"planners.lookahead:LookaheadPlanner\",$common,\"beta\":0.5}"
  [C]="{\"agent\":\"planners.subgoal_progress:SubgoalProgressPlanner\",$common,\"hold\":1}"
  [C2]="{\"agent\":\"planners.subgoal_progress:SubgoalProgressPlanner\",$common,\"hold\":2}"
  [R]="{\"agent\":\"planners.relocalize:RelocalizePlanner\",$common,\"back\":2,\"ahead\":3,\"margin\":0.7,\"patience\":4}"
  [CR]="{\"agent\":\"planners.progress_relocalize:ProgressRelocalizePlanner\",$common,\"hold\":2,\"back\":2,\"ahead\":3,\"margin\":0.7,\"patience\":4}"
  [CRb0]="{\"agent\":\"planners.progress_relocalize:ProgressRelocalizePlanner\",$common,\"hold\":2,\"back\":0,\"ahead\":3,\"margin\":0.7,\"patience\":4}"
  [D]="{\"agent\":\"planners.displacement:DisplacementPlanner\",$common,\"alpha\":0.5}"
  [DR]="{\"agent\":\"planners.short:DR\",$common,\"alpha\":0.5,\"back\":2,\"ahead\":3,\"margin\":0.7,\"patience\":4}"
  [DCR]="{\"agent\":\"planners.dcr:DCR\",$common,\"alpha\":0.5,\"hold\":2,\"back\":2,\"ahead\":3,\"margin\":0.7,\"patience\":4}"
  # DR with R limited to the neighbouring subgoals (-1..+1); s = no back-jumps to subgoals still within tau
  [DR11]="{\"agent\":\"planners.short:DR\",$common,\"alpha\":0.5,\"back\":1,\"ahead\":1,\"margin\":0.7,\"patience\":4}"
  [DR11s]="{\"agent\":\"planners.short:DR\",$common,\"alpha\":0.5,\"back\":1,\"ahead\":1,\"margin\":0.7,\"patience\":4,\"skip_reached\":true}"
  # dwell: hold each new subgoal for 8 decisions (4 s) before the next change
  [DRd]="{\"agent\":\"planners.short:DR\",$common,\"alpha\":0.5,\"back\":2,\"ahead\":3,\"margin\":0.7,\"patience\":4,\"dwell\":8}"
  [DR11sd]="{\"agent\":\"planners.short:DR\",$common,\"alpha\":0.5,\"back\":1,\"ahead\":1,\"margin\":0.7,\"patience\":4,\"skip_reached\":true,\"dwell\":8}"
  # E: offset-corrected goal (compare E vs D, ER vs DR)
  [E]="{\"agent\":\"planners.offset_goal:E\",$common,\"beta\":0.5}"
  [ER]="{\"agent\":\"planners.offset_goal:ER\",$common,\"beta\":0.5,\"back\":2,\"ahead\":3,\"margin\":0.7,\"patience\":4}"
  # tighter subgoal switching (tau 0.15 instead of 0.25)
  [D15]="{\"agent\":\"planners.displacement:DisplacementPlanner\",\"candidates\":16,\"generate\":16,\"execute\":1,\"tau\":0.15,\"alpha\":0.5}"
  [DR15]="{\"agent\":\"planners.short:DR\",\"candidates\":16,\"generate\":16,\"execute\":1,\"tau\":0.15,\"alpha\":0.5,\"back\":2,\"ahead\":3,\"margin\":0.7,\"patience\":4}"
  # score vs compute for the CR planners: same settings, N candidates
  [CR8]='{"agent":"planners.progress_relocalize:ProgressRelocalizePlanner","candidates":8,"generate":16,"execute":1,"tau":0.25,"hold":2,"back":2,"ahead":3,"margin":0.7,"patience":4}'
  [CR32]='{"agent":"planners.progress_relocalize:ProgressRelocalizePlanner","candidates":32,"generate":16,"execute":1,"tau":0.25,"hold":2,"back":2,"ahead":3,"margin":0.7,"patience":4}'
  [CRb0_8]='{"agent":"planners.progress_relocalize:ProgressRelocalizePlanner","candidates":8,"generate":16,"execute":1,"tau":0.25,"hold":2,"back":0,"ahead":3,"margin":0.7,"patience":4}'
  [CRb0_32]='{"agent":"planners.progress_relocalize:ProgressRelocalizePlanner","candidates":32,"generate":16,"execute":1,"tau":0.25,"hold":2,"back":0,"ahead":3,"margin":0.7,"patience":4}'
  # score vs compute: baseline scoring with N candidates
  [n8]='{"candidates":8,"generate":16,"execute":1,"tau":0.25}'
  [n32]='{"candidates":32,"generate":16,"execute":1,"tau":0.25}'
  [n48]='{"candidates":48,"generate":16,"execute":1,"tau":0.25}'
  [C32]='{"agent":"planners.subgoal_progress:SubgoalProgressPlanner","candidates":32,"generate":16,"execute":1,"tau":0.25,"hold":1}'
)
configs=()
for name in "$@"; do configs+=("${CFG[$name]:?unknown planner $name}"); done

case $mode in
  dev)      scenes=${SCENES:-24};  seeds=${SEEDS:-0};     out=results/dev${START:+-from$START} ;;
  official) scenes=300;            seeds=${SEEDS:-0 2 3}; out=results/official ;;
  *) echo "mode must be dev or official" >&2; exit 2 ;;
esac

# Permanent per-run log (never overwritten): everything below is also appended to results/logs/runs/.
mkdir -p results/logs/runs
log="results/logs/runs/$(date +%Y%m%d-%H%M%S)_${mode}_$(IFS=_; echo "$*")${START:+_from$START}.log"
exec > >(tee -a "$log") 2>&1
echo "# $(date -Is) eval.sh $mode $* START=${START:-100000} SCENES=$scenes SEEDS=$seeds WORKERS=${WORKERS:-12} commit=$(git rev-parse --short HEAD 2>/dev/null || echo ?)"

# Fail now, not after hours of GPU time, if evaluate.py could not save a report (filename > 255 bytes).
python tools/check_names.py --start-seed "${START:-100000}" --scenes "$scenes" --sample-seeds $seeds \
  --goals dataset/goals/scripted-val300-every80/goals.npz --configs "${configs[@]}"
if [ -n "${DRYRUN:-}" ]; then echo "dry run: names OK"; exit 0; fi

python -m assignment.training.planning.evaluate \
  checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt \
  --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz --start-seed "${START:-100000}" \
  --scenes "$scenes" --target-count 4 --horizon 1795 --sample-seeds $seeds \
  --workers "${WORKERS:-12}" --out-dir "$out" \
  --configs "${configs[@]}"
