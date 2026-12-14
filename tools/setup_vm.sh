#!/usr/bin/env bash
# One-time setup of a GPU VM (Ubuntu + NVIDIA driver) for this repo. Run from the repo root:
#   bash tools/setup_vm.sh
# Installs system libraries for headless MuJoCo rendering, runs the course's scripts/setup.sh (.venv with
# pinned packages + hand assets), then downloads the frozen checkpoints and subgoal files to the paths the
# course's Stage 5 commands use (checkpoints/..., dataset/goals/...). Weights are not in git.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi not found: install the NVIDIA driver first (or use a GCP Deep Learning VM image)" >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "CPUs: $(nproc)"

sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  libegl1 libgl1 libgles2 libglib2.0-0 ffmpeg git python3-venv python3-dev

# The course setup defaults to python3.12; use the system python3 (3.13 on Debian 13) if 3.12 is missing.
export PYTHON_BIN="${PYTHON_BIN:-$(command -v python3.12 || command -v python3)}"
echo "python: $PYTHON_BIN ($($PYTHON_BIN --version))"
bash scripts/setup.sh --worldmodel

export HF_HUB_DISABLE_XET=1
.venv/bin/python - <<'EOF'
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download

files = [
    ("YongYong/cis6280-stack-world-models-v2", "model", "jepa/smwm-c3/model.pt", "checkpoints/jepa/smwm-c3/model.pt"),
    ("YongYong/cis6280-stack-world-models-v2", "model", "policy/df-smwm-c1-sigma04/policy.pt",
     "checkpoints/policy/df-smwm-c1-sigma04/policy.pt"),
    ("YongYong/cis6280-stack-datasets-v2", "dataset", "goals/scripted-val300-every80/goals.npz",
     "dataset/goals/scripted-val300-every80/goals.npz"),
    ("YongYong/cis6280-stack-datasets-v2", "dataset", "goals/scripted-val100-every80/goals.npz",
     "dataset/goals/scripted-val100-every80/goals.npz"),
]
for repo, kind, name, dest in files:
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        print("already there", dest)
        continue
    dest.parent.mkdir(parents=True, exist_ok=True)
    print("downloading", name, flush=True)
    shutil.copyfile(hf_hub_download(repo, name, repo_type=kind), dest)
print("checkpoints and goals ready")
EOF

MUJOCO_GL=egl .venv/bin/python -c "
import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))
from assignment.training.data.task import StackTaskEnv, TaskConfig
env = StackTaskEnv(TaskConfig(target_count=4, horizon=10, terminate_on_ground=False), 100038)
env.reset(('init', 100038)); env.env.resolution = 128
print('render', [f.shape for f in env.env.render()]); env.close()
"
echo "VM ready. Activate with: source .venv/bin/activate && export MUJOCO_GL=egl"
