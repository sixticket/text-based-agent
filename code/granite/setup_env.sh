#!/bin/bash
set -euo pipefail

project_root="${GRANITE_PROJECT_ROOT:-/u/yplee/projects/last_experiment/granite}"
pyrk_repo="${PYRK_REPO:-/u/yplee/projects/last_experiment/pyrk_repo}"
export GRANITE_WORK_ROOT="${GRANITE_WORK_ROOT:-/work/hdd/bhqp/yplee/last_experiment/granite}"
export HF_HOME="${HF_HOME:-${GRANITE_WORK_ROOT}/cache/huggingface}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${GRANITE_WORK_ROOT}/cache/pip}"
mkdir -p "${HF_HOME}" "${PIP_CACHE_DIR}"

module use /sw/user/modules/python
module load python/miniforge3_pytorch

cd "$project_root"
python -m venv --system-site-packages venv
source venv/bin/activate
python -m pip install --upgrade pip wheel
python -m pip install -r requirements.txt
python -m pip install -e "$pyrk_repo"

python - <<'PY'
import torch
import transformers
import datasets
import pyXSteam
import pyrk

print("torch:", torch.__version__)
print("transformers:", transformers.__version__)
print("datasets:", datasets.__version__)
print("CUDA visible on login node:", torch.cuda.is_available())
print("Environment setup complete.")
PY
