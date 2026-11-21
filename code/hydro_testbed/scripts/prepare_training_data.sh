#!/bin/bash
set -euo pipefail

export REPO_DIR="${REPO_DIR:-/u/yplee/projects/last_experiment/hydro_testbed}"
export VENV_PATH="${VENV_PATH:-${REPO_DIR}/../granite/venv}"
export HYDRO_WORK_ROOT="${HYDRO_WORK_ROOT:-/work/hdd/bhqp/yplee/hydro_testbed/training_outputs_state}"

cd "$REPO_DIR"
module use /sw/user/modules/python
module load python/miniforge3_pytorch
source "$VENV_PATH/bin/activate"

python data/validate_measurements.py
python data/validate_split.py
python distillation/validate_reasoning.py
python train/prepare_cpt_data.py
python train/prepare_sft_data.py
python train/train_cpt.py --validate-only
python train/train_sft.py --validate-only

echo "DeltaAI training data ready under $HYDRO_WORK_ROOT/train_data"
