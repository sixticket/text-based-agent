#!/bin/bash
set -euo pipefail

export REPO_DIR="${REPO_DIR:-/u/yplee/projects/last_experiment/hydro_testbed}"
export VENV_PATH="${VENV_PATH:-${REPO_DIR}/../granite/venv}"
export HYDRO_WORK_ROOT="${HYDRO_WORK_ROOT:-/work/hdd/bhqp/yplee/hydro_testbed/training_outputs_state}"
export TBA_WORK_ROOT="${TBA_WORK_ROOT:-/work/hdd/bhqp/yplee/last_experiment}"
export BASE_MODEL_PATH="${BASE_MODEL_PATH:-${TBA_WORK_ROOT}/olmo3_7b/model_weights}"

cd "$REPO_DIR"
mkdir -p logs "$HYDRO_WORK_ROOT"

test -f "$BASE_MODEL_PATH/config.json"
test -d "$HYDRO_WORK_ROOT/train_data/hydro_cpt_dataset"
test -d "$HYDRO_WORK_ROOT/train_data/hydro_sft_dataset"

cpt_job="$(sbatch --parsable --export=ALL slurm/run_cpt.slurm)"
sft_job="$(sbatch --parsable --dependency="afterok:${cpt_job}" --export=ALL slurm/run_sft.slurm)"

echo "CPT job: $cpt_job"
echo "SFT job: $sft_job (afterok:$cpt_job)"
