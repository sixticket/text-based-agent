#!/bin/bash
#SBATCH --job-name=olmo-nuclear-cpt
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --account=bhqp-dtai-gh
#SBATCH --output=/work/hdd/bhqp/yplee/last_experiment/slurm_logs/%x-%j.out

set -euo pipefail
PROJECT_ROOT="${LAST_EXPERIMENT_ROOT:-/u/yplee/projects/last_experiment}"
export TBA_WORK_ROOT="${TBA_WORK_ROOT:-/work/hdd/bhqp/yplee/last_experiment}"
export TBA_OUTPUT_ROOT="${TBA_OUTPUT_ROOT:-${TBA_WORK_ROOT}}"
export HF_HOME="${HF_HOME:-${TBA_WORK_ROOT}/cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export TORCH_HOME="${TORCH_HOME:-${TBA_WORK_ROOT}/cache/torch}"
export TMPDIR="${TMPDIR:-${TBA_OUTPUT_ROOT}/tmp/${SLURM_JOB_ID}}"
mkdir -p "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}" "${TORCH_HOME}" "${TMPDIR}"

module use /sw/user/modules/python
module load python/miniforge3_pytorch
source "${OLMO_VENV:-${PROJECT_ROOT}/granite/venv}/bin/activate"
cd "${PROJECT_ROOT}"
module list
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
srun python -u olmo/cpt/nuclear_train_cpt.py
