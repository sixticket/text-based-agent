#!/bin/bash
#SBATCH --job-name=sft_olmo3
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --account=bhqp-dtai-gh
#SBATCH --output=/work/hdd/bhqp/yplee/last_experiment/slurm_logs/%x-%j.out

set -euo pipefail
PROJECT_ROOT="${LAST_EXPERIMENT_ROOT:-/u/yplee/projects/last_experiment}"
export TBA_WORK_ROOT="${TBA_WORK_ROOT:-/work/hdd/bhqp/yplee/last_experiment}"
export HF_HOME="${HF_HOME:-${TBA_WORK_ROOT}/cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export TORCH_HOME="${TORCH_HOME:-${TBA_WORK_ROOT}/cache/torch}"
export TMPDIR="${TMPDIR:-${TBA_WORK_ROOT}/tmp/${SLURM_JOB_ID}}"
mkdir -p "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}" "${TORCH_HOME}" "${TMPDIR}"

echo "============================================"
echo "Start: $(date)"
echo "Node:  $(hostname)"
echo "GPU:   $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "============================================"

module load python/3.11.9
source "${OLMO_VENV:-${PROJECT_ROOT}/granite/venv}/bin/activate"
cd "${PROJECT_ROOT}/olmo/nuclear"

python -u train_sft.py

echo ""
echo "============================================"
echo "Done: $(date)"
echo "============================================"
