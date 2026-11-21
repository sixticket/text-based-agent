#!/bin/bash
#SBATCH --job-name=infer_olmo3
#SBATCH --partition=ghx4
#SBATCH --gpus=1
#SBATCH --time=06:00:00
#SBATCH --account=bhqp-dtai-gh
#SBATCH --output=/work/hdd/bhqp/yplee/last_experiment/slurm_logs/%x-%j.out

set -euo pipefail
PROJECT_ROOT="${LAST_EXPERIMENT_ROOT:-/u/yplee/projects/last_experiment}"
export TBA_WORK_ROOT="${TBA_WORK_ROOT:-/work/hdd/bhqp/yplee/last_experiment}"

echo "============================================"
echo "Start: $(date)"
echo "Node:  $(hostname)"
echo "============================================"

module load python/3.11.9
source "${OLMO_VENV:-${PROJECT_ROOT}/granite/venv}/bin/activate"
cd "${PROJECT_ROOT}/olmo/nuclear"

python -u run_inference.py

echo ""
echo "============================================"
echo "Done: $(date)"
echo "============================================"
