#!/bin/bash
#SBATCH --job-name=infer_gas
#SBATCH --partition=ghx4
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --account=bhqp-dtai-gh
#SBATCH --output=/work/hdd/bhqp/yplee/last_experiment/slurm_logs/%x-%j.out

set -euo pipefail
PROJECT_ROOT="${LAST_EXPERIMENT_ROOT:-/u/yplee/projects/last_experiment}"
export TBA_WORK_ROOT="${TBA_WORK_ROOT:-/work/hdd/bhqp/yplee/last_experiment}"

echo "============================================"
echo "Start: $(date)"
echo "Node:  $(hostname)"
echo "GPU:   $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "============================================"

module load python/3.11.9
source "${OLMO_VENV:-${PROJECT_ROOT}/granite/venv}/bin/activate"
cd "${PROJECT_ROOT}/olmo/gas"

python -u run_inference_gas.py

echo ""
echo "============================================"
echo "Done: $(date)"
echo "============================================"
