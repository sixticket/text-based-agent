#!/bin/bash
#SBATCH --job-name=3dom-olmo-sft-only
#SBATCH --account=bhqp-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=/work/hdd/bhqp/yplee/last_experiment/slurm_logs/%x-%j.out

set -euo pipefail
PROJECT_ROOT="${LAST_EXPERIMENT_ROOT:-/u/yplee/projects/last_experiment}"
WORK_ROOT="${TBA_WORK_ROOT:-/work/hdd/bhqp/yplee/last_experiment}"
OUTPUT_ROOT="${THREE_DOMAIN_OUTPUT_ROOT:-${WORK_ROOT}/trained_model/three_domain_state}"
export TBA_WORK_ROOT="$WORK_ROOT"
export TBA_SFT_MODEL="${WORK_ROOT}/olmo3_7b/model_weights"
export TBA_SFT_DATASET_DIR="${THREE_DOMAIN_DATA_ROOT:-${WORK_ROOT}/train_data/three_domain_state}/three_domain_sft_dataset"
export TBA_SFT_OUTPUT_DIR="${OUTPUT_ROOT}/olmo/sft_only"
export TBA_SFT_LOG_DIR="${WORK_ROOT}/logs/three_domain_state/olmo/sft_only"
export TBA_EXPERIMENT_NAME="SFT_only_three_domain_olmo3_7b"
export TBA_DOMAINS="nuclear,gas,hydro"
export TBA_EXPECTED_TRAIN=24000
export TBA_EXPECTED_VALIDATION=6000
export TBA_EXPECTED_PER_DOMAIN_TRAIN=8000
export TBA_EXPECTED_PER_DOMAIN_VALIDATION=2000
export HF_HOME="${HF_HOME:-${WORK_ROOT}/cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export TORCH_HOME="${TORCH_HOME:-${WORK_ROOT}/cache/torch}"
export TMPDIR="${TMPDIR:-${WORK_ROOT}/tmp/${SLURM_JOB_ID}}"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME" "$TMPDIR"
module use /sw/user/modules/python
module load python/miniforge3_pytorch
source "${OLMO_VENV:-${PROJECT_ROOT}/granite/venv}/bin/activate"
cd "$PROJECT_ROOT"
srun python -u olmo/integrated/train_sft_unified.py
