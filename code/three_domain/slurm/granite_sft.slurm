#!/bin/bash
#SBATCH --job-name=3dom-granite-sft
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
GRANITE_ROOT="${GRANITE_PROJECT_ROOT:-${PROJECT_ROOT}/granite}"
WORK_ROOT="${TBA_WORK_ROOT:-/work/hdd/bhqp/yplee/last_experiment}"
OUTPUT_ROOT="${THREE_DOMAIN_OUTPUT_ROOT:-${WORK_ROOT}/trained_model/three_domain_state}"
export GRANITE_PROJECT_ROOT="$GRANITE_ROOT"
export GRANITE_WORK_ROOT="${GRANITE_WORK_ROOT:-${WORK_ROOT}/granite}"
export GRANITE_SFT_DATASET_DIR="${THREE_DOMAIN_DATA_ROOT:-${WORK_ROOT}/train_data/three_domain_state}/three_domain_sft_dataset"
export GRANITE_CPT_FINAL_DIR="${OUTPUT_ROOT}/granite/cpt/final"
export GRANITE_SFT_OUTPUT_DIR="${OUTPUT_ROOT}/granite/sft"
export GRANITE_SFT_FINAL_DIR="${OUTPUT_ROOT}/granite/sft/final"
export GRANITE_LOG_ROOT="${WORK_ROOT}/logs/three_domain_state/granite"
export GRANITE_EXPERIMENT_NAME="SFT_three_domain_granite_4.2_8b"
export GRANITE_EXPECTED_DOMAINS="nuclear,gas,hydro"
export GRANITE_EXPECTED_TRAIN=24000
export GRANITE_EXPECTED_VALIDATION=6000
export GRANITE_EXPECTED_PER_DOMAIN_TRAIN=8000
export GRANITE_EXPECTED_PER_DOMAIN_VALIDATION=2000
export HF_HOME="${HF_HOME:-${WORK_ROOT}/cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export TORCH_HOME="${TORCH_HOME:-${WORK_ROOT}/cache/torch}"
export TMPDIR="${TMPDIR:-${WORK_ROOT}/tmp/${SLURM_JOB_ID}}"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME" "$TMPDIR"
module use /sw/user/modules/python
module load python/miniforge3_pytorch
source "$GRANITE_ROOT/venv/bin/activate"
cd "$GRANITE_ROOT"
srun python -u sft/train.py
