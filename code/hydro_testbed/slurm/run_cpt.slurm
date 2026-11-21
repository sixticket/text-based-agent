#!/bin/bash
#SBATCH --job-name=hydro10k_cpt
#SBATCH --account=bhqp-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=logs/hydro10k_cpt_%j.out
#SBATCH --error=logs/hydro10k_cpt_%j.err

set -euo pipefail
: "${REPO_DIR:?Set REPO_DIR}"
: "${VENV_PATH:?Set VENV_PATH}"
: "${HYDRO_WORK_ROOT:?Set HYDRO_WORK_ROOT}"
: "${BASE_MODEL_PATH:?Set BASE_MODEL_PATH}"

cd "$REPO_DIR"
module use /sw/user/modules/python
module load python/miniforge3_pytorch
source "$VENV_PATH/bin/activate"
srun python -u train/train_cpt.py
