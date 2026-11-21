#!/bin/bash
#SBATCH --job-name=3dom-validate
#SBATCH --account=bhqp-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=96G
#SBATCH --time=48:00:00
#SBATCH --output=/work/hdd/bhqp/yplee/last_experiment/slurm_logs/%x-%j.out

set -euo pipefail

: "${EVAL_VARIANT:?Set EVAL_VARIANT}"

PROJECT_ROOT="${LAST_EXPERIMENT_ROOT:-/u/yplee/projects/last_experiment}"
WORK_ROOT="${TBA_WORK_ROOT:-/work/hdd/bhqp/yplee/last_experiment}"
EVAL_ROOT="${THREE_DOMAIN_EVAL_ROOT:-${WORK_ROOT}/results/three_domain_state}"
RUN_ROOT="${EVAL_ROOT}/${EVAL_VARIANT}"
VENV_PATH="${EVAL_VENV:-${PROJECT_ROOT}/granite/venv}"
XAI_DIR="${RUN_ROOT}/results/xai/sweep"

read -r -a domains <<< "${EVAL_DOMAINS:-nuclear gas}"
for domain in "${domains[@]}"; do
  case "$domain" in nuclear|gas) ;; *) echo "Invalid domain: $domain" >&2; exit 2 ;; esac
  test -f "${RUN_ROOT}/results/inference/${domain}_inference_sweep.csv"
done
if [[ -e "${RUN_ROOT}/VALIDATION_COMPLETE" ]]; then
  echo "Refusing to overwrite completed validation: ${RUN_ROOT}" >&2
  exit 3
fi

module use /sw/user/modules/python
module load python/miniforge3_pytorch/2.10.0
source "${VENV_PATH}/bin/activate"

export GRANITE_PROJECT_ROOT="${PROJECT_ROOT}/granite"
export GRANITE_WORK_ROOT="$RUN_ROOT"
export TBA_WORK_ROOT="$WORK_ROOT"
export PYRK_REPO="${PROJECT_ROOT}/pyrk_repo"
export MPLCONFIGDIR="${RUN_ROOT}/.matplotlib"
mkdir -p "${RUN_ROOT}/results/validation" "$MPLCONFIGDIR"

cd "$PROJECT_ROOT"
case "${VALIDATE_STAGE:-all}" in
  simulators|all)
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    for domain in "${domains[@]}"; do
      python -u "granite/validation/validate_${domain}.py"
    done
    ;;
  analysis) ;;
  *) echo "Invalid VALIDATE_STAGE" >&2; exit 2 ;;
esac
if [[ "${VALIDATE_STAGE:-all}" == "simulators" ]]; then
  exit 0
fi
test -f "${XAI_DIR}/metadata.json"

export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
python -u three_domain/analyze_sweep_xai.py analyze \
  --xai-dir "$XAI_DIR" \
  --validation-dir "${RUN_ROOT}/results/validation"

printf '%s\n' \
  "variant=${EVAL_VARIANT}" \
  "completed=$(date --iso-8601=seconds)" > "${RUN_ROOT}/VALIDATION_COMPLETE"
