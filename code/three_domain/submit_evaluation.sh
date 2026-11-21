#!/bin/bash
set -euo pipefail

PROJECT_ROOT="${LAST_EXPERIMENT_ROOT:-/u/yplee/projects/last_experiment}"
WORK_ROOT="${TBA_WORK_ROOT:-/work/hdd/bhqp/yplee/last_experiment}"
MODEL_ROOT="${THREE_DOMAIN_OUTPUT_ROOT:-${WORK_ROOT}/trained_model/three_domain_state}"
EVAL_ROOT="${THREE_DOMAIN_EVAL_ROOT:-${WORK_ROOT}/results/three_domain_state}"
SLURM_ROOT="${PROJECT_ROOT}/three_domain/slurm"
export LAST_EXPERIMENT_ROOT="$PROJECT_ROOT"
export TBA_WORK_ROOT="$WORK_ROOT"
export THREE_DOMAIN_OUTPUT_ROOT="$MODEL_ROOT"
export THREE_DOMAIN_EVAL_ROOT="$EVAL_ROOT"

declare -A MODELS=(
  [olmo_cpt_sft]="${MODEL_ROOT}/olmo/sft/final"
  [olmo_sft_only]="${MODEL_ROOT}/olmo/sft_only/final"
  [granite_cpt_sft]="${MODEL_ROOT}/granite/sft/final"
)
VARIANTS=(olmo_cpt_sft olmo_sft_only granite_cpt_sft)

for variant in "${VARIANTS[@]}"; do
  model_dir="${MODELS[$variant]}"
  test -f "${model_dir}/config.json" || {
    echo "Missing completed model: ${model_dir}" >&2
    exit 1
  }
  test -f "${model_dir}/model.safetensors.index.json" || {
    echo "Missing model shard index: ${model_dir}" >&2
    exit 1
  }
  if [[ -e "${EVAL_ROOT}/${variant}" ]]; then
    echo "Refusing to overwrite evaluation output: ${EVAL_ROOT}/${variant}" >&2
    exit 1
  fi
done

"${EVAL_VENV:-${PROJECT_ROOT}/granite/venv}/bin/python" \
  "${PROJECT_ROOT}/three_domain/preflight_evaluation.py"

if [[ "${CONFIRM_THREE_DOMAIN_EVALUATION:-}" != "YES" ]]; then
  echo "Preflight passed; no jobs submitted."
  echo "Models:"
  for variant in "${VARIANTS[@]}"; do
    echo "  ${variant}: ${MODELS[$variant]}"
  done
  echo "Output: ${EVAL_ROOT}"
  echo "To submit: CONFIRM_THREE_DOMAIN_EVALUATION=YES $0"
  exit 0
fi

mkdir -p "${WORK_ROOT}/slurm_logs"
previous_job=""
for variant in "${VARIANTS[@]}"; do
  dependency=()
  if [[ -n "$previous_job" ]]; then dependency=(--dependency="afterok:${previous_job}"); fi
  compare=0
  if [[ "$variant" == "granite_cpt_sft" ]]; then compare=1; fi
  gpu_job="$(sbatch --parsable --job-name="eval-${variant}" "${dependency[@]}" \
    --export="ALL,EVAL_VARIANT=${variant},EVAL_COMPARE_AFTER=${compare}" "${SLURM_ROOT}/evaluate_gpu.slurm")"
  previous_job="${gpu_job%%;*}"
  echo "${variant}: inference + all-sweep XAI + simulators + analysis = ${gpu_job}"
done
echo "Three sequential 1-GPU jobs. The final job also compares all three models."
