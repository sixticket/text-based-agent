#!/bin/bash
#SBATCH --job-name=3dom-eval-gpu
#SBATCH --account=bhqp-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest
#SBATCH --mem=128G
#SBATCH --time=16:00:00
#SBATCH --output=/work/hdd/bhqp/yplee/last_experiment/slurm_logs/%x-%j.out

set -euo pipefail

: "${EVAL_VARIANT:?Set EVAL_VARIANT}"

PROJECT_ROOT="${LAST_EXPERIMENT_ROOT:-/u/yplee/projects/last_experiment}"
WORK_ROOT="${TBA_WORK_ROOT:-/work/hdd/bhqp/yplee/last_experiment}"
MODEL_ROOT="${THREE_DOMAIN_OUTPUT_ROOT:-${WORK_ROOT}/trained_model/three_domain_state}"
EVAL_ROOT="${THREE_DOMAIN_EVAL_ROOT:-${WORK_ROOT}/results/three_domain_state}"
VENV_PATH="${EVAL_VENV:-${PROJECT_ROOT}/granite/venv}"
export EVAL_DOMAINS="nuclear gas"
export TBA_INFERENCE_PROMPT_STYLE=tagged

case "$EVAL_VARIANT" in
  olmo_cpt_sft)
    MODEL_KIND="olmo"
    MODEL_DIR="${MODEL_ROOT}/olmo/sft/final"
    ;;
  olmo_sft_only)
    MODEL_KIND="olmo"
    MODEL_DIR="${MODEL_ROOT}/olmo/sft_only/final"
    ;;
  granite_cpt_sft)
    MODEL_KIND="granite"
    MODEL_DIR="${MODEL_ROOT}/granite/sft/final"
    ;;
  nuclear_cpt_sft|nuclear_sft_only|gas_cpt_sft|gas_sft_only)
    MODEL_KIND="olmo"
    export EVAL_DOMAINS="${EVAL_VARIANT%%_*}"
    export TBA_INFERENCE_PROMPT_STYLE=single
    case "$EVAL_VARIANT" in
      nuclear_cpt_sft) MODEL_DIR="${WORK_ROOT}/trained_model/sft/final" ;;
      nuclear_sft_only) MODEL_DIR="${WORK_ROOT}/trained_model/nuclear/sft_only/final" ;;
      gas_cpt_sft) MODEL_DIR="${WORK_ROOT}/trained_model/gas/sft/final" ;;
      gas_sft_only) MODEL_DIR="${WORK_ROOT}/trained_model/gas/sft_only/final" ;;
    esac
    ;;
  *)
    echo "Unknown EVAL_VARIANT: $EVAL_VARIANT" >&2
    exit 2
    ;;
esac

RUN_ROOT="${EVAL_ROOT}/${EVAL_VARIANT}"
INFERENCE_DIR="${RUN_ROOT}/results/inference"
XAI_DIR="${RUN_ROOT}/results/xai/sweep"

test -f "${MODEL_DIR}/config.json"
test -x "${VENV_PATH}/bin/python"
if [[ -e "${RUN_ROOT}/GPU_COMPLETE" ]]; then
  echo "Refusing to overwrite completed GPU evaluation: ${RUN_ROOT}" >&2
  exit 3
fi
if [[ -d "$RUN_ROOT" ]]; then
  if [[ -n "$(find "$RUN_ROOT" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Refusing to overwrite partial evaluation: ${RUN_ROOT}" >&2
    echo "Inspect or move that directory before retrying." >&2
    exit 4
  fi
fi

mkdir -p "$INFERENCE_DIR" "${RUN_ROOT}/results/xai" "${WORK_ROOT}/slurm_logs"
printf 'stage\tstart_epoch\tend_epoch\telapsed_seconds\texit_code\n' > "${RUN_ROOT}/timings.tsv"
run_timed() {
  local stage="$1" started ended rc
  shift
  local -a command
  if [[ "$1" == "srun" ]]; then
    shift
    command=(srun /usr/bin/time -v -o "${RUN_ROOT}/${stage}.resources.txt" "$@")
  else
    command=(/usr/bin/time -v -o "${RUN_ROOT}/${stage}.resources.txt" "$@")
  fi
  started=$(date +%s)
  echo "START stage=$stage at=$(date --iso-8601=seconds)"
  if "${command[@]}" > "${RUN_ROOT}/${stage}.log" 2>&1; then rc=0; else rc=$?; fi
  ended=$(date +%s)
  printf '%s\t%s\t%s\t%s\t%s\n' "$stage" "$started" "$ended" "$((ended-started))" "$rc" >> "${RUN_ROOT}/timings.tsv"
  echo "END stage=$stage elapsed_seconds=$((ended-started)) exit_code=$rc log=${RUN_ROOT}/${stage}.log"
  return "$rc"
}
export -f run_timed
export RUN_ROOT
job_started=$(date +%s)
simulator_pid=""
gpu_monitor_pid=""
cleanup() {
  local rc=$?
  if [[ -n "$simulator_pid" ]]; then kill "$simulator_pid" 2>/dev/null || true; fi
  if [[ -n "$gpu_monitor_pid" ]]; then kill "$gpu_monitor_pid" 2>/dev/null || true; fi
  local ended
  ended=$(date +%s)
  printf 'job_total\t%s\t%s\t%s\t%s\n' "$job_started" "$ended" "$((ended-job_started))" "$rc" >> "${RUN_ROOT}/timings.tsv"
}
trap cleanup EXIT
export HF_HOME="${HF_HOME:-${WORK_ROOT}/cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export TORCH_HOME="${TORCH_HOME:-${WORK_ROOT}/cache/torch}"
export TMPDIR="${TMPDIR:-${WORK_ROOT}/tmp/${SLURM_JOB_ID}}"
export TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="${RUN_ROOT}/.matplotlib"
mkdir -p "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME" "$TMPDIR" "$MPLCONFIGDIR"

module use /sw/user/modules/python
module load python/miniforge3_pytorch/2.10.0
source "${VENV_PATH}/bin/activate"
if [[ -n "${EVAL_SUBMISSION_RECORD:-}" ]]; then
  python - "$EVAL_SUBMISSION_RECORD" "$PROJECT_ROOT" <<'PY'
import hashlib, json, pathlib, sys
record = json.loads(pathlib.Path(sys.argv[1]).read_text())
root = pathlib.Path(sys.argv[2])
for name, expected in record['source_sha256'].items():
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
        raise SystemExit(f'Submitted evaluation source changed: {name}. Inspect before retrying.')
print('Submitted source hashes verified.')
PY
fi

echo "variant=${EVAL_VARIANT}"
echo "model_kind=${MODEL_KIND}"
echo "model_dir=${MODEL_DIR}"
echo "run_root=${RUN_ROOT}"
echo "started=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total \
  --format=csv -l 30 > "${RUN_ROOT}/gpu.csv" &
gpu_monitor_pid=$!

export TBA_INFERENCE_MODEL_DIR="$MODEL_DIR"
export TBA_INFERENCE_OUTPUT_DIR="$INFERENCE_DIR"
export TBA_INFERENCE_SEED=42
export TBA_INFERENCE_DOMAINS="${EVAL_DOMAINS// /,}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
cd "$PROJECT_ROOT"
run_timed inference srun python -u olmo/integrated/run_inference_unified.py

# DeltaAI requires a GPU for every job. Run the 12-worker CPU simulators
# alongside single-GPU XAI inside the same 16-CPU allocation.
run_timed simulators env VALIDATE_STAGE=simulators bash three_domain/slurm/validate_cpu.slurm &
simulator_pid=$!

read -r -a domain_args <<< "$EVAL_DOMAINS"
run_timed xai srun python -u three_domain/sweep_xai.py \
  --model-name "$MODEL_KIND" \
  --model-dir "$MODEL_DIR" \
  --inference-dir "$INFERENCE_DIR" \
  --output-dir "$XAI_DIR" \
  --domains "${domain_args[@]}" \
  --prompt-style "$TBA_INFERENCE_PROMPT_STYLE" \
  --device cuda

wait "$simulator_pid"
simulator_pid=""
run_timed analysis env VALIDATE_STAGE=analysis bash three_domain/slurm/validate_cpu.slurm

printf '%s\n' \
  "variant=${EVAL_VARIANT}" \
  "model_kind=${MODEL_KIND}" \
  "model_dir=${MODEL_DIR}" \
  "completed=$(date --iso-8601=seconds)" > "${RUN_ROOT}/GPU_COMPLETE"

if [[ "${EVAL_COMPARE_AFTER:-0}" == "1" ]]; then
  run_timed comparison bash three_domain/slurm/compare_xai.slurm
fi
