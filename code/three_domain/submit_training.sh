#!/bin/bash
set -euo pipefail
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--check-only" ) ]]; then
    echo "Usage: $0 [--check-only]" >&2
    exit 2
fi

PROJECT_ROOT="${LAST_EXPERIMENT_ROOT:-/u/yplee/projects/last_experiment}"
WORK_ROOT="${TBA_WORK_ROOT:-/work/hdd/bhqp/yplee/last_experiment}"
DATA_ROOT="${THREE_DOMAIN_DATA_ROOT:-${WORK_ROOT}/train_data/three_domain_state}"
OUTPUT_ROOT="${THREE_DOMAIN_OUTPUT_ROOT:-${WORK_ROOT}/trained_model/three_domain_state}"
SLURM_DIR="$PROJECT_ROOT/three_domain/slurm"
export LAST_EXPERIMENT_ROOT="$PROJECT_ROOT" TBA_WORK_ROOT="$WORK_ROOT"
export THREE_DOMAIN_DATA_ROOT="$DATA_ROOT" THREE_DOMAIN_OUTPUT_ROOT="$OUTPUT_ROOT"

test -f "$WORK_ROOT/olmo3_7b/model_weights/config.json"
test -f "${GRANITE_BASE_MODEL_DIR:-${WORK_ROOT}/granite/models/granite-4.2-8b}/config.json"
test -f "$DATA_ROOT/three_domain_cpt_dataset/dataset_dict.json"
test -f "$DATA_ROOT/three_domain_sft_dataset/dataset_dict.json"
mkdir -p "$WORK_ROOT/slurm_logs"

for output in \
    "$OUTPUT_ROOT/olmo/cpt" \
    "$OUTPUT_ROOT/olmo/sft" \
    "$OUTPUT_ROOT/olmo/sft_only" \
    "$OUTPUT_ROOT/granite/cpt" \
    "$OUTPUT_ROOT/granite/sft"; do
    if [[ -e "$output" ]]; then
        echo "Refusing to overwrite existing output: $output" >&2
        exit 1
    fi
done

module use /sw/user/modules/python
module load python/miniforge3_pytorch
source "${OLMO_VENV:-$PROJECT_ROOT/granite/venv}/bin/activate"
python "$PROJECT_ROOT/maintenance/preflight_state_training.py" --group three_domain
if [[ "${1:-}" == "--check-only" ]]; then
    echo "PASS three-domain submission checks; no lock created and no jobs submitted"
    exit 0
fi
mkdir -p "$OUTPUT_ROOT"
source "$PROJECT_ROOT/maintenance/state_submission_guard.sh"
init_state_submission_guard "$OUTPUT_ROOT/STATE_SUBMISSION.lock"
olmo_cpt="$(submit_state_stage olmo_cpt sbatch --parsable "$SLURM_DIR/olmo_cpt.slurm")"
olmo_sft="$(submit_state_stage olmo_sft sbatch --parsable --dependency="afterok:${olmo_cpt}" "$SLURM_DIR/olmo_sft.slurm")"
olmo_sft_only="$(submit_state_stage olmo_sft_only sbatch --parsable "$SLURM_DIR/olmo_sft_only.slurm")"
granite_cpt="$(submit_state_stage granite_cpt sbatch --parsable "$SLURM_DIR/granite_cpt.slurm")"
granite_sft="$(submit_state_stage granite_sft sbatch --parsable --dependency="afterok:${granite_cpt}" "$SLURM_DIR/granite_sft.slurm")"
printf 'status=submitted\n' >> "$submission_lock/status.txt"

echo "OLMo CPT:    $olmo_cpt"
echo "OLMo SFT:    $olmo_sft (afterok:$olmo_cpt)"
echo "OLMo SFT-only: $olmo_sft_only"
echo "Granite CPT: $granite_cpt"
echo "Granite SFT: $granite_sft (afterok:$granite_cpt)"
