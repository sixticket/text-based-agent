#!/bin/bash
set -euo pipefail

if [[ "$(uname -s)" == "Darwin" && "${HYDRO_CAFFEINATED:-0}" != "1" ]]; then
  export HYDRO_CAFFEINATED=1
  exec caffeinate -i bash "$0" "$@"
fi

repo_dir="${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$repo_dir"

python data/validate_measurements.py
python data/validate_split.py
if [[ "${HYDRO_REDISTILL:-0}" == "1" ]]; then
  # Optional: regenerate reasoning with the state in the teacher prompt (10,000 Gemini requests).
  python distillation/generate_reasoning.py \
    --model "${TEACHER_MODEL:-gemini-3-flash-preview}" \
    --workers "${DISTILL_WORKERS:-10}" \
    --max-retries "${DISTILL_RETRIES:-5}" \
    --request-timeout-seconds "${DISTILL_TIMEOUT_SECONDS:-90}"
else
  # Default: reuse the existing distillation and attach the current state (no API call).
  python distillation/attach_state_to_augmented.py --overwrite
fi
python distillation/validate_reasoning.py

echo "Reasoning dataset ready: data/hydro_reasoning_augmented_10000_state.json"
