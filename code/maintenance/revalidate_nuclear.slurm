#!/bin/bash
#SBATCH --job-name=nuclear-revalidate
#SBATCH --account=bhqp-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=20:00:00
#SBATCH --output=/work/hdd/bhqp/yplee/last_experiment/slurm_logs/%x-%A_%a.out

set -euo pipefail
project_root=/u/yplee/projects/last_experiment
eval_root=/work/hdd/bhqp/yplee/last_experiment/results/three_domain
: "${NUCLEAR_REVALIDATION_ROOT:?Provide a new, isolated output root}"
: "${NUCLEAR_VALIDATOR_SHA256:?Provide the reviewed validator hash}"
: "${NUCLEAR_ANALYSIS_SHA256:?Provide the reviewed analysis helper hash}"
validator="$project_root/granite/validation/validate_nuclear.py"
analysis_helper="$project_root/maintenance/refresh_nuclear_analysis.py"
test "$(sha256sum "$validator" | cut -d ' ' -f 1)" = "$NUCLEAR_VALIDATOR_SHA256"
test "$(sha256sum "$analysis_helper" | cut -d ' ' -f 1)" = "$NUCLEAR_ANALYSIS_SHA256"

module use /sw/user/modules/python
module load python/miniforge3_pytorch/2.10.0
source "$project_root/granite/venv/bin/activate"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYRK_REPO="$project_root/pyrk_repo"
cd "$project_root"

variants=(olmo_cpt_sft olmo_sft_only granite_cpt_sft nuclear_cpt_sft nuclear_sft_only)
if [[ "${NUCLEAR_STAGE:-full}" == smoke ]]; then
  for variant in "${variants[@]}"; do
    python -u "$validator" \
      --input-csv "$eval_root/$variant/results/inference/nuclear_inference_sweep.csv" \
      --output-dir "$NUCLEAR_REVALIDATION_ROOT/smoke/$variant" \
      --sample-indices 0,2250,4499 --workers 3 --resume
  done
else
  variant="${variants[${SLURM_ARRAY_TASK_ID:?Expected array index}]}"
  : "${NUCLEAR_SHARED_ANALYSIS_SHA256:?Provide reviewed shared analysis hash}"
  test "$(sha256sum "$project_root/three_domain/analyze_sweep_xai.py" | cut -d ' ' -f 1)" = "$NUCLEAR_SHARED_ANALYSIS_SHA256"
  python - "$NUCLEAR_REVALIDATION_ROOT" "$variant" "$eval_root" <<'PY'
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, '/u/yplee/projects/last_experiment/granite/validation')
import validate_nuclear as validator
root, variant, source = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
for name in ('olmo_cpt_sft','olmo_sft_only','granite_cpt_sft','nuclear_cpt_sft','nuclear_sft_only'):
    summary=json.loads((root/'smoke'/name/'nuclear_validation_summary.json').read_text())
    manifest=json.loads((root/'smoke'/name/'nuclear_validation_manifest.json').read_text())
    assert summary['total_predictions'] == summary['sim_success'] == 3, name
    assert summary['all_simulations_successful'], name
    assert manifest['pyrk_source'] == validator.source_provenance(), name
    assert manifest['validator_sha256'] == hashlib.sha256(Path(validator.__file__).read_bytes()).hexdigest(), name
    assert manifest['input_sha256'] == hashlib.sha256((source/name/'results/inference/nuclear_inference_sweep.csv').read_bytes()).hexdigest(), name
print('All 15 smoke cases succeeded with identical source and inputs', flush=True)
PY
  python -u "$validator" \
    --input-csv "$eval_root/$variant/results/inference/nuclear_inference_sweep.csv" \
    --output-dir "$NUCLEAR_REVALIDATION_ROOT/$variant/validation" \
    --workers 12 --resume
  python -u "$analysis_helper" \
    --original-run "$eval_root/$variant" \
    --corrected-run "$NUCLEAR_REVALIDATION_ROOT/$variant"
fi
