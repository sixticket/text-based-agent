#!/usr/bin/env python3
"""Submit completed Nuclear/Gas comparison models, never unfinished training.

Read-only by default. --submit reserves each variant and records every job ID
immediately. Existing reservations/results are not overwritten or resubmitted.
Hydro hardware evaluation and cross-model CKA comparison are excluded here.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from preflight_evaluation import validate_model, quota_headroom

PROJECT = Path('/u/yplee/projects/last_experiment')
WORK = Path('/work/hdd/bhqp/yplee/last_experiment')
OUTPUT = WORK / 'results/three_domain_state'
DEFAULT_VARIANTS = ['olmo_cpt_sft', 'olmo_sft_only', 'granite_cpt_sft']
MODELS = {
    'gas_cpt_sft': WORK / 'trained_model/gas/sft/final',
    'gas_sft_only': WORK / 'trained_model/gas/sft_only/final',
    'nuclear_cpt_sft': WORK / 'trained_model/sft/final',
    'nuclear_sft_only': WORK / 'trained_model/nuclear/sft_only/final',
    'olmo_cpt_sft': WORK / 'trained_model/three_domain_state/olmo/sft/final',
    'olmo_sft_only': WORK / 'trained_model/three_domain_state/olmo/sft_only/final',
    'granite_cpt_sft': WORK / 'trained_model/three_domain_state/granite/sft/final',
}
SOURCES = [
    'three_domain/submit_ready_evaluation.py',
    'three_domain/preflight_evaluation.py',
    'three_domain/slurm/evaluate_gpu.slurm',
    'three_domain/slurm/validate_cpu.slurm',
    'three_domain/sweep_xai.py', 'three_domain/analyze_sweep_xai.py',
    'olmo/integrated/run_inference_unified.py',
    'granite/validation/validate_nuclear.py', 'granite/validation/validate_gas.py',
    'granite/granite_config.py',
    'xai/attention_gpt/xai_common.py', 'xai/attention_gpt/extract_attention.py',
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submit', action='store_true')
    parser.add_argument('--variants', nargs='+', choices=list(MODELS), default=DEFAULT_VARIANTS)
    args = parser.parse_args()
    variants = list(dict.fromkeys(args.variants))
    selected = []
    for variant in variants:
        model = MODELS[variant]
        reservation = OUTPUT / '.submissions' / variant
        if reservation.exists() or (OUTPUT / variant).exists():
            print(f'SKIP already reserved/results exist: {variant}', flush=True)
            continue
        if not (model / 'model.safetensors.index.json').is_file():
            print(f'SKIP final model not ready: {variant}', flush=True)
            continue
        validate_model(model)
        selected.append(variant)
        print(f'READY {variant}: {model}', flush=True)
    if not selected:
        print('No new completed models to submit.')
        return
    report = subprocess.check_output(['quota', '-s'], text=True, timeout=30)
    available = quota_headroom(report, OUTPUT)
    if available < 60 * 1024**3:
        raise RuntimeError(f'Need 60 GiB allocation headroom; available={available / 1024**3:.1f} GiB')
    hashes = {source: hashlib.sha256((PROJECT / source).read_bytes()).hexdigest() for source in SOURCES}
    print(f'Headroom={available / 1024**3:.1f} GiB; jobs={len(selected)}, GPU=1/job, wall limit=16h/job')
    print('Independent jobs: no dependencies. No Hydro hardware or NLA collection. No comparison job yet.')
    if not args.submit:
        print('Read-only preflight PASS; no jobs submitted. Add --submit to submit.')
        return
    (WORK / 'slurm_logs').mkdir(exist_ok=True)
    for variant in selected:
        reservation = OUTPUT / '.submissions' / variant
        reservation.parent.mkdir(parents=True, exist_ok=True)
        reservation.mkdir()  # Atomic duplicate-submit guard; never removed automatically.
        record = dict(variant=variant, model=str(MODELS[variant]), output=str(OUTPUT / variant),
                      timestamp=datetime.now(timezone.utc).isoformat(), status='reserved',
                      predecessor=None, source_sha256=hashes, quota_report=report)
        record_path = reservation / 'submission.json'
        record_path.write_text(json.dumps(record, indent=2) + '\n')
        for source in SOURCES:
            dest = reservation / 'source' / source
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(PROJECT / source, dest)
        # Runtime scripts execute from the project tree: abort before inference
        # if they differ from this reviewed/submitted source snapshot.
        env = os.environ.copy()
        env.update(LAST_EXPERIMENT_ROOT=str(PROJECT), TBA_WORK_ROOT=str(WORK),
                   THREE_DOMAIN_EVAL_ROOT=str(OUTPUT),
                   THREE_DOMAIN_OUTPUT_ROOT=str(WORK / 'trained_model/three_domain_state'),
                   EVAL_VENV=str(PROJECT / 'granite/venv'), EVAL_VARIANT=variant,
                   EVAL_COMPARE_AFTER='0', EVAL_SUBMISSION_RECORD=str(record_path),
                   TBA_INFERENCE_BATCH_SIZE='64', TBA_MAX_NEW_TOKENS='512')
        command = ['sbatch', '--parsable', f'--job-name=eval-{variant}',
                   '--time=16:00:00', '--export=ALL']
        command.append(str(PROJECT / 'three_domain/slurm/evaluate_gpu.slurm'))
        record['command'] = command
        try:
            job = subprocess.check_output(command, env=env, text=True).strip().split(';')[0]
            if not job.isdigit():
                raise RuntimeError(f'Unexpected sbatch response: {job!r}; inspect queue before retrying')
        except Exception as exc:
            record.update(status='submission_error_inspect_before_retry', error=str(exc))
            record_path.write_text(json.dumps(record, indent=2) + '\n')
            raise
        record.update(status='submitted', job_id=job)
        record_path.write_text(json.dumps(record, indent=2) + '\n')
        print(f'SUBMITTED {variant}: {job}', flush=True)


if __name__ == '__main__':
    main()
