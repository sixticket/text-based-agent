"""Read-only state dataset, model and disk checks. Never submit or build data."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/'hydro_testbed'))
sys.path.insert(0, str(PROJECT/'three_domain'))
from hydro_common import STATE_FIELDS
from preflight_evaluation import validate_model, quota_headroom


def main():
    from datasets import load_from_disk
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=['hydro', 'three_domain'], required=True)
    args = parser.parse_args()
    work = Path(os.environ.get('TBA_WORK_ROOT', '/work/hdd/bhqp/yplee/last_experiment'))
    hydro = Path(os.environ.get('HYDRO_WORK_ROOT', '/work/hdd/bhqp/yplee/hydro_testbed/training_outputs_state'))
    if args.group == 'hydro':
        data = hydro/'train_data'; prefix='hydro'; output=hydro
        if output.resolve().name != 'training_outputs_state':
            raise RuntimeError('State-only entry point requires training_outputs_state')
    else:
        data = Path(os.environ.get('THREE_DOMAIN_DATA_ROOT', work/'train_data/three_domain_state'))
        output = Path(os.environ.get('THREE_DOMAIN_OUTPUT_ROOT', work/'trained_model/three_domain_state'))
        prefix='three_domain'
        if output.resolve().name != 'three_domain_state':
            raise RuntimeError('State-only entry point requires three_domain_state')
    cpt=load_from_disk(str(data/f'{prefix}_cpt_dataset'))
    sft=load_from_disk(str(data/f'{prefix}_sft_dataset'))
    for split, single_count in [('train',8000),('validation',2000)]:
        expected=single_count*(3 if args.group=='three_domain' else 1)
        if len(cpt[split]) != expected or len(sft[split]) != expected:
            raise RuntimeError(f'Wrong {split} size')
        by_id={str(r['id']):r for r in cpt[split]}
        if len(by_id)!=expected or set(by_id)!={str(r['id']) for r in sft[split]}:
            raise RuntimeError('CPT/SFT IDs mismatch')
        count=0
        for row in sft[split]:
            if by_id[str(row['id'])]['text'] != row['input_text']+row['output_text']:
                raise RuntimeError('CPT/SFT text mismatch')
            if '[Micro-Hydro Generator]' in row['input_text']:
                count+=1
                if not all(label+':' in row['input_text'] for _,label,_,_,_ in STATE_FIELDS):
                    raise RuntimeError('Missing Hydro state fields; target-only data refused')
        if count!=single_count:
            raise RuntimeError('Hydro state sample count mismatch')
    if set(map(str,sft['train']['id'])) & set(map(str,sft['validation']['id'])):
        raise RuntimeError('Supervised sample IDs overlap')
    validate_model(Path(os.environ.get('BASE_MODEL_PATH', work/'olmo3_7b/model_weights')))
    if args.group=='three_domain':
        validate_model(Path(os.environ.get('GRANITE_BASE_MODEL_DIR',work/'granite/models/granite-4.2-8b')))
    report=subprocess.check_output(['quota','-s'],text=True,timeout=30)
    free=quota_headroom(report,output.resolve())/2**30
    # Eight final stage models ~114 GiB + concurrently replacing best models,
    # new dataset caches and shared-allocation safety margin.
    if free<225:
        raise RuntimeError(f'Require >=225 GiB shared HDD headroom before new state matrix; available={free:.1f}')
    print(f'PASS {args.group}: state inputs, fixed IDs, completed base models; HDD headroom={free:.1f} GiB')


if __name__=='__main__':
    main()
