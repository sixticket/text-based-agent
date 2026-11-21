#!/usr/bin/env python3
"""Read-only model-shard and allocation-quota check before expensive evaluation."""
import json
import os
from pathlib import Path
import re
import struct
import subprocess


def validate_model(path):
    for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors.index.json'):
        if not (path / name).is_file():
            raise FileNotFoundError(f'Missing completed model artifact: {path / name}')
    index = json.loads((path / 'model.safetensors.index.json').read_text())
    for name in set(index['weight_map'].values()):
        shard = path / name
        with shard.open('rb') as f:
            n_header = struct.unpack('<Q', f.read(8))[0]
            if n_header > 100 * 1024**2:
                raise ValueError(f'Invalid safetensors header: {shard}')
            header = json.loads(f.read(n_header))
        end = max(v['data_offsets'][1] for k, v in header.items() if k != '__metadata__')
        if shard.stat().st_size != 8 + n_header + end:
            raise ValueError(f'Truncated or inconsistent model shard: {shard}')
        expected = {k for k, v in index['weight_map'].items() if v == name}
        if expected != set(header) - {'__metadata__'}:
            raise ValueError(f'Shard tensor names differ from the index: {shard}')


def size_bytes(value):
    match = re.fullmatch(r'([\d.]+)([KMGT])\*?', value)
    if not match:
        raise ValueError(f'Unrecognized quota size: {value}')
    return float(match[1]) * 1024 ** ('KMGT'.index(match[2]) + 1)


def quota_headroom(report, output):
    matches = []
    for line in report.splitlines():
        columns = [v.strip() for v in line.split('|')]
        if len(columns) < 5 or not columns[1].startswith('/'):
            continue
        mount = Path(columns[1])
        if output == mount or mount in output.parents:
            matches.append((len(str(mount)), size_bytes(columns[3]) - size_bytes(columns[2])))
    if not matches:
        raise RuntimeError(f'Allocation quota was not reported for {output}')
    return max(matches)[1]


def main():
    work = Path(os.environ.get('TBA_WORK_ROOT', '/work/hdd/bhqp/yplee/last_experiment'))
    models = Path(os.environ.get('THREE_DOMAIN_OUTPUT_ROOT', work / 'trained_model/three_domain_state'))
    output = Path(os.environ.get('THREE_DOMAIN_EVAL_ROOT', work / 'results/three_domain_state')).resolve()
    for relative in ('olmo/sft/final', 'olmo/sft_only/final', 'granite/sft/final'):
        validate_model(models / relative)
        print(f'Complete model shards: {models / relative}', flush=True)
    report = subprocess.check_output(['quota', '-s'], text=True, timeout=30)
    free = quota_headroom(report, output)
    if free < 30 * 1024**3:
        raise RuntimeError(f'Need 30 GiB quota headroom for all-sweep XAI; available={free / 1024**3:.1f} GiB')
    print(f'Allocation headroom below soft quota: {free / 1024**3:.1f} GiB; required >=30 GiB')
    print('Read-only evaluation preflight PASS')


if __name__ == '__main__':
    main()
