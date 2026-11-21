"""Repair only the known Granite index defect; never rewrite model weights.

Fingerprints were checked against the official pinned Hub revision on 2026-09-09.
Default is read-only. --apply backs up the original index and atomically publishes
an index derived from the verified safetensors headers. No GPU/model allocation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path('/work/hdd/bhqp/yplee/last_experiment/granite/models/granite-4.2-8b')
REVISION = '41a8a2d41c54ef4a71741b3e62604f4caaec9295'
INDEX = 'model.safetensors.index.json'
ORIGINAL_INDEX_GIT_SHA1 = '8737d34d62bd21a22d69f6d87703751dfac6d7b2'
CONFIG_GIT_SHA1 = 'e044486e59a3ede61ff23123a282a71172e09cff'
SHARD_SHA256 = {
    'model-00001-of-00004.safetensors': 'baed4f3128d1f2e3792ad896ac5621124929bb4f658722f132e614108751e96c',
    'model-00002-of-00004.safetensors': '69e7a59b810f4c029339b7a208b4dac0c1eee6b88a66e830e74882cbd191803c',
    'model-00003-of-00004.safetensors': 'c2c52fd2baa6ec5003d3ac9842bfd782c0a5a80fc9a1b406a007cae6af008a89',
    'model-00004-of-00004.safetensors': '0dfcc074193c1cb81270fd6e99cace27d4b0461e8739691c2a347b657c030ffc',
}


def git_blob_sha1(data):
    return hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()


def inspect_shards(model_dir):
    """Check complete payload hashes, safe_open validity, shapes and byte counts."""
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    config_data = (model_dir / 'config.json').read_bytes()
    if git_blob_sha1(config_data) != CONFIG_GIT_SHA1:
        raise RuntimeError('Unknown config; this repair is only for the pinned Granite revision')
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config)
    expected_shapes = {key: list(tensor.shape) for key, tensor in model.state_dict().items()}
    shapes, weight_map, report = {}, {}, {}
    total_size = 0
    for name, expected_hash in SHARD_SHA256.items():
        shard = model_dir / name
        hasher = hashlib.sha256()
        with shard.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b''):
                hasher.update(block)
        if hasher.hexdigest() != expected_hash:
            raise RuntimeError(f'Weight hash differs from official pinned revision: {shard}')
        with shard.open('rb') as stream:
            header_size = struct.unpack('<Q', stream.read(8))[0]
            if header_size > 100 * 1024**2:
                raise RuntimeError(f'Invalid header size: {shard}')
            header = json.loads(stream.read(header_size))
        payload_bytes = 0
        with safe_open(shard, framework='pt', device='cpu') as tensors:
            for key in tensors.keys():
                if key in weight_map:
                    raise RuntimeError(f'Duplicate tensor: {key}')
                tensor = tensors.get_slice(key)
                shapes[key] = tensor.get_shape()
                if tensor.get_dtype() != 'BF16':
                    raise RuntimeError(f'Unexpected tensor dtype: {key}')
                start, end = header[key]['data_offsets']
                size = 2
                for dimension in shapes[key]:
                    size *= dimension
                if end - start != size:
                    raise RuntimeError(f'Invalid tensor byte size: {key}')
                payload_bytes += size
                weight_map[key] = name
        if shard.stat().st_size != 8 + header_size + payload_bytes:
            raise RuntimeError(f'Invalid shard length: {shard}')
        total_size += payload_bytes
        report[name] = {'sha256': hasher.hexdigest(), 'payload_bytes': payload_bytes}
        print(f'PASS official SHA256 and tensor layout: {name}', flush=True)
    if shapes != expected_shapes:
        raise RuntimeError('Tensor keys/shapes do not match the Granite architecture')
    return {'metadata': {'total_size': total_size}, 'weight_map': dict(sorted(weight_map.items()))}, report


def repair(model_dir, apply=False, records_root=None):
    model_dir = Path(model_dir).resolve()
    path = model_dir / INDEX
    if path.is_symlink():
        raise RuntimeError('Refusing to replace a symlink index')
    original = path.read_bytes()
    original_index = json.loads(original)
    corrected, shards = inspect_shards(model_dir)
    if original_index == corrected:
        print('PASS: index already matches verified official weights')
        return None
    if git_blob_sha1(original) != ORIGINAL_INDEX_GIT_SHA1:
        raise RuntimeError('Unknown index; refusing automatic repair')
    if set(original_index['weight_map']) != set(corrected['weight_map']):
        raise RuntimeError('Global tensor names differ; this is not an index-only repair')
    changed = sum(original_index['weight_map'][k] != v for k, v in corrected['weight_map'].items())
    print(f'Index-only repair: {changed} tensor locations; total_size '
          f'{original_index["metadata"]["total_size"]} -> {corrected["metadata"]["total_size"]}')
    if not apply:
        print('READ ONLY; rerun with --apply to back up and replace the index')
        return None
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    records = Path(records_root or PROJECT / 'maintenance/records') / f'granite_index_{timestamp}'
    records.mkdir(parents=True, exist_ok=False)
    replacement = (json.dumps(corrected, indent=2) + '\n').encode()
    (records / 'original.index.json').write_bytes(original)
    (records / 'corrected.index.json').write_bytes(replacement)
    report = {
        'model_dir': str(model_dir), 'repo_id': 'ibm-granite/granite-4.2-8b',
        'revision': REVISION, 'changed_tensor_locations': changed,
        'original_index_git_sha1': git_blob_sha1(original),
        'corrected_index_sha256': hashlib.sha256(replacement).hexdigest(),
        'old_total_size': original_index['metadata']['total_size'],
        'new_total_size': corrected['metadata']['total_size'],
        'architecture_tensors': len(corrected['weight_map']), 'shards': shards,
        'weights_modified': False,
    }
    (records / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    if path.read_bytes() != original:
        raise RuntimeError('Index changed concurrently; refusing replacement')
    descriptor, temp_name = tempfile.mkstemp(prefix='.index-repair-', dir=model_dir)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(replacement)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temp_name, stat.S_IMODE(path.stat().st_mode))
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    print(f'REPAIRED index only; original and verification: {records}')
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    repair(args.model_dir, apply=args.apply)
