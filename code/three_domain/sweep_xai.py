#!/usr/bin/env python3
"""Collect XAI for EVERY saved Nuclear/Gas sweep response, using actual token IDs.

No generation, independent prompt sampling, optimizer, or model checkpoints.
Three hidden phases: response onset and state BEFORE the FIRST numeric token
of each control. Attention averages all numeric-token queries within a control.
Perturbations score the ORIGINAL controls under fixed output context;
they do not represent newly generated actions or counterfactual simulator runs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'xai/attention_gpt'))
from xai_common import build_prompt as tagged_prompt, PromptSpec, find_control_value_spans, overlapping_token_indices
from extract_attention import validate_runtime_config

PHASES = ['response_onset', 'control_1', 'control_2']
GROUPS = ['domain_tag', 'target', 'other_prompt', 'generated_context']
CONDITIONS = ['mask_domain_tag', 'mask_target', 'target_minus', 'target_plus']


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')


def build_prompt(domain, target_mw, prompt_style='tagged'):
    spec = tagged_prompt(domain, target_mw)
    if prompt_style == 'tagged':
        return spec
    if prompt_style != 'single':
        raise ValueError(f'Invalid prompt style: {prompt_style}')
    offset = spec.tag_span[1] + 1
    return PromptSpec(domain, target_mw, spec.text[offset:], (0, 0),
                      tuple(i - offset for i in spec.target_span))


def read_cases(inference_dir, domains=('nuclear', 'gas'), prompt_style='tagged'):
    """Join by domain + idx, rejecting duplicates, stale text and missing rows."""
    cases = []
    for domain in domains:
        stem = inference_dir / f'{domain}_inference_sweep'
        with stem.with_suffix('.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        with stem.with_suffix('.tokens.jsonl').open() as f:
            tokens = [json.loads(line) for line in f if line.strip()]
        by_id = {int(row['idx']): row for row in tokens}
        if len(by_id) != len(tokens) or len({int(r['idx']) for r in rows}) != len(rows):
            raise ValueError(f'Duplicate {domain} IDs')
        if {int(r['idx']) for r in rows} != set(by_id):
            raise ValueError(f'{domain}: CSV and token records do not match')
        for row in rows:
            record = by_id[int(row['idx'])]
            if (row['raw_output'] != record['raw_output'] and
                    row['raw_output'].replace('\\n', '\n') != record['raw_output']):
                raise ValueError(f'{domain}/{row["idx"]}: stale response text')
            spec = build_prompt(domain, float(row['P_target_MW']), prompt_style)
            if record['prompt'] != spec.text:
                raise ValueError(f'{domain}/{row["idx"]}: prompt mismatch')
            cases.append(dict(row=row, tokens=record, domain=domain, prompt_style=prompt_style))
    return cases


def align_case(tokenizer, case):
    """Align character spans onto actual generation IDs, never replace those IDs."""
    row, saved = case['row'], case['tokens']
    prompt_style = case.get('prompt_style', 'tagged')
    spec = build_prompt(case['domain'], float(row['P_target_MW']), prompt_style)
    prompt = tokenizer(spec.text, add_special_tokens=True, return_offsets_mapping=True)
    if list(prompt['input_ids']) != saved['prompt_ids']:
        raise ValueError('Saved prompt IDs differ from the selected model tokenizer')
    generated = list(saved['generated_ids'])
    text = tokenizer.decode(generated, skip_special_tokens=True)
    if text != saved['raw_output']:
        raise ValueError('Saved response IDs differ from saved response text')
    # Fast path preserves IDs when canonical re-tokenization matches them.
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    non_special = [x for x in generated if x not in tokenizer.all_special_ids]
    if list(encoded['input_ids']) == non_special and generated[:len(non_special)] == non_special:
        offsets = list(encoded['offset_mapping'])
        offsets += [(len(text), len(text))] * (len(generated) - len(offsets))
        alignment = 'verified_retokenization'
    else:
        # Generated BPE sequences need not be canonical. Prefix decoding locates
        # ASCII control values while retaining the original IDs and positions.
        lengths = [0] + [len(tokenizer.decode(generated[:i], skip_special_tokens=True))
                         for i in range(1, len(generated) + 1)]
        offsets = [(max(0, lengths[i]), max(lengths[i], lengths[i + 1]))
                   for i in range(len(generated))]
        alignment = 'original_ids_prefix_decode'
    n_prompt = len(prompt['input_ids'])
    tag = (overlapping_token_indices(prompt['offset_mapping'], spec.tag_span)
           if spec.tag_span[1] > spec.tag_span[0] else ())
    target = overlapping_token_indices(prompt['offset_mapping'], spec.target_span)
    control_queries = [(), ()]
    values = [None, None]
    reason = ''
    try:
        spans = find_control_value_spans(case['domain'], text)
        values = [float(text[a:b]) for a, b in spans]
        if not all(np.isfinite(values)):
            raise ValueError('Nonfinite control value')
        control_queries = [tuple(n_prompt + i - 1 for i in overlapping_token_indices(offsets, span))
                           for span in spans]
        last_end = max(b for _, b in spans)
        newline = text.find('\n', last_end)
        cutoff = len(text) if newline < 0 else newline + 1
        keep = max(i + 1 for i, (a, b) in enumerate(offsets) if b > a and a < cutoff)
        ids = list(prompt['input_ids']) + generated[:keep]
    except ValueError as exc:
        reason = str(exc)
        control_queries, values = [(), ()], [None, None]
        ids = list(prompt['input_ids'])
    return dict(ids=ids, n_prompt=n_prompt, queries=[(n_prompt - 1,), *control_queries],
                tag=tag, target=target, values=values, error=reason, alignment=alignment,
                spec=spec, prompt_style=prompt_style)


def control_score(logits, ids, groups):
    """Mean log probability per variable; equal weight for the two variables."""
    import torch
    scores = []
    for qs in groups:
        if not qs:
            scores.append(None)
            continue
        q = torch.as_tensor(qs, device=logits.device)
        labels = ids[0, q + 1]
        scores.append(logits[0, q].float().log_softmax(-1).gather(1, labels[:, None]).mean())
    return scores


def attention_metrics(attention, aligned):
    """Return per-phase/head partitions, normalized entropy and token weights."""
    import torch
    heads, seq, _ = attention.shape
    result = np.full((3, heads, 6), np.nan, np.float32)
    token = np.full((3, seq), np.nan, np.float32)
    tag, target = set(aligned['tag']), set(aligned['target'])
    for phase, queries in enumerate(aligned['queries']):
        if not queries:
            continue
        observations, weights = [], []
        for q in queries:
            a = attention[:, q, :].float()
            noncausal = q + 1 < seq and torch.max(a[:, q + 1:]).item() > .01
            if not torch.isfinite(a).all() or noncausal:
                raise ValueError('Nonfinite or noncausal attention')
            if (a.sum(-1) - 1).abs().max().item() > .03:
                raise ValueError('Attention rows are not normalized')
            a = a / a.sum(-1, keepdim=True).clamp_min(1e-12)
            groups = [sorted(tag), sorted(target),
                      [i for i in range(aligned['n_prompt']) if i not in tag | target],
                      list(range(aligned['n_prompt'], q + 1))]
            mass = torch.stack([a[:, g].sum(-1) for g in groups], -1)
            entropy = -(a * a.clamp_min(1e-12).log()).sum(-1) / np.log(max(q + 1, 2))
            enrichment = ((mass[:, 0] / (len(tag) / (q + 1))).clamp_min(1e-12).log2()
                          if tag else torch.full_like(mass[:, 0], float('nan')))
            observations.append(torch.cat((mass, entropy[:, None], enrichment[:, None]), -1))
            weights.append(a.mean(0))
        result[phase] = torch.stack(observations).mean(0).cpu().numpy()
        token[phase] = torch.stack(weights).mean(0).cpu().numpy()
    return result, token


def perturbation_scores(model, tokenizer, aligned, ids, baseline):
    """Fixed-response interventions; deletions mask keys and preserve positions."""
    import torch
    reports = []
    for condition in CONDITIONS:
        if condition == 'mask_domain_tag' and not aligned['tag']:
            continue  # Not applicable: single-domain training has no domain tag.
        modified = dict(aligned)
        mask = torch.ones_like(ids)
        condition_ids = ids
        target_mw = aligned['spec'].target_mw
        if condition.startswith('mask_'):
            group = aligned['tag'] if condition == 'mask_domain_tag' else aligned['target']
            mask[0, list(group)] = 0
        else:
            lo, hi = (20., 240.) if aligned['spec'].domain == 'nuclear' else (60., 225.)
            delta = .01 * (hi - lo) * (-1 if condition == 'target_minus' else 1)
            target_mw = round(float(np.clip(target_mw + delta, lo, hi)), 2)
            spec = build_prompt(aligned['spec'].domain, target_mw, aligned.get('prompt_style', 'tagged'))
            prefix = tokenizer(spec.text, add_special_tokens=True)['input_ids']
            shift = len(prefix) - aligned['n_prompt']
            modified['queries'] = [tuple(q + shift for q in qs) for qs in aligned['queries']]
            condition_ids = torch.tensor([prefix + aligned['ids'][aligned['n_prompt']:]], device=ids.device)
            mask = torch.ones_like(condition_ids)
        with torch.inference_mode():
            out = model(input_ids=condition_ids, attention_mask=mask, use_cache=False)
            scores = control_score(out.logits, condition_ids, modified['queries'][1:])
            scores = [float(s) for s in scores]
        reports.append(dict(condition=condition, target_mw=target_mw,
                            control_logprob=scores,
                            delta_logprob=[s - b for s, b in zip(scores, baseline)]))
        del out
    return reports


def gradient_attribution(model, ids, aligned):
    """Input×gradient of equal-variable mean logprob; weights stay frozen."""
    import torch
    embeddings = model.get_input_embeddings()(ids).detach().requires_grad_(True)
    out = model(inputs_embeds=embeddings, attention_mask=torch.ones_like(ids), use_cache=False)
    score = torch.stack(control_score(out.logits, ids, aligned['queries'][1:])).mean()
    grad = torch.autograd.grad(score, embeddings)[0]
    signed = (grad.float() * embeddings.float()).sum(-1)[0]
    magnitude = (grad.float() * embeddings.float()).abs().sum(-1)[0]
    result = torch.stack((signed, magnitude)).detach().cpu().numpy()
    del out, embeddings, grad, score
    return result


def extract(args):
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from tqdm import tqdm

    domains = getattr(args, 'domains', ['nuclear', 'gas'])
    prompt_style = getattr(args, 'prompt_style', 'tagged')
    cases = read_cases(args.inference_dir, domains, prompt_style)
    expected = {'nuclear': 4500, 'gas': 1250}
    if not args.allow_reduced and any(sum(c['domain'] == d for c in cases) != expected[d] for d in domains):
        raise ValueError(f'Expected full domain sweeps: {domains}')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f'Refusing to overwrite extraction: {args.output_dir}')
    cfg = AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
    validate_runtime_config(args, cfg, transformers.__version__)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, use_fast=True)
    n, layers, width, heads = len(cases), cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads
    estimated = n * (3 * (layers + 1) * width * 2 + 3 * layers * heads * 6 * 4)
    print(f'All {n} cases; fixed arrays={estimated / 2**30:.2f} GiB plus token records', flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    token_dir = args.output_dir / 'tokens'
    token_dir.mkdir()
    tokenizer.save_pretrained(args.output_dir / 'tokenizer')
    arrays = {
        'hidden': np.lib.format.open_memmap(args.output_dir / 'hidden.npy', mode='w+',
                   dtype='float16', shape=(n, 3, layers + 1, width)),
        'attention': np.lib.format.open_memmap(args.output_dir / 'attention.npy', mode='w+',
                   dtype='float32', shape=(n, 3, layers, heads, 6)),
    }
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, local_files_only=True,
             torch_dtype=torch.bfloat16 if args.device == 'cuda' else torch.float32,
             attn_implementation='eager').to(args.device).eval()
    model.requires_grad_(False)
    started = time.time()
    completed = 0
    with (args.output_dir / 'cases.jsonl').open('w') as manifest:
        for i, case in enumerate(tqdm(cases, desc='Sweep XAI (every response)')):
            aligned = align_case(tokenizer, case)
            ids = torch.tensor([aligned['ids']], device=args.device)
            arrays['hidden'][i] = np.nan
            arrays['attention'][i] = np.nan
            with torch.inference_mode():
                model.set_attn_implementation('eager')
                out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                            output_attentions=True, output_hidden_states=True)
                for phase, queries in enumerate(aligned['queries']):
                    if queries:
                        for l, hidden in enumerate(out.hidden_states):
                            arrays['hidden'][i, phase, l] = hidden[0, queries[0]].float().cpu().numpy()
                prompt_attention = np.full((3, layers, aligned['n_prompt']), np.nan, np.float32)
                last_tokens = None
                for l, attn in enumerate(out.attentions):
                    stats, token_weights = attention_metrics(attn[0], aligned)
                    arrays['attention'][i, :, l] = stats
                    prompt_attention[:, l] = token_weights[:, :aligned['n_prompt']]
                    last_tokens = token_weights
                baseline = [float(s) if s is not None else None
                            for s in control_score(out.logits, ids, aligned['queries'][1:])]
            del out
            record = dict(array_row=i, domain=case['domain'], idx=int(case['row']['idx']),
                          bin_idx=int(case['row']['bin_idx']), target_mw=float(case['row']['P_target_MW']),
                          parse_success=case['row']['parse_success'].lower() == 'true',
                          control_valid=not bool(aligned['error']), controls=aligned['values'],
                          unavailable_reason=aligned['error'], alignment=aligned['alignment'],
                          n_prompt=aligned['n_prompt'], sequence_length=len(aligned['ids']),
                          control_logprob=baseline, perturbations=[])
            gradients = np.full((2, len(aligned['ids'])), np.nan, np.float32)
            # Eager exposes attention; SDPA has identical causal semantics and
            # avoids retaining all attention matrices for the backward pass.
            model.set_attn_implementation('sdpa')
            if record['control_valid']:
                with torch.inference_mode():
                    reference = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
                    sdpa_baseline = [float(s) for s in control_score(reference.logits, ids, aligned['queries'][1:])]
                del reference
                record['perturbation_reference_logprob'] = sdpa_baseline
                record['perturbations'] = perturbation_scores(model, tokenizer, aligned, ids, sdpa_baseline)
                if not args.no_gradients:
                    gradients = gradient_attribution(model, ids, aligned)
            np.savez_compressed(token_dir / f'{i:05d}.npz',
                input_ids=np.asarray(aligned['ids']),
                prompt_attention=prompt_attention, last_layer_token_attention=last_tokens,
                gradient_signed=gradients[0], gradient_magnitude=gradients[1],
                tag_indices=np.asarray(aligned['tag']), target_indices=np.asarray(aligned['target']),
                **{f'query_{p}': np.asarray(q, dtype=np.int64) for p, q in enumerate(aligned['queries'])})
            manifest.write(json.dumps(record, allow_nan=False) + '\n')
            manifest.flush()
            completed += 1
            if completed % 25 == 0:
                for arr in arrays.values():
                    arr.flush()
                write_json(args.output_dir / 'progress.json', dict(completed=completed, total=n))
    for arr in arrays.values():
        arr.flush()
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in args.inference_dir.glob('*') if p.suffix in ('.csv', '.jsonl')}
    write_json(args.output_dir / 'metadata.json', dict(
        complete=True, samples=n, model=str(args.model_dir.resolve()), model_name=args.model_name,
        phases=PHASES, hidden_shape=list(arrays['hidden'].shape), hidden_dtype='float16',
        attention_features=GROUPS + ['normalized_entropy', 'tag_log2_enrichment'],
        source_hashes=source_hashes, runtime_s=time.time() - started,
        gradients=not args.no_gradients,
        domains=list(domains), prompt_style=prompt_style,
        perturbations=[c for c in CONDITIONS if prompt_style == 'tagged' or c != 'mask_domain_tag'],
        unavailable_metrics=[] if prompt_style == 'tagged' else ['domain_tag_enrichment', 'mask_domain_tag', 'domain_silhouette', 'domain_classifier'],
        hidden_definition='response onset / immediately before first numeric token of each control; embedding state included',
        perturbation_definition='fixed-response control logprob; target +/-1% of domain range, clipped',
        gradient_definition='input_times_gradient of equal-variable mean control logprob',
        token_attention_definition='head-mean prompt token attention per layer; all keys at final layer',
        transformers=transformers.__version__, torch=torch.__version__,
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device == 'cuda' else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-name', choices=['olmo', 'granite'], required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--inference-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--domains', nargs='+', choices=['nuclear', 'gas'], default=['nuclear', 'gas'])
    parser.add_argument('--prompt-style', choices=['tagged', 'single'], default='tagged')
    parser.add_argument('--allow-reduced', action='store_true', help='Testing only; normal runs require 5750 cases')
    parser.add_argument('--no-gradients', action='store_true')
    extract(parser.parse_args())


if __name__ == '__main__':
    main()
