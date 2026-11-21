#!/usr/bin/env python3
"""CPU analysis of sweep-aligned XAI; all statistics retain domain + source ID.

Exploratory analyses, not claims of causal circuits. Silhouette uses PCA(50)
with explained variance reported; CKA includes full saved hidden vectors and
PCA50. Probe scores use held-out target
groups and shuffled-label controls. t-SNE is visualization only.
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.manifold import TSNE
from sklearn.metrics import balanced_accuracy_score, r2_score, silhouette_samples
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

PHASES = ['response_onset', 'control_1', 'control_2']
VARIANTS = ['olmo_cpt_sft', 'olmo_sft_only', 'granite_cpt_sft']


def records(root):
    meta = json.loads((root / 'metadata.json').read_text())
    if not meta.get('complete'):
        raise ValueError(f'Incomplete extraction: {root}')
    rows = [json.loads(line) for line in (root / 'cases.jsonl').read_text().splitlines()]
    if len(rows) != meta['samples'] or [r['array_row'] for r in rows] != list(range(len(rows))):
        raise ValueError('Manifest does not match fixed array order')
    if len({(r['domain'], r['idx']) for r in rows}) != len(rows):
        raise ValueError('Duplicate sample keys')
    return meta, rows


def linear_cka(x, y):
    x = np.array(x, dtype=np.float64, copy=True)
    y = np.array(y, dtype=np.float64, copy=True)
    x -= x.mean(0)
    y -= y.mean(0)
    numerator = np.square(x.T @ y).sum()
    denominator = np.sqrt(np.square(x.T @ x).sum() * np.square(y.T @ y).sum())
    return float(numerator / denominator) if denominator > 0 else np.nan


def full_cka(x, y, device):
    """Linear CKA without a projection; bounded feature-Gram memory on GPU."""
    if device == 'cpu':
        return linear_cka(x, y)
    import torch
    with torch.inference_mode():
        tx = torch.as_tensor(np.asarray(x, np.float32), device=device)
        ty = torch.as_tensor(np.asarray(y, np.float32), device=device)
        tx = tx - tx.mean(0); ty = ty - ty.mean(0)
        xy = (tx.T @ ty).double().square().sum()
        xx = (tx.T @ tx).double().square().sum()
        yy = (ty.T @ ty).double().square().sum()
        denom = (xx * yy).sqrt()
        return float(xy / denom) if denom > 0 else np.nan


def target_groups(rows):
    # Duplicated rounded target powers never cross the probe train/test split.
    return np.array([f'{r["domain"]}:{r["target_mw"]:.2f}' for r in rows])


def probe(x, y, groups, classification=False, seed=42):
    if len(x) < 20:
        return dict(score=np.nan, shuffled_score=np.nan, test_n=0)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(x, y, groups))
    components = min(50, x.shape[1], len(train) - 1)
    def fit_predict(labels):
        estimator = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=seed) if classification else Ridge(alpha=1.)
        # Fitted only on training examples; descriptive PCA is never used here.
        pipeline = make_pipeline(StandardScaler(), PCA(n_components=components,
                  svd_solver='randomized', random_state=seed), estimator)
        pipeline.fit(x[train], labels)
        return pipeline.predict(x[test])
    if classification and len(np.unique(y[train])) < 2:
        return dict(score=np.nan, shuffled_score=np.nan, test_n=len(test))
    shuffled = np.random.default_rng(seed).permutation(y[train])
    metric = balanced_accuracy_score if classification else r2_score
    return dict(score=float(metric(y[test], fit_predict(y[train]))),
                shuffled_score=float(metric(y[test], fit_predict(shuffled))), test_n=len(test))


def regression_probes(x, tasks, groups, seed=42):
    """Share train-only PCA across targets with identical available sample masks."""
    cache, result = {}, {}
    for task, y in tasks.items():
        valid = np.isfinite(y)
        if valid.sum() < 20:
            result[task] = dict(score=np.nan, shuffled_score=np.nan, test_n=0)
            continue
        key = valid.tobytes()
        if key not in cache:
            xv, gv = x[valid], groups[valid]
            train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(xv, groups=gv))
            pipe = make_pipeline(StandardScaler(), PCA(n_components=min(50, xv.shape[1], len(train)-1),
                                        svd_solver='randomized', random_state=seed))
            cache[key] = (train, test, pipe.fit_transform(xv[train]), pipe.transform(xv[test]))
        train, test, ztrain, ztest = cache[key]
        yv = y[valid]
        actual = Ridge(alpha=1.).fit(ztrain, yv[train]).predict(ztest)
        shuffled = Ridge(alpha=1.).fit(ztrain, np.random.default_rng(seed).permutation(yv[train])).predict(ztest)
        result[task] = dict(score=float(r2_score(yv[test], actual)),
                            shuffled_score=float(r2_score(yv[test], shuffled)), test_n=len(test))
    return result


def join_validation(rows, validation_dir):
    frame = pd.DataFrame(rows)
    frame['key'] = frame['domain'] + ':' + frame['idx'].astype(str)
    measurements = []
    for domain in dict.fromkeys(frame['domain']):
        path = validation_dir / f'{domain}_validation_results.csv'
        table = pd.read_csv(path)
        table['domain'] = domain
        table['key'] = domain + ':' + table['idx'].astype(str)
        if table['key'].duplicated().any():
            raise ValueError(f'Duplicate simulator IDs: {path}')
        status = 'pyrk_status' if domain == 'nuclear' else 'sim_status'
        error = 'P_final_error_pct' if domain == 'nuclear' else 'P_error_pct'
        table['simulator_status'] = table[status]
        table['error_pct'] = table[error]
        table['simulator_target_mw'] = table['P_target_MW']
        measurements.append(table[['key', 'simulator_target_mw', 'simulator_status', 'error_pct']])
    simulation = pd.concat(measurements, ignore_index=True)
    if not set(simulation['key']) <= set(frame['key']):
        raise ValueError('Simulator rows outside the XAI sweep')
    joined = frame.merge(simulation, on='key', how='left', validate='one_to_one', sort=False)
    available = joined['simulator_target_mw'].notna()
    if not np.allclose(joined.loc[available, 'target_mw'],
                       joined.loc[available, 'simulator_target_mw'], atol=1e-6, rtol=0):
        raise ValueError('Simulator targets do not match sweep IDs')
    joined['simulator_status'] = joined['simulator_status'].fillna('not_simulated')
    return joined


def correlate(frame, features):
    rows = []
    # Always domain-specific; also bin-specific to expose target-range confounding.
    for domain, group in frame.groupby('domain'):
        partitions = [('all', group)] + [(str(b), g) for b, g in group.groupby('bin_idx')]
        for bin_id, subset in partitions:
            for feature in features:
                pairs = subset.groupby('target_mw')[[feature, 'error_pct']].mean().replace([np.inf, -np.inf], np.nan).dropna()
                rho, p = np.nan, np.nan
                if len(pairs) >= 5 and pairs.nunique().min() > 1:
                    rho, p = spearmanr(pairs[feature], pairs['error_pct'])
                rows.append(dict(domain=domain, bin_idx=bin_id, metric=feature,
                                 n_unique_targets=len(pairs), sweep_rows=len(subset), spearman_rho=rho, p_value=p))
    result = pd.DataFrame(rows)
    # Benjamini-Hochberg adjustment across this exploratory family.
    valid = result['p_value'].dropna().sort_values()
    if len(valid):
        adjusted = np.minimum.accumulate((valid.to_numpy() * len(valid) / np.arange(1, len(valid)+1))[::-1])[::-1]
        result.loc[valid.index, 'q_value_bh'] = np.minimum(adjusted, 1.)
    return result


def summary_figures(dest, head, silhouettes, probes, correlations):
    """Plot measured statistics; token arrays and full coordinates remain on disk."""
    for phase in PHASES:
        table = head[head.phase == phase] if len(head) else head
        if len(table) and np.isfinite(table.tag_log2_enrichment).any():
            fig, axes = plt.subplots(1, 3, figsize=(14, 4))
            maps = []
            for ax, domain in zip(axes[:2], ('nuclear', 'gas')):
                subset = table[table.domain == domain]
                if not len(subset):
                    maps.append(None); continue
                values = subset.pivot(index='layer', columns='head', values='tag_log2_enrichment').to_numpy()
                maps.append(values)
                im = ax.imshow(values, aspect='auto', cmap='coolwarm', vmin=-4, vmax=4)
                ax.set_title(domain); ax.set_xlabel('Head'); ax.set_ylabel('Layer')
                fig.colorbar(im, ax=ax, label='Tag log2 enrichment')
            if all(m is not None for m in maps):
                diff = maps[0] - maps[1]
                limit = max(float(np.max(np.abs(diff))), 1e-6)
                im = axes[2].imshow(diff, aspect='auto', cmap='coolwarm', vmin=-limit, vmax=limit)
                axes[2].set_title('Nuclear minus Gas'); axes[2].set_xlabel('Head')
                fig.colorbar(im, ax=axes[2], label='Enrichment difference')
            fig.suptitle(phase); fig.tight_layout()
            fig.savefig(dest / f'attention_heads_{phase}.png', dpi=180); plt.close(fig)
    if len(silhouettes):
        fig, ax = plt.subplots(figsize=(8, 4))
        for name, group in silhouettes.groupby('phase'):
            ax.plot(group.state_index, group.domain_balanced_silhouette, label=name)
        ax.set_xlabel('Hidden-state index (0 = embedding)'); ax.set_ylabel('Domain-balanced PCA50 silhouette')
        ax.legend(); fig.tight_layout(); fig.savefig(dest / 'silhouette.png', dpi=180)
        fig.savefig(dest / 'silhouette.pdf'); plt.close(fig)
    if len(probes):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, phase in zip(axes, PHASES):
            for (domain, task), group in probes[probes.phase == phase].groupby(['domain', 'task']):
                ax.plot(group.state_index, group.score, label=f'{domain}: {task}')
            ax.set_title(phase); ax.set_xlabel('Hidden-state index'); ax.set_ylabel('Held-out balanced accuracy / R²')
            ax.legend(fontsize=5)
        fig.tight_layout(); fig.savefig(dest / 'probes.png', dpi=180); plt.close(fig)
    overall = correlations[correlations.bin_idx == 'all']
    if len(overall):
        matrix = overall.pivot(index='metric', columns='domain', values='spearman_rho')
        fig, ax = plt.subplots(figsize=(6, max(5, len(matrix)*.23)))
        im = ax.imshow(matrix.to_numpy(), aspect='auto', cmap='coolwarm', vmin=-1, vmax=1)
        ax.set_yticks(range(len(matrix)), matrix.index, fontsize=6)
        ax.set_xticks(range(len(matrix.columns)), matrix.columns)
        fig.colorbar(im, ax=ax, label='Spearman rho vs simulator error')
        fig.tight_layout(); fig.savefig(dest / 'error_correlations.png', dpi=180); plt.close(fig)


def token_summary(root, rows, dest):
    """Readable top-token tables for every case, not a separate prompt sample."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(root / 'tokenizer', local_files_only=True)
    with (dest / 'top_tokens.jsonl').open('w') as stream:
        for i, row in enumerate(rows):
            with np.load(root / 'tokens' / f'{i:05d}.npz') as t:
                ids = t['input_ids']
                entry = dict(domain=row['domain'], idx=row['idx'], phases={})
                for p, phase in enumerate(PHASES):
                    weights = t['last_layer_token_attention'][p]
                    if not np.isfinite(weights).all():
                        continue
                    top = np.argsort(weights)[-10:][::-1]
                    entry['phases'][phase] = [dict(position=int(j), token=tokenizer.decode([int(ids[j])]),
                        head_mean_attention=float(weights[j])) for j in top]
                magnitude = t['gradient_magnitude']
                if np.isfinite(magnitude).all():
                    top = np.argsort(magnitude)[-10:][::-1]
                    entry['input_x_gradient'] = [dict(position=int(j), token=tokenizer.decode([int(ids[j])]),
                        signed=float(t['gradient_signed'][j]), magnitude=float(magnitude[j])) for j in top]
                stream.write(json.dumps(entry, ensure_ascii=False) + '\n')


def analyze(root, validation_dir):
    meta, rows = records(root)
    dest = root / 'analysis'
    dest.mkdir(exist_ok=True)
    hidden = np.load(root / 'hidden.npy', mmap_mode='r')
    attn = np.load(root / 'attention.npy', mmap_mode='r')
    domains = np.array([r['domain'] for r in rows])
    labels = (domains == 'gas').astype(int)
    groups = target_groups(rows)
    joined = join_validation(rows, validation_dir)
    per_head, features = [], []
    for phase, name in enumerate(PHASES):
        for k, metric in enumerate(meta['attention_features']):
            feature = f'{name}_{metric}'
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                joined[feature] = np.nanmean(attn[:, phase, :, :, k], axis=(1, 2))
            features.append(feature)
        for domain in ('nuclear', 'gas'):
            good = (domains == domain) & np.isfinite(attn[:, phase, 0, 0, 0])
            if not good.any():
                continue
            mean = np.mean(attn[good, phase], axis=0)
            for l in range(mean.shape[0]):
                for h in range(mean.shape[1]):
                    per_head.append(dict(domain=domain, phase=name, layer=l, head=h, n=int(good.sum()),
                                         **dict(zip(meta['attention_features'], mean[l, h]))))
    head_frame = pd.DataFrame(per_head)
    head_frame.to_csv(dest / 'attention_per_head.csv', index=False)
    for condition in meta['perturbations']:
        for control in range(2):
            name = f'{condition}_control_{control+1}_delta_logprob'
            joined[name] = [next((p['delta_logprob'][control] for p in r['perturbations']
                                  if p['condition'] == condition), np.nan) for r in rows]
            features.append(name)
    for group in ('tag', 'target'):
        name = f'input_gradient_{group}_fraction'
        values = []
        for i in range(len(rows)):
            with np.load(root / 'tokens' / f'{i:05d}.npz') as token:
                magnitude = token['gradient_magnitude']
                denom = magnitude.sum()
                values.append(float(magnitude[token[f'{group}_indices'].astype(int)].sum() / denom)
                              if np.isfinite(denom) and denom > 0 else np.nan)
        joined[name] = values
        features.append(name)
    silhouettes, probes, projections = [], [], {}
    plot_layers = sorted(set([0, (hidden.shape[2]-1)//2, hidden.shape[2]-1]))
    for phase, name in enumerate(PHASES):
        good = np.isfinite(hidden[:, phase, -1, 0])
        positions = np.flatnonzero(good)
        if len(positions) < 4:
            continue
        for layer in tqdm(range(hidden.shape[2]), desc=f'{name}: all sweep layers'):
            x = np.asarray(hidden[positions, phase, layer], np.float32)
            if not np.isfinite(x).all():
                raise ValueError('Nonfinite hidden state in a valid sample')
            pca = PCA(n_components=min(50, x.shape[1], len(x)-1), svd_solver='randomized', random_state=42)
            constant = not np.any(np.ptp(x, axis=0))
            reduced = np.zeros((len(x), min(50, x.shape[1], len(x)-1)), np.float32) if constant else pca.fit_transform(x)
            projections[f'{phase}_{layer}'] = reduced.astype(np.float32)
            projections[f'rows_{phase}'] = positions
            if len(np.unique(labels[positions])) == 2:
                sample_scores = silhouette_samples(reduced, labels[positions])
                silhouettes.append(dict(phase=name, state_index=layer, n=len(x),
                    silhouette=float(sample_scores.mean()),
                    domain_balanced_silhouette=float(np.mean([sample_scores[labels[positions] == d].mean() for d in (0, 1)])),
                    pca_explained_variance=0. if constant else float(pca.explained_variance_ratio_.sum())))
                probes.append(dict(phase=name, state_index=layer, task='domain', domain='both',
                              **probe(x, labels[positions], groups[positions], classification=True)))
            for domain in ('nuclear', 'gas'):
                mask = domains[positions] == domain
                if not mask.any():
                    continue
                indices = positions[mask]
                task_values = {'target_mw': np.array([rows[i]['target_mw'] for i in indices])}
                for c in range(2):
                    task_values[f'generated_control_{c+1}'] = np.array([
                        rows[i]['controls'][c] if rows[i]['controls'][c] is not None else np.nan for i in indices])
                for task, scores in regression_probes(x[mask], task_values, groups[indices]).items():
                    probes.append(dict(phase=name, state_index=layer, task=task, domain=domain,
                                        **scores))
            if layer in plot_layers:
                coords = np.zeros((len(x), 2)) if constant else TSNE(
                    n_components=2, perplexity=min(30., (len(x)-1)/3),
                    random_state=42, init='pca', learning_rate='auto').fit_transform(reduced)
                pd.DataFrame(dict(domain=domains[positions], idx=[rows[i]['idx'] for i in positions],
                                  PC1=reduced[:, 0], PC2=reduced[:, 1],
                                  TSNE1=coords[:, 0], TSNE2=coords[:, 1])).to_csv(
                                      dest / f'coordinates_{name}_state{layer}.csv', index=False)
                fig, axes = plt.subplots(1, 2, figsize=(10, 4))
                for d, color in [('nuclear', 'tab:blue'), ('gas', 'tab:orange')]:
                    m = domains[positions] == d
                    axes[0].scatter(reduced[m, 0], reduced[m, 1], s=3, alpha=.35, label=d, color=color)
                    axes[1].scatter(coords[m, 0], coords[m, 1], s=3, alpha=.35, label=d, color=color)
                axes[0].set_title('PCA'); axes[1].set_title('t-SNE (visualization only)')
                axes[0].legend(); fig.suptitle(f'{name}, state {layer}, n={len(x)}')
                fig.savefig(dest / f'latent_{name}_state{layer}.png', dpi=180)
                plt.close(fig)
    np.savez_compressed(dest / 'pca50_projections.npz', **projections)
    silhouette_frame, probe_frame = pd.DataFrame(silhouettes), pd.DataFrame(probes)
    silhouette_frame.to_csv(dest / 'silhouette_per_state.csv', index=False)
    probe_frame.to_csv(dest / 'probes_per_state.csv', index=False)
    # List/dict columns remain in cases.jsonl; this table is the numeric join.
    joined.drop(columns=['perturbations', 'controls', 'control_logprob', 'perturbation_reference_logprob'],
                errors='ignore').to_csv(dest / 'xai_simulator_join.csv', index=False)
    correlations = correlate(joined, features)
    correlations.to_csv(dest / 'xai_error_correlations.csv', index=False)
    summary_figures(dest, head_frame, silhouette_frame, probe_frame, correlations)
    token_summary(root, rows, dest)
    joined.groupby(['domain', 'bin_idx']).agg(samples=('idx', 'size'),
        control_parse_rate=('control_valid', 'mean'), mean_error_pct=('error_pct', 'mean')).to_csv(dest / 'coverage_by_bin.csv')
    counts = joined.groupby(['domain', 'control_valid', 'simulator_status']).size()
    counts.rename('count').to_csv(dest / 'coverage.csv')
    (dest / 'COMPLETE').write_text(json.dumps(dict(samples=len(rows),
        control_cases=int(joined.control_valid.sum()),
        unavailable_metrics=meta.get('unavailable_metrics', []),
        notes=['Domain silhouette is descriptive and can reflect prompt tags.',
               'Probes predict accessible information, not evidence that it is causally used.',
               'Input gradients are local and baseline-dependent; masking preserves token positions.',
               'Perturbations hold the original completion fixed; no new simulator action is generated.',
               'Target power is explicitly present in the input; target probes are a sanity check.',
               'Silhouette uses PCA50; comparisons include both full-vector and PCA50 CKA.']), indent=2))


def compare(eval_root):
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cuda.matmul.allow_tf32 = False
    dest = eval_root / 'comparisons/sweep_xai'
    dest.mkdir(parents=True, exist_ok=True)
    data = {}
    for variant in VARIANTS:
        root = eval_root / variant / 'results/xai/sweep'
        if not (root / 'analysis/COMPLETE').is_file():
            raise ValueError(f'Analysis not complete: {variant}')
        meta, rows = records(root)
        archive = np.load(root / 'analysis/pca50_projections.npz')
        data[variant] = (meta, rows, archive, np.load(root / 'hidden.npy', mmap_mode='r'))
    output = []
    for left, right in combinations(VARIANTS, 2):
        lm, lr, la, lh = data[left]; rm, rr, ra, rh = data[right]
        lk = [(r['domain'], r['idx'], r['target_mw']) for r in lr]
        rk = [(r['domain'], r['idx'], r['target_mw']) for r in rr]
        if lk != rk:
            raise ValueError('Models were not evaluated on identical ordered cases')
        for phase, name in enumerate(PHASES):
            if f'rows_{phase}' not in la or f'rows_{phase}' not in ra:
                continue
            lrows, rrows = la[f'rows_{phase}'], ra[f'rows_{phase}']
            common, li, ri = np.intersect1d(lrows, rrows, return_indices=True)
            lcount, rcount = lm['hidden_shape'][2], rm['hidden_shape'][2]
            for l in tqdm(range(lcount), desc=f'CKA {left}/{right}/{name}'):
                r = round(l / (lcount-1) * (rcount-1))
                x, y = la[f'{phase}_{l}'][li], ra[f'{phase}_{r}'][ri]
                raw_x, raw_y = lh[common, phase, l], rh[common, phase, r]
                for domain in ('both', 'nuclear', 'gas'):
                    mask = np.ones(len(common), bool) if domain == 'both' else np.array([lr[i]['domain'] == domain for i in common])
                    output.append(dict(left=left, right=right, phase=name, domain=domain,
                        left_state=l, right_state=r, n=int(mask.sum()),
                        full_linear_cka=full_cka(raw_x[mask], raw_y[mask], device) if mask.sum() > 2 else np.nan,
                        pca50_linear_cka=linear_cka(x[mask], y[mask]) if mask.sum() > 2 else np.nan))
    frame = pd.DataFrame(output)
    frame.to_csv(dest / 'cka_pairs.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, phase in zip(axes, PHASES):
        for (left, right), g in frame[(frame.phase == phase) & (frame.domain == 'both')].groupby(['left', 'right']):
            ax.plot(g.left_state / max(g.left_state.max(), 1), g.full_linear_cka, label=f'{left} / {right}')
        ax.set_title(phase); ax.set_xlabel('Relative depth'); ax.set_ylabel('Full-vector linear CKA'); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(dest / 'cka_pairs.png', dpi=180); fig.savefig(dest / 'cka_pairs.pdf')
    plt.close(fig)
    for _, _, archive, _ in data.values():
        archive.close()
    (dest / 'COMPLETE').write_text(json.dumps(dict(
        status='PASS', pairs=3, full_cka_device=device,
        full_cka_definition='linear CKA on saved unprojected float16 hidden vectors; float32 GPU matmul with TF32 disabled, float64 squared-norm accumulation',
        identical_sweep_keys=True), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    one = sub.add_parser('analyze'); one.add_argument('--xai-dir', type=Path, required=True)
    one.add_argument('--validation-dir', type=Path, required=True)
    pair = sub.add_parser('compare'); pair.add_argument('--eval-root', type=Path, required=True)
    args = p.parse_args()
    if args.mode == 'analyze':
        analyze(args.xai_dir, args.validation_dir)
    else:
        compare(args.eval_root)


if __name__ == '__main__':
    main()
