#!/usr/bin/env python3
"""Refresh only simulator-dependent statistics; retain all original XAI arrays."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'three_domain'))
from analyze_sweep_xai import correlate, join_validation


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-run', type=Path, required=True)
    parser.add_argument('--corrected-run', type=Path, required=True)
    args = parser.parse_args()
    old = args.original_run / 'results/xai/sweep/analysis'
    dest = args.corrected_run / 'analysis'
    validation = args.corrected_run / 'validation'
    summary = json.loads((validation / 'nuclear_validation_summary.json').read_text())
    if not summary.get('all_simulations_successful') or summary['total_predictions'] != 4500:
        raise RuntimeError('Full successful Nuclear validation required before analysis')
    if (args.corrected_run / 'COMPLETE.json').exists():
        raise FileExistsError('Corrected analysis is already complete')
    source = pd.read_csv(old / 'xai_simulator_join.csv')
    if 'gas' in set(source.domain):
        for filename in ('gas_validation_results.csv', 'gas_validation_summary.json'):
            shutil.copy2(args.original_run / 'results/validation' / filename, validation / filename)
    source = source.drop(columns=['key', 'simulator_target_mw', 'simulator_status', 'error_pct'])
    joined = join_validation(source.to_dict('records'), validation)
    if not np.array_equal(joined['idx'], source['idx']) or not np.array_equal(joined.domain, source.domain):
        raise RuntimeError('Sample order changed while rejoining simulator results')
    nuclear = joined[joined.domain == 'nuclear']
    if len(nuclear) != 4500 or not nuclear.simulator_status.eq('success').all() or not np.isfinite(nuclear.error_pct).all():
        raise RuntimeError('Corrected Nuclear join is incomplete or contains failed/nonfinite results')
    features = pd.read_csv(old / 'xai_error_correlations.csv')['metric'].drop_duplicates().tolist()
    if not set(features) <= set(joined.columns):
        raise RuntimeError('Missing saved XAI features')
    correlations = correlate(joined, features)
    dest.mkdir(parents=True, exist_ok=True)
    joined.to_csv(dest / 'xai_simulator_join.csv', index=False)
    correlations.to_csv(dest / 'xai_error_correlations.csv', index=False)
    joined.groupby(['domain', 'bin_idx']).agg(samples=('idx', 'size'),
        control_parse_rate=('control_valid', 'mean'), mean_error_pct=('error_pct', 'mean')).to_csv(dest / 'coverage_by_bin.csv')
    joined.groupby(['domain', 'control_valid', 'simulator_status']).size().rename('count').to_csv(dest / 'coverage.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    valid = correlations[(correlations.bin_idx == 'all') & correlations.spearman_rho.notna()]
    if len(valid):
        pivot = valid.pivot(index='metric', columns='domain', values='spearman_rho')
        ax = pivot.plot.barh(figsize=(10, max(5, len(pivot) * .3)))
        ax.set_xlabel('Spearman rho (exploratory; see BH-adjusted q values in CSV)')
        ax.figure.tight_layout()
        ax.figure.savefig(dest / 'xai_error_correlations.png', dpi=160)
        plt.close(ax.figure)
    receipt = {'original_run': str(args.original_run),
        'original_xai_join_sha256': digest(old / 'xai_simulator_join.csv'),
        'original_correlations_sha256': digest(old / 'xai_error_correlations.csv'),
        'new_validation_sha256': digest(validation / 'nuclear_validation_results.csv'),
        'analysis_helper_sha256': digest(Path(__file__)),
        'shared_analysis_sha256': digest(Path(__file__).resolve().parents[1] / 'three_domain/analyze_sweep_xai.py'),
        'samples': len(joined), 'nuclear_sim_success': summary['sim_success'],
        'notes': ['Original failed results and XAI arrays were not modified.',
                  'Only simulator-dependent joins, coverage and correlations were recomputed.',
                  'Unchanged hidden/attention extraction, PCA, probes and CKA remain in original_run.']}
    (args.corrected_run / 'COMPLETE.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
