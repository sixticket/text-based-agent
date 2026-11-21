"""CPU tests: actual tiny-model forward/backward and whole-sweep bookkeeping."""
import argparse
import copy
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from unittest.mock import MagicMock

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep_xai as sx
import analyze_sweep_xai as ax
import preflight_evaluation as pf

MODEL_ROOT = Path('/work/hdd/bhqp/yplee/last_experiment/trained_model/three_domain')


def fixture(directory, tokenizer, domains=('nuclear', 'gas'), prompt_style='tagged'):
    directory.mkdir()
    for domain in domains:
        rows, tokens = [], []
        for idx in range(4):
            target = 80. + idx * 10
            prompt = sx.build_prompt(domain, target, prompt_style).text
            response = ('[Reasoning]\nExample\nReactivity: -50.25 pcm\nDuration: 12.5 s\n'
                        if domain == 'nuclear' else
                        '[Reasoning]\nExample\nFuel Flow: 2.25 kg/s\nFeedwater Flow: 35.5 kg/s\n')
            if idx == 3:
                response = 'Could not produce a control value.\n'
            ids = tokenizer(response, add_special_tokens=False)['input_ids']
            # Mirror generation decode exactly, including its default cleanup.
            response = tokenizer.decode(ids, skip_special_tokens=True)
            rows.append(dict(idx=idx, bin_idx=idx, P_target_MW=target,
                             parse_success=idx != 3, raw_output=response.replace('\n', '\\n')))
            tokens.append(dict(idx=idx, prompt=prompt,
                               prompt_ids=tokenizer(prompt)['input_ids'],
                               generated_ids=ids + [tokenizer.eos_token_id], raw_output=response))
        with (directory / f'{domain}_inference_sweep.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        (directory / f'{domain}_inference_sweep.tokens.jsonl').write_text(
            ''.join(json.dumps(r) + '\n' for r in tokens))


class MetricTests(unittest.TestCase):
    def test_selected_inference_domains_and_prompt_contract(self):
        spec = importlib.util.spec_from_file_location('selected_inference',
            sx.PROJECT / 'olmo/integrated/run_inference_unified.py')
        inference = importlib.util.module_from_spec(spec); spec.loader.exec_module(inference)
        for domains, style in [(('nuclear',), 'single'), (('gas',), 'single'),
                               (('nuclear', 'gas'), 'tagged')]:
            with tempfile.TemporaryDirectory(prefix='infer-selection-') as temp:
                inference.DOMAINS = domains; inference.PROMPT_STYLE = style
                inference.OUTPUT_DIR = temp
                for domain in domains:
                    prompt = (inference.format_nuclear_input(250., 90.) if domain == 'nuclear'
                              else inference.format_gas_input(90.))
                    self.assertEqual(prompt, sx.build_prompt(domain, 90., style).text)
                def run(*args):
                    return len(args[4]), [args[-3]] * args[-4], 1.
                with patch.object(inference.AutoTokenizer, 'from_pretrained', return_value=MagicMock()), \
                     patch.object(inference.AutoModelForCausalLM, 'from_pretrained', return_value=MagicMock()), \
                     patch.object(inference, 'run_domain_inference', side_effect=run) as calls, \
                     patch('builtins.print'):
                    inference.main()
                self.assertEqual(calls.call_count, len(domains))
                meta = json.loads((Path(temp) / 'integrated_inference_meta.json').read_text())
                self.assertEqual(set(meta) & {'nuclear', 'gas'}, set(domains))
                self.assertEqual(meta['prompt_style'], style)

    def test_generation_keeps_exact_ids_and_strips_padded_prompt(self):
        spec = importlib.util.spec_from_file_location('sweep_inference',
            sx.PROJECT / 'olmo/integrated/run_inference_unified.py')
        inference = importlib.util.module_from_spec(spec); spec.loader.exec_module(inference)
        class Batch(dict):
            def to(self, device): return self
        class Tokenizer:
            eos_token_id = 2
            pad_token_id = 0
            def __call__(self, *args, **kwargs):
                return Batch(input_ids=torch.tensor([[0, 0, 3, 4], [7, 8, 9, 10]]),
                             attention_mask=torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]]))
            def decode(self, ids, **kwargs): return ','.join(str(i) for i in ids if i not in (0, 2))
        class Model:
            def generate(self, input_ids, **kwargs):
                return torch.cat((input_ids, torch.tensor([[11, 2, 0], [12, 13, 2]])), dim=1)
        result = inference.batched_generate(Model(), Tokenizer(), ['a', 'b'], 'cpu', 3, 2, return_tokens=True)
        self.assertEqual(result, [('11', [3, 4], [11, 2]), ('12,13', [7, 8, 9, 10], [12, 13, 2])])
        self.assertIsNone(inference.parse_nuclear_output('Reactivity: --1 pcm')['reactivity_pcm'])

    def test_allocation_quota_not_filesystem_capacity(self):
        report = ('| /u/yplee | 30G | 100G | 103G |\n'
                  '| /work/hdd/bhqp | 768.5G | 1000G | 1.074T |\n')
        self.assertAlmostEqual(pf.quota_headroom(report, Path('/work/hdd/bhqp/yplee/results')) / 1024**3, 231.5)
        self.assertLess(pf.quota_headroom(report.replace('768.5G', '1005G*'), Path('/work/hdd/bhqp/yplee/results')), 0)
        with self.assertRaises(RuntimeError):
            pf.quota_headroom('', Path('/work/hdd/bhqp/yplee/results'))

    def test_cka_scale_rotation_and_nonmutation(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(30, 8)); original = x.copy()
        q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        self.assertAlmostEqual(ax.linear_cka(x, 3 * x @ q + 7), 1., places=10)
        np.testing.assert_array_equal(x, original)

    def test_uniform_attention_partition_and_entropy(self):
        a = torch.zeros(2, 8, 8)
        for i in range(8):
            a[:, i, :i+1] = 1 / (i+1)
        aligned = dict(tag=[0], target=[2], n_prompt=4, queries=[(3,), (4,), (6, 7)])
        stats, _ = sx.attention_metrics(a, aligned)
        np.testing.assert_allclose(stats[:, :, :4].sum(-1), 1., atol=1e-6)
        np.testing.assert_allclose(stats[:, :, 4], 1., atol=1e-6)
        np.testing.assert_allclose(stats[:, :, 5], 0., atol=1e-6)
        a[0, 3, 7] = .2
        with self.assertRaises(ValueError):
            sx.attention_metrics(a, aligned)

    def test_control_score_predicts_next_token(self):
        logits = torch.zeros(1, 4, 6, requires_grad=True)
        ids = torch.tensor([[0, 1, 2, 3]])
        with torch.no_grad():
            logits[0, 1, 2] = 10.
        values = sx.control_score(logits, ids, [(1,), (2,)])
        self.assertGreater(float(values[0].detach()), -.001)
        self.assertAlmostEqual(float(values[1].detach()), -np.log(6), places=5)
        torch.stack(values).mean().backward()
        self.assertGreater(float(logits.grad[0, 1, 2]), 0.)

    def test_probe_group_split_and_signal(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(100, 6)); y = 4*x[:, 0] - 2*x[:, 1]
        groups = np.array([str(i//2) for i in range(100)])
        score = ax.regression_probes(x, dict(control=y), groups)['control']
        self.assertGreater(score['score'], .9)
        self.assertGreater(score['score'], score['shuffled_score'])


class WholePipelineTests(unittest.TestCase):
    def test_single_domain_untagged_extract_and_analyze(self):
        torch.set_num_threads(1)
        model_path = MODEL_ROOT / 'olmo/sft/final'
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        for domain in ('nuclear', 'gas'):
            with self.subTest(domain=domain), tempfile.TemporaryDirectory(prefix='single-xai-test-') as temp:
                temp = Path(temp)
                config = AutoConfig.from_pretrained(model_path, local_files_only=True)
                config.hidden_size = 32; config.intermediate_size = 64
                config.num_hidden_layers = 2; config.num_attention_heads = 2
                config.num_key_value_heads = 2; config.head_dim = 16
                config._attn_implementation = 'eager'
                model = AutoModelForCausalLM.from_config(config)
                inference = temp / 'inference'
                fixture(inference, tokenizer, [domain], 'single')
                cases = sx.read_cases(inference, [domain], 'single')
                for case in cases:
                    self.assertFalse(sx.align_case(tokenizer, case)['tag'])
                    self.assertNotIn('[', case['tokens']['prompt'])
                outdir = temp / 'xai'
                args = argparse.Namespace(model_name='olmo', model_dir=model_path,
                    inference_dir=inference, output_dir=outdir, allow_reduced=True,
                    device='cpu', no_gradients=False, domains=[domain], prompt_style='single')
                with patch('transformers.AutoConfig.from_pretrained', return_value=config), \
                     patch('transformers.AutoModelForCausalLM.from_pretrained', return_value=model), \
                     patch.object(sx, 'validate_runtime_config'):
                    sx.extract(args)
                meta, rows = ax.records(outdir)
                self.assertNotIn('mask_domain_tag', meta['perturbations'])
                self.assertEqual(len(rows), 4)
                self.assertEqual(len(rows[0]['perturbations']), 3)
                attention = np.load(outdir / 'attention.npy')
                self.assertTrue(np.isnan(attention[..., 5]).all())
                simdir = temp / 'validation'; simdir.mkdir()
                rows_sim = [dict(idx=i, P_target_MW=80+i*10,
                    **({'pyrk_status':'success', 'P_final_error_pct':i*.2} if domain == 'nuclear'
                       else {'sim_status':'success', 'P_error_pct':i*.2})) for i in range(3)]
                with (simdir / f'{domain}_validation_results.csv').open('w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows_sim[0]))
                    writer.writeheader(); writer.writerows(rows_sim)
                ax.analyze(outdir, simdir)
                self.assertTrue((outdir / 'analysis/COMPLETE').exists())

    def test_tiny_model_extract_analyze_compare(self):
        torch.set_num_threads(1)
        for kind, rel in [('olmo', 'olmo/sft/final'), ('granite', 'granite/cpt/final')]:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory(prefix='sweep-xai-test-') as temp:
                temp = Path(temp)
                model_path = MODEL_ROOT / rel
                if not model_path.exists():
                    self.skipTest(f'Local tokenizer/config missing: {model_path}')
                tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
                config = AutoConfig.from_pretrained(model_path, local_files_only=True)
                sx.validate_runtime_config(argparse.Namespace(model_name=kind), config, '4.57.1')
                config.hidden_size = 32; config.intermediate_size = 64
                config.num_hidden_layers = 2; config.num_attention_heads = 2
                config.num_key_value_heads = 2; config.head_dim = 16
                config._attn_implementation = 'eager'
                model = AutoModelForCausalLM.from_config(config)
                inference = temp / 'inference'; fixture(inference, tokenizer)
                cases = sx.read_cases(inference)
                for c in cases:
                    aligned = sx.align_case(tokenizer, c)
                    self.assertEqual(bool(aligned['error']), int(c['row']['idx']) == 3)
                    for queries in aligned['queries'][1:]:
                        for q in queries:
                            self.assertLess(q + 1, len(aligned['ids']))
                outdir = temp / 'xai'
                args = argparse.Namespace(model_name=kind, model_dir=model_path,
                    inference_dir=inference, output_dir=outdir, allow_reduced=True,
                    device='cpu', no_gradients=False)
                with patch('transformers.AutoConfig.from_pretrained', return_value=config), \
                     patch('transformers.AutoModelForCausalLM.from_pretrained', return_value=model), \
                     patch.object(sx, 'validate_runtime_config'):
                    sx.extract(args)
                meta, rows = ax.records(outdir)
                self.assertEqual(len(rows), 8)
                self.assertEqual(sum(r['control_valid'] for r in rows), 6)
                h = np.load(outdir / 'hidden.npy')
                self.assertTrue(np.isfinite(h[:, 0]).all())
                self.assertTrue(np.isnan(h[3, 1:]).all())
                for r in rows:
                    if r['control_valid']:
                        self.assertEqual(len(r['perturbations']), 4)
                        self.assertTrue(np.isfinite(r['control_logprob']).all())
                with np.load(outdir / 'tokens/00000.npz') as tokens:
                    self.assertGreater(np.max(tokens['gradient_magnitude']), 0.)
                self.assertTrue(all(p.grad is None for p in model.parameters()))
                simdir = temp / 'validation'; simdir.mkdir()
                for domain in ('nuclear', 'gas'):
                    rows_sim = [dict(idx=i, P_target_MW=80+i*10,
                        **({'pyrk_status':'success', 'P_final_error_pct':i*.2} if domain == 'nuclear'
                           else {'sim_status':'success', 'P_error_pct':i*.2})) for i in range(3)]
                    with (simdir / f'{domain}_validation_results.csv').open('w', newline='') as f:
                        writer = csv.DictWriter(f, fieldnames=list(rows_sim[0]))
                        writer.writeheader(); writer.writerows(rows_sim[::-1])
                ax.analyze(outdir, simdir)
                import pandas as pd
                join = pd.read_csv(outdir / 'analysis/xai_simulator_join.csv')
                self.assertEqual(len(join), 8)
                self.assertEqual((join.simulator_status == 'not_simulated').sum(), 2)
                self.assertTrue((outdir / 'analysis/COMPLETE').exists())
                # Test all three pair wiring with identical known arrays.
                for variant in ax.VARIANTS:
                    link = temp / 'eval' / variant / 'results/xai/sweep'
                    link.parent.mkdir(parents=True)
                    link.symlink_to(outdir, target_is_directory=True)
                ax.compare(temp / 'eval')
                cka = pd.read_csv(temp / 'eval/comparisons/sweep_xai/cka_pairs.csv')
                self.assertTrue((cka.full_linear_cka.dropna() > .999).all())
                self.assertTrue((temp / 'eval/comparisons/sweep_xai/COMPLETE').exists())


if __name__ == '__main__':
    unittest.main()
