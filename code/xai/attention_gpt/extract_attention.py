#!/usr/bin/env python3
"""Extract matched, query-specific attention metrics from one model backbone.

This script intentionally excludes tag-swap/counterfactual conditions.  It
reuses the model's saved inference outputs, truncates each response immediately
after the second control value, and performs a teacher-forced forward pass.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any
import re

import numpy as np

from xai_common import (
    CONTEXT_GROUPS,
    build_prompt,
    encode_teacher_forced_sample,
    summarize_layer_attention,
    validate_metric_arrays,
)


MODEL_DEFAULTS = {
    "olmo": {
        "model_dir": "<local>/last_experiment/mirror/olmo/trained_model/integrated/sft/final",
        "nuclear_csv": "<local>/last_experiment/olmo/integrated/nuclear_inference_sweep.csv",
        "gas_csv": "<local>/last_experiment/olmo/integrated/gas_inference_sweep.csv",
        "display_name": "OLMo 3 7B",
    },
    "granite": {
        "model_dir": "<local>/last_experiment/mirror/granite/checkpoints/integrated_sft/final",
        "nuclear_csv": "<local>/last_experiment/mirror/granite/results/inference/nuclear_inference_sweep.csv",
        "gas_csv": "<local>/last_experiment/mirror/granite/results/inference/gas_inference_sweep.csv",
        "display_name": "Granite 4.2 8B",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", choices=sorted(MODEL_DEFAULTS), required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--nuclear-csv", type=Path)
    parser.add_argument("--gas-csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples-per-domain", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "float16", "float32"),
        default="auto",
    )
    parser.add_argument("--attn-implementation", default="eager")
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Validate CSV/token spans and write the sample manifest without loading a model.",
    )
    return parser.parse_args()


def resolve_paths(args: argparse.Namespace) -> None:
    defaults = MODEL_DEFAULTS[args.model_name]
    args.model_dir = args.model_dir or Path(defaults["model_dir"])
    args.nuclear_csv = args.nuclear_csv or Path(defaults["nuclear_csv"])
    args.gas_csv = args.gas_csv or Path(defaults["gas_csv"])
    for path in (args.model_dir, args.nuclear_csv, args.gas_csv):
        if not path.exists():
            raise FileNotFoundError(path)
    if args.samples_per_domain < 1:
        raise ValueError("--samples-per-domain must be positive")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    try:
        csv.field_size_limit(sys.maxsize)
    except OverflowError:
        csv.field_size_limit(2**31 - 1)
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No rows in {path}")
    required = {"idx", "P_target_MW", "raw_output"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"{path} lacks columns: {sorted(missing)}")
    return rows


def deterministic_rows(rows: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    """Choose rows spanning the ordered evaluation sweep."""

    if count > len(rows):
        raise ValueError(f"Requested {count} samples from only {len(rows)} rows")
    indices = np.linspace(0, len(rows) - 1, count, dtype=int)
    if len(np.unique(indices)) != count:
        raise ValueError("Sample selection produced duplicate row positions")
    return [rows[int(index)] for index in indices]


def resolve_device(torch_module, requested: str) -> str:
    if requested != "auto":
        if requested == "cuda" and not torch_module.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if requested == "mps" and not torch_module.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable")
        return requested
    if torch_module.cuda.is_available():
        return "cuda"
    if torch_module.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(torch_module, requested: str, device: str):
    if requested == "auto":
        return torch_module.bfloat16 if device == "cuda" else torch_module.float32
    return {
        "bfloat16": torch_module.bfloat16,
        "float16": torch_module.float16,
        "float32": torch_module.float32,
    }[requested]


def version_tuple(version: str) -> tuple[int, int, int]:
    numbers = [int(value) for value in re.findall(r"\d+", version)[:3]]
    return tuple((numbers + [0, 0, 0])[:3])


def validate_runtime_config(args: argparse.Namespace, config, transformers_version: str) -> None:
    """Protect against silently loading a checkpoint with the wrong config semantics."""

    expected = {
        "olmo": {"model_type": "olmo3", "layers": 32, "heads": 32, "kv_heads": 32},
        "granite": {"model_type": "granite", "layers": 40, "heads": 32, "kv_heads": 8},
    }[args.model_name]
    observed = {
        "model_type": getattr(config, "model_type", None),
        "layers": getattr(config, "num_hidden_layers", None),
        "heads": getattr(config, "num_attention_heads", None),
        "kv_heads": getattr(config, "num_key_value_heads", None),
    }
    if observed != expected:
        raise RuntimeError(f"Checkpoint architecture mismatch: expected={expected}, observed={observed}")

    if args.model_name == "olmo":
        # Transformers 4.x stores this checkpoint's native YaRN settings in
        # rope_scaling, while Transformers 5.x exposes the equivalent mapping
        # as rope_parameters.  The three-domain OLMo models were trained and
        # saved with 4.57.1, so accept either representation and verify every
        # semantic field rather than rejecting the training runtime itself.
        rope = getattr(config, "rope_parameters", None)
        if not isinstance(rope, dict):
            rope = getattr(config, "rope_scaling", None)
        if not isinstance(rope, dict):
            raise RuntimeError(
                "OLMo config has neither rope_parameters nor rope_scaling"
            )
        required_rope = {
            "factor": 8.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "yarn",
        }
        for key, expected_value in required_rope.items():
            if rope.get(key) != expected_value:
                raise RuntimeError(
                    f"OLMo YaRN config mismatch for {key}: {rope.get(key)!r} != {expected_value!r}"
                )
        rope_theta = rope.get("rope_theta", getattr(config, "rope_theta", None))
        if float(rope_theta) != 500_000.0:
            raise RuntimeError(f"OLMo rope_theta mismatch: {rope_theta!r}")
    else:
        theta = getattr(config, "rope_theta", None)
        if float(theta) != 10_000_000.0:
            raise RuntimeError(f"Granite rope_theta mismatch: {theta!r}")


def validate_attention_tensor(layer, sample) -> None:
    """Check head count, causal normalization, and absence of future attention."""

    import torch

    queries = (sample.prompt_query,) + tuple(
        query for group in sample.control_queries for query in group
    )
    selected = layer[:, queries, :]
    row_error = float((selected.sum(dim=-1) - 1.0).abs().max().float().cpu())
    if row_error > 0.02:
        raise RuntimeError(f"Attention rows are not normalized; max error={row_error:.5f}")
    future_max = 0.0
    for local_index, query in enumerate(queries):
        if query + 1 < layer.shape[-1]:
            value = float(selected[:, local_index, query + 1 :].abs().max().float().cpu())
            future_max = max(future_max, value)
    if future_max > 1e-5:
        raise RuntimeError(f"Non-causal future attention encountered; max={future_max:.5g}")


def prepare_samples(tokenizer, selected: dict[str, list[dict[str, str]]]):
    prepared = []
    manifest = []
    for domain in ("nuclear", "gas"):
        for row_position, row in enumerate(selected[domain]):
            target = float(row["P_target_MW"])
            prompt = build_prompt(domain, target)
            sample = encode_teacher_forced_sample(tokenizer, prompt, row["raw_output"])
            prepared.append((domain, row, target, sample))
            manifest.append(
                {
                    "domain": domain,
                    "selection_position": row_position,
                    "source_idx": int(row["idx"]),
                    "target_mw": target,
                    "sequence_length": len(sample.input_ids),
                    "tag_token_count": len(sample.tag_token_indices),
                    "control_1_query_count": len(sample.control_queries[0]),
                    "control_2_query_count": len(sample.control_queries[1]),
                    "prompt_query": sample.prompt_query,
                }
            )
    return prepared, manifest


def write_dict_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows supplied for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def extract(model, torch_module, device: str, prepared):
    records: dict[str, list[Any]] = {
        "domain": [],
        "source_idx": [],
        "target_mw": [],
        "sequence_length": [],
        "tag_token_count": [],
        "control_query_count": [],
        "prompt_tag_mass": [],
        "prompt_tag_log2_enrichment": [],
        "control_tag_mass": [],
        "control_tag_log2_enrichment": [],
        "control_context_mass": [],
    }
    n_layers = None
    n_heads = None

    for sample_number, (domain, row, target, sample) in enumerate(prepared, start=1):
        started = time.time()
        input_ids = torch_module.tensor(
            sample.input_ids, dtype=torch_module.long, device=device
        ).unsqueeze(0)
        attention_mask = torch_module.tensor(
            sample.attention_mask, dtype=torch_module.long, device=device
        ).unsqueeze(0)

        with torch_module.inference_mode():
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
                output_hidden_states=False,
                use_cache=False,
                return_dict=True,
            )
        if output.attentions is None:
            raise RuntimeError("Model returned no attention tensors; eager attention is required")

        layer_metrics = []
        for layer_index, attention in enumerate(output.attentions):
            if attention is None:
                raise RuntimeError("At least one model layer returned attention=None")
            layer = attention[0]
            if layer.ndim != 3:
                raise ValueError(f"Expected [heads, query, key], received {tuple(layer.shape)}")
            if sample_number == 1 or layer_index in (0, len(output.attentions) - 1):
                validate_attention_tensor(layer, sample)
            layer_metrics.append(summarize_layer_attention(layer, sample))

        n_layers = n_layers or len(layer_metrics)
        n_heads = n_heads or int(layer_metrics[0][0].shape[0])
        if len(layer_metrics) != n_layers:
            raise ValueError("Number of attention layers changed between samples")
        if int(layer_metrics[0][0].shape[0]) != n_heads:
            raise ValueError("Number of query-attention heads changed between samples")

        stacked = [
            torch_module.stack([metrics[index] for metrics in layer_metrics])
            .float()
            .cpu()
            .numpy()
            for index in range(5)
        ]
        records["domain"].append(domain)
        records["source_idx"].append(int(row["idx"]))
        records["target_mw"].append(target)
        records["sequence_length"].append(len(sample.input_ids))
        records["tag_token_count"].append(len(sample.tag_token_indices))
        records["control_query_count"].append(
            len(sample.control_queries[0]) + len(sample.control_queries[1])
        )
        for key, value in zip(
            (
                "prompt_tag_mass",
                "prompt_tag_log2_enrichment",
                "control_tag_mass",
                "control_tag_log2_enrichment",
                "control_context_mass",
            ),
            stacked,
        ):
            records[key].append(value)

        elapsed = time.time() - started
        print(
            f"[{sample_number:03d}/{len(prepared):03d}] {domain:7s} "
            f"source={int(row['idx']):4d} target={target:7.2f} MW "
            f"tokens={len(sample.input_ids):3d} time={elapsed:6.2f}s",
            flush=True,
        )
        del output, input_ids, attention_mask, layer_metrics, stacked
        gc.collect()
        if device == "cuda":
            torch_module.cuda.empty_cache()

    arrays = {
        "domain": np.asarray(records["domain"], dtype="U8"),
        "source_idx": np.asarray(records["source_idx"], dtype=np.int64),
        "target_mw": np.asarray(records["target_mw"], dtype=np.float64),
        "sequence_length": np.asarray(records["sequence_length"], dtype=np.int64),
        "tag_token_count": np.asarray(records["tag_token_count"], dtype=np.int64),
        "control_query_count": np.asarray(records["control_query_count"], dtype=np.int64),
        "prompt_tag_mass": np.stack(records["prompt_tag_mass"]).astype(np.float32),
        "prompt_tag_log2_enrichment": np.stack(
            records["prompt_tag_log2_enrichment"]
        ).astype(np.float32),
        "control_tag_mass": np.stack(records["control_tag_mass"]).astype(np.float32),
        "control_tag_log2_enrichment": np.stack(
            records["control_tag_log2_enrichment"]
        ).astype(np.float32),
        "control_context_mass": np.stack(records["control_context_mass"]).astype(
            np.float32
        ),
        "normalized_attention_depth": np.linspace(0.0, 1.0, int(n_layers)).astype(
            np.float32
        ),
    }
    validate_metric_arrays(arrays)
    return arrays, int(n_layers), int(n_heads)


def write_derived_csvs(output_dir: Path, arrays: dict[str, np.ndarray]) -> None:
    layer_rows = []
    head_rows = []
    domains = np.asarray(arrays["domain"])
    depth = arrays["normalized_attention_depth"]

    for domain in ("nuclear", "gas"):
        mask = domains == domain
        for phase, mass_key, enrichment_key in (
            ("response_onset", "prompt_tag_mass", "prompt_tag_log2_enrichment"),
            ("control_decision", "control_tag_mass", "control_tag_log2_enrichment"),
        ):
            mass = arrays[mass_key][mask]
            enrichment = arrays[enrichment_key][mask]
            mean_mass = mass.mean(axis=(0, 2))
            mean_log = enrichment.mean(axis=(0, 2))
            for layer in range(mass.shape[1]):
                row = {
                    "domain": domain,
                    "phase": phase,
                    "layer": layer,
                    "normalized_depth": float(depth[layer]),
                    "tag_attention_percent": float(100.0 * mean_mass[layer]),
                    "mean_log2_enrichment": float(mean_log[layer]),
                }
                if phase == "control_decision":
                    allocation = arrays["control_context_mass"][mask, layer].mean(axis=(0, 1))
                    for group_name, value in zip(CONTEXT_GROUPS, allocation):
                        row[group_name.replace(" ", "_") + "_percent"] = float(100.0 * value)
                else:
                    for group_name in CONTEXT_GROUPS:
                        row[group_name.replace(" ", "_") + "_percent"] = ""
                layer_rows.append(row)

            mean_mass_heads = mass.mean(axis=0)
            mean_log_heads = enrichment.mean(axis=0)
            for layer in range(mass.shape[1]):
                for head in range(mass.shape[2]):
                    head_rows.append(
                        {
                            "domain": domain,
                            "phase": phase,
                            "layer": layer,
                            "normalized_depth": float(depth[layer]),
                            "query_attention_head": head,
                            "tag_attention_percent": float(100.0 * mean_mass_heads[layer, head]),
                            "mean_log2_enrichment": float(mean_log_heads[layer, head]),
                        }
                    )

    write_dict_rows(output_dir / "attention_per_layer.csv", layer_rows)
    write_dict_rows(output_dir / "attention_head_maps.csv", head_rows)


def main() -> None:
    args = parse_args()
    resolve_paths(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    defaults = MODEL_DEFAULTS[args.model_name]

    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir,
        use_fast=True,
        trust_remote_code=True,
        local_files_only=True,
    )
    if not tokenizer.is_fast:
        raise RuntimeError("A fast tokenizer with offset mappings is required")

    selected = {
        "nuclear": deterministic_rows(read_csv_rows(args.nuclear_csv), args.samples_per_domain),
        "gas": deterministic_rows(read_csv_rows(args.gas_csv), args.samples_per_domain),
    }
    prepared, manifest = prepare_samples(tokenizer, selected)
    write_dict_rows(args.output_dir / "sample_manifest.csv", manifest)

    lengths = np.asarray([row["sequence_length"] for row in manifest])
    print(
        f"Prepared {len(prepared)} samples; sequence length "
        f"min/median/max={lengths.min()}/{np.median(lengths):.0f}/{lengths.max()}",
        flush=True,
    )
    if args.plan_only:
        print("Plan-only validation complete; model was not loaded.")
        return

    import torch

    device = resolve_device(torch, args.device)
    dtype = resolve_dtype(torch, args.dtype, device)
    config = AutoConfig.from_pretrained(
        args.model_dir,
        trust_remote_code=True,
        local_files_only=True,
    )
    validate_runtime_config(args, config, transformers.__version__)
    print(
        f"Loading {defaults['display_name']} from {args.model_dir}\n"
        f"device={device}, dtype={dtype}, attention={args.attn_implementation}",
        flush=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        torch_dtype=dtype,
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=True,
        attn_implementation=args.attn_implementation,
    )
    model.config.use_cache = False
    model.eval()
    model.to(device)

    started = time.time()
    arrays, n_layers, n_heads = extract(model, torch, device, prepared)
    np.savez_compressed(args.output_dir / "attention_metrics.npz", **arrays)
    write_derived_csvs(args.output_dir, arrays)

    metadata = {
        "schema_version": 1,
        "model_key": args.model_name,
        "display_name": defaults["display_name"],
        "model_dir": str(args.model_dir),
        "nuclear_csv": str(args.nuclear_csv),
        "gas_csv": str(args.gas_csv),
        "samples_per_domain": args.samples_per_domain,
        "sample_selection": "equally spaced source-row positions over each ordered evaluation sweep",
        "seed": args.seed,
        "device": device,
        "dtype": str(dtype),
        "attention_implementation": args.attn_implementation,
        "n_attention_layers": n_layers,
        "n_query_attention_heads": n_heads,
        "context_groups": list(CONTEXT_GROUPS),
        "metric_definitions": {
            "prompt_tag_mass": "sum of attention over all domain-identifier key tokens at the final prompt query",
            "control_tag_mass": "sum of attention over all domain-identifier keys at numeric control prediction queries; numeric tokens averaged within each variable and the two variables weighted equally",
            "tag_log2_enrichment": "log2(observed domain-tag attention mass / uniform causal-attention expectation)",
            "control_context_mass": "attention partition over domain identifier, target value, remaining prompt, and generated context at control-value prediction queries",
        },
        "tag_swap_included": False,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "rope_parameters": getattr(model.config, "rope_parameters", None),
        "rope_scaling": getattr(model.config, "rope_scaling", None),
        "rope_theta": getattr(model.config, "rope_theta", None),
        "elapsed_seconds": time.time() - started,
    }
    with (args.output_dir / "metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")

    print(f"Saved {args.output_dir / 'attention_metrics.npz'}")
    print(f"Total extraction time: {metadata['elapsed_seconds']:.1f} s")


if __name__ == "__main__":
    main()
