"""Shared metric and token-alignment utilities for attention analysis.

The primary quantity is attention *mass* assigned to the full domain
identifier at two causally meaningful query locations:

1. the last prompt token (response onset), and
2. the queries that predict the two generated control values.

The corresponding enrichment divides the observed mass by the mass expected
under uniform causal attention.  This corrects for domain-tag and sequence
length, which differ between the reactor and boiler prompts.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Iterable, Sequence

import numpy as np


FLOAT_PATTERN = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"

CONTROL_PATTERNS = {
    "nuclear": (
        re.compile(rf"Reactivity\s*:\s*({FLOAT_PATTERN})", re.IGNORECASE),
        re.compile(rf"Duration\s*:\s*({FLOAT_PATTERN})", re.IGNORECASE),
    ),
    "gas": (
        re.compile(rf"Fuel\s+Flow\s*:\s*({FLOAT_PATTERN})", re.IGNORECASE),
        re.compile(rf"Feedwater\s+Flow\s*:\s*({FLOAT_PATTERN})", re.IGNORECASE),
    ),
}

DOMAIN_TAGS = {
    "nuclear": "[Nuclear Reactor]",
    "gas": "[Gas Boiler]",
}

CONTEXT_GROUPS = (
    "domain identifier",
    "target value",
    "other prompt",
    "generated context",
)


@dataclass(frozen=True)
class PromptSpec:
    domain: str
    target_mw: float
    text: str
    tag_span: tuple[int, int]
    target_span: tuple[int, int]


@dataclass(frozen=True)
class EncodedSample:
    text: str
    prompt: str
    input_ids: Sequence[int]
    attention_mask: Sequence[int]
    offsets: Sequence[tuple[int, int]]
    tag_token_indices: tuple[int, ...]
    target_token_indices: tuple[int, ...]
    prompt_token_indices: tuple[int, ...]
    prompt_query: int
    control_queries: tuple[tuple[int, ...], tuple[int, ...]]


def build_prompt(domain: str, target_mw: float) -> PromptSpec:
    """Build the exact inference prompt and retain character spans."""

    if domain == "nuclear":
        tag = DOMAIN_TAGS[domain]
        prefix = f"{tag}\nCurrent Power: 250.0 MW\nTarget Power: "
        target = f"{target_mw:.2f}"
        text = f"{prefix}{target} MW\n\n"
    elif domain == "gas":
        tag = DOMAIN_TAGS[domain]
        prefix = f"{tag}\nTarget Electrical Power: "
        target = f"{target_mw:.2f}"
        text = f"{prefix}{target} MW\n\n"
    else:
        raise ValueError(f"Unsupported domain: {domain!r}")

    return PromptSpec(
        domain=domain,
        target_mw=float(target_mw),
        text=text,
        tag_span=(0, len(tag)),
        target_span=(len(prefix), len(prefix) + len(target)),
    )


def restore_newlines(raw_output: str) -> str:
    """Restore literal backslash-n sequences used in the saved CSV files."""

    text = "" if raw_output is None else str(raw_output)
    return text.replace("\\n", "\n")


def find_control_value_spans(domain: str, output: str) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return the first numeric-value character span for both controls."""

    try:
        patterns = CONTROL_PATTERNS[domain]
    except KeyError as exc:
        raise ValueError(f"Unsupported domain: {domain!r}") from exc

    spans: list[tuple[int, int]] = []
    for pattern in patterns:
        match = pattern.search(output)
        if match is None:
            raise ValueError(
                f"Could not locate control field {pattern.pattern!r} in {domain} output"
            )
        spans.append(match.span(1))
    return spans[0], spans[1]


def truncate_after_controls(domain: str, raw_output: str) -> tuple[str, tuple[tuple[int, int], tuple[int, int]]]:
    """Keep the generated prefix through the line containing the second control.

    Including the rest of the line prevents the tokenizer from changing the
    final numeric token merely because the string was cut at the number.
    """

    output = restore_newlines(raw_output)
    spans = find_control_value_spans(domain, output)
    last_end = max(end for _, end in spans)
    newline = output.find("\n", last_end)
    cutoff = len(output) if newline < 0 else newline + 1
    return output[:cutoff], spans


def overlapping_token_indices(
    offsets: Sequence[tuple[int, int]], char_span: tuple[int, int]
) -> tuple[int, ...]:
    """Map a character span to every non-empty token that overlaps it."""

    start, end = char_span
    indices = tuple(
        idx
        for idx, (token_start, token_end) in enumerate(offsets)
        if token_end > token_start and token_end > start and token_start < end
    )
    if not indices:
        raise ValueError(f"Character span {char_span} did not overlap a token")
    return indices


def encode_teacher_forced_sample(tokenizer, prompt_spec: PromptSpec, raw_output: str) -> EncodedSample:
    """Tokenize a prompt and its generated prefix, locating causal queries."""

    completion, output_spans = truncate_after_controls(prompt_spec.domain, raw_output)
    text = prompt_spec.text + completion
    # Generation appends sampled token IDs to the already-tokenized prompt.
    # Tokenizing the concatenated decoded string can change a BPE token at the
    # boundary, so reproduce that process explicitly: prompt first, response
    # separately, then concatenate the IDs.
    prompt_encoded = tokenizer(
        prompt_spec.text,
        add_special_tokens=True,
        return_attention_mask=True,
        return_offsets_mapping=True,
    )
    output_encoded = tokenizer(
        completion,
        add_special_tokens=False,
        return_attention_mask=True,
        return_offsets_mapping=True,
    )
    prompt_end_char = len(prompt_spec.text)

    prompt_offsets = tuple(
        tuple(map(int, item)) for item in prompt_encoded["offset_mapping"]
    )
    output_offsets_local = tuple(
        tuple(map(int, item)) for item in output_encoded["offset_mapping"]
    )
    output_offsets = tuple(
        (start + prompt_end_char, end + prompt_end_char)
        for start, end in output_offsets_local
    )
    offsets = prompt_offsets + output_offsets
    input_ids = tuple(map(int, prompt_encoded["input_ids"])) + tuple(
        map(int, output_encoded["input_ids"])
    )
    attention_mask = tuple(map(int, prompt_encoded["attention_mask"])) + tuple(
        map(int, output_encoded["attention_mask"])
    )

    tag_tokens = overlapping_token_indices(prompt_offsets, prompt_spec.tag_span)
    target_tokens = overlapping_token_indices(prompt_offsets, prompt_spec.target_span)
    prompt_tokens = tuple(range(len(prompt_encoded["input_ids"])))
    if not prompt_tokens:
        raise ValueError("Prompt did not contain any tokens")

    prompt_query = prompt_tokens[-1]
    control_queries: list[tuple[int, ...]] = []
    for span in output_spans:
        value_tokens_local = overlapping_token_indices(output_offsets_local, span)
        value_tokens = tuple(
            len(prompt_encoded["input_ids"]) + index for index in value_tokens_local
        )
        queries = tuple(index - 1 for index in value_tokens)
        if not queries or min(queries) < 0:
            raise ValueError(f"Invalid control prediction queries for output span {span}")
        control_queries.append(queries)

    return EncodedSample(
        text=text,
        prompt=prompt_spec.text,
        input_ids=input_ids,
        attention_mask=attention_mask,
        offsets=offsets,
        tag_token_indices=tag_tokens,
        target_token_indices=target_tokens,
        prompt_token_indices=prompt_tokens,
        prompt_query=prompt_query,
        control_queries=(control_queries[0], control_queries[1]),
    )


def _index_tensor(torch_module, values: Iterable[int], device):
    return torch_module.as_tensor(tuple(values), dtype=torch_module.long, device=device)


def _summarize_query_group(
    layer_attention,
    query_indices: Sequence[int],
    tag_indices: Sequence[int],
    target_indices: Sequence[int],
    prompt_indices: Sequence[int],
):
    """Summarize one variable's numeric-token prediction queries.

    Parameters
    ----------
    layer_attention
        Tensor shaped ``[heads, sequence, sequence]``.

    Returns
    -------
    tag_mass, log2_enrichment, context_mass
        Head-wise tensors. ``context_mass`` is shaped ``[heads, 4]`` and
        partitions all causally available key positions.
    """

    import torch

    device = layer_attention.device
    sequence_length = layer_attention.shape[-1]
    tag_set = set(map(int, tag_indices))
    target_set = set(map(int, target_indices))
    prompt_set = set(map(int, prompt_indices))
    if tag_set & target_set:
        raise ValueError("Domain-tag and target token groups overlap")

    masses = []
    log_enrichments = []
    allocations = []

    for query in query_indices:
        query = int(query)
        if query < 0 or query >= sequence_length:
            raise IndexError(f"Query {query} outside sequence length {sequence_length}")

        available_tag = sorted(index for index in tag_set if index <= query)
        available_target = sorted(index for index in target_set if index <= query)
        other_prompt = sorted(
            index
            for index in prompt_set
            if index <= query and index not in tag_set and index not in target_set
        )
        generated_context = sorted(
            index for index in range(query + 1) if index not in prompt_set
        )
        groups = (available_tag, available_target, other_prompt, generated_context)

        covered = set().union(*(set(group) for group in groups))
        expected = set(range(query + 1))
        if covered != expected:
            missing = sorted(expected - covered)
            duplicate_count = sum(len(group) for group in groups) - len(covered)
            raise ValueError(
                f"Context groups do not partition causal keys at query {query}; "
                f"missing={missing[:8]}, duplicate_count={duplicate_count}"
            )

        attention_at_query = layer_attention[:, query, :]
        group_mass = []
        for group in groups:
            if group:
                group_mass.append(
                    attention_at_query.index_select(-1, _index_tensor(torch, group, device)).sum(-1)
                )
            else:
                group_mass.append(torch.zeros(attention_at_query.shape[0], device=device))
        allocation = torch.stack(group_mass, dim=-1)
        # Eager BF16 attention rows can sum to e.g. 0.995 or 1.005 after
        # rounding.  Renormalize the exhaustive four-way partition in float32
        # before reporting percentages or enrichment.
        allocation = allocation.float()
        allocation = allocation / allocation.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        mass = allocation[:, 0]
        null_mass = len(available_tag) / float(query + 1)
        if null_mass <= 0:
            raise ValueError("Domain tag is not causally available at the requested query")

        masses.append(mass)
        log_enrichments.append(torch.log2((mass / null_mass).clamp_min(1e-12)))
        allocations.append(allocation)

    return (
        torch.stack(masses).mean(0),
        torch.stack(log_enrichments).mean(0),
        torch.stack(allocations).mean(0),
    )


def summarize_layer_attention(layer_attention, sample: EncodedSample):
    """Calculate response-onset and equal-variable-weighted control metrics."""

    prompt_mass, prompt_log_enrichment, _ = _summarize_query_group(
        layer_attention=layer_attention,
        query_indices=(sample.prompt_query,),
        tag_indices=sample.tag_token_indices,
        target_indices=sample.target_token_indices,
        prompt_indices=sample.prompt_token_indices,
    )

    per_variable = [
        _summarize_query_group(
            layer_attention=layer_attention,
            query_indices=queries,
            tag_indices=sample.tag_token_indices,
            target_indices=sample.target_token_indices,
            prompt_indices=sample.prompt_token_indices,
        )
        for queries in sample.control_queries
    ]

    # Each physical control receives weight 1/2, irrespective of how many BPE
    # tokens happen to encode its numeric value.
    control_mass = sum(item[0] for item in per_variable) / len(per_variable)
    control_log_enrichment = sum(item[1] for item in per_variable) / len(per_variable)
    context_mass = sum(item[2] for item in per_variable) / len(per_variable)
    return (
        prompt_mass,
        prompt_log_enrichment,
        control_mass,
        control_log_enrichment,
        context_mass,
    )


def bootstrap_mean_ci(
    values: np.ndarray,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prompt-level non-parametric bootstrap CI along axis zero."""

    array = np.asarray(values, dtype=float)
    if array.ndim < 1 or array.shape[0] < 1:
        raise ValueError("values must contain at least one sample")
    mean = np.nanmean(array, axis=0)
    if array.shape[0] == 1:
        return mean, mean.copy(), mean.copy()

    rng = np.random.default_rng(seed)
    draws = np.empty((n_bootstrap,) + array.shape[1:], dtype=float)
    for idx in range(n_bootstrap):
        sample_indices = rng.integers(0, array.shape[0], array.shape[0])
        draws[idx] = np.nanmean(array[sample_indices], axis=0)
    alpha = (1.0 - confidence) / 2.0
    lower = np.nanquantile(draws, alpha, axis=0)
    upper = np.nanquantile(draws, 1.0 - alpha, axis=0)
    return mean, lower, upper


def finite_symmetric_limit(arrays: Sequence[np.ndarray], quantile: float = 0.99) -> float:
    """Choose one finite symmetric heatmap limit shared by all arrays."""

    values = np.concatenate([np.ravel(np.asarray(array, dtype=float)) for array in arrays])
    values = np.abs(values[np.isfinite(values)])
    if values.size == 0:
        return 1.0
    limit = float(np.quantile(values, quantile))
    return max(limit, 0.25)


def validate_metric_arrays(data: dict[str, np.ndarray]) -> None:
    """Fail loudly when extraction output is internally inconsistent."""

    required = {
        "domain",
        "source_idx",
        "target_mw",
        "prompt_tag_mass",
        "prompt_tag_log2_enrichment",
        "control_tag_mass",
        "control_tag_log2_enrichment",
        "control_context_mass",
        "normalized_attention_depth",
    }
    missing = sorted(required - set(data))
    if missing:
        raise ValueError(f"Missing metric arrays: {missing}")

    prompt = np.asarray(data["prompt_tag_mass"])
    control = np.asarray(data["control_tag_mass"])
    context = np.asarray(data["control_context_mass"])
    if prompt.ndim != 3 or control.shape != prompt.shape:
        raise ValueError("Tag-mass arrays must both have shape [samples, layers, heads]")
    if context.shape != prompt.shape + (4,):
        raise ValueError("control_context_mass must have shape [samples, layers, heads, 4]")
    if len(data["domain"]) != prompt.shape[0]:
        raise ValueError("Domain labels and sample arrays have different lengths")
    if len(data["normalized_attention_depth"]) != prompt.shape[1]:
        raise ValueError("Normalized depth and attention layers have different lengths")
    if not np.all(np.isfinite(prompt)) or not np.all(np.isfinite(control)):
        raise ValueError("Non-finite attention mass encountered")
    if np.nanmin(prompt) < -1e-6 or np.nanmax(prompt) > 1.0 + 1e-5:
        raise ValueError("Prompt tag mass lies outside [0, 1]")
    if np.nanmin(control) < -1e-6 or np.nanmax(control) > 1.0 + 1e-5:
        raise ValueError("Control tag mass lies outside [0, 1]")
    partition_error = float(np.nanmax(np.abs(context.sum(axis=-1) - 1.0)))
    if partition_error > 5e-4:
        raise ValueError(f"Context attention does not sum to one; max error={partition_error}")


def format_percent(value: float) -> str:
    if not math.isfinite(value):
        return "nan"
    return f"{100.0 * value:.3f}"
