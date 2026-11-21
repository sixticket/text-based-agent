"""
run_inference_unified.py
Run integrated SFT model inference across both domains — BATCHED.

Domain 1 — Nuclear Reactor:
  Fixed: Current Power = 250.0 MW
  Sweep: Target Power 20–240 MW, 45 bins × 100 samples = 4,500

Domain 2 — Gas Boiler:
  Sweep: Target Power 60–225 MW, 25 bins × 50 samples = 1,250

Total: 5,750 predictions from single integrated model.
"""

import os
import json
import csv
import re
import time
import math
import torch
import numpy as np
from datetime import datetime
from transformers import AutoModelForCausalLM, AutoTokenizer

# ——— Config ———
WORK_ROOT = os.environ.get("TBA_WORK_ROOT", "/work/hdd/bhqp/yplee/last_experiment")
MODEL_DIR = os.environ.get(
    "TBA_INFERENCE_MODEL_DIR", f"{WORK_ROOT}/trained_model/integrated/sft/final"
)
OUTPUT_DIR = os.environ.get("TBA_INFERENCE_OUTPUT_DIR", "./results")

# --- Nuclear Config ---
NUC_P_CURRENT = 250.0
NUC_P_MIN = 20.0
NUC_P_MAX = 240.0
NUC_N_BINS = 45
NUC_SAMPLES_PER_BIN = 100  # 45 × 100 = 4,500

# --- Gas Config ---
GAS_P_MIN = 60.0
GAS_P_MAX = 225.0
GAS_N_BINS = 25
GAS_SAMPLES_PER_BIN = 50   # 25 × 50 = 1,250

BATCH_SIZE = int(os.environ.get("TBA_INFERENCE_BATCH_SIZE", "64"))
MAX_NEW_TOKENS = int(os.environ.get("TBA_MAX_NEW_TOKENS", "512"))
DTYPE = torch.bfloat16
SEED = int(os.environ.get("TBA_INFERENCE_SEED", "42"))
DOMAINS = tuple(os.environ.get("TBA_INFERENCE_DOMAINS", "nuclear,gas").split(","))
PROMPT_STYLE = os.environ.get("TBA_INFERENCE_PROMPT_STYLE", "tagged")
if not DOMAINS or not set(DOMAINS) <= {"nuclear", "gas"} or len(set(DOMAINS)) != len(DOMAINS):
    raise ValueError("Invalid TBA_INFERENCE_DOMAINS")
if PROMPT_STYLE not in ("tagged", "single"):
    raise ValueError("Invalid TBA_INFERENCE_PROMPT_STYLE")


# ——— Input Formatters ———
def format_nuclear_input(p_current, p_target):
    return (
        ("[Nuclear Reactor]\n" if PROMPT_STYLE == "tagged" else "") +
        f"Current Power: {p_current:.1f} MW\n"
        f"Target Power: {p_target:.2f} MW\n\n"
    )


def format_gas_input(p_target):
    return (
        ("[Gas Boiler]\n" if PROMPT_STYLE == "tagged" else "") +
        f"Target Electrical Power: {p_target:.2f} MW\n\n"
    )


# ——— Output Parsers ———
def parse_nuclear_output(text):
    fields = {
        "reactivity_pcm": r"Reactivity:\s*([-\d.]+)\s*pcm",
        "duration_s": r"Duration:\s*([-\d.]+)\s*s",
        "P_max_MW": r"P_max:\s*([-\d.]+)\s*MW",
        "P_final_MW": r"P_final:\s*([-\d.]+)\s*MW",
        "T_fuel_max_C": r"T_fuel_max:\s*([-\d.]+)",
        "T_fuel_final_C": r"T_fuel_final:\s*([-\d.]+)",
        "T_cool_max_C": r"T_cool_max:\s*([-\d.]+)",
        "T_cool_min_C": r"T_cool_min:\s*([-\d.]+)",
    }

    result = {}
    for key, pattern in fields.items():
        match = re.search(pattern, text)
        try:
            value = float(match.group(1)) if match else None
            result[key] = value if value is not None and math.isfinite(value) else None
        except ValueError:
            result[key] = None

    safety_match = re.search(r"\[Assessment\]\s*(.+?)(?:\n|$)", text)
    result["assessment"] = safety_match.group(1).strip() if safety_match else None

    return result


def parse_gas_output(text):
    fields = {
        "Fuel_Flow_kg_s": r"Fuel Flow:\s*([-\d.eE+]+)\s*kg/s",
        "Feedwater_Flow_kg_s": r"Feedwater Flow:\s*([-\d.eE+]+)\s*kg/s",
        "Steam_Temp_C": r"Steam Temperature:\s*([-\d.eE+]+)\s*[°C]",
        "Power_MW": r"Electrical Power:\s*([-\d.eE+]+)\s*MW",
        "Efficiency": r"Plant Efficiency:\s*([-\d.eE+]+)",
    }

    result = {}
    for key, pattern in fields.items():
        match = re.search(pattern, text)
        try:
            value = float(match.group(1)) if match else None
            result[key] = value if value is not None and math.isfinite(value) else None
        except ValueError:
            result[key] = None

    return result


# ——— Shared Utilities ———
def build_samples(p_min, p_max, n_bins, samples_per_bin, seed):
    rng = np.random.default_rng(seed)
    bin_edges = np.linspace(p_min, p_max, n_bins + 1)

    samples = []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        bin_center = (lo + hi) / 2
        targets = rng.uniform(lo, hi, size=samples_per_bin)
        for t in targets:
            samples.append({
                "bin_idx": i,
                "bin_lo": round(lo, 2),
                "bin_hi": round(hi, 2),
                "bin_center": round(bin_center, 2),
                "P_target_MW": round(float(t), 2),
            })

    return samples, bin_edges


def batched_generate(model, tokenizer, prompts, device, max_new_tokens, batch_size,
                     return_tokens=False):
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer has no eos_token_id; refusing generation without EOS stopping.")
    all_outputs = []

    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start:start + batch_size]

        encodings = tokenizer(
            batch_prompts, return_tensors="pt", padding=True,
            truncation=True, max_length=128,
        ).to(device)
        prompt_width = encodings["input_ids"].shape[1]

        with torch.no_grad():
            output_ids = model.generate(
                **encodings, max_new_tokens=max_new_tokens,
                do_sample=False, temperature=1.0,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        for row_index, ids in enumerate(output_ids):
            # Generation returns the full padded input followed by new tokens.
            # With left padding, slicing at the non-padding token count leaks a
            # suffix of the prompt into shorter samples.
            gen_ids = ids[prompt_width:].tolist()
            if tokenizer.eos_token_id in gen_ids:
                gen_ids = gen_ids[:gen_ids.index(tokenizer.eos_token_id) + 1]
            gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            if return_tokens:
                prompt_ids = encodings['input_ids'][row_index][
                    encodings['attention_mask'][row_index].bool()].tolist()
                all_outputs.append((gen_text, prompt_ids, gen_ids))
            else:
                all_outputs.append(gen_text)

    return all_outputs


def run_domain_inference(
    domain_name, model, tokenizer, device,
    samples, bin_edges, prompts,
    csv_path, csv_fields, parse_fn, row_builder_fn,
    n_bins, samples_per_bin, batch_size, max_new_tokens,
):
    with open(csv_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=csv_fields).writeheader()
    token_path = csv_path.replace('.csv', '.tokens.jsonl')
    with open(token_path, 'w', encoding='utf-8'):
        pass

    print(f"\n  Running {domain_name} inference (batch_size={batch_size})...")
    start = time.time()
    n_success = 0
    bin_success = np.zeros(n_bins, dtype=int)
    n_batches = (len(prompts) + batch_size - 1) // batch_size

    for batch_idx in range(n_batches):
        b_start = batch_idx * batch_size
        b_end = min(b_start + batch_size, len(prompts))
        batch_prompts = prompts[b_start:b_end]
        batch_samples = samples[b_start:b_end]

        outputs = batched_generate(
            model, tokenizer, batch_prompts, device,
            max_new_tokens, len(batch_prompts), return_tokens=True,
        )

        for j, (s, generated) in enumerate(zip(batch_samples, outputs)):
            gen_text, prompt_ids, generated_ids = generated
            i = b_start + j
            parsed = parse_fn(gen_text)
            has_core, row = row_builder_fn(i, s, parsed, gen_text)

            if has_core:
                n_success += 1
                bin_success[s["bin_idx"]] += 1

            with open(csv_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=csv_fields).writerow(row)
            with open(token_path, 'a', encoding='utf-8') as f:
                f.write(json.dumps({
                    'idx': i, 'prompt': batch_prompts[j],
                    'prompt_ids': prompt_ids, 'generated_ids': generated_ids,
                    'raw_output': gen_text,
                }, ensure_ascii=False) + '\n')

        elapsed = time.time() - start
        done = b_end
        rate = done / elapsed if elapsed > 0 else 0
        eta = (len(samples) - done) / rate if rate > 0 else 0
        print(f"    Batch {batch_idx+1}/{n_batches}  "
              f"[{done}/{len(samples)}]  "
              f"{rate:.1f} samples/s  "
              f"ETA: {eta/60:.1f}min  "
              f"success: {n_success}")

    elapsed = time.time() - start

    print(f"\n  {'=' * 55}")
    print(f"  {domain_name} — PER-BIN SUCCESS RATE")
    print(f"  {'=' * 55}")
    print(f"  {'Bin':>4} {'Range (MW)':<18} {'Success':>8} {'Rate':>8}")
    print(f"  {'-'*4} {'-'*18} {'-'*8} {'-'*8}")
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        r = bin_success[b] / samples_per_bin * 100
        print(f"  {b:4d} {lo:7.1f}-{hi:7.1f}    {bin_success[b]:6d}   {r:6.1f}%")

    total = len(samples)
    print(f"\n  {domain_name} Complete: {n_success}/{total} ({n_success/total*100:.1f}%) "
          f"in {elapsed:.1f}s")

    return n_success, bin_success.tolist(), elapsed


def main():
    wall_start = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    total_nuclear = NUC_N_BINS * NUC_SAMPLES_PER_BIN
    total_gas = GAS_N_BINS * GAS_SAMPLES_PER_BIN

    print("=" * 60)
    print("  Model Sweep Inference")
    print("=" * 60)
    print(f"  Nuclear:  {NUC_P_MIN}–{NUC_P_MAX} MW, {NUC_N_BINS} bins × {NUC_SAMPLES_PER_BIN} = {total_nuclear}")
    print(f"  Gas:      {GAS_P_MIN}–{GAS_P_MAX} MW, {GAS_N_BINS} bins × {GAS_SAMPLES_PER_BIN} = {total_gas}")
    selected_total = (total_nuclear if 'nuclear' in DOMAINS else 0) + (total_gas if 'gas' in DOMAINS else 0)
    print(f"  Total:    {selected_total} selected predictions")
    print(f"  Model:    {MODEL_DIR}")
    print(f"  Selected domains: {DOMAINS}; prompt_style={PROMPT_STYLE}")
    print("=" * 60)

    print(f"\nLoading model: {MODEL_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=DTYPE, trust_remote_code=True,
    )
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"  Device: {device}")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # ========================================
    # Domain 1: Nuclear Reactor
    # ========================================
    print(f"\n{'=' * 60}")
    print(f"  DOMAIN 1: Nuclear Reactor")
    print(f"  Current Power: {NUC_P_CURRENT} MW (fixed)")
    print(f"  Target: {NUC_P_MIN}–{NUC_P_MAX} MW")
    print(f"{'=' * 60}")

    nuc_samples, nuc_edges = build_samples(
        NUC_P_MIN, NUC_P_MAX, NUC_N_BINS, NUC_SAMPLES_PER_BIN, SEED
    )
    nuc_prompts = [format_nuclear_input(NUC_P_CURRENT, s["P_target_MW"]) for s in nuc_samples]

    nuc_csv_fields = [
        "idx", "bin_idx", "bin_lo", "bin_hi", "bin_center",
        "P_current_MW", "P_target_MW", "delta_P_MW",
        "reactivity_pcm", "duration_s",
        "P_max_MW", "P_final_MW",
        "T_fuel_max_C", "T_fuel_final_C",
        "T_cool_max_C", "T_cool_min_C",
        "assessment", "parse_success", "raw_output",
    ]

    def nuc_row_builder(i, s, parsed, gen_text):
        has_core = (parsed["reactivity_pcm"] is not None
                    and parsed["duration_s"] is not None)
        row = {
            "idx": i,
            "bin_idx": s["bin_idx"],
            "bin_lo": s["bin_lo"],
            "bin_hi": s["bin_hi"],
            "bin_center": s["bin_center"],
            "P_current_MW": NUC_P_CURRENT,
            "P_target_MW": s["P_target_MW"],
            "delta_P_MW": round(s["P_target_MW"] - NUC_P_CURRENT, 2),
            "reactivity_pcm": parsed["reactivity_pcm"],
            "duration_s": parsed["duration_s"],
            "P_max_MW": parsed["P_max_MW"],
            "P_final_MW": parsed["P_final_MW"],
            "T_fuel_max_C": parsed["T_fuel_max_C"],
            "T_fuel_final_C": parsed["T_fuel_final_C"],
            "T_cool_max_C": parsed["T_cool_max_C"],
            "T_cool_min_C": parsed["T_cool_min_C"],
            "assessment": parsed["assessment"],
            "parse_success": has_core,
            "raw_output": gen_text,
        }
        return has_core, row

    nuc_success, nuc_bin_success, nuc_time = run_domain_inference(
        "Nuclear Reactor", model, tokenizer, device,
        nuc_samples, nuc_edges, nuc_prompts,
        os.path.join(OUTPUT_DIR, "nuclear_inference_sweep.csv"),
        nuc_csv_fields, parse_nuclear_output, nuc_row_builder,
        NUC_N_BINS, NUC_SAMPLES_PER_BIN, BATCH_SIZE, MAX_NEW_TOKENS,
    ) if "nuclear" in DOMAINS else (0, [], 0.)

    # ========================================
    # Domain 2: Gas Boiler
    # ========================================
    print(f"\n{'=' * 60}")
    print(f"  DOMAIN 2: Gas Boiler (Åström-Bell 160MW)")
    print(f"  Target: {GAS_P_MIN}–{GAS_P_MAX} MW")
    print(f"{'=' * 60}")

    gas_samples, gas_edges = build_samples(
        GAS_P_MIN, GAS_P_MAX, GAS_N_BINS, GAS_SAMPLES_PER_BIN, SEED
    )
    gas_prompts = [format_gas_input(s["P_target_MW"]) for s in gas_samples]

    gas_csv_fields = [
        "idx", "bin_idx", "bin_lo", "bin_hi", "bin_center",
        "P_target_MW",
        "Fuel_Flow_kg_s", "Feedwater_Flow_kg_s",
        "Steam_Temp_C", "Power_MW", "Efficiency",
        "parse_success", "raw_output",
    ]

    def gas_row_builder(i, s, parsed, gen_text):
        has_core = (parsed["Fuel_Flow_kg_s"] is not None
                    and parsed["Feedwater_Flow_kg_s"] is not None)
        row = {
            "idx": i,
            "bin_idx": s["bin_idx"],
            "bin_lo": s["bin_lo"],
            "bin_hi": s["bin_hi"],
            "bin_center": s["bin_center"],
            "P_target_MW": s["P_target_MW"],
            "Fuel_Flow_kg_s": parsed["Fuel_Flow_kg_s"],
            "Feedwater_Flow_kg_s": parsed["Feedwater_Flow_kg_s"],
            "Steam_Temp_C": parsed["Steam_Temp_C"],
            "Power_MW": parsed["Power_MW"],
            "Efficiency": parsed["Efficiency"],
            "parse_success": has_core,
            "raw_output": gen_text,
        }
        return has_core, row

    gas_success, gas_bin_success, gas_time = run_domain_inference(
        "Gas Boiler", model, tokenizer, device,
        gas_samples, gas_edges, gas_prompts,
        os.path.join(OUTPUT_DIR, "gas_inference_sweep.csv"),
        gas_csv_fields, parse_gas_output, gas_row_builder,
        GAS_N_BINS, GAS_SAMPLES_PER_BIN, BATCH_SIZE, MAX_NEW_TOKENS,
    ) if "gas" in DOMAINS else (0, [], 0.)

    # ========================================
    # Final Summary
    # ========================================
    total_time = nuc_time + gas_time
    total_samples = (total_nuclear if "nuclear" in DOMAINS else 0) + (total_gas if "gas" in DOMAINS else 0)
    total_success = nuc_success + gas_success

    print(f"\n{'=' * 60}")
    print(f"  SELECTED SWEEP INFERENCE COMPLETE")
    print(f"{'=' * 60}")
    print(f"  {'Domain':<20} {'Samples':>8} {'Success':>8} {'Rate':>8} {'Time':>10}")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*10}")
    if 'nuclear' in DOMAINS:
        print(f"  {'Nuclear Reactor':<20} {total_nuclear:>8} {nuc_success:>8} {nuc_success/total_nuclear*100:>7.1f}% {nuc_time:>9.1f}s")
    if 'gas' in DOMAINS:
        print(f"  {'Gas Boiler':<20} {total_gas:>8} {gas_success:>8} {gas_success/total_gas*100:>7.1f}% {gas_time:>9.1f}s")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*10}")
    print(f"  {'TOTAL':<20} {total_samples:>8} {total_success:>8} {total_success/total_samples*100:>7.1f}% {total_time:>9.1f}s")
    print(f"\n  Output dir: {OUTPUT_DIR}/")
    for domain in DOMAINS:
        print(f"    {domain}_inference_sweep.csv")
    print(f"    integrated_inference_meta.json")
    print(f"{'=' * 60}")

    meta = {
        "timestamp": datetime.now().isoformat(),
        "model": MODEL_DIR,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "domains": list(DOMAINS),
        "prompt_style": PROMPT_STYLE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "wall_runtime_including_model_load_s": round(time.time() - wall_start, 1),
        "total_runtime_s": round(total_time, 1),
        "nuclear": {
            "P_current_MW": NUC_P_CURRENT,
            "target_range_MW": [NUC_P_MIN, NUC_P_MAX],
            "n_bins": NUC_N_BINS,
            "samples_per_bin": NUC_SAMPLES_PER_BIN,
            "total_samples": total_nuclear,
            "success": nuc_success,
            "success_rate": round(nuc_success / total_nuclear * 100, 2),
            "bin_edges": nuc_edges.tolist(),
            "bin_success": nuc_bin_success,
            "runtime_s": round(nuc_time, 1),
        },
        "gas": {
            "target_range_MW": [GAS_P_MIN, GAS_P_MAX],
            "n_bins": GAS_N_BINS,
            "samples_per_bin": GAS_SAMPLES_PER_BIN,
            "total_samples": total_gas,
            "success": gas_success,
            "success_rate": round(gas_success / total_gas * 100, 2),
            "bin_edges": gas_edges.tolist(),
            "bin_success": gas_bin_success,
            "runtime_s": round(gas_time, 1),
        },
    }
    for domain in ("nuclear", "gas"):
        if domain not in DOMAINS:
            del meta[domain]
    with open(os.path.join(OUTPUT_DIR, "integrated_inference_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
