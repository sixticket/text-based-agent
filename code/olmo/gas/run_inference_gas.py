"""
run_inference.py — Gas Boiler (Åström-Bell 160MW)
Run SFT model inference across target electrical power range — BATCHED.

Sweep: Target power from 60 to 225 MW, 25 bins × 50 random samples = 1,250
Input: Target electrical power
Output: Fuel flow, feedwater flow (+ reasoning)
"""

import os
import json
import csv
import re
import time
import torch
import numpy as np
from datetime import datetime
from transformers import AutoModelForCausalLM, AutoTokenizer

# ——— Config ———
WORK_ROOT = os.environ.get("TBA_WORK_ROOT", "/work/hdd/bhqp/yplee/last_experiment")
MODEL_DIR = f"{WORK_ROOT}/trained_model/gas/sft/final"
OUTPUT_DIR = "./results"

# Target power sweep (skip <60 MW — simulation error region)
P_TARGET_MIN = 60.0   # MW
P_TARGET_MAX = 225.0  # MW
N_BINS = 25
SAMPLES_PER_BIN = 50  # 25 × 50 = 1,250 total

BATCH_SIZE = 64
MAX_NEW_TOKENS = 512
DTYPE = torch.bfloat16
SEED = 42


def format_input(p_target):
    return f"Target Electrical Power: {p_target:.2f} MW\n\n"


def parse_output(text):
    """Extract boiler parameters from model output."""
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
        result[key] = float(match.group(1)) if match else None

    return result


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


def batched_generate(model, tokenizer, prompts, device, max_new_tokens, batch_size):
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer has no eos_token_id; refusing generation without EOS stopping.")
    all_outputs = []

    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start:start + batch_size]

        encodings = tokenizer(
            batch_prompts, return_tensors="pt", padding=True,
            truncation=True, max_length=128,
        ).to(device)

        with torch.no_grad():
            output_ids = model.generate(
                **encodings, max_new_tokens=max_new_tokens,
                do_sample=False, temperature=1.0,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        for j, ids in enumerate(output_ids):
            input_len = encodings["attention_mask"][j].sum().item()
            gen_ids = ids[input_len:]
            gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            all_outputs.append(gen_text)

    return all_outputs


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  Gas Boiler — SFT Model Inference")
    print(f"  Target range:  {P_TARGET_MIN} → {P_TARGET_MAX} MW")
    print(f"  Bins: {N_BINS}, Samples/bin: {SAMPLES_PER_BIN}")
    print(f"  Total: {N_BINS * SAMPLES_PER_BIN} predictions")
    print(f"  Batch size: {BATCH_SIZE}")
    print("=" * 60)

    # ——— Load model ———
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

    # ——— Build samples ———
    samples, bin_edges = build_samples(
        P_TARGET_MIN, P_TARGET_MAX, N_BINS, SAMPLES_PER_BIN, SEED
    )
    print(f"\n  Bin width: {bin_edges[1]-bin_edges[0]:.2f} MW")
    print(f"  Total samples: {len(samples)}")

    prompts = [format_input(s["P_target_MW"]) for s in samples]

    # ——— Inference ———
    csv_path = os.path.join(OUTPUT_DIR, "inference_sweep.csv")
    csv_fields = [
        "idx", "bin_idx", "bin_lo", "bin_hi", "bin_center",
        "P_target_MW",
        "Fuel_Flow_kg_s", "Feedwater_Flow_kg_s",
        "Steam_Temp_C", "Power_MW", "Efficiency",
        "parse_success", "raw_output",
    ]

    with open(csv_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=csv_fields).writeheader()

    print(f"\nRunning batched inference...")
    start = time.time()
    n_success = 0
    bin_success = np.zeros(N_BINS, dtype=int)
    n_batches = (len(prompts) + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_idx in range(n_batches):
        b_start = batch_idx * BATCH_SIZE
        b_end = min(b_start + BATCH_SIZE, len(prompts))
        batch_prompts = prompts[b_start:b_end]
        batch_samples = samples[b_start:b_end]

        outputs = batched_generate(
            model, tokenizer, batch_prompts, device,
            MAX_NEW_TOKENS, len(batch_prompts),
        )

        for j, (s, gen_text) in enumerate(zip(batch_samples, outputs)):
            i = b_start + j
            parsed = parse_output(gen_text)

            # Core check: fuel flow and feedwater flow must be parsed
            has_core = (parsed["Fuel_Flow_kg_s"] is not None
                        and parsed["Feedwater_Flow_kg_s"] is not None)
            if has_core:
                n_success += 1
                bin_success[s["bin_idx"]] += 1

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
                "raw_output": gen_text.replace("\n", "\\n")[:2000],
            }

            with open(csv_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=csv_fields).writerow(row)

        elapsed = time.time() - start
        done = b_end
        rate = done / elapsed if elapsed > 0 else 0
        eta = (len(samples) - done) / rate if rate > 0 else 0
        print(f"  Batch {batch_idx+1}/{n_batches}  "
              f"[{done}/{len(samples)}]  "
              f"{rate:.1f} samples/s  "
              f"ETA: {eta/60:.1f}min  "
              f"success: {n_success}")

    elapsed = time.time() - start

    # ——— Per-bin summary ———
    print(f"\n{'=' * 60}")
    print(f"  PER-BIN SUCCESS RATE")
    print(f"{'=' * 60}")
    print(f"  {'Bin':>4} {'Range (MW)':<18} {'Success':>8} {'Rate':>8}")
    print(f"  {'-'*4} {'-'*18} {'-'*8} {'-'*8}")
    for b in range(N_BINS):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        rate = bin_success[b] / SAMPLES_PER_BIN * 100
        print(f"  {b:4d} {lo:7.1f}-{hi:7.1f}    {bin_success[b]:6d}   {rate:6.1f}%")

    print(f"\n{'=' * 60}")
    print(f"  Gas Boiler Inference Complete!")
    print(f"  Total: {len(samples)} predictions")
    print(f"  Parse success: {n_success}/{len(samples)} ({n_success/len(samples)*100:.1f}%)")
    print(f"  Runtime: {elapsed:.1f}s ({elapsed/len(samples):.3f}s/sample)")
    print(f"  Output: {csv_path}")
    print(f"{'=' * 60}")

    # ——— Save metadata ———
    meta = {
        "timestamp": datetime.now().isoformat(),
        "model": MODEL_DIR,
        "domain": "gas_boiler",
        "target_range_MW": [P_TARGET_MIN, P_TARGET_MAX],
        "n_bins": N_BINS,
        "samples_per_bin": SAMPLES_PER_BIN,
        "total_samples": len(samples),
        "batch_size": BATCH_SIZE,
        "bin_edges": bin_edges.tolist(),
        "bin_success": bin_success.tolist(),
        "overall_success": n_success,
        "runtime_s": round(elapsed, 1),
        "seed": SEED,
    }
    with open(os.path.join(OUTPUT_DIR, "inference_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
