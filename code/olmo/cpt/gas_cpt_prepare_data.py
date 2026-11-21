"""
prepare_cpt_data.py — Gas Boiler (Åström-Bell 160MW)
Prepare data for Continual Pre-Training (CPT) on OLMo-3-1025-7B.

Framing: INVERSE PROBLEM
  Known: Target Electrical Power (MW)
  Unknown (model derives): Fuel Flow, Feedwater Flow, Reasoning
"""

import json
import os
import numpy as np
from pathlib import Path
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split

# ——— Config ———
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_ROOT = os.path.join(os.environ.get("TBA_WORK_ROOT", "/work/hdd/bhqp/yplee/last_experiment"), "train_data")
RAW_DATA = f"{REPO_ROOT}/data/boiler_reasoning_augmented.json"
OUTPUT_DIR = f"{DATA_ROOT}/gas_cpt_dataset"
TEST_SIZE = 0.2
N_BINS = 10
SEED = 42


def format_cpt_text(sample: dict) -> str:
    """
    Only target electrical power as input context.
    Everything else is the derived analysis.
    """
    text = (
        f"Target Electrical Power: {sample['Output_Electrical_Power_MW']:.2f} MW\n\n"
        f"{sample['reasoning']}\n"
    )
    return text


def main():
    # ——— Load ———
    print(f"Loading {RAW_DATA}...")
    with open(RAW_DATA, "r") as f:
        raw_data = json.load(f)

    # ——— Format ———
    formatted = []
    powers = []
    fuels = []
    waters = []
    steam_temps = []
    efficiencies = []
    for sample in raw_data:
        text = format_cpt_text(sample)
        formatted.append({"id": sample["idx"], "text": text})
        powers.append(sample["Output_Electrical_Power_MW"])
        fuels.append(sample["Input_Fuel_Flow_kg_s"])
        waters.append(sample["Input_Feedwater_Flow_kg_s"])
        steam_temps.append(sample["Output_Steam_Temp_C"])
        efficiencies.append(sample["Plant_Efficiency"])

    powers = np.array(powers)
    fuels = np.array(fuels)
    waters = np.array(waters)
    steam_temps = np.array(steam_temps)
    efficiencies = np.array(efficiencies)

    # ——— Dataset Overview ———
    print()
    print("=" * 70)
    print("  GAS BOILER (Åström-Bell 160MW) — DATASET OVERVIEW")
    print("=" * 70)
    print(f"  Total samples:       {len(raw_data)}")
    print(f"  Split ratio:         {int((1-TEST_SIZE)*100)}% train / {int(TEST_SIZE*100)}% validation")
    print(f"  Stratification:      {N_BINS} bins on Target Power (MW)")
    print(f"  Random seed:         {SEED}")
    print()
    print(f"  {'Variable':<25} {'Min':>10} {'Max':>10} {'Mean':>10} {'Std':>10}")
    print(f"  {'-'*25} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    print(f"  {'Power (MW)':<25} {powers.min():>10.2f} {powers.max():>10.2f} {powers.mean():>10.2f} {powers.std():>10.2f}")
    print(f"  {'Fuel Flow (kg/s)':<25} {fuels.min():>10.3f} {fuels.max():>10.3f} {fuels.mean():>10.3f} {fuels.std():>10.3f}")
    print(f"  {'Feedwater Flow (kg/s)':<25} {waters.min():>10.3f} {waters.max():>10.3f} {waters.mean():>10.3f} {waters.std():>10.3f}")
    print(f"  {'Steam Temp (°C)':<25} {steam_temps.min():>10.2f} {steam_temps.max():>10.2f} {steam_temps.mean():>10.2f} {steam_temps.std():>10.2f}")
    print(f"  {'Efficiency':<25} {efficiencies.min():>10.4f} {efficiencies.max():>10.4f} {efficiencies.mean():>10.4f} {efficiencies.std():>10.4f}")

    # ——— Bin & Stratify ———
    bins = np.linspace(powers.min(), powers.max(), N_BINS + 1)
    bin_labels = np.digitize(powers, bins[:-1]) - 1

    unique_bins, counts = np.unique(bin_labels, return_counts=True)
    for b_val, count in zip(unique_bins, counts):
        if count < 2:
            bin_labels[bin_labels == b_val] = 0

    train_idx, val_idx = train_test_split(
        np.arange(len(formatted)),
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=bin_labels,
    )

    train_labels = bin_labels[train_idx]
    val_labels = bin_labels[val_idx]

    # ——— Stratification Detail ———
    print()
    print("=" * 70)
    print("  STRATIFIED SPLIT — BIN DETAIL")
    print("=" * 70)
    print(f"  {'Bin':<5} {'Range (MW)':<20} {'Total':>7} {'Train':>7} {'Val':>7} {'Train%':>8} {'Val%':>8}")
    print(f"  {'-'*5} {'-'*20} {'-'*7} {'-'*7} {'-'*7} {'-'*8} {'-'*8}")

    for i in range(N_BINS):
        lo, hi = bins[i], bins[i + 1]
        total = int(np.sum(bin_labels == i))
        train_count = int(np.sum(train_labels == i))
        val_count = int(np.sum(val_labels == i))
        train_pct = train_count / total * 100 if total > 0 else 0
        val_pct = val_count / total * 100 if total > 0 else 0
        print(f"  {i:<5} {f'{lo:.1f} - {hi:.1f}':<20} {total:>7} {train_count:>7} {val_count:>7} {train_pct:>7.1f}% {val_pct:>7.1f}%")

    total_all = len(formatted)
    total_train = len(train_idx)
    total_val = len(val_idx)
    print(f"  {'-'*5} {'-'*20} {'-'*7} {'-'*7} {'-'*7} {'-'*8} {'-'*8}")
    print(f"  {'TOTAL':<5} {'':<20} {total_all:>7} {total_train:>7} {total_val:>7} {total_train/total_all*100:>7.1f}% {total_val/total_all*100:>7.1f}%")

    # ——— Distribution Verification ———
    train_pw = powers[train_idx]
    val_pw = powers[val_idx]

    print()
    print("=" * 70)
    print("  DISTRIBUTION VERIFICATION")
    print("=" * 70)
    print(f"  {'Metric':<30} {'Train':>12} {'Val':>12}")
    print(f"  {'-'*30} {'-'*12} {'-'*12}")
    print(f"  {'Count':<30} {len(train_idx):>12} {len(val_idx):>12}")
    print(f"  {'Power mean (MW)':<30} {train_pw.mean():>12.2f} {val_pw.mean():>12.2f}")
    print(f"  {'Power std (MW)':<30} {train_pw.std():>12.2f} {val_pw.std():>12.2f}")
    print(f"  {'Power min (MW)':<30} {train_pw.min():>12.2f} {val_pw.min():>12.2f}")
    print(f"  {'Power max (MW)':<30} {train_pw.max():>12.2f} {val_pw.max():>12.2f}")
    print(f"  {'Fuel mean (kg/s)':<30} {fuels[train_idx].mean():>12.3f} {fuels[val_idx].mean():>12.3f}")
    print(f"  {'Water mean (kg/s)':<30} {waters[train_idx].mean():>12.3f} {waters[val_idx].mean():>12.3f}")

    # ——— Token Statistics ———
    train_lengths = [len(formatted[i]["text"]) // 4 for i in train_idx]
    val_lengths = [len(formatted[i]["text"]) // 4 for i in val_idx]

    print()
    print("=" * 70)
    print("  TOKEN STATISTICS (estimated, 1 token ≈ 4 chars)")
    print("=" * 70)
    print(f"  {'Metric':<30} {'Train':>12} {'Val':>12}")
    print(f"  {'-'*30} {'-'*12} {'-'*12}")
    print(f"  {'Total tokens':<30} {sum(train_lengths):>12,} {sum(val_lengths):>12,}")
    print(f"  {'Avg tokens/sample':<30} {sum(train_lengths)//len(train_lengths):>12,} {sum(val_lengths)//len(val_lengths):>12,}")
    print(f"  {'Min tokens/sample':<30} {min(train_lengths):>12,} {min(val_lengths):>12,}")
    print(f"  {'Max tokens/sample':<30} {max(train_lengths):>12,} {max(val_lengths):>12,}")

    # ——— Save ———
    train_data = [formatted[i] for i in train_idx]
    val_data = [formatted[i] for i in val_idx]

    dataset = DatasetDict({
        "train": Dataset.from_list(train_data),
        "validation": Dataset.from_list(val_data),
    })

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(OUTPUT_DIR)

    print()
    print("=" * 70)
    print(f"  SAVED: {OUTPUT_DIR}/")
    print(f"    train/      ({len(train_data)} samples)")
    print(f"    validation/ ({len(val_data)} samples)")
    print("=" * 70)

    # ——— Example ———
    print()
    print("=" * 70)
    print("  EXAMPLE (first sample):")
    print("=" * 70)
    print(formatted[0]["text"])


if __name__ == "__main__":
    main()
