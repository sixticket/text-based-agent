"""
prepare_cpt_data.py
Prepare data for Continual Pre-Training (CPT) on OLMo-3-1025-7B.

Framing: INVERSE PROBLEM
  Known: Current Power, Target Power
  Unknown (model derives): Reactivity, Duration, T trajectories, Safety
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
RAW_DATA = f"{REPO_ROOT}/data/nuscale_reasoning_augmented.json"
OUTPUT_DIR = f"{DATA_ROOT}/cpt_dataset"
TEST_SIZE = 0.2  # 80:20 split
N_BINS = 10      # stratification bins for target power
SEED = 42


def format_cpt_text(sample: dict) -> str:
    """
    Only power_initial and power_final as input context.
    Everything else is the derived analysis — matching SFT output structure.
    """
    inp = sample["input"]

    text = (
        f"Current Power: {inp['power_initial_MW']:.1f} MW\n"
        f"Target Power: {inp['power_final_MW']:.2f} MW\n\n"
        f"{sample['output']}\n"
    )
    return text


def main():
    # ——— Load ———
    print(f"Loading {RAW_DATA}...")
    with open(RAW_DATA, "r") as f:
        raw_data = json.load(f)

    # ——— Format ———
    formatted = []
    power_finals = []
    reactivities = []
    durations = []
    for sample in raw_data:
        text = format_cpt_text(sample)
        formatted.append({"id": sample["id"], "text": text})
        power_finals.append(sample["input"]["power_final_MW"])
        reactivities.append(sample["input"]["reactivity_pcm"])
        durations.append(sample["input"]["duration_s"])

    power_finals = np.array(power_finals)
    reactivities = np.array(reactivities)
    durations = np.array(durations)

    # ——— Dataset Overview ———
    print()
    print("=" * 70)
    print("  DATASET OVERVIEW")
    print("=" * 70)
    print(f"  Total samples:       {len(raw_data)}")
    print(f"  Split ratio:         {int((1-TEST_SIZE)*100)}% train / {int(TEST_SIZE*100)}% validation")
    print(f"  Stratification:      {N_BINS} bins on Target Power (power_final_MW)")
    print(f"  Random seed:         {SEED}")
    print()
    print(f"  {'Variable':<25} {'Min':>10} {'Max':>10} {'Mean':>10} {'Std':>10}")
    print(f"  {'-'*25} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    print(f"  {'Target Power (MW)':<25} {power_finals.min():>10.2f} {power_finals.max():>10.2f} {power_finals.mean():>10.2f} {power_finals.std():>10.2f}")
    print(f"  {'Reactivity (pcm)':<25} {reactivities.min():>10.2f} {reactivities.max():>10.2f} {reactivities.mean():>10.2f} {reactivities.std():>10.2f}")
    print(f"  {'Duration (s)':<25} {durations.min():>10.2f} {durations.max():>10.2f} {durations.mean():>10.2f} {durations.std():>10.2f}")

    # ——— Bin & Stratify ———
    bins = np.linspace(power_finals.min(), power_finals.max(), N_BINS + 1)
    bin_labels = np.digitize(power_finals, bins[:-1]) - 1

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
    train_powers = power_finals[train_idx]
    val_powers = power_finals[val_idx]

    print()
    print("=" * 70)
    print("  DISTRIBUTION VERIFICATION")
    print("=" * 70)
    print(f"  {'Metric':<30} {'Train':>12} {'Val':>12}")
    print(f"  {'-'*30} {'-'*12} {'-'*12}")
    print(f"  {'Count':<30} {len(train_idx):>12} {len(val_idx):>12}")
    print(f"  {'Power mean (MW)':<30} {train_powers.mean():>12.2f} {val_powers.mean():>12.2f}")
    print(f"  {'Power std (MW)':<30} {train_powers.std():>12.2f} {val_powers.std():>12.2f}")
    print(f"  {'Power min (MW)':<30} {train_powers.min():>12.2f} {val_powers.min():>12.2f}")
    print(f"  {'Power max (MW)':<30} {train_powers.max():>12.2f} {val_powers.max():>12.2f}")
    print(f"  {'Reactivity mean (pcm)':<30} {reactivities[train_idx].mean():>12.2f} {reactivities[val_idx].mean():>12.2f}")
    print(f"  {'Duration mean (s)':<30} {durations[train_idx].mean():>12.2f} {durations[val_idx].mean():>12.2f}")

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
