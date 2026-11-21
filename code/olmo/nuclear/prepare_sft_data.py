"""
prepare_sft_data.py
Prepare SFT dataset from existing CPT dataset.

Reads cpt_dataset (already stratified split), splits each "text" field
into "input_text" (masked) and "output_text" (loss computed).

Same train/val split as CPT — no data leakage.
"""

import os
from pathlib import Path
from datasets import load_from_disk, Dataset, DatasetDict

# ——— Config ———
DATA_ROOT = os.path.join(os.environ.get("TBA_WORK_ROOT", "/work/hdd/bhqp/yplee/last_experiment"), "train_data")
CPT_DIR = f"{DATA_ROOT}/cpt_dataset"
OUTPUT_DIR = f"{DATA_ROOT}/sft_dataset"

# The input portion ends after "Target Power: xxx MW\n\n"
# Everything after that is the output.
SPLIT_MARKER = "\n\n"  # double newline after Target Power line


def split_text(text: str) -> dict:
    """
    Split CPT text into input (Current/Target Power) and output (rest).
    Format: "Current Power: ...\nTarget Power: ...\n\n[Reasoning]..."
    """
    idx = text.index(SPLIT_MARKER) + len(SPLIT_MARKER)
    return {
        "input_text": text[:idx],
        "output_text": text[idx:],
    }


def process_split(dataset):
    records = []
    for item in dataset:
        parts = split_text(item["text"])
        parts["id"] = item["id"]
        records.append(parts)
    return Dataset.from_list(records)


def main():
    print(f"Loading CPT dataset: {CPT_DIR}")
    cpt = load_from_disk(CPT_DIR)
    print(f"  Train: {len(cpt['train'])}, Val: {len(cpt['validation'])}")

    print("\nSplitting text → input_text + output_text...")
    sft = DatasetDict({
        "train": process_split(cpt["train"]),
        "validation": process_split(cpt["validation"]),
    })

    # ——— Verify ———
    ex = sft["train"][0]
    print(f"\n{'=' * 60}")
    print("  EXAMPLE:")
    print(f"{'=' * 60}")
    print(f"[INPUT — masked, no loss]")
    print(ex["input_text"])
    print(f"[OUTPUT — loss computed]")
    print(ex["output_text"][:300] + "...")
    print(f"{'=' * 60}")

    # ——— Save ———
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    sft.save_to_disk(OUTPUT_DIR)

    print(f"\n  SAVED: {OUTPUT_DIR}/")
    print(f"    train/      ({len(sft['train'])} samples)")
    print(f"    validation/ ({len(sft['validation'])} samples)")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
