#!/usr/bin/env python3
"""Prepare masked-input SFT data from the exact 8,000/2,000 CPT split."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from datasets import Dataset, DatasetDict, load_from_disk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hydro_common import INPUT_PREFIX, STATE_FIELDS, STATE_KEYS  # noqa: E402


def work_root() -> Path:
    return Path(
        os.environ.get(
            "HYDRO_WORK_ROOT",
            "/work/hdd/bhqp/yplee/hydro_testbed/training_outputs_state",
        )
    )


def convert(dataset) -> Dataset:
    records = []
    for item in dataset:
        marker = "\n\n"
        if marker not in item["text"]:
            raise ValueError(f"sample id={item['id']} has no input/output delimiter")
        offset = item["text"].index(marker) + len(marker)
        output_text = item["text"][offset:]
        input_text = item["text"][:offset]
        if "Pump PWM:" not in output_text:
            raise ValueError(f"sample id={item['id']} has no supervised PWM field")
        for label in [field[1] for field in STATE_FIELDS] + [INPUT_PREFIX]:
            if f"{label}:" not in input_text:
                raise ValueError(f"sample id={item['id']} input lacks '{label}'")
        records.append(
            {
                "id": item["id"],
                "domain": item["domain"],
                "source_run_id": item["source_run_id"],
                "target_power_mW": item["target_power_mW"],
                "target_pwm_percent": item["target_pwm_percent"],
                **{key: item[key] for key in STATE_KEYS},
                "state_source": item["state_source"],
                "input_text": input_text,
                "output_text": output_text,
            }
        )
    return Dataset.from_list(records)


def main() -> None:
    root = work_root() / "train_data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpt", type=Path, default=root / "hydro_cpt_dataset")
    parser.add_argument("--output", type=Path, default=root / "hydro_sft_dataset")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"output exists; pass --overwrite: {args.output}")
    cpt = load_from_disk(args.cpt)
    if len(cpt["train"]) != 8_000 or len(cpt["validation"]) != 2_000:
        raise ValueError("CPT split must be exactly 8000/2000")
    if args.output.exists():
        shutil.rmtree(args.output)
    sft = DatasetDict(
        {"train": convert(cpt["train"]), "validation": convert(cpt["validation"])}
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sft.save_to_disk(args.output)
    print(f"SAVED SFT DATASET: {args.output}")
    print("TRAIN=8000 VALIDATION=2000; INPUT MASK PRESERVED; STATE-CONDITIONED INPUT")


if __name__ == "__main__":
    main()
