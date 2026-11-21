#!/usr/bin/env python3
"""Build CPT data from the fixed 10,000-record split manifest."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from datasets import Dataset, DatasetDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hydro_common import (  # noqa: E402
    ContractError,
    DEFAULT_AUGMENTED,
    DEFAULT_SPLIT_MANIFEST,
    DOMAIN_TAG,
    EXPECTED_RECORDS,
    EXPECTED_TRAIN_RECORDS,
    EXPECTED_VALIDATION_RECORDS,
    FORMULATION,
    STATE_KEYS,
    format_input,
    load_augmented,
    sha256_file,
)


def work_root() -> Path:
    return Path(
        os.environ.get(
            "HYDRO_WORK_ROOT",
            "/work/hdd/bhqp/yplee/hydro_testbed/training_outputs_state",
        )
    )


def format_text(sample: dict) -> str:
    """CPT text == SFT input + SFT output, byte for byte (three_domain asserts this)."""
    return format_input(
        float(sample["Output_Electrical_Power_mW"]),
        {key: float(sample[key]) for key in STATE_KEYS},
    ) + f"{str(sample['reasoning']).strip()}\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_AUGMENTED)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST)
    parser.add_argument("--output", type=Path, default=work_root() / "train_data" / "hydro_cpt_dataset")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"output exists; pass --overwrite: {args.output}")

    rows = load_augmented(args.input)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("source_sha256") != sha256_file(ROOT / "data" / "hydro_measurements_10000.csv"):
        raise ContractError("split manifest does not match the packaged measurement dataset")
    if len(rows) != EXPECTED_RECORDS:
        raise ContractError(f"expected 10000 augmented rows, found {len(rows)}")
    by_id = {int(row["idx"]): row for row in rows}
    if len(by_id) != EXPECTED_RECORDS or set(by_id) != set(range(EXPECTED_RECORDS)):
        raise ContractError("augmented IDs must be unique and exactly 0..9999")
    train_ids = [int(value) for value in manifest["train_ids"]]
    validation_ids = [int(value) for value in manifest["validation_ids"]]
    if len(train_ids) != EXPECTED_TRAIN_RECORDS or len(validation_ids) != EXPECTED_VALIDATION_RECORDS:
        raise ContractError("manifest is not the fixed 8000/2000 split")
    if set(train_ids) & set(validation_ids) or set(train_ids + validation_ids) != set(by_id):
        raise ContractError("manifest IDs overlap or do not cover the full dataset")

    def convert(ids: list[int]) -> list[dict]:
        result = []
        for idx in ids:
            row = by_id[idx]
            if row.get("domain_tag") != DOMAIN_TAG:
                raise ContractError(f"wrong domain tag at idx={idx}")
            if row.get("formulation") != FORMULATION:
                raise ContractError(
                    f"idx={idx}: augmented record is not {FORMULATION}; re-run distillation"
                )
            result.append(
                {
                    "id": idx,
                    "domain": "micro_hydro_generator",
                    "source_run_id": row["run_id"],
                    "target_power_mW": float(row["Output_Electrical_Power_mW"]),
                    "target_pwm_percent": float(row["Input_Pump_PWM_percent"]),
                    **{key: float(row[key]) for key in STATE_KEYS},
                    "state_source": str(row["state_source"]),
                    "text": format_text(row),
                }
            )
        return result

    if args.output.exists():
        shutil.rmtree(args.output)
    dataset = DatasetDict(
        {
            "train": Dataset.from_list(convert(train_ids)),
            "validation": Dataset.from_list(convert(validation_ids)),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(args.output)
    print(f"SAVED CPT DATASET: {args.output}")
    print("TRAIN=8000 VALIDATION=2000 GROUP_OVERLAP=0")
    print(f"DOMAIN TAG: {DOMAIN_TAG}; FORMULATION: {FORMULATION}")


if __name__ == "__main__":
    main()
