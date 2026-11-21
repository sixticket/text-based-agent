#!/usr/bin/env python3
"""Export the fixed Hydro SFT split as portable JSONL for joint training."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from datasets import load_from_disk


def main() -> None:
    work_root = Path(
        os.environ.get(
            "HYDRO_WORK_ROOT",
            "/work/hdd/bhqp/yplee/hydro_testbed/training_outputs_state",
        )
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=work_root / "train_data" / "hydro_sft_dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=work_root / "train_data" / "hydro_integrated_jsonl",
    )
    args = parser.parse_args()

    dataset = load_from_disk(args.dataset)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        path = args.output_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for item in dataset[split]:
                record = {
                    "id": item["id"],
                    "domain": item["domain"],
                    "input_text": item["input_text"],
                    "output_text": item["output_text"],
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Wrote {len(dataset[split])} records: {path}")


if __name__ == "__main__":
    main()
