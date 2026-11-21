#!/usr/bin/env python3
"""Validate the self-contained 10,000-record DeltaAI measurement copy."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hydro_common import (  # noqa: E402
    ADDITIONAL_RUN_ID,
    APPROVED_RUN_COUNTS,
    BASE_RUN_ID,
    ContractError,
    DEFAULT_MEASUREMENTS,
    DEFAULT_MEASUREMENTS_META,
    EXPECTED_RECORDS,
    load_csv,
    sha256_file,
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_MEASUREMENTS)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_MEASUREMENTS_META)
    args = parser.parse_args()

    rows = load_csv(args.input)
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    require(len(rows) == EXPECTED_RECORDS, f"expected 10000 rows, found {len(rows)}")
    require([int(row["idx"]) for row in rows] == list(range(EXPECTED_RECORDS)), "idx must be 0..9999")
    run_counts = Counter(row["run_id"] for row in rows)
    require(dict(run_counts) == APPROVED_RUN_COUNTS, f"wrong source counts: {dict(run_counts)}")

    identities: set[tuple[str, int]] = set()
    numeric_fields = (
        "Input_Pump_PWM_percent",
        "Input_Previous_Pump_PWM_percent",
        "Output_Electrical_Power_mW",
        "Output_Flow_LPM",
        "Output_Pressure_PSI",
        "Output_Turbine_Voltage_V",
        "Output_Generator_Current_mA",
        "Output_Electrical_Power_Std_mW",
    )
    for idx, row in enumerate(rows):
        expected_run = BASE_RUN_ID if idx < 6_000 else ADDITIONAL_RUN_ID
        expected_operation = idx if idx < 6_000 else idx - 6_000
        require(row["run_id"] == expected_run, f"wrong run_id at idx={idx}")
        require(int(row["operation_id"]) == expected_operation, f"wrong operation_id at idx={idx}")
        identity = (row["run_id"], int(row["operation_id"]))
        require(identity not in identities, f"duplicate source identity at idx={idx}")
        identities.add(identity)
        require(int(row["Steady_Sample_Count"]) > 0, f"no steady samples at idx={idx}")
        for field in numeric_fields:
            value = float(row[field])
            require(math.isfinite(value), f"non-finite {field} at idx={idx}")
        require(0.0 <= float(row["Input_Pump_PWM_percent"]) <= 100.0, f"PWM outside 0..100 at idx={idx}")

    output_hash = sha256_file(args.input)
    require(metadata.get("records") == EXPECTED_RECORDS, "metadata count mismatch")
    require(metadata.get("leak_records") == 0, "metadata contains leak records")
    require(metadata.get("output_sha256") == output_hash, "dataset SHA-256 mismatch")
    require(metadata.get("base_dataset_unchanged") is True, "base preservation flag missing")

    # The first 6,001 physical lines are the CSV header plus the immutable base
    # 6,000 rows. Hash them without requiring the original file on DeltaAI.
    with args.input.open("rb") as handle:
        prefix = b"".join(handle.readlines()[:6_001])
    prefix_hash = hashlib.sha256(prefix).hexdigest()
    require(prefix_hash == metadata.get("base_dataset_sha256"), "base 6,000-row prefix hash mismatch")
    print("VALID: 10,000 clean physical Hydro measurements")
    print("SOURCE COUNTS: base=6000, additional=4000")
    print(f"DATASET SHA256: {output_hash}")
    print(f"BASE PREFIX SHA256: {prefix_hash}")


if __name__ == "__main__":
    main()
