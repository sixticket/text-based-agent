#!/usr/bin/env python3
"""Create the fixed source-aware, power-stratified 8,000/2,000 split.

Twenty adjacent operations from the same physical run form one indivisible
trajectory group. Groups are sorted by median measured power independently in
each source run, divided into ten equal strata, shuffled with seed 42, and 20%
of every source/stratum is assigned to validation. This guarantees exact source
ratios (4800/1200 and 3200/800) and prevents trajectory leakage.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hydro_common import (  # noqa: E402
    APPROVED_RUN_COUNTS,
    ContractError,
    DEFAULT_MEASUREMENTS,
    DEFAULT_SPLIT_MANIFEST,
    EXPECTED_RECORDS,
    EXPECTED_TRAIN_RECORDS,
    EXPECTED_VALIDATION_RECORDS,
    atomic_json_dump,
    finite_float,
    load_csv,
    sha256_file,
)

TRAJECTORY_BLOCK = 20
POWER_STRATA = 10
SEED = 42


def group_key(row: dict[str, str]) -> str:
    local_operation = int(row["operation_id"])
    return f"{row['run_id']}:{local_operation // TRAJECTORY_BLOCK:04d}"


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_MEASUREMENTS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "splits")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    train_path = args.output_dir / "train_measurements.csv"
    validation_path = args.output_dir / "validation_measurements.csv"
    outputs = (args.manifest, train_path, validation_path)
    if any(path.exists() for path in outputs) and not args.overwrite:
        raise SystemExit("split output exists; pass --overwrite to replace only derived split files")

    rows = load_csv(args.input)
    if len(rows) != EXPECTED_RECORDS:
        raise ContractError(f"expected {EXPECTED_RECORDS} measurements, found {len(rows)}")
    if [int(row["idx"]) for row in rows] != list(range(EXPECTED_RECORDS)):
        raise ContractError("measurement idx must be contiguous 0..9999")

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[group_key(row)].append(row)
    if any(len(items) != TRAJECTORY_BLOCK for items in grouped.values()):
        raise ContractError("every trajectory group must contain exactly 20 operations")

    groups_by_run: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for key, items in grouped.items():
        run_id = items[0]["run_id"]
        ordered_power = sorted(
            finite_float(row["Output_Electrical_Power_mW"], "power") for row in items
        )
        median_power = (ordered_power[9] + ordered_power[10]) / 2.0
        groups_by_run[run_id].append((key, median_power))
    if {run: len(groups) * TRAJECTORY_BLOCK for run, groups in groups_by_run.items()} != APPROVED_RUN_COUNTS:
        raise ContractError("source-run group counts do not match the approved 6000/4000 contract")

    train_groups: set[str] = set()
    validation_groups: set[str] = set()
    strata_report: list[dict[str, object]] = []
    for run_index, run_id in enumerate(APPROVED_RUN_COUNTS):
        ordered = sorted(groups_by_run[run_id], key=lambda item: (item[1], item[0]))
        if len(ordered) % POWER_STRATA:
            raise ContractError(f"{run_id} group count is not divisible by {POWER_STRATA}")
        groups_per_stratum = len(ordered) // POWER_STRATA
        validation_per_stratum = groups_per_stratum // 5
        if validation_per_stratum * 5 != groups_per_stratum:
            raise ContractError("each source/stratum must divide exactly into 80/20")
        for stratum in range(POWER_STRATA):
            start = stratum * groups_per_stratum
            bucket = ordered[start : start + groups_per_stratum]
            shuffled = [key for key, _ in bucket]
            random.Random(SEED + run_index * 10_000 + stratum).shuffle(shuffled)
            selected_validation = set(shuffled[:validation_per_stratum])
            validation_groups.update(selected_validation)
            train_groups.update(set(shuffled) - selected_validation)
            strata_report.append(
                {
                    "run_id": run_id,
                    "power_stratum": stratum,
                    "total_groups": groups_per_stratum,
                    "train_groups": groups_per_stratum - validation_per_stratum,
                    "validation_groups": validation_per_stratum,
                    "median_power_min_mW": bucket[0][1],
                    "median_power_max_mW": bucket[-1][1],
                }
            )

    if train_groups & validation_groups:
        raise ContractError("trajectory group leakage detected")
    train_rows = [row for row in rows if group_key(row) in train_groups]
    validation_rows = [row for row in rows if group_key(row) in validation_groups]
    if len(train_rows) != EXPECTED_TRAIN_RECORDS or len(validation_rows) != EXPECTED_VALIDATION_RECORDS:
        raise ContractError(
            f"expected 8000/2000, got {len(train_rows)}/{len(validation_rows)}"
        )
    train_source_counts = {run: sum(row["run_id"] == run for row in train_rows) for run in APPROVED_RUN_COUNTS}
    validation_source_counts = {run: sum(row["run_id"] == run for row in validation_rows) for run in APPROVED_RUN_COUNTS}
    if sorted(int(row["idx"]) for row in train_rows + validation_rows) != list(range(EXPECTED_RECORDS)):
        raise ContractError("split does not partition all 10,000 IDs exactly once")

    write_csv(train_path, train_rows)
    write_csv(validation_path, validation_rows)
    manifest = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": "data/hydro_measurements_10000.csv",
        "source_sha256": sha256_file(args.input),
        "seed": SEED,
        "method": "source-aware group-stratified deterministic split",
        "trajectory_block_operations": TRAJECTORY_BLOCK,
        "power_strata_per_source": POWER_STRATA,
        "train_records": len(train_rows),
        "validation_records": len(validation_rows),
        "train_source_counts": train_source_counts,
        "validation_source_counts": validation_source_counts,
        "train_group_count": len(train_groups),
        "validation_group_count": len(validation_groups),
        "group_overlap": 0,
        "train_ids": sorted(int(row["idx"]) for row in train_rows),
        "validation_ids": sorted(int(row["idx"]) for row in validation_rows),
        "strata": strata_report,
        "outputs": {
            "train_measurements": "data/splits/train_measurements.csv",
            "validation_measurements": "data/splits/validation_measurements.csv",
        },
    }
    atomic_json_dump(manifest, args.manifest)
    print("VALID SPLIT: train=8000, validation=2000")
    print(f"TRAIN SOURCE COUNTS: {train_source_counts}")
    print(f"VALIDATION SOURCE COUNTS: {validation_source_counts}")
    print(f"GROUPS: train={len(train_groups)}, validation={len(validation_groups)}, overlap=0")
    print(f"MANIFEST: {args.manifest}")


if __name__ == "__main__":
    main()
