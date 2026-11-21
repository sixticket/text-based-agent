#!/usr/bin/env python3
"""Validate fixed split completeness, stratification, and trajectory isolation."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hydro_common import (  # noqa: E402
    ADDITIONAL_RUN_ID,
    BASE_RUN_ID,
    ContractError,
    DEFAULT_MEASUREMENTS,
    DEFAULT_SPLIT_MANIFEST,
    load_csv,
    attach_state,
    sha256_file,
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, default=DEFAULT_MEASUREMENTS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST)
    parser.add_argument("--split-dir", type=Path, default=ROOT / "data" / "splits")
    args = parser.parse_args()

    rows = load_csv(args.measurements)
    train = load_csv(args.split_dir / "train_measurements.csv")
    validation = load_csv(args.split_dir / "validation_measurements.csv")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    require(len(rows) == 10_000, "measurement count is not 10000")
    require(len(train) == 8_000 and len(validation) == 2_000, "split is not 8000/2000")
    require(manifest.get("source_sha256") == sha256_file(args.measurements), "manifest source hash mismatch")

    all_by_id = {int(row["idx"]): row for row in rows}
    train_ids = [int(row["idx"]) for row in train]
    validation_ids = [int(row["idx"]) for row in validation]
    require(train_ids == [int(value) for value in manifest["train_ids"]], "train CSV and manifest differ")
    require(validation_ids == [int(value) for value in manifest["validation_ids"]], "validation CSV and manifest differ")
    require(not (set(train_ids) & set(validation_ids)), "record leakage between splits")
    require(set(train_ids + validation_ids) == set(all_by_id), "split does not cover all IDs")
    require(train == [all_by_id[idx] for idx in train_ids], "train rows differ from source")
    require(validation == [all_by_id[idx] for idx in validation_ids], "validation rows differ from source")

    def groups(items: list[dict[str, str]]) -> set[tuple[str, int]]:
        return {(row["run_id"], int(row["operation_id"]) // 20) for row in items}

    require(not (groups(train) & groups(validation)), "20-operation trajectory group leakage")
    train_counts = Counter(row["run_id"] for row in train)
    validation_counts = Counter(row["run_id"] for row in validation)
    require(train_counts == {BASE_RUN_ID: 4_800, ADDITIONAL_RUN_ID: 3_200}, f"wrong train source counts: {train_counts}")
    require(validation_counts == {BASE_RUN_ID: 1_200, ADDITIONAL_RUN_ID: 800}, f"wrong validation source counts: {validation_counts}")
    require(len(manifest.get("strata", [])) == 20, "expected 10 power strata for each of two source runs")
    print("VALID SPLIT: train=8000, validation=2000")
    print("SOURCE RATIOS: train=4800+3200, validation=1200+800")
    print("POWER STRATA: 10 per source; TRAJECTORY GROUP OVERLAP: 0")
    # The user explicitly retains this split for methodological comparability.
    # Adjacent state context may cross splits; do not call it state-disjoint.
    states = attach_state(rows)
    lookup = {(r['run_id'], int(r['operation_id'])): int(r['idx']) for r in rows}
    train_set, validation_set = set(train_ids), set(validation_ids)
    train_context = validation_context = 0
    for row in rows:
        idx = int(row['idx'])
        previous = lookup.get((row['run_id'], states[idx]['state_operation_id']))
        train_context += int(idx in train_set and previous in validation_set)
        validation_context += int(idx in validation_set and previous in train_set)
    print(f"ACCEPTED SHARED STATE CONTEXT: train uses validation={train_context}, "
          f"validation uses train={validation_context}; supervised IDs remain disjoint")


if __name__ == "__main__":
    main()
