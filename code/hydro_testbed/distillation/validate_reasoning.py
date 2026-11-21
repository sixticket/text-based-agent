#!/usr/bin/env python3
"""Validate count, identity, formatting, and numeric fidelity of distillation."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hydro_common import (  # noqa: E402
    APPROVED_RUN_COUNTS,
    ContractError,
    DEFAULT_AUGMENTED,
    DEFAULT_MEASUREMENTS,
    DOMAIN_TAG,
    EXPECTED_RECORDS,
    FORMULATION,
    STATE_KEYS,
    attach_state,
    load_csv,
    load_augmented,
)

PWM_PATTERN = re.compile(r"Pump PWM:\s*([-+]?\d+(?:\.\d+)?)\s*%", re.IGNORECASE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_AUGMENTED)
    parser.add_argument("--measurements", type=Path, default=DEFAULT_MEASUREMENTS)
    parser.add_argument("--expected-count", type=int, default=EXPECTED_RECORDS)
    args = parser.parse_args()

    rows = load_augmented(args.input)
    if len(rows) != args.expected_count:
        raise ContractError(f"expected {args.expected_count} rows, found {len(rows)}")
    ids = [int(row["idx"]) for row in rows]
    if ids != list(range(args.expected_count)):
        raise ContractError("distilled IDs must be the ordered contiguous range 0..9999")
    measurements = load_csv(args.measurements)
    if len(measurements) != args.expected_count:
        raise ContractError("measurement and distillation counts differ")

    states = attach_state(measurements)
    run_counts = {run_id: 0 for run_id in APPROVED_RUN_COUNTS}
    for row, measured in zip(rows, measurements):
        idx = int(row["idx"])
        if row.get("domain_tag") != DOMAIN_TAG:
            raise ContractError(f"wrong domain tag at idx={row['idx']}")
        if row.get("formulation") != FORMULATION:
            raise ContractError(f"idx={idx}: not a {FORMULATION} record")
        expected_state = states[idx]
        for key in STATE_KEYS:
            if abs(float(row[key]) - float(expected_state[key])) > 1e-9:
                raise ContractError(f"idx={idx}: {key} drifted from the measurement table")
        if row.get("state_source") != expected_state["state_source"]:
            raise ContractError(f"idx={idx}: state_source drift")
        if row.get("run_id") != measured["run_id"]:
            raise ContractError(f"source run drift at idx={idx}")
        if int(row.get("operation_id", -1)) != int(measured["operation_id"]):
            raise ContractError(f"operation identity drift at idx={idx}")
        if row["run_id"] not in run_counts:
            raise ContractError(f"unapproved source run at idx={idx}")
        run_counts[row["run_id"]] += 1
        if abs(float(row["Output_Electrical_Power_mW"]) - float(measured["Output_Electrical_Power_mW"])) > 1e-9:
            raise ContractError(f"power label drift at idx={idx}")
        if abs(float(row["Input_Pump_PWM_percent"]) - float(measured["Input_Pump_PWM_percent"])) > 1e-9:
            raise ContractError(f"PWM label drift at idx={idx}")
        reasoning = str(row.get("reasoning", ""))
        if "[Reasoning]" not in reasoning or "[Required Parameters]" not in reasoning:
            raise ContractError(f"missing response section at idx={row['idx']}")
        matches = PWM_PATTERN.findall(reasoning)
        if len(matches) != 1:
            raise ContractError(f"invalid Pump PWM field count at idx={row['idx']}")
        expected = float(row["Input_Pump_PWM_percent"])
        if abs(float(matches[0]) - expected) > 0.0005:
            raise ContractError(f"PWM label drift at idx={row['idx']}")

    if run_counts != APPROVED_RUN_COUNTS:
        raise ContractError(f"wrong distilled source counts: {run_counts}")

    print(f"VALID: {len(rows)} reasoning-distilled hydro records ({FORMULATION})")


if __name__ == "__main__":
    main()
