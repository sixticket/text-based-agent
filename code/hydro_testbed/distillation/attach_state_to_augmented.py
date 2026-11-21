#!/usr/bin/env python3
"""Attach the current operating state to the existing hydro distillation.

No API call.  The reasoning text and the supervised PWM are reused unchanged;
only the state fields that the state-conditioned input needs are added, taken
from the measurement table (``hydro_common.attach_state``).

    python distillation/attach_state_to_augmented.py
    -> data/hydro_reasoning_augmented_10000_state.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hydro_common import (  # noqa: E402
    ContractError,
    DEFAULT_AUGMENTED,
    DEFAULT_MEASUREMENTS,
    EXPECTED_RECORDS,
    FORMULATION,
    STATE_KEYS,
    atomic_json_dump,
    attach_state,
    load_augmented,
    load_csv,
)

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **kwargs):
        return iterable


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=ROOT / "data" / "hydro_reasoning_augmented_10000.json"
    )
    parser.add_argument("--measurements", type=Path, default=DEFAULT_MEASUREMENTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_AUGMENTED)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"output exists; pass --overwrite: {args.output}")

    rows = load_augmented(args.input)
    if len(rows) != EXPECTED_RECORDS:
        raise ContractError(f"expected {EXPECTED_RECORDS} augmented rows, found {len(rows)}")
    states = attach_state(load_csv(args.measurements))
    result = []
    for row in tqdm(rows, desc="Attaching state", unit="record"):
        idx = int(row["idx"])
        state = states[idx]
        result.append(
            {
                **row,
                "formulation": FORMULATION,
                **{key: state[key] for key in STATE_KEYS},
                "state_source": state["state_source"],
                "state_operation_id": state["state_operation_id"],
                "reasoning_source": "target_only_distillation_reused",
            }
        )
    atomic_json_dump(result, args.output)
    print(f"Wrote {len(result)} state-attached records: {args.output}")
    print("Reasoning text and PWM labels are unchanged; run distillation/validate_reasoning.py next.")


if __name__ == "__main__":
    main()
