"""Shared immutable contracts for the 10,000-record DeltaAI Hydro package.

Formulation: state-conditioned direct inverse action inference.

    input  = domain tag + current measured state (pump PWM, flow, pressure,
             turbine voltage, generator current, electrical power)
             + target electrical power
    output = reasoning + required pump PWM

The current state of record ``i`` is the steady window of the immediately
preceding operation in the same physical run (``operation_id - 1``).  The two
runs are single continuous sessions, so this is the state the pump was in when
the recorded command was applied.  The first operation of each run starts from
the pump stopped (PWM 0.0 %, power 0.0 mW) and is marked ``run_start``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable


FORMULATION = "state_conditioned_v3"
DOMAIN_TAG = "[Micro-Hydro Generator]"
# (dataset column, prompt label, unit, decimals, measurement-table column)
STATE_FIELDS: tuple[tuple[str, str, str, int, str], ...] = (
    ("current_pwm_percent", "Current Pump PWM", "%", 3, "Input_Pump_PWM_percent"),
    ("current_flow_lpm", "Current Flow", "L/min", 3, "Output_Flow_LPM"),
    ("current_pressure_psi", "Current Pressure", "PSI", 3, "Output_Pressure_PSI"),
    ("current_turbine_voltage_v", "Current Turbine Voltage", "V", 3, "Output_Turbine_Voltage_V"),
    ("current_generator_current_ma", "Current Generator Current", "mA", 3, "Output_Generator_Current_mA"),
    ("current_power_mW", "Current Electrical Power", "mW", 6, "Output_Electrical_Power_mW"),
)
STATE_KEYS = tuple(field[0] for field in STATE_FIELDS)
CURRENT_PWM_LABEL = "Current Pump PWM"
CURRENT_POWER_LABEL = "Current Electrical Power"
INPUT_PREFIX = "Target Electrical Power"
OUTPUT_PWM_LABEL = "Pump PWM"
EXPECTED_RECORDS = 10_000
EXPECTED_TRAIN_RECORDS = 8_000
EXPECTED_VALIDATION_RECORDS = 2_000
BASE_RUN_ID = "normal_step2_20260822T212933_389337Z"
ADDITIONAL_RUN_ID = "normal_add4000_step2_20260901T203644_223220Z"
APPROVED_RUN_COUNTS = {BASE_RUN_ID: 6_000, ADDITIONAL_RUN_ID: 4_000}
RUN_START_PWM_PERCENT = 0.0
RUN_START_POWER_MW = 0.0
RUN_START_STATE = {key: 0.0 for key in STATE_KEYS}  # pump stopped, loop at rest

REPO_DIR = Path(__file__).resolve().parent
DEFAULT_MEASUREMENTS = REPO_DIR / "data" / "hydro_measurements_10000.csv"
DEFAULT_MEASUREMENTS_META = REPO_DIR / "data" / "hydro_measurements_10000_meta.json"
DEFAULT_SPLIT_MANIFEST = REPO_DIR / "data" / "hydro_split_manifest_10000.json"
# New file names: the earlier target-only distillation is left untouched.
DEFAULT_AUGMENTED = REPO_DIR / "data" / "hydro_reasoning_augmented_10000_state.json"
DEFAULT_CHECKPOINT = REPO_DIR / "data" / "hydro_reasoning_checkpoint_10000_state.jsonl"
DEFAULT_ERRORS = REPO_DIR / "data" / "hydro_reasoning_errors_10000_state.jsonl"


class ContractError(RuntimeError):
    """Raised when a source or generated artifact violates the fixed contract."""


def finite_float(value: Any, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{field} must be numeric, got {value!r}") from exc
    if not math.isfinite(result):
        raise ContractError(f"{field} must be finite, got {value!r}")
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json_dump(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    temporary.replace(path)


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_augmented(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ContractError(f"augmented dataset must be a JSON list: {path}")
    return data


def format_input(target_power_mw: float, state: dict[str, Any]) -> str:
    """The exact prompt seen by the model; the Raspberry Pi fills the same slots."""
    lines = [DOMAIN_TAG]
    for key, label, unit, decimals, _ in STATE_FIELDS:
        lines.append(f"{label}: {finite_float(state[key], key):.{decimals}f} {unit}")
    lines.append(f"{INPUT_PREFIX}: {target_power_mw:.6f} mW")
    return "\n".join(lines) + "\n\n"


def state_from_measurement(row: dict[str, Any]) -> dict[str, float]:
    """Steady-window state of one measurement-table row (or a Pi/sim operation)."""
    return {key: finite_float(row[column], column) for key, _, _, _, column in STATE_FIELDS}


def attach_state(rows: list[dict[str, str]]) -> dict[int, dict[str, Any]]:
    """Map ``idx`` -> current operating state taken from the previous operation.

    Verifies that the measurement table's ``Input_Previous_Pump_PWM_percent``
    column equals the previous operation's applied PWM, so the state used for
    training is exactly the state the hardware was in.
    """
    by_run: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_run.setdefault(row["run_id"], []).append(row)
    state: dict[int, dict[str, Any]] = {}
    for run_id, items in by_run.items():
        items = sorted(items, key=lambda item: int(item["operation_id"]))
        if [int(item["operation_id"]) for item in items] != list(range(len(items))):
            raise ContractError(f"{run_id}: operation IDs are not contiguous from 0")
        previous: dict[str, str] | None = None
        for item in items:
            idx = int(item["idx"])
            recorded_previous_pwm = finite_float(
                item["Input_Previous_Pump_PWM_percent"], "previous PWM"
            )
            if previous is None:
                current = dict(RUN_START_STATE)
                source = "run_start"
            else:
                current = state_from_measurement(previous)
                source = "previous_operation"
            if abs(recorded_previous_pwm - current["current_pwm_percent"]) > 1e-6:
                raise ContractError(
                    f"idx={idx}: recorded previous PWM {recorded_previous_pwm} differs "
                    f"from the preceding operation's PWM {current['current_pwm_percent']}"
                )
            state[idx] = {
                **current,
                "state_source": source,
                "state_operation_id": None if previous is None else int(previous["operation_id"]),
            }
            previous = item
    if len(state) != len(rows):
        raise ContractError("state attachment did not cover every record")
    return state


def percentile(values: Iterable[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ContractError("cannot compute a percentile of an empty sequence")
    position = (len(ordered) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction
