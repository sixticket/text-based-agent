#!/usr/bin/env python3
"""Distill physical reasoning for all 10,000 measured hydro operations.

The teacher receives the measured operating point so it can explain the real
calibration record.  The student input is the domain tag, the current operating
state (pump PWM and measured electrical power of the preceding operation) and
the target electrical power; the exact applied PWM appears in the supervised
output.  State-conditioned formulation (see ``hydro_common.FORMULATION``).

Progress is appended to JSONL after every successful response.  Re-running the
same command resumes by ``idx`` and never repeats completed API requests.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # Dry-run prompt inspection does not require python-dotenv.
    def load_dotenv(*args, **kwargs):
        return False

try:
    from tqdm import tqdm
except ImportError:  # Keep dry-run and low-dependency recovery usable.
    def tqdm(iterable, **kwargs):
        return iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hydro_common import (  # noqa: E402
    ContractError,
    DEFAULT_AUGMENTED,
    DEFAULT_CHECKPOINT,
    DEFAULT_ERRORS,
    DEFAULT_MEASUREMENTS,
    DOMAIN_TAG,
    EXPECTED_RECORDS,
    FORMULATION,
    STATE_FIELDS,
    STATE_KEYS,
    atomic_json_dump,
    attach_state,
    finite_float,
    load_csv,
)


PWM_PATTERN = re.compile(r"Pump PWM:\s*([-+]?\d+(?:\.\d+)?)\s*%", re.IGNORECASE)
REQUIRED_SECTIONS = ("[Reasoning]", "[Required Parameters]")


class QuotaExhausted(RuntimeError):
    """A project-level limit that should stop the batch instead of being retried."""


def is_hard_quota_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return "resource_exhausted" in message and (
        "generate_requests_per_model_per_day" in message
        or "prepayment credits are depleted" in message
    )


def quota_error_summary(message: str) -> str:
    """Turn Gemini's long 429 payload into an actionable one-line reason."""
    lowered = message.lower()
    if "generate_requests_per_model_per_day" in lowered:
        retry_match = re.search(r"please retry in ([^.'\n]+)", message, re.IGNORECASE)
        retry_hint = f"; retry in {retry_match.group(1)}" if retry_match else ""
        return f"daily request quota exhausted (10,000 requests/model/day{retry_hint})"
    if "prepayment credits are depleted" in lowered:
        return "prepayment credits are depleted (confirm that the balance is positive)"
    return message


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_MEASUREMENTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_AUGMENTED)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--errors", type=Path)
    parser.add_argument("--model", default="gemini-3-flash-preview")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument(
        "--request-timeout-seconds",
        type=float,
        default=90.0,
        help="hard timeout for each Gemini HTTP request (default: 90 seconds)",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def build_prompt(row: dict[str, str], state: dict[str, Any]) -> str:
    power = finite_float(row["Output_Electrical_Power_mW"], "power")
    pwm = finite_float(row["Input_Pump_PWM_percent"], "PWM")
    state_lines = "\n".join(
        f"- {label}: {finite_float(state[key], key):.{decimals}f} {unit}"
        for key, label, unit, decimals, _ in STATE_FIELDS
    )
    if state["state_source"] == "run_start":
        state_note = "The pump was stopped before this operation (start of the physical run)."
    else:
        state_note = "This is the measured steady state of the immediately preceding 2-second operation."
    return f"""You are a senior experimental energy-systems engineer analyzing a real micro-hydro electricity generator. Create a concise reasoning trace for a text-based operational model that decides the next pump command from the current operating state.

[Physical System]
- 12 V diaphragm pump drives a recirculating water loop.
- Water passes through a micro-turbine generator and a fixed 47 ohm electrical load.
- Pump PWM is the single control variable, from 0 to 100 percent.
- The record comes from a dedicated fault-free physical run.
- The pump command was held for 2 seconds; reported telemetry is the measured mean from the final 1-second steady window.

[Current Operating State Given to the Model]
{state_lines}
- {state_note}

[Operating Target]
- Desired/Measured Electrical Power: {power:.6f} mW

[Measured Operating Point Used as the Supervision Target]
- Applied Pump PWM: {pwm:.3f} %
- Flow: {finite_float(row['Output_Flow_LPM'], 'flow'):.6f} L/min
- Pressure: {finite_float(row['Output_Pressure_PSI'], 'pressure'):.6f} PSI
- Turbine Voltage: {finite_float(row['Output_Turbine_Voltage_V'], 'voltage'):.6f} V
- Generator Current: {finite_float(row['Output_Generator_Current_mA'], 'current'):.6f} mA
- Power standard deviation in the steady window: {finite_float(row['Output_Electrical_Power_Std_mW'], 'power std'):.6f} mW

[Task]
Write 3-4 straightforward sentences explaining why moving the plant from the current operating state to the target power requires the recorded pump PWM. State whether the pump must be increased, decreased or held relative to the current PWM and why, explain that PWM changes hydraulic drive and therefore turbine voltage/current, and acknowledge the measured dead region and sensor noise near zero output when relevant. Treat the supplied telemetry as empirical evidence; do not invent an analytic formula, simulator, fault, safety event, or unmeasured quantity. Do not claim that every PWM has a unique power because the real plant is noisy.

Return exactly this format:
[Reasoning]
<3-4 sentences>

[Required Parameters]
Pump PWM: {pwm:.3f} %
"""


def validate_response(text: str, expected_pwm: float) -> None:
    if any(section not in text for section in REQUIRED_SECTIONS):
        raise ContractError("teacher response is missing a required section")
    if text.index("[Reasoning]") > text.index("[Required Parameters]"):
        raise ContractError("teacher response sections are out of order")
    matches = PWM_PATTERN.findall(text)
    if len(matches) != 1:
        raise ContractError(f"expected exactly one Pump PWM field, found {len(matches)}")
    actual = float(matches[0])
    if abs(actual - expected_pwm) > 0.0005:
        raise ContractError(
            f"teacher changed the supervised PWM: expected {expected_pwm:.3f}, got {actual}"
        )


def load_checkpoint(path: Path) -> dict[int, dict[str, Any]]:
    completed: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return completed
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            idx = int(item["idx"])
            if idx in completed:
                raise ContractError(f"duplicate idx={idx} in {path}:{line_number}")
            completed[idx] = item
    return completed


def result_record(
    row: dict[str, str], state: dict[str, Any], reasoning: str, model: str
) -> dict[str, Any]:
    return {
        "idx": int(row["idx"]),
        "run_id": row["run_id"],
        "operation_id": int(row["operation_id"]),
        "formulation": FORMULATION,
        **{key: finite_float(state[key], key) for key in STATE_KEYS},
        "state_source": str(state["state_source"]),
        "state_operation_id": state["state_operation_id"],
        "Input_Pump_PWM_percent": finite_float(row["Input_Pump_PWM_percent"], "PWM"),
        "Output_Electrical_Power_mW": finite_float(
            row["Output_Electrical_Power_mW"], "power"
        ),
        "Output_Electrical_Power_Std_mW": finite_float(
            row["Output_Electrical_Power_Std_mW"], "power std"
        ),
        "Output_Flow_LPM": finite_float(row["Output_Flow_LPM"], "flow"),
        "Output_Pressure_PSI": finite_float(row["Output_Pressure_PSI"], "pressure"),
        "Output_Turbine_Voltage_V": finite_float(
            row["Output_Turbine_Voltage_V"], "voltage"
        ),
        "Output_Generator_Current_mA": finite_float(
            row["Output_Generator_Current_mA"], "current"
        ),
        "domain_tag": DOMAIN_TAG,
        "teacher_model": model,
        "reasoning": reasoning.strip() + "\n",
    }


class GeminiTeacher:
    def __init__(self, model: str, max_retries: int, request_timeout_seconds: float):
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise SystemExit(
                "google-genai is required: python -m pip install google-genai"
            ) from exc
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise SystemExit("GOOGLE_API_KEY is not set")
        if request_timeout_seconds <= 0:
            raise SystemExit("--request-timeout-seconds must be positive")
        self.api_key = api_key
        self.types = types
        self.model = model
        self.max_retries = max_retries
        self.request_timeout_ms = int(request_timeout_seconds * 1000)
        self.local = threading.local()

    def client(self):
        """Give each worker its own bounded-timeout SDK client."""
        client = getattr(self.local, "client", None)
        if client is None:
            from google import genai

            client = genai.Client(
                api_key=self.api_key,
                http_options=self.types.HttpOptions(timeout=self.request_timeout_ms),
            )
            self.local.client = client
        return client

    def generate(self, row: dict[str, str], state: dict[str, Any]) -> dict[str, Any]:
        expected_pwm = finite_float(row["Input_Pump_PWM_percent"], "PWM")
        prompt = build_prompt(row, state)
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = self.client().models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=self.types.GenerateContentConfig(
                        temperature=0.2,
                        automatic_function_calling=self.types.AutomaticFunctionCallingConfig(
                            disable=True
                        ),
                    ),
                )
                text = response.text or ""
                validate_response(text, expected_pwm)
                return result_record(row, state, text, self.model)
            except Exception as exc:  # API and validation failures are retried.
                last_error = exc
                if is_hard_quota_error(exc):
                    raise QuotaExhausted(str(exc)) from exc
                if attempt + 1 < self.max_retries:
                    delay = min(30.0, (2**attempt) + random.random())
                    print(
                        f"Retry idx={row['idx']} attempt={attempt + 1}/"
                        f"{self.max_retries} after {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(delay)
        raise RuntimeError(f"idx={row['idx']} failed after retries: {last_error}")


def main() -> None:
    args = parse_args()
    load_dotenv(ROOT / ".env")
    checkpoint = args.checkpoint or DEFAULT_CHECKPOINT
    errors = args.errors or DEFAULT_ERRORS

    rows = load_csv(args.input)
    if len(rows) != EXPECTED_RECORDS:
        raise ContractError(f"expected {EXPECTED_RECORDS} measurements, found {len(rows)}")
    states = attach_state(rows)
    if args.limit is not None:
        rows = rows[: args.limit]
    if args.dry_run:
        print(build_prompt(rows[min(1, len(rows) - 1)], states[int(rows[min(1, len(rows) - 1)]["idx"])]))
        print(f"Dry run only; no API request. Selected rows: {len(rows)}")
        return

    completed = load_checkpoint(checkpoint)
    pending = [row for row in rows if int(row["idx"]) not in completed]
    print(f"Selected: {len(rows)}, completed: {len(completed)}, pending: {len(pending)}")
    if not pending:
        ordered = [completed[int(row["idx"])] for row in rows]
        atomic_json_dump(ordered, args.output)
        print(f"Already complete: {args.output}")
        return

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    errors.parent.mkdir(parents=True, exist_ok=True)
    teacher = GeminiTeacher(
        args.model, args.max_retries, args.request_timeout_seconds
    )
    failures: list[dict[str, Any]] = []
    quota_stop: str | None = None

    with checkpoint.open("a", encoding="utf-8") as checkpoint_handle:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(teacher.generate, row, states[int(row["idx"])]): row
                for row in pending
            }
            for future in tqdm(
                as_completed(futures), total=len(futures), desc="Distilling", unit="sample"
            ):
                row = futures[future]
                try:
                    item = future.result()
                except QuotaExhausted as exc:
                    quota_stop = str(exc)
                    for queued in futures:
                        queued.cancel()
                    break
                except Exception as exc:
                    failure = {"idx": int(row["idx"]), "error": str(exc)}
                    failures.append(failure)
                    with errors.open("a", encoding="utf-8") as error_handle:
                        error_handle.write(json.dumps(failure, ensure_ascii=False) + "\n")
                    continue
                completed[int(item["idx"])] = item
                checkpoint_handle.write(
                    json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
                checkpoint_handle.flush()

    missing = [int(row["idx"]) for row in rows if int(row["idx"]) not in completed]
    ordered = [completed[int(row["idx"])] for row in rows if int(row["idx"]) in completed]
    atomic_json_dump(ordered, args.output)
    print(f"Wrote {len(ordered)} distilled records to {args.output}")
    if quota_stop is not None:
        raise SystemExit(
            f"Gemini stopped: {quota_error_summary(quota_stop)}. Stopped without "
            f"retrying the remaining {len(missing)} records; rerun the same command "
            "after resolving the reported limit."
        )
    if missing:
        raise SystemExit(
            f"{len(missing)} records failed; rerun to resume. First missing IDs: {missing[:20]}"
        )


if __name__ == "__main__":
    main()
