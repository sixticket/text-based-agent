#!/usr/bin/env python3
"""Collect fixed-cadence LHS normal-operation data on the hydro testbed.

Run this file on the Mac for the normal-only dataset.  The same file is also
uploaded automatically as the Raspberry Pi hardware logger.  GPIO18/GPIO27
are forced LOW on start, normal exit, error, and interrupt.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import shlex
import shutil
import signal
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable


PUMP_GPIO = 18
FLOW_GPIO = 17
SOLENOID_GPIO = 27
I2C_BUS = 1
ADS1115_ADDRESS = 0x48
INA219_ADDRESS = 0x40

ADS1115_FULL_SCALE_V = 4.096
PRESSURE_DIVIDER_GAIN = (10_000 + 22_000) / 22_000
PRESSURE_SENSOR_ZERO_V = 0.5
PRESSURE_SENSOR_SPAN_V = 4.0
PRESSURE_SENSOR_FULL_SCALE_PSI = 100.0
FLOW_HZ_PER_LPM = 7.5
INA219_SHUNT_OHMS = 0.1
DEFAULT_SCHEDULE_SEED = 42

PI_HOST = os.environ.get("HYDRO_PI_HOST", "raspberrypi.local")
PI_USER = os.environ.get("HYDRO_PI_USER", "pi")
REMOTE_DATA_DIR = "hydro_testbed/data_generation"
RESULT_FILENAMES = (
    "plan.json",
    "operation_commands.json",
    "operation_events.jsonl",
    "checkpoint.json",
    "metadata.json",
    "raw.csv",
    "segments.csv",
    "events.csv",
)

RAW_FIELDS = (
    "run_id",
    "session_id",
    "session_index",
    "utc_time",
    "scheduled_elapsed_s",
    "session_elapsed_s",
    "sample_index",
    "segment_index",
    "segment_attempt",
    "plan_source",
    "segment_elapsed_s",
    "segment_duration_s",
    "phase",
    "command_changed",
    "planned_previous_pump_duty",
    "actual_previous_pump_duty",
    "decision_id",
    "action_name",
    "decision_interval_s",
    "step_percent",
    "boundary_event",
    "goal_duty",
    "goal_episode_id",
    "goal_reached",
    "hold_streak_id",
    "hold_streak_position",
    "hold_streak_length",
    "leak_pattern",
    "operation_id",
    "operation_mode",
    "control_profile",
    "operation_current",
    "operation_target",
    "operation_time_s",
    "operation_delta",
    "operation_rate_per_s",
    "operation_rate_percent_per_s",
    "operation_elapsed_s",
    "operation_progress",
    "pump_target_duty",
    "pump_target_percent",
    "pump_duty",
    "pump_percent",
    "pump_delta_actual",
    "transition_direction_plan",
    "transition_direction_actual",
    "seconds_since_pump_change",
    "solenoid_command",
    "leak_commanded",
    "leak_changed",
    "leak_transition_plan",
    "leak_transition_actual",
    "seconds_since_leak_change",
    "leak_episode_index",
    "leak_episode_position",
    "leak_episode_length",
    "leak_duration_class",
    "normal_operation",
    "needle_valve_setting",
    "ball_valve_setting",
    "sample_dt_s",
    "flow_pulses_total",
    "flow_pulses_delta",
    "flow_lpm_1s",
    "pressure_adc_raw",
    "pressure_adc_voltage_v",
    "pressure_sensor_voltage_v",
    "pressure_psi",
    "pressure_zeroed_psi",
    "ina_shunt_raw",
    "ina_shunt_voltage_mv",
    "ina_bus_voltage_v",
    "turbine_voltage_v",
    "generator_current_ma",
    "generator_current_zeroed_ma",
    "generator_power_mw",
    "generator_power_zeroed_mw",
)

SEGMENT_FIELDS = (
    "run_id",
    "session_id",
    "segment_index",
    "segment_attempt",
    "plan_source",
    "transition_direction_plan",
    "transition_direction_actual",
    "planned_previous_pump_duty",
    "actual_previous_pump_duty",
    "decision_id",
    "action_name",
    "decision_interval_s",
    "step_percent",
    "boundary_event",
    "goal_duty",
    "goal_episode_id",
    "goal_reached",
    "hold_streak_id",
    "hold_streak_position",
    "hold_streak_length",
    "leak_pattern",
    "operation_id",
    "operation_mode",
    "control_profile",
    "operation_current",
    "operation_target",
    "operation_time_s",
    "operation_delta",
    "operation_rate_per_s",
    "operation_rate_percent_per_s",
    "actual_start_pump_duty",
    "actual_end_pump_duty",
    "pump_duty",
    "pump_percent",
    "solenoid_command",
    "leak_commanded",
    "leak_transition_plan",
    "leak_transition_actual",
    "leak_episode_index",
    "leak_episode_position",
    "leak_episode_length",
    "leak_duration_class",
    "planned_duration_s",
    "actual_duration_s",
    "sample_count",
    "flow_pulses",
    "mean_flow_lpm",
    "mean_pressure_psi",
    "std_pressure_psi",
    "min_pressure_psi",
    "max_pressure_psi",
    "mean_turbine_voltage_v",
    "std_turbine_voltage_v",
    "mean_generator_current_ma",
    "std_generator_current_ma",
    "mean_generator_power_mw",
    "std_generator_power_mw",
    "peak_generator_power_mw",
)

EVENT_FIELDS = (
    "run_id",
    "session_id",
    "utc_time",
    "event",
    "segment_index",
    "segment_attempt",
    "pump_duty",
    "message",
)


class DataGenerationError(RuntimeError):
    """Expected failure with an operator-readable message."""


class SafetyAbort(DataGenerationError):
    """The run stopped because a configured safety limit was exceeded."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


def direction(previous: float, target: float, *, tolerance: float = 1e-9) -> str:
    delta = target - previous
    if delta > tolerance:
        return "up"
    if delta < -tolerance:
        return "down"
    return "hold"


def create_operation_command(
    current: float,
    target: float,
    decision_interval_s: float = 2.0,
) -> dict[str, Any]:
    """Build one immediate PWM step-and-hold command or explicit HOLD."""
    current = float(current)
    target = float(target)
    decision_interval_s = float(decision_interval_s)
    if not 0.0 <= current <= 1.0:
        raise ValueError("current must be between 0 and 1")
    if not 0.0 <= target <= 1.0:
        raise ValueError("target must be between 0 and 1")
    if not 1.0 <= decision_interval_s <= 300.0:
        raise ValueError("decision_interval_s must be between 1 and 300 seconds")

    delta = target - current
    if abs(delta) <= 1e-9:
        mode = action = "hold"
    elif delta > 0:
        mode = "restart" if current <= 1e-9 else "increase"
        action = "increase"
    else:
        mode = "shutdown" if target <= 1e-9 else "decrease"
        action = "decrease"
    boundary_event = mode if mode in {"restart", "shutdown"} else "none"
    return {
        "current": round(current, 6),
        "target": round(target, 6),
        "time_s": round(decision_interval_s, 3),
        "delta": round(delta, 6),
        "rate_per_s": round(delta / decision_interval_s, 9),
        "rate_percent_per_s": round(delta * 100.0 / decision_interval_s, 6),
        "mode": mode,
        "profile": "step_hold",
        "action": action,
        "boundary_event": boundary_event,
        "decision_interval_s": round(decision_interval_s, 3),
        "step_percent": round(delta * 100.0, 3),
        "model_action_contract": ["current", "target"],
    }


def use_project_venv() -> None:
    """Re-execute a Mac-side entry point with the project venv when present."""
    project_root = Path(__file__).resolve().parents[2]
    venv_dir = project_root / "venv"
    venv_python = venv_dir / "bin" / "python"
    if Path(sys.prefix) == venv_dir or not venv_python.exists():
        return
    os.execv(
        str(venv_python),
        [str(venv_python), str(Path(sys.argv[0]).resolve()), *sys.argv[1:]],
    )


def latin_hypercube_values(
    count: int, minimum: float, maximum: float, rng: random.Random
) -> list[float]:
    width = maximum - minimum
    values = [
        minimum + ((index + rng.random()) / count) * width for index in range(count)
    ]
    rng.shuffle(values)
    return values


def balanced_bidirectional_order(
    values: list[float], rng: random.Random, initial: float = 0.0
) -> list[float]:
    """Shuffle LHS points while keeping both up and down transitions represented."""
    if len(values) < 3:
        return values[:]
    best = values[:]
    best_score = math.inf
    for _ in range(500):
        candidate = values[:]
        rng.shuffle(candidate)
        previous = initial
        up = down = 0
        for target in candidate:
            move = direction(previous, target)
            up += move == "up"
            down += move == "down"
            previous = target
        score = abs(up - down)
        if up and down and score < best_score:
            best = candidate
            best_score = score
            if score <= 1:
                break
    return best


def canonical_plan_hash(plan: dict[str, Any]) -> str:
    unsigned = {key: value for key, value in plan.items() if key != "plan_hash"}
    payload = json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def generate_plan(args: argparse.Namespace, run_id: str) -> dict[str, Any]:
    seed = int(args.seed)
    rng = random.Random(seed)

    duties = latin_hypercube_values(args.segments, args.min_duty, args.max_duty, rng)
    duties = balanced_bidirectional_order(duties, rng)
    durations = latin_hypercube_values(
        args.segments, args.min_hold_seconds, args.max_hold_seconds, rng
    )

    base: list[dict[str, Any]] = [
        {
            "target_duty": round(duty, 6),
            "duration_s": round(duration_s, 3),
            "source": "lhs",
        }
        for duty, duration_s in zip(duties, durations)
    ]

    if args.include_anchors:
        anchors = [args.min_duty, args.max_duty]
        rng.shuffle(anchors)
        for target in anchors:
            insert_at = rng.randrange(0, len(base) + 1)
            base.insert(
                insert_at,
                {
                    "target_duty": round(target, 6),
                    "duration_s": round(
                        rng.uniform(args.min_hold_seconds, args.max_hold_seconds), 3
                    ),
                    "source": "anchor",
                },
            )

    hold_count = round(len(base) * args.repeat_hold_fraction)
    hold_after = set(rng.sample(range(len(base)), k=min(hold_count, len(base))))
    expanded: list[dict[str, Any]] = []
    for index, item in enumerate(base):
        expanded.append(item)
        if index in hold_after:
            expanded.append(
                {
                    "target_duty": item["target_duty"],
                    "duration_s": round(
                        rng.uniform(args.min_hold_seconds, args.max_hold_seconds), 3
                    ),
                    "source": "repeat_hold",
                }
            )

    previous = 0.0
    scheduled_elapsed = 0.0
    segments: list[dict[str, Any]] = []
    for index, item in enumerate(expanded):
        target = float(item["target_duty"])
        duration_s = float(item["duration_s"])
        move = direction(previous, target)
        segments.append(
            {
                "segment_index": index,
                "target_duty": target,
                "pump_percent": round(target * 100.0, 3),
                "duration_s": duration_s,
                "source": item["source"],
                "planned_previous_duty": round(previous, 6),
                "transition_direction": move,
                "scheduled_start_s": round(scheduled_elapsed, 3),
            }
        )
        scheduled_elapsed += duration_s
        previous = target

    plan: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "created_utc": utc_now(),
        "seed": seed,
        "normal_operation": True,
        "solenoid_command": 0,
        "leak_commanded": 0,
        "configuration": {
            "lhs_segments": args.segments,
            "total_segments": len(segments),
            "min_duty": args.min_duty,
            "max_duty": args.max_duty,
            "min_hold_seconds": args.min_hold_seconds,
            "max_hold_seconds": args.max_hold_seconds,
            "repeat_hold_fraction": args.repeat_hold_fraction,
            "include_anchors": args.include_anchors,
            "sample_hz": args.sample_hz,
            "baseline_seconds": args.baseline_seconds,
            "transition_seconds": args.transition_seconds,
            "max_pressure_psi": args.max_pressure_psi,
            "load_ohms": args.load_ohms,
            "needle_valve_setting": args.needle_valve_setting,
            "ball_valve_setting": args.ball_valve_setting,
        },
        "estimated_duration_s": round(scheduled_elapsed, 3),
        "segments": segments,
    }
    plan["plan_hash"] = canonical_plan_hash(plan)
    return plan


def validate_plan(plan: dict[str, Any]) -> None:
    if plan.get("schema_version") not in (1, 2, 3, 4):
        raise DataGenerationError("Unsupported plan schema")
    if plan.get("plan_hash") != canonical_plan_hash(plan):
        raise DataGenerationError("plan.json hash mismatch; refusing unsafe resume")
    segments = plan.get("segments")
    if not isinstance(segments, list) or not segments:
        raise DataGenerationError("plan.json has no segments")
    for expected, segment in enumerate(segments):
        if int(segment["segment_index"]) != expected:
            raise DataGenerationError("plan.json segment indices are not contiguous")
        duty = float(segment["target_duty"])
        duration_s = float(segment["duration_s"])
        if not 0.0 <= duty <= 1.0 or not 1.0 <= duration_s <= 300.0:
            raise DataGenerationError("plan.json contains an unsafe segment")
        if int(segment.get("leak_commanded", 0)) not in (0, 1):
            raise DataGenerationError("plan.json leak_commanded must be 0 or 1")
    commands = plan.get("operation_commands")
    if commands is not None:
        if not isinstance(commands, list) or not commands:
            raise DataGenerationError("plan.json operation_commands must be non-empty")
        previous_target: float | None = None
        for expected, command in enumerate(commands):
            if int(command["operation_id"]) != expected:
                raise DataGenerationError("operation command indices are not contiguous")
            current = float(command["current"])
            target = float(command["target"])
            duration_s = float(command["time_s"])
            rate = float(command["rate_per_s"])
            if not 0.0 <= current <= 1.0 or not 0.0 <= target <= 1.0:
                raise DataGenerationError("operation command duty is outside 0..1")
            if not 1.0 <= duration_s <= 300.0:
                raise DataGenerationError("operation command time is outside 1..300s")
            if previous_target is not None and abs(current - previous_target) > 1e-5:
                raise DataGenerationError("operation command current/target chain is broken")
            expected_rate = (target - current) / duration_s
            if abs(rate - expected_rate) > 1e-6:
                raise DataGenerationError("operation command rate is inconsistent")
            action = command.get("action")
            if action is not None and action not in {
                "increase",
                "decrease",
                "hold",
            }:
                raise DataGenerationError(f"unsupported operation action: {action}")
            decision_interval = float(command.get("decision_interval_s", duration_s))
            if abs(decision_interval - duration_s) > 1e-9:
                raise DataGenerationError(
                    "decision interval and command duration are inconsistent"
                )
            previous_target = target


def plan_statistics(plan: dict[str, Any]) -> dict[str, Any]:
    moves = {"up": 0, "down": 0, "hold": 0}
    sources: dict[str, int] = {}
    for segment in plan["segments"]:
        moves[str(segment["transition_direction"])] += 1
        source = str(segment["source"])
        sources[source] = sources.get(source, 0) + 1
    return {
        "segments": len(plan["segments"]),
        "duration_s": float(plan["estimated_duration_s"]),
        "moves": moves,
        "sources": sources,
    }


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def run(command: list[str], *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
        stderr=subprocess.PIPE if capture else None,
    )


def require_remote_environment() -> None:
    if os.geteuid() != 0:
        raise DataGenerationError("Remote data generation must run with sudo")
    for command in ("pinctrl", "i2ctransfer"):
        if shutil.which(command) is None:
            raise DataGenerationError(f"Required command is missing: {command}")
    try:
        __import__("gpiozero")
    except ImportError as exc:
        raise DataGenerationError(
            "gpiozero is missing from the Raspberry Pi Python environment"
        ) from exc


def force_outputs_safe() -> None:
    for gpio in (PUMP_GPIO, SOLENOID_GPIO):
        subprocess.run(
            ["pinctrl", "set", str(gpio), "op", "dl"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def i2c_read(address: int, register: int, count: int = 2) -> list[int]:
    result = run(
        [
            "i2ctransfer",
            "-y",
            str(I2C_BUS),
            f"w1@0x{address:02x}",
            f"0x{register:02x}",
            f"r{count}",
        ],
        capture=True,
    )
    values = [int(token, 16) for token in result.stdout.split()]
    if len(values) != count:
        raise DataGenerationError(
            f"I2C 0x{address:02X}: expected {count} bytes, got {result.stdout.strip()!r}"
        )
    return values


def i2c_write(address: int, register: int, values: list[int]) -> None:
    run(
        [
            "i2ctransfer",
            "-y",
            str(I2C_BUS),
            f"w{1 + len(values)}@0x{address:02x}",
            f"0x{register:02x}",
            *(f"0x{value:02x}" for value in values),
        ]
    )


def signed_16(msb: int, lsb: int) -> int:
    raw = (msb << 8) | lsb
    return raw - 65536 if raw & 0x8000 else raw


def probe_i2c() -> None:
    for name, address, register in (
        ("ADS1115", ADS1115_ADDRESS, 0x01),
        ("INA219", INA219_ADDRESS, 0x00),
    ):
        try:
            i2c_read(address, register)
        except (subprocess.CalledProcessError, DataGenerationError) as exc:
            raise DataGenerationError(f"{name} 0x{address:02X} did not respond") from exc
        print(f"{name} 0x{address:02X}: PASS")


def read_pressure() -> dict[str, float | int]:
    i2c_write(ADS1115_ADDRESS, 0x01, [0xC3, 0x83])
    time.sleep(0.02)
    msb, lsb = i2c_read(ADS1115_ADDRESS, 0x00)
    raw = signed_16(msb, lsb)
    adc_voltage = raw * ADS1115_FULL_SCALE_V / 32768.0
    sensor_voltage = adc_voltage * PRESSURE_DIVIDER_GAIN
    pressure_psi = (
        (sensor_voltage - PRESSURE_SENSOR_ZERO_V)
        / PRESSURE_SENSOR_SPAN_V
        * PRESSURE_SENSOR_FULL_SCALE_PSI
    )
    return {
        "raw": raw,
        "adc_voltage_v": adc_voltage,
        "sensor_voltage_v": sensor_voltage,
        "pressure_psi": pressure_psi,
    }


def read_ina219() -> dict[str, float | int]:
    shunt_msb, shunt_lsb = i2c_read(INA219_ADDRESS, 0x01)
    bus_msb, bus_lsb = i2c_read(INA219_ADDRESS, 0x02)
    shunt_raw = signed_16(shunt_msb, shunt_lsb)
    bus_raw = (bus_msb << 8) | bus_lsb
    shunt_mv = shunt_raw * 0.01
    bus_voltage = (bus_raw >> 3) * 0.004
    shunt_voltage = shunt_mv / 1000.0
    current_a = shunt_voltage / INA219_SHUNT_OHMS
    turbine_voltage = bus_voltage + shunt_voltage
    return {
        "shunt_raw": shunt_raw,
        "shunt_voltage_mv": shunt_mv,
        "bus_voltage_v": bus_voltage,
        "turbine_voltage_v": turbine_voltage,
        "current_a": current_a,
        "power_w": turbine_voltage * current_a,
    }


def safe_stats(values: Iterable[float]) -> tuple[float, float, float, float]:
    items = list(values)
    if not items:
        return (math.nan, math.nan, math.nan, math.nan)
    return (mean(items), pstdev(items), min(items), max(items))


def append_csv_row(
    handle: Any, writer: csv.DictWriter, row: dict[str, Any]
) -> None:
    writer.writerow(row)
    handle.flush()


def append_jsonl(handle: Any, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    handle.flush()


def sensor_state_from_row(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {
        "sample_index": row["sample_index"],
        "utc_time": row["utc_time"],
        "pump_duty": row["pump_duty"],
        "leak_commanded": row["leak_commanded"],
        "flow_lpm_1s": row["flow_lpm_1s"],
        "pressure_zeroed_psi": row["pressure_zeroed_psi"],
        "turbine_voltage_v": row["turbine_voltage_v"],
        "generator_current_ma": row["generator_current_ma"],
        "generator_power_mw": row["generator_power_mw"],
    }


def open_append_csv(path: Path, fields: Iterable[str]) -> tuple[Any, csv.DictWriter]:
    field_list = list(fields)
    exists = path.exists() and path.stat().st_size > 0
    if exists:
        with path.open(newline="", encoding="utf-8") as existing_handle:
            existing_header = next(csv.reader(existing_handle), [])
        if existing_header != field_list:
            raise DataGenerationError(
                f"CSV schema mismatch in {path}; refusing to append incompatible rows"
            )
    handle = path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(handle, fieldnames=field_list)
    if not exists:
        writer.writeheader()
        handle.flush()
    return handle, writer


def default_checkpoint(plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "run_id": plan["run_id"],
        "plan_hash": plan["plan_hash"],
        "status": "not_started",
        "next_segment_index": 0,
        "next_sample_index": 0,
        "completed_scheduled_seconds": 0.0,
        "attempt_counts": {},
        "resume_count": 0,
        "active_segment_index": None,
        "updated_utc": utc_now(),
    }


def load_checkpoint(path: Path, plan: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return default_checkpoint(plan)
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    if checkpoint.get("run_id") != plan["run_id"]:
        raise DataGenerationError("checkpoint run_id does not match plan")
    if checkpoint.get("plan_hash") != plan["plan_hash"]:
        raise DataGenerationError("checkpoint plan hash does not match plan")
    return checkpoint


def reconcile_checkpoint_from_csv(
    checkpoint: dict[str, Any],
    plan: dict[str, Any],
    raw_path: Path,
    segments_path: Path,
) -> dict[str, Any]:
    """Recover progress after a hard power loss between checkpoint writes."""
    attempt_counts = checkpoint.setdefault("attempt_counts", {})
    completed_indices: set[int] = set()
    max_sample_index = int(checkpoint.get("next_sample_index", 0)) - 1

    if segments_path.exists() and segments_path.stat().st_size > 0:
        with segments_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("run_id") != plan["run_id"]:
                    continue
                try:
                    segment_index = int(row["segment_index"])
                    attempt = int(row["segment_attempt"])
                except (KeyError, TypeError, ValueError):
                    continue
                completed_indices.add(segment_index)
                attempt_counts[str(segment_index)] = max(
                    int(attempt_counts.get(str(segment_index), 0)), attempt
                )

    if raw_path.exists() and raw_path.stat().st_size > 0:
        with raw_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("run_id") != plan["run_id"]:
                    continue
                try:
                    sample_index = int(row["sample_index"])
                    segment_index = int(row["segment_index"])
                    attempt = int(row["segment_attempt"])
                except (KeyError, TypeError, ValueError):
                    continue
                max_sample_index = max(max_sample_index, sample_index)
                attempt_counts[str(segment_index)] = max(
                    int(attempt_counts.get(str(segment_index), 0)), attempt
                )

    contiguous_complete = 0
    while contiguous_complete in completed_indices:
        contiguous_complete += 1
    next_segment = max(
        int(checkpoint.get("next_segment_index", 0)), contiguous_complete
    )
    next_segment = min(next_segment, len(plan["segments"]))
    checkpoint.update(
        {
            "next_segment_index": next_segment,
            "next_sample_index": max_sample_index + 1,
            "completed_scheduled_seconds": round(
                sum(
                    float(segment["duration_s"])
                    for segment in plan["segments"][:next_segment]
                ),
                6,
            ),
            "reconciled_from_csv_utc": utc_now(),
        }
    )
    return checkpoint


def build_segment_summary(
    *,
    run_id: str,
    session_id: str,
    segment: dict[str, Any],
    attempt: int,
    actual_previous_duty: float,
    actual_end_duty: float,
    actual_previous_leak: int,
    actual_duration_s: float,
    flow_pulses: int,
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    pressure = safe_stats(float(row["pressure_zeroed_psi"]) for row in samples)
    voltage = safe_stats(float(row["turbine_voltage_v"]) for row in samples)
    current = safe_stats(float(row["generator_current_ma"]) for row in samples)
    power = safe_stats(float(row["generator_power_mw"]) for row in samples)
    flow_lpm = (
        (flow_pulses / actual_duration_s) / FLOW_HZ_PER_LPM
        if actual_duration_s > 0
        else 0.0
    )
    target = float(segment["target_duty"])
    leak_target = int(segment.get("leak_commanded", 0))
    leak_transition_actual = (
        "onset"
        if leak_target > actual_previous_leak
        else "offset" if leak_target < actual_previous_leak else "hold"
    )
    return {
        "run_id": run_id,
        "session_id": session_id,
        "segment_index": segment["segment_index"],
        "segment_attempt": attempt,
        "plan_source": segment["source"],
        "transition_direction_plan": segment["transition_direction"],
        "transition_direction_actual": direction(actual_previous_duty, target),
        "planned_previous_pump_duty": segment["planned_previous_duty"],
        "actual_previous_pump_duty": round(actual_previous_duty, 6),
        "decision_id": segment.get("decision_id", segment["segment_index"]),
        "action_name": segment.get("action_name", "legacy_step"),
        "decision_interval_s": segment.get(
            "decision_interval_s", segment["duration_s"]
        ),
        "step_percent": segment.get("step_percent", ""),
        "boundary_event": segment.get("boundary_event", "none"),
        "goal_duty": segment.get("goal_duty", target),
        "goal_episode_id": segment.get("goal_episode_id", ""),
        "goal_reached": segment.get("goal_reached", ""),
        "hold_streak_id": segment.get("hold_streak_id", ""),
        "hold_streak_position": segment.get("hold_streak_position", ""),
        "hold_streak_length": segment.get("hold_streak_length", 0),
        "leak_pattern": segment.get("leak_pattern", "off_hold"),
        "operation_id": segment.get("operation_id", ""),
        "operation_mode": segment.get("operation_mode", ""),
        "control_profile": segment.get("control_profile", "step"),
        "operation_current": segment.get("operation_current", ""),
        "operation_target": segment.get("operation_target", target),
        "operation_time_s": segment.get("operation_time_s", segment["duration_s"]),
        "operation_delta": segment.get("operation_delta", target - actual_previous_duty),
        "operation_rate_per_s": segment.get("operation_rate_per_s", ""),
        "operation_rate_percent_per_s": segment.get(
            "operation_rate_percent_per_s", ""
        ),
        "actual_start_pump_duty": round(actual_previous_duty, 6),
        "actual_end_pump_duty": round(actual_end_duty, 6),
        "pump_duty": round(target, 6),
        "pump_percent": round(target * 100.0, 3),
        "solenoid_command": leak_target,
        "leak_commanded": leak_target,
        "leak_transition_plan": segment.get("leak_transition", "hold"),
        "leak_transition_actual": leak_transition_actual,
        "leak_episode_index": segment.get("leak_episode_index", ""),
        "leak_episode_position": segment.get("leak_episode_position", ""),
        "leak_episode_length": segment.get("leak_episode_length", ""),
        "leak_duration_class": segment.get("leak_duration_class", "none"),
        "planned_duration_s": segment["duration_s"],
        "actual_duration_s": round(actual_duration_s, 6),
        "sample_count": len(samples),
        "flow_pulses": flow_pulses,
        "mean_flow_lpm": round(flow_lpm, 6),
        "mean_pressure_psi": round(pressure[0], 6),
        "std_pressure_psi": round(pressure[1], 6),
        "min_pressure_psi": round(pressure[2], 6),
        "max_pressure_psi": round(pressure[3], 6),
        "mean_turbine_voltage_v": round(voltage[0], 6),
        "std_turbine_voltage_v": round(voltage[1], 6),
        "mean_generator_current_ma": round(current[0], 6),
        "std_generator_current_ma": round(current[1], 6),
        "mean_generator_power_mw": round(power[0], 6),
        "std_generator_power_mw": round(power[1], 6),
        "peak_generator_power_mw": round(power[3], 6),
    }


def remote_generate(args: argparse.Namespace) -> int:
    if not args.remote_output_dir or not args.remote_plan:
        raise DataGenerationError("--remote-output-dir and --remote-plan are required")

    # Do this before plan/checkpoint validation as well.  A stale output must not
    # remain energized merely because a resume file is corrupt or already done.
    force_outputs_safe()

    output_dir = Path(args.remote_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pid_path = output_dir / "runner.pid"
    if pid_path.exists():
        try:
            existing_pid = int(pid_path.read_text(encoding="utf-8").strip())
            os.kill(existing_pid, 0)
        except (OSError, ValueError):
            pid_path.unlink(missing_ok=True)
        else:
            raise DataGenerationError(
                f"run is already active on the Pi (PID {existing_pid}); "
                "refusing a second runner"
            )
    plan_path = Path(args.remote_plan)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    validate_plan(plan)
    if plan["run_id"] != args.run_id:
        raise DataGenerationError("remote --run-id does not match plan")

    stored_plan_path = output_dir / "plan.json"
    if stored_plan_path.exists():
        stored_plan = json.loads(stored_plan_path.read_text(encoding="utf-8"))
        if stored_plan.get("plan_hash") != plan["plan_hash"]:
            raise DataGenerationError("remote plan differs from existing run plan")
    else:
        atomic_write_json(stored_plan_path, plan)

    operation_commands_path = output_dir / "operation_commands.json"
    operation_commands = {
        "schema_version": 1,
        "run_id": plan["run_id"],
        "plan_hash": plan["plan_hash"],
        "schedule_seed": plan.get("seed"),
        "seed_policy": plan.get("seed_policy", "recorded"),
        "model_action_contract": ["current", "target"],
        "fixed_decision_interval_s": plan.get("configuration", {}).get(
            "decision_interval_seconds"
        ),
        "commands": plan.get("operation_commands", []),
    }
    if operation_commands_path.exists():
        stored_commands = json.loads(
            operation_commands_path.read_text(encoding="utf-8")
        )
        if stored_commands.get("plan_hash") != plan["plan_hash"]:
            raise DataGenerationError("operation_commands.json plan hash mismatch")
    else:
        atomic_write_json(operation_commands_path, operation_commands)

    checkpoint_path = output_dir / "checkpoint.json"
    metadata_path = output_dir / "metadata.json"
    raw_path = output_dir / "raw.csv"
    segments_path = output_dir / "segments.csv"
    events_path = output_dir / "events.csv"
    operation_events_path = output_dir / "operation_events.jsonl"

    checkpoint = load_checkpoint(checkpoint_path, plan)
    checkpoint = reconcile_checkpoint_from_csv(
        checkpoint, plan, raw_path, segments_path
    )
    atomic_write_json(checkpoint_path, checkpoint)
    if int(checkpoint["next_segment_index"]) >= len(plan["segments"]):
        print(
            f"Run is already complete; GPIO{PUMP_GPIO} LOW, "
            f"GPIO{SOLENOID_GPIO} LOW; nothing to resume"
        )
        return 0

    metadata: dict[str, Any]
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("plan_hash") != plan["plan_hash"]:
            raise DataGenerationError("metadata.json plan hash mismatch")
        metadata.setdefault("schedule_seed", plan.get("seed"))
        metadata.setdefault("seed_policy", plan.get("seed_policy", "recorded"))
    else:
        metadata = {
            "schema_version": 1,
            "run_id": plan["run_id"],
            "plan_hash": plan["plan_hash"],
            "schedule_seed": plan.get("seed"),
            "seed_policy": plan.get("seed_policy", "recorded"),
            "created_utc": utc_now(),
            "configuration": plan["configuration"],
            "units": {
                "time": "s",
                "flow": "L/min",
                "pressure": "PSI",
                "voltage": "V",
                "current": "mA",
                "power": "mW",
            },
            "sessions": [],
        }

    checkpoint["resume_count"] = int(checkpoint.get("resume_count", 0)) + 1
    session_index = len(metadata.get("sessions", []))
    session_id = f"session_{session_index:03d}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    session_started_utc = utc_now()
    session_started_monotonic = time.monotonic()
    session_record: dict[str, Any] = {
        "session_id": session_id,
        "session_index": session_index,
        "started_utc": session_started_utc,
        "resumed_at_segment": checkpoint["next_segment_index"],
        "status": "running",
    }
    metadata.setdefault("sessions", []).append(session_record)
    metadata["status"] = "running"
    atomic_write_json(metadata_path, metadata)

    checkpoint.update(
        {
            "status": "running",
            "active_segment_index": None,
            "updated_utc": utc_now(),
        }
    )
    atomic_write_json(checkpoint_path, checkpoint)
    pid_path.write_text(str(os.getpid()), encoding="utf-8")

    pump = flow = solenoid = None
    raw_handle = segment_handle = event_handle = operation_event_handle = None
    status = "error"
    error_message: str | None = None
    exit_code = 1
    baseline: dict[str, float] = {}
    active_segment: dict[str, Any] | None = None
    active_attempt: int | None = None
    active_operation_id: int | str | None = None
    active_operation_started_monotonic: float | None = None
    active_operation_started_utc: str | None = None
    active_operation_start_duty: float | None = None
    active_operation_start_sensor: dict[str, Any] | None = None
    active_operation_last_sensor: dict[str, Any] | None = None

    def terminate_as_interrupt(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate_as_interrupt)

    try:
        require_remote_environment()
        force_outputs_safe()
        print(
            f"Fail-safe outputs: GPIO{PUMP_GPIO} LOW, "
            f"GPIO{SOLENOID_GPIO} LOW (solenoid OFF)"
        )
        probe_i2c()

        from gpiozero import DigitalInputDevice, DigitalOutputDevice, PWMOutputDevice

        pulse_count = 0

        def count_pulse() -> None:
            nonlocal pulse_count
            pulse_count += 1

        flow = DigitalInputDevice(FLOW_GPIO, pull_up=True)
        flow.when_activated = count_pulse
        pump = PWMOutputDevice(PUMP_GPIO, frequency=1000, initial_value=0)
        solenoid = DigitalOutputDevice(SOLENOID_GPIO, initial_value=False)

        config = plan["configuration"]
        interval_s = 1.0 / float(config["sample_hz"])
        baseline_pressure: list[float] = []
        baseline_current: list[float] = []
        baseline_bus: list[float] = []
        baseline_end = time.monotonic() + float(config["baseline_seconds"])
        next_sample = time.monotonic()
        while time.monotonic() < baseline_end:
            now = time.monotonic()
            if now < next_sample:
                time.sleep(min(next_sample, baseline_end) - now)
                if time.monotonic() >= baseline_end:
                    break
            pressure = read_pressure()
            ina = read_ina219()
            baseline_pressure.append(float(pressure["pressure_psi"]))
            baseline_current.append(float(ina["current_a"]) * 1000.0)
            baseline_bus.append(float(ina["bus_voltage_v"]))
            next_sample += interval_s
        baseline = {
            "pressure_psi": mean(baseline_pressure),
            "generator_current_ma": mean(baseline_current),
            "ina_bus_voltage_v": mean(baseline_bus),
        }
        session_record["baseline"] = baseline
        atomic_write_json(metadata_path, metadata)
        print(
            "Baseline: "
            f"pressure {baseline['pressure_psi']:.3f} PSI, "
            f"current {baseline['generator_current_ma']:.3f} mA, "
            f"bus {baseline['ina_bus_voltage_v']:.3f} V"
        )

        raw_handle, raw_writer = open_append_csv(raw_path, RAW_FIELDS)
        segment_handle, segment_writer = open_append_csv(segments_path, SEGMENT_FIELDS)
        event_handle, event_writer = open_append_csv(events_path, EVENT_FIELDS)
        operation_event_handle = operation_events_path.open("a", encoding="utf-8")
        append_jsonl(
            operation_event_handle,
            {
                "schema_version": 1,
                "run_id": plan["run_id"],
                "session_id": session_id,
                "utc_time": utc_now(),
                "event": "session_start",
                "resumed_at_segment": checkpoint["next_segment_index"],
                "pump_duty": 0.0,
                "leak_commanded": 0,
            },
        )

        append_csv_row(
            event_handle,
            event_writer,
            {
                "run_id": plan["run_id"],
                "session_id": session_id,
                "utc_time": utc_now(),
                "event": "session_start",
                "segment_index": checkpoint["next_segment_index"],
                "segment_attempt": "",
                "pump_duty": 0.0,
                "message": "pump and solenoid start LOW",
            },
        )

        next_segment_index = int(checkpoint["next_segment_index"])
        remaining = plan["segments"][next_segment_index:]
        remaining_s = sum(float(item["duration_s"]) for item in remaining)
        print(
            f"Fixed-cadence operation run: segment "
            f"{next_segment_index}/{len(plan['segments'])}, "
            f"about {remaining_s / 60.0:.1f} min remaining"
        )

        rolling_pulses: deque[tuple[float, int]] = deque()
        previous_sample_time = time.monotonic()
        previous_sample_pulses = pulse_count
        sample_index = int(checkpoint["next_sample_index"])
        actual_previous_duty = 0.0
        last_actual_change_time = time.monotonic()
        actual_previous_leak = 0
        last_actual_leak_change_time = time.monotonic()

        for segment in remaining:
            active_segment = segment
            segment_index = int(segment["segment_index"])
            attempts = checkpoint.setdefault("attempt_counts", {})
            attempt = int(attempts.get(str(segment_index), 0)) + 1
            attempts[str(segment_index)] = attempt
            active_attempt = attempt
            checkpoint["active_segment_index"] = segment_index
            checkpoint["updated_utc"] = utc_now()
            atomic_write_json(checkpoint_path, checkpoint)

            target = float(segment["target_duty"])
            profile = str(segment.get("control_profile", ""))
            if profile != "step_hold":
                raise DataGenerationError(
                    f"unsupported control profile {profile!r}; "
                    "this dataset requires immediate step-and-hold"
                )
            actual_move = direction(actual_previous_duty, target)
            operation_id = segment.get("operation_id", segment_index)
            new_operation = active_operation_id != operation_id
            command_changed = new_operation and actual_move != "hold"
            leak_target = int(segment.get("leak_commanded", 0))
            if leak_target not in (0, 1):
                raise DataGenerationError("leak_commanded must be 0 or 1")
            leak_transition_actual = (
                "onset"
                if leak_target > actual_previous_leak
                else "offset" if leak_target < actual_previous_leak else "hold"
            )
            leak_changed = leak_transition_actual != "hold"
            pump.value = target
            solenoid.value = bool(leak_target)
            command_time = time.monotonic()
            if command_changed:
                last_actual_change_time = command_time
            if leak_changed:
                last_actual_leak_change_time = command_time
                append_jsonl(
                    operation_event_handle,
                    {
                        "schema_version": 1,
                        "run_id": plan["run_id"],
                        "session_id": session_id,
                        "utc_time": utc_now(),
                        "event": "leak_command_change",
                        "scheduled_elapsed_s": segment["scheduled_start_s"],
                        "segment_index": segment_index,
                        "leak_commanded": leak_target,
                        "transition": leak_transition_actual,
                        "leak_episode_index": segment.get(
                            "leak_episode_index", ""
                        ),
                        "leak_duration_class": segment.get(
                            "leak_duration_class", "none"
                        ),
                        "leak_pattern": segment.get(
                            "leak_pattern", "off_hold"
                        ),
                    },
                )

            if new_operation:
                active_operation_id = operation_id
                active_operation_started_monotonic = command_time
                active_operation_started_utc = utc_now()
                active_operation_start_duty = actual_previous_duty
                active_operation_start_sensor = None
                active_operation_last_sensor = None
                append_jsonl(
                    operation_event_handle,
                    {
                        "schema_version": 1,
                        "run_id": plan["run_id"],
                        "session_id": session_id,
                        "utc_time": active_operation_started_utc,
                        "event": "operation_command_start",
                        "operation_id": operation_id,
                        "decision_id": segment.get("decision_id", operation_id),
                        "action": segment.get("action_name", "legacy_step"),
                        "decision_interval_s": segment.get(
                            "decision_interval_s", segment["duration_s"]
                        ),
                        "step_percent": segment.get("step_percent", ""),
                        "goal_duty": segment.get("goal_duty", target),
                        "goal_episode_id": segment.get("goal_episode_id", ""),
                        "hold_streak_id": segment.get("hold_streak_id", ""),
                        "hold_streak_position": segment.get(
                            "hold_streak_position", ""
                        ),
                        "hold_streak_length": segment.get(
                            "hold_streak_length", 0
                        ),
                        "leak_pattern": segment.get(
                            "leak_pattern", "off_hold"
                        ),
                        "mode": segment.get("operation_mode", actual_move),
                        "profile": profile,
                        "current": segment.get(
                            "operation_current", actual_previous_duty
                        ),
                        "target": segment.get("operation_target", target),
                        "time_s": segment.get(
                            "operation_time_s", segment["duration_s"]
                        ),
                        "delta": segment.get(
                            "operation_delta", target - actual_previous_duty
                        ),
                        "rate_per_s": segment.get("operation_rate_per_s", ""),
                        "rate_percent_per_s": segment.get(
                            "operation_rate_percent_per_s", ""
                        ),
                        "scheduled_start_s": segment.get(
                            "operation_scheduled_start_s",
                            segment["scheduled_start_s"],
                        ),
                        "scheduled_end_s": round(
                            float(
                                segment.get(
                                    "operation_scheduled_start_s",
                                    segment["scheduled_start_s"],
                                )
                            )
                            + float(
                                segment.get(
                                    "operation_time_s", segment["duration_s"]
                                )
                            ),
                            3,
                        ),
                        "actual_start_pump_duty": round(
                            actual_previous_duty, 6
                        ),
                        "started_at_segment": segment_index,
                        "resumed_mid_operation": int(
                            not bool(segment.get("operation_starts_here", 1))
                        ),
                    },
                )

            append_csv_row(
                event_handle,
                event_writer,
                {
                    "run_id": plan["run_id"],
                    "session_id": session_id,
                    "utc_time": utc_now(),
                    "event": "segment_start",
                    "segment_index": segment_index,
                    "segment_attempt": attempt,
                    "pump_duty": target,
                    "message": (
                        f"plan={segment['transition_direction']}; actual={actual_move}; "
                        f"leak={leak_target}; duration={segment['duration_s']}s"
                    ),
                },
            )
            print(
                f"\n[{segment_index + 1:03d}/{len(plan['segments']):03d}] "
                f"{actual_previous_duty * 100:5.1f}% -> {target * 100:5.1f}% "
                f"({segment.get('action_name', actual_move)}, {profile}, "
                f"{float(segment['duration_s']):.1f}s, "
                f"{segment['source']}), leak {'ON' if leak_target else 'OFF'} "
                f"[{leak_transition_actual}]",
                flush=True,
            )

            segment_started = time.monotonic()
            segment_started_pulses = pulse_count
            deadline = segment_started + float(segment["duration_s"])
            next_due = segment_started
            segment_rows: list[dict[str, Any]] = []
            first_sample = True
            while True:
                before_wait = time.monotonic()
                if before_wait >= deadline:
                    break
                if before_wait < next_due:
                    time.sleep(min(next_due, deadline) - before_wait)
                    if time.monotonic() >= deadline:
                        break

                segment_progress = 1.0
                pump_command = target

                pressure = read_pressure()
                ina = read_ina219()
                sampled_at = time.monotonic()
                pulses_now = pulse_count
                sample_dt = sampled_at - previous_sample_time
                pulse_delta = pulses_now - previous_sample_pulses
                previous_sample_time = sampled_at
                previous_sample_pulses = pulses_now

                rolling_pulses.append((sampled_at, pulses_now))
                while (
                    len(rolling_pulses) > 1
                    and sampled_at - rolling_pulses[0][0] > 1.0
                ):
                    rolling_pulses.popleft()
                if len(rolling_pulses) > 1:
                    rolling_dt = sampled_at - rolling_pulses[0][0]
                    rolling_delta = pulses_now - rolling_pulses[0][1]
                    flow_lpm_1s = (
                        (rolling_delta / rolling_dt) / FLOW_HZ_PER_LPM
                        if rolling_dt > 0
                        else 0.0
                    )
                else:
                    flow_lpm_1s = 0.0

                segment_elapsed = sampled_at - segment_started
                since_change = sampled_at - last_actual_change_time
                since_leak_change = sampled_at - last_actual_leak_change_time
                phase = (
                    "transition"
                    if command_changed
                    and segment_elapsed < float(config["transition_seconds"])
                    else "steady"
                )
                operation_elapsed = (
                    sampled_at - active_operation_started_monotonic
                    if active_operation_started_monotonic is not None
                    else segment_elapsed
                )
                operation_time_s = float(
                    segment.get("operation_time_s", segment["duration_s"])
                )
                operation_progress = 1.0
                pressure_psi = float(pressure["pressure_psi"])
                pressure_zeroed = pressure_psi - baseline["pressure_psi"]
                current_ma = float(ina["current_a"]) * 1000.0
                current_zeroed_ma = current_ma - baseline["generator_current_ma"]
                turbine_voltage = float(ina["turbine_voltage_v"])
                power_mw = float(ina["power_w"]) * 1000.0
                power_zeroed_mw = turbine_voltage * current_zeroed_ma

                row: dict[str, Any] = {
                    "run_id": plan["run_id"],
                    "session_id": session_id,
                    "session_index": session_index,
                    "utc_time": utc_now(),
                    "scheduled_elapsed_s": round(
                        float(segment["scheduled_start_s"]) + segment_elapsed, 6
                    ),
                    "session_elapsed_s": round(
                        sampled_at - session_started_monotonic, 6
                    ),
                    "sample_index": sample_index,
                    "segment_index": segment_index,
                    "segment_attempt": attempt,
                    "plan_source": segment["source"],
                    "segment_elapsed_s": round(segment_elapsed, 6),
                    "segment_duration_s": segment["duration_s"],
                    "phase": phase,
                    "command_changed": int(first_sample and command_changed),
                    "planned_previous_pump_duty": segment["planned_previous_duty"],
                    "actual_previous_pump_duty": round(actual_previous_duty, 6),
                    "decision_id": segment.get("decision_id", operation_id),
                    "action_name": segment.get("action_name", "legacy_step"),
                    "decision_interval_s": segment.get(
                        "decision_interval_s", segment["duration_s"]
                    ),
                    "step_percent": segment.get("step_percent", ""),
                    "boundary_event": segment.get("boundary_event", "none"),
                    "goal_duty": segment.get("goal_duty", target),
                    "goal_episode_id": segment.get("goal_episode_id", ""),
                    "goal_reached": segment.get("goal_reached", ""),
                    "hold_streak_id": segment.get("hold_streak_id", ""),
                    "hold_streak_position": segment.get(
                        "hold_streak_position", ""
                    ),
                    "hold_streak_length": segment.get("hold_streak_length", 0),
                    "leak_pattern": segment.get("leak_pattern", "off_hold"),
                    "operation_id": operation_id,
                    "operation_mode": segment.get("operation_mode", actual_move),
                    "control_profile": profile,
                    "operation_current": segment.get(
                        "operation_current", actual_previous_duty
                    ),
                    "operation_target": segment.get("operation_target", target),
                    "operation_time_s": operation_time_s,
                    "operation_delta": segment.get(
                        "operation_delta", target - actual_previous_duty
                    ),
                    "operation_rate_per_s": segment.get(
                        "operation_rate_per_s", ""
                    ),
                    "operation_rate_percent_per_s": segment.get(
                        "operation_rate_percent_per_s", ""
                    ),
                    "operation_elapsed_s": round(operation_elapsed, 6),
                    "operation_progress": round(operation_progress, 6),
                    "pump_target_duty": round(target, 6),
                    "pump_target_percent": round(target * 100.0, 3),
                    "pump_duty": round(pump_command, 6),
                    "pump_percent": round(pump_command * 100.0, 3),
                    "pump_delta_actual": round(target - actual_previous_duty, 6),
                    "transition_direction_plan": segment["transition_direction"],
                    "transition_direction_actual": actual_move,
                    "seconds_since_pump_change": round(since_change, 6),
                    "solenoid_command": leak_target,
                    "leak_commanded": leak_target,
                    "leak_changed": int(first_sample and leak_changed),
                    "leak_transition_plan": segment.get("leak_transition", "hold"),
                    "leak_transition_actual": leak_transition_actual,
                    "seconds_since_leak_change": round(since_leak_change, 6),
                    "leak_episode_index": segment.get("leak_episode_index", ""),
                    "leak_episode_position": segment.get(
                        "leak_episode_position", ""
                    ),
                    "leak_episode_length": segment.get(
                        "leak_episode_length", ""
                    ),
                    "leak_duration_class": segment.get(
                        "leak_duration_class", "none"
                    ),
                    "normal_operation": int(plan.get("normal_operation", True)),
                    "needle_valve_setting": config["needle_valve_setting"],
                    "ball_valve_setting": config["ball_valve_setting"],
                    "sample_dt_s": round(sample_dt, 6),
                    "flow_pulses_total": pulses_now,
                    "flow_pulses_delta": pulse_delta,
                    "flow_lpm_1s": round(flow_lpm_1s, 6),
                    "pressure_adc_raw": pressure["raw"],
                    "pressure_adc_voltage_v": round(
                        float(pressure["adc_voltage_v"]), 8
                    ),
                    "pressure_sensor_voltage_v": round(
                        float(pressure["sensor_voltage_v"]), 8
                    ),
                    "pressure_psi": round(pressure_psi, 6),
                    "pressure_zeroed_psi": round(pressure_zeroed, 6),
                    "ina_shunt_raw": ina["shunt_raw"],
                    "ina_shunt_voltage_mv": round(
                        float(ina["shunt_voltage_mv"]), 6
                    ),
                    "ina_bus_voltage_v": round(float(ina["bus_voltage_v"]), 6),
                    "turbine_voltage_v": round(turbine_voltage, 6),
                    "generator_current_ma": round(current_ma, 6),
                    "generator_current_zeroed_ma": round(current_zeroed_ma, 6),
                    "generator_power_mw": round(power_mw, 6),
                    "generator_power_zeroed_mw": round(power_zeroed_mw, 6),
                }
                append_csv_row(raw_handle, raw_writer, row)
                segment_rows.append(row)
                if active_operation_start_sensor is None:
                    active_operation_start_sensor = sensor_state_from_row(row)
                active_operation_last_sensor = sensor_state_from_row(row)
                sample_index += 1
                first_sample = False

                if pressure_zeroed >= float(config["max_pressure_psi"]):
                    raise SafetyAbort(
                        f"pressure limit reached: {pressure_zeroed:.3f} PSI "
                        f">= {float(config['max_pressure_psi']):.3f} PSI"
                    )

                next_due += interval_s
                if next_due < sampled_at:
                    next_due = sampled_at

            actual_end_duty = target
            actual_duration = time.monotonic() - segment_started
            flow_pulses = pulse_count - segment_started_pulses
            summary = build_segment_summary(
                run_id=plan["run_id"],
                session_id=session_id,
                segment=segment,
                attempt=attempt,
                actual_previous_duty=actual_previous_duty,
                actual_end_duty=actual_end_duty,
                actual_previous_leak=actual_previous_leak,
                actual_duration_s=actual_duration,
                flow_pulses=flow_pulses,
                samples=segment_rows,
            )
            append_csv_row(segment_handle, segment_writer, summary)
            append_csv_row(
                event_handle,
                event_writer,
                {
                    "run_id": plan["run_id"],
                    "session_id": session_id,
                    "utc_time": utc_now(),
                    "event": "segment_complete",
                    "segment_index": segment_index,
                    "segment_attempt": attempt,
                    "pump_duty": target,
                    "message": (
                        f"flow={summary['mean_flow_lpm']:.3f}L/min; "
                        f"pressure={summary['mean_pressure_psi']:.3f}PSI; "
                        f"power={summary['mean_generator_power_mw']:.3f}mW"
                    ),
                },
            )
            print(
                f"     flow {summary['mean_flow_lpm']:.3f} L/min, "
                f"pressure {summary['mean_pressure_psi']:.3f} PSI, "
                f"power {summary['mean_generator_power_mw']:.3f} mW",
                flush=True,
            )

            if bool(segment.get("operation_ends_here", 1)):
                operation_finished_monotonic = time.monotonic()
                operation_finished_utc = utc_now()
                operation_actual_duration = operation_finished_monotonic - (
                    active_operation_started_monotonic
                    if active_operation_started_monotonic is not None
                    else operation_finished_monotonic
                )
                operation_actual_start = float(
                    active_operation_start_duty
                    if active_operation_start_duty is not None
                    else actual_previous_duty
                )
                operation_actual_delta = actual_end_duty - operation_actual_start
                append_jsonl(
                    operation_event_handle,
                    {
                        "schema_version": 1,
                        "run_id": plan["run_id"],
                        "session_id": session_id,
                        "utc_time": operation_finished_utc,
                        "event": "operation_command_complete",
                        "operation_id": operation_id,
                        "decision_id": segment.get("decision_id", operation_id),
                        "action": segment.get("action_name", "legacy_step"),
                        "decision_interval_s": segment.get(
                            "decision_interval_s", segment["duration_s"]
                        ),
                        "step_percent": segment.get("step_percent", ""),
                        "goal_duty": segment.get("goal_duty", target),
                        "goal_episode_id": segment.get("goal_episode_id", ""),
                        "hold_streak_id": segment.get("hold_streak_id", ""),
                        "hold_streak_position": segment.get(
                            "hold_streak_position", ""
                        ),
                        "hold_streak_length": segment.get(
                            "hold_streak_length", 0
                        ),
                        "leak_pattern": segment.get(
                            "leak_pattern", "off_hold"
                        ),
                        "mode": segment.get("operation_mode", actual_move),
                        "profile": profile,
                        "current": segment.get(
                            "operation_current", active_operation_start_duty
                        ),
                        "target": segment.get("operation_target", target),
                        "time_s": segment.get(
                            "operation_time_s", segment["duration_s"]
                        ),
                        "delta": segment.get(
                            "operation_delta",
                            target - float(active_operation_start_duty or 0.0),
                        ),
                        "rate_per_s": segment.get("operation_rate_per_s", ""),
                        "rate_percent_per_s": segment.get(
                            "operation_rate_percent_per_s", ""
                        ),
                        "scheduled_start_s": segment.get(
                            "operation_scheduled_start_s",
                            segment["scheduled_start_s"],
                        ),
                        "scheduled_end_s": round(
                            float(
                                segment.get(
                                    "operation_scheduled_start_s",
                                    segment["scheduled_start_s"],
                                )
                            )
                            + float(
                                segment.get(
                                    "operation_time_s", segment["duration_s"]
                                )
                            ),
                            3,
                        ),
                        "actual_started_utc": active_operation_started_utc,
                        "actual_finished_utc": operation_finished_utc,
                        "actual_duration_s": round(operation_actual_duration, 6),
                        "actual_start_pump_duty": round(operation_actual_start, 6),
                        "actual_end_pump_duty": round(actual_end_duty, 6),
                        "actual_delta": round(operation_actual_delta, 6),
                        "actual_rate_per_s": round(
                            operation_actual_delta / operation_actual_duration, 9
                        ),
                        "actual_rate_percent_per_s": round(
                            operation_actual_delta * 100.0
                            / operation_actual_duration,
                            6,
                        ),
                        "completed_at_segment": segment_index,
                        "start_sensor_state": active_operation_start_sensor,
                        "end_sensor_state": active_operation_last_sensor,
                    },
                )
                active_operation_id = None
                active_operation_started_monotonic = None
                active_operation_started_utc = None
                active_operation_start_duty = None
                active_operation_start_sensor = None
                active_operation_last_sensor = None

            checkpoint.update(
                {
                    "status": "running",
                    "next_segment_index": segment_index + 1,
                    "next_sample_index": sample_index,
                    "completed_scheduled_seconds": round(
                        float(checkpoint["completed_scheduled_seconds"])
                        + float(segment["duration_s"]),
                        6,
                    ),
                    "active_segment_index": None,
                    "updated_utc": utc_now(),
                }
            )
            atomic_write_json(checkpoint_path, checkpoint)
            actual_previous_duty = actual_end_duty
            actual_previous_leak = leak_target
            active_segment = None
            active_attempt = None

        status = "complete"
        exit_code = 0
    except KeyboardInterrupt:
        status = "interrupted"
        error_message = "operator interrupt"
        exit_code = 130
        print("\nInterrupted; checkpoint preserved and outputs forced LOW", file=sys.stderr)
    except SafetyAbort as exc:
        status = "safety_abort"
        error_message = str(exc)
        exit_code = 2
        print(f"\nSAFETY ABORT: {exc}", file=sys.stderr)
    except (DataGenerationError, subprocess.CalledProcessError, OSError) as exc:
        status = "error"
        error_message = str(exc)
        exit_code = 1
        print(f"\nERROR: {exc}", file=sys.stderr)
    finally:
        if pump is not None:
            try:
                pump.off()
                pump.close()
            except Exception:
                pass
        if solenoid is not None:
            try:
                solenoid.off()
                solenoid.close()
            except Exception:
                pass
        if flow is not None:
            try:
                flow.close()
            except Exception:
                pass
        force_outputs_safe()

        if operation_event_handle is not None and active_operation_id is not None:
            try:
                interrupted_at = time.monotonic()
                interrupted_duration = interrupted_at - (
                    active_operation_started_monotonic
                    if active_operation_started_monotonic is not None
                    else interrupted_at
                )
                append_jsonl(
                    operation_event_handle,
                    {
                        "schema_version": 1,
                        "run_id": plan["run_id"],
                        "session_id": session_id,
                        "utc_time": utc_now(),
                        "event": "operation_command_incomplete",
                        "operation_id": active_operation_id,
                        "status": status,
                        "mode": (
                            active_segment.get("operation_mode", "")
                            if active_segment
                            else ""
                        ),
                        "current": (
                            active_segment.get("operation_current", "")
                            if active_segment
                            else ""
                        ),
                        "target": (
                            active_segment.get("operation_target", "")
                            if active_segment
                            else ""
                        ),
                        "time_s": (
                            active_segment.get("operation_time_s", "")
                            if active_segment
                            else ""
                        ),
                        "rate_percent_per_s": (
                            active_segment.get("operation_rate_percent_per_s", "")
                            if active_segment
                            else ""
                        ),
                        "actual_started_utc": active_operation_started_utc,
                        "actual_duration_s": round(interrupted_duration, 6),
                        "actual_start_pump_duty": active_operation_start_duty,
                        "last_sensor_state": active_operation_last_sensor,
                        "message": error_message or "outputs forced LOW",
                    },
                )
            except Exception:
                pass

        if event_handle is not None:
            try:
                append_csv_row(
                    event_handle,
                    event_writer,
                    {
                        "run_id": plan["run_id"],
                        "session_id": session_id,
                        "utc_time": utc_now(),
                        "event": f"session_{status}",
                        "segment_index": (
                            active_segment["segment_index"] if active_segment else ""
                        ),
                        "segment_attempt": active_attempt or "",
                        "pump_duty": 0.0,
                        "message": error_message or "outputs forced LOW",
                    },
                )
            except Exception:
                pass

        if operation_event_handle is not None:
            try:
                append_jsonl(
                    operation_event_handle,
                    {
                        "schema_version": 1,
                        "run_id": plan["run_id"],
                        "session_id": session_id,
                        "utc_time": utc_now(),
                        "event": f"session_{status}",
                        "status": status,
                        "active_segment_index": (
                            active_segment["segment_index"]
                            if active_segment
                            else None
                        ),
                        "message": error_message or "outputs forced LOW",
                    },
                )
            except Exception:
                pass

        for handle in (
            raw_handle,
            segment_handle,
            event_handle,
            operation_event_handle,
        ):
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass

        checkpoint.update(
            {
                "status": status,
                "active_segment_index": (
                    active_segment["segment_index"] if active_segment else None
                ),
                "next_sample_index": (
                    locals().get("sample_index", checkpoint["next_sample_index"])
                ),
                "updated_utc": utc_now(),
                "error": error_message,
            }
        )
        atomic_write_json(checkpoint_path, checkpoint)

        session_record.update(
            {
                "status": status,
                "finished_utc": utc_now(),
                "elapsed_s": round(time.monotonic() - session_started_monotonic, 6),
                "error": error_message,
                "baseline": baseline or None,
            }
        )
        metadata.update(
            {
                "status": status,
                "updated_utc": utc_now(),
                "completed_segments": checkpoint["next_segment_index"],
                "total_segments": len(plan["segments"]),
                "error": error_message,
            }
        )
        atomic_write_json(metadata_path, metadata)
        pid_path.unlink(missing_ok=True)
        print(
            f"\nFail-safe shutdown: GPIO{PUMP_GPIO} LOW, "
            f"GPIO{SOLENOID_GPIO} LOW (solenoid OFF)"
        )
        print(f"Remote results: {output_dir}")
    return exit_code


def load_check_module() -> Any:
    check_path = (
        Path(__file__).resolve().parent.parent
        / "test"
        / "check"
        / "system_check.py"
    )
    spec = importlib.util.spec_from_file_location("hydro_system_check", check_path)
    if spec is None or spec.loader is None:
        raise DataGenerationError(f"Could not load SSH configuration from {check_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ssh_capture(client: Any, command: str) -> tuple[int, str, str]:
    _, stdout, stderr = client.exec_command(command, get_pty=False)
    output = stdout.read().decode("utf-8", errors="replace")
    error = stderr.read().decode("utf-8", errors="replace")
    return stdout.channel.recv_exit_status(), output, error


def stream_remote(client: Any, command: str, password: str) -> int:
    stdin, stdout, _ = client.exec_command(command, get_pty=False)
    stdin.write(password + "\n")
    stdin.flush()
    channel = stdout.channel
    while (
        not channel.exit_status_ready()
        or channel.recv_ready()
        or channel.recv_stderr_ready()
    ):
        received = False
        if channel.recv_ready():
            print(channel.recv(4096).decode("utf-8", errors="replace"), end="", flush=True)
            received = True
        if channel.recv_stderr_ready():
            print(
                channel.recv_stderr(4096).decode("utf-8", errors="replace"),
                end="",
                file=sys.stderr,
                flush=True,
            )
            received = True
        if not received:
            time.sleep(0.02)
    return channel.recv_exit_status()


def interrupt_remote(
    client: Any, remote_output_dir: str, password: str
) -> None:
    script = (
        f"pid_file={shlex.quote(remote_output_dir + '/runner.pid')}; "
        "if test -f \"$pid_file\"; then "
        "pid=$(cat \"$pid_file\"); kill -INT \"$pid\" 2>/dev/null || true; "
        "i=0; while kill -0 \"$pid\" 2>/dev/null && test $i -lt 50; do "
        "sleep 0.1; i=$((i+1)); done; fi"
    )
    command = " ".join(
        shlex.quote(value)
        for value in ["sudo", "-S", "-p", "", "sh", "-c", script]
    )
    stdin, stdout, _ = client.exec_command(command, get_pty=False)
    stdin.write(password + "\n")
    stdin.flush()
    stdout.channel.recv_exit_status()


def download_results(sftp: Any, remote_dir: str, local_dir: Path) -> list[Path]:
    local_dir.mkdir(parents=True, exist_ok=True)
    remote_names = set(sftp.listdir(remote_dir))
    downloaded: list[Path] = []
    for filename in RESULT_FILENAMES:
        if filename not in remote_names:
            continue
        local_path = local_dir / filename
        sftp.get(f"{remote_dir}/{filename}", str(local_path))
        downloaded.append(local_path)
    return downloaded


def print_plan_summary(plan: dict[str, Any]) -> None:
    stats = plan_statistics(plan)
    print(
        f"Run plan: {stats['segments']} segments, about "
        f"{stats['duration_s'] / 60.0:.1f} min, seed {plan['seed']}"
    )
    print(
        "Transitions: "
        f"UP {stats['moves']['up']}, DOWN {stats['moves']['down']}, "
        f"HOLD {stats['moves']['hold']}"
    )
    print("Sources: " + ", ".join(f"{k}={v}" for k, v in stats["sources"].items()))


def mac_generate(args: argparse.Namespace) -> int:
    try:
        import paramiko
    except ImportError as exc:
        raise DataGenerationError(
            "paramiko is missing; activate the project venv and install requirements-mac.txt"
        ) from exc

    base_dir = Path(__file__).resolve().parent
    results_root = base_dir / "results"
    if args.resume:
        run_id = args.resume
        local_result_dir = results_root / run_id
        plan_path = local_result_dir / "plan.json"
        if not plan_path.exists():
            raise DataGenerationError(f"Local resume plan not found: {plan_path}")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        validate_plan(plan)
        if plan["run_id"] != run_id:
            raise DataGenerationError("Resume directory and plan run_id differ")
        print(f"Resuming normal-operation run: {run_id}")
    else:
        run_id = datetime.now(timezone.utc).strftime("normal_%Y%m%dT%H%M%S_%fZ")
        plan = generate_plan(args, run_id)
        local_result_dir = results_root / run_id
        local_result_dir.mkdir(parents=True, exist_ok=False)
        atomic_write_json(local_result_dir / "plan.json", plan)

    print_plan_summary(plan)
    print("Solenoid command: always LOW/OFF; leak_commanded=0")
    print(f"Mac -> Raspberry Pi SSH ({args.user}@{args.host}) ...")

    check_module = load_check_module()
    password = str(check_module.PI_PASSWORD)
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    remote_status = 1
    remote_output_dir = ""
    try:
        client.connect(
            hostname=args.host,
            username=args.user,
            password=password,
            timeout=8,
            auth_timeout=8,
            banner_timeout=8,
            look_for_keys=False,
            allow_agent=False,
        )
        print("SSH connection: PASS")
        status, home, error = ssh_capture(client, "printf '%s' \"$HOME\"")
        if status != 0 or not home.strip():
            raise DataGenerationError(
                f"Could not determine Pi home directory: {error.strip()}"
            )

        remote_dir = f"{home.strip()}/{REMOTE_DATA_DIR}"
        remote_output_dir = f"{remote_dir}/results/{run_id}"
        status, _, error = ssh_capture(
            client,
            f"mkdir -p {shlex.quote(remote_dir)} {shlex.quote(remote_output_dir)}",
        )
        if status != 0:
            raise DataGenerationError(
                f"Could not create Pi data directory: {error.strip()}"
            )

        remote_script = f"{remote_dir}/normal_operation.py"
        remote_plan = f"{remote_output_dir}/incoming_plan.json"
        with client.open_sftp() as sftp:
            sftp.put(str(Path(__file__).resolve()), remote_script)
            sftp.put(str(local_result_dir / "plan.json"), remote_plan)
        print("Current normal_operation.py and plan.json upload: PASS")

        remote_args = [
            "sudo",
            "-S",
            "-p",
            "",
            "python3",
            remote_script,
            "--remote",
            "--run-id",
            run_id,
            "--remote-output-dir",
            remote_output_dir,
            "--remote-plan",
            remote_plan,
        ]
        command = " ".join(shlex.quote(value) for value in remote_args)
        print("\nRunning Pi normal-operation data generation ...\n")
        try:
            remote_status = stream_remote(client, command, password)
        except KeyboardInterrupt:
            print("\nInterrupt requested; stopping Pi process and preserving checkpoint ...")
            interrupt_remote(client, remote_output_dir, password)
            remote_status = 130

        with client.open_sftp() as sftp:
            downloaded = download_results(sftp, remote_output_dir, local_result_dir)
        print("\nDownloaded/updated results:")
        for path in downloaded:
            print(f"  {path}")
    except (OSError, paramiko.SSHException) as exc:
        raise DataGenerationError(f"Pi SSH data generation failed: {exc}") from exc
    finally:
        client.close()

    label = "COMPLETE" if remote_status == 0 else "INCOMPLETE / RESUMABLE"
    print(f"\nNORMAL-OPERATION DATA GENERATION: {label}")
    print(f"Local result directory: {local_result_dir}")
    if remote_status != 0:
        print(f"Resume with: python normal_operation.py --resume {run_id}")
    return remote_status


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-id", help=argparse.SUPPRESS)
    parser.add_argument("--remote-output-dir", help=argparse.SUPPRESS)
    parser.add_argument("--remote-plan", help=argparse.SUPPRESS)
    parser.add_argument("--host", default=PI_HOST, help=f"Pi address (default: {PI_HOST})")
    parser.add_argument("--user", default=PI_USER, help=f"Pi SSH user (default: {PI_USER})")
    parser.add_argument("--resume", metavar="RUN_ID", help="resume an existing local run")
    parser.add_argument("--dry-run", action="store_true", help="print a plan without SSH")
    parser.add_argument(
        "--segments", type=int, default=120, help="number of LHS pump targets"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SCHEDULE_SEED,
        help=f"fixed reproducible schedule seed (default: {DEFAULT_SCHEDULE_SEED})",
    )
    parser.add_argument("--min-duty", type=float, default=0.0)
    parser.add_argument("--max-duty", type=float, default=1.0)
    parser.add_argument("--min-hold-seconds", type=float, default=2.0)
    parser.add_argument("--max-hold-seconds", type=float, default=5.0)
    parser.add_argument(
        "--repeat-hold-fraction",
        type=float,
        default=0.20,
        help="fraction of repeated no-change segments",
    )
    parser.add_argument(
        "--no-anchors",
        dest="include_anchors",
        action="store_false",
        help="do not add exact minimum/maximum duty points",
    )
    parser.set_defaults(include_anchors=True)
    parser.add_argument("--sample-hz", type=float, default=10.0)
    parser.add_argument("--baseline-seconds", type=float, default=2.0)
    parser.add_argument("--transition-seconds", type=float, default=1.0)
    parser.add_argument("--max-pressure-psi", type=float, default=10.0)
    parser.add_argument("--load-ohms", type=float, default=47.0)
    parser.add_argument("--needle-valve-setting", default="closed")
    parser.add_argument("--ball-valve-setting", default="fully_open")
    args = parser.parse_args()

    if args.resume and args.remote:
        parser.error("--resume is a Mac-side option")
    if not 4 <= args.segments <= 10_000:
        parser.error("--segments must be between 4 and 10000")
    if not 0.0 <= args.min_duty < args.max_duty <= 1.0:
        parser.error("require 0 <= --min-duty < --max-duty <= 1")
    if not 1.0 <= args.min_hold_seconds <= args.max_hold_seconds <= 300.0:
        parser.error("hold duration must satisfy 1 <= min <= max <= 300 seconds")
    if not 0.0 <= args.repeat_hold_fraction <= 1.0:
        parser.error("--repeat-hold-fraction must be between 0 and 1")
    if not 1.0 <= args.sample_hz <= 20.0:
        parser.error("--sample-hz must be between 1 and 20")
    if not 0.5 <= args.baseline_seconds <= 30.0:
        parser.error("--baseline-seconds must be between 0.5 and 30")
    if not 0.0 <= args.transition_seconds <= args.max_hold_seconds:
        parser.error("--transition-seconds must be between 0 and max hold duration")
    if not 0.5 <= args.max_pressure_psi <= 100.0:
        parser.error("--max-pressure-psi must be between 0.5 and 100")
    if args.load_ohms <= 0:
        parser.error("--load-ohms must be positive")
    return args


def main() -> int:
    args = parse_args()
    try:
        if args.remote:
            return remote_generate(args)
        if args.dry_run:
            if args.resume:
                plan_path = Path(__file__).resolve().parent / "results" / args.resume / "plan.json"
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                validate_plan(plan)
            else:
                plan = generate_plan(args, "dry_run")
            print_plan_summary(plan)
            print("\nFirst 12 segments:")
            for segment in plan["segments"][:12]:
                print(
                    f"  {segment['segment_index']:03d}: "
                    f"{segment['pump_percent']:6.2f}% for {segment['duration_s']:6.2f}s "
                    f"[{segment['transition_direction']}, {segment['source']}]"
                )
            return 0
        return mac_generate(args)
    except (DataGenerationError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    if "--remote" in sys.argv:
        raise SystemExit(main())
    use_project_venv()
    from leak_generation import main as generation_main

    raise SystemExit(generation_main(scenario="normal"))
