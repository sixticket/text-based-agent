#!/usr/bin/env python3
"""Hydro testbed accuracy experiment: the frozen model drives the pump.

One file, two roles.

Mac (controller + model):
    the Pi streams sensor samples at 10 Hz without pause.  For every requested
    target power the Mac takes the latest 1-second window of that stream as the
    current state, builds the training prompt (hydro_common.format_input), calls
    the model ONCE, parses ``Pump PWM: x %`` and sends it.  The outcome is the
    1-second window that ends 2 s after the PWM was applied (the training
    definition of the steady window).  The next target is requested right then,
    so the outcome window is also the next state.  Nothing waits beyond the
    plant's own 2 s.  Invalid output holds the current PWM.  No parameter update.

Raspberry Pi (``--pi-runtime``, uploaded by the Mac):
    continuous 10 Hz sampling, PWM commands applied the moment they arrive,
    pressure safety abort, fail-safe LOW on exit.

Targets: every ordered pair of the level list is visited once (Eulerian circuit
on the complete digraph), so the result is a from-level x to-level accuracy
matrix.  Each model gets its own run directory with

    hydro_inference.csv           one row per target: state, target, PWM, outcome, error
    hydro_inference.tokens.jsonl  {idx, prompt, prompt_ids, generated_ids, raw_output}
                                  (the format three_domain/sweep_xai.py and nla/archive.py read)
    samples.jsonl                 the full 10 Hz stream
    summary.json, transition_matrix.csv, transition_heatmap.png, tracking_timeseries.png

    python run_hydro.py --self-test
    python run_hydro.py --simulate --model <final/>                       # isotonic plant, no SSH
    export HYDRO_PI_PASSWORD=...
    python run_hydro.py --model <olmo sft final/> --model <olmo sft_only final/> --model <granite sft final/>
"""

from __future__ import annotations

import argparse
import csv
import getpass
import json
import math
import os
import queue
import random
import re
import shlex
import signal
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
if "--pi-runtime" not in sys.argv:  # Mac side only; the Pi copy has no hydro_common
    from hydro_common import DEFAULT_MEASUREMENTS, STATE_KEYS, format_input, load_csv

SAMPLE_HZ = 10.0
STEADY_SECONDS = 1.0          # training: mean of the final 1 s of a 2 s operation
OUTCOME_DELAY_SECONDS = 2.0   # training: PWM applied, 2 s later the steady window ends
BASELINE_SECONDS = 2.0
MAX_PRESSURE_PSI = 10.0
MAX_NEW_TOKENS = 320
MAX_PROMPT_TOKENS = 192
DEFAULT_LEVELS = [0.05, 0.2, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
PWM_PATTERN = re.compile(r"Pump PWM:\s*([-+]?\d+(?:\.\d+)?)\s*%", re.IGNORECASE)

PI_HOST = os.environ.get("HYDRO_PI_HOST", "raspberrypi.local")
PI_USER = os.environ.get("HYDRO_PI_USER", "pi")
PI_REMOTE_DIR = os.environ.get("HYDRO_PI_REMOTE_DIR", "hydro_testbed/run_hydro")
HARDWARE_MODULE = Path(os.environ.get("HYDRO_HARDWARE_MODULE", str(ROOT / "hardware" / "normal_operation.py")))
RESULTS_DIR = ROOT / "results"


# ----------------------------------------------------------------------------- shared
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def append_jsonl(handle: Any, payload: dict[str, Any]) -> None:
    handle.write(json.dumps(payload, separators=(",", ":")) + "\n")
    handle.flush()


def parse_pwm(text: str) -> float | None:
    found = PWM_PATTERN.findall(text)
    if len(found) != 1:
        return None
    value = float(found[0])
    return value if 0.0 <= value <= 100.0 else None


def state_from_window(samples: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "current_pwm_percent": mean(s["pwm"] for s in samples),
        "current_flow_lpm": mean(s["flow"] for s in samples),
        "current_pressure_psi": mean(s["pressure"] for s in samples),
        "current_turbine_voltage_v": mean(s["voltage"] for s in samples),
        "current_generator_current_ma": mean(s["current"] for s in samples),
        "current_power_mW": mean(s["power"] for s in samples),
    }


def target_sequence(levels: list[float], repeats: int, seed: int) -> list[float]:
    """Eulerian circuit on K_n: every ordered (from, to) pair exactly once per repeat."""
    rng = random.Random(seed)
    n = len(levels)
    out: list[float] = []
    for _ in range(repeats):
        edges = {i: [j for j in range(n) if j != i] for i in range(n)}
        for i in edges:
            rng.shuffle(edges[i])
        stack, circuit = [rng.randrange(n)], []
        while stack:
            node = stack[-1]
            if edges[node]:
                stack.append(edges[node].pop())
            else:
                circuit.append(stack.pop())
        circuit.reverse()
        nodes = circuit[1:] if out and levels[circuit[0]] == out[-1] else circuit
        out.extend(levels[i] for i in nodes)
    return out


def expand_holds(targets: list[float], hold: int) -> list[float]:
    """Each target requested `hold` times in a row; every request starts from the state it finds."""
    return [t for t in targets for _ in range(max(1, hold))]


# ----------------------------------------------------------------------------- Raspberry Pi
def run_pi() -> int:
    """Continuous sampler.  stdin: {"type":"pwm","value":x} | {"type":"stop"}.  stdout: JSON lines."""
    import normal_operation as hw  # uploaded next to this file

    commands: queue.Queue[dict[str, Any]] = queue.Queue()
    stop = threading.Event()

    def read_stdin() -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                cmd = json.loads(line)
            except json.JSONDecodeError:
                continue  # e.g. the sudo password line echoed into stdin
            if isinstance(cmd, dict):
                commands.put(cmd)
        stop.set()

    def interrupt(_s: int, _f: Any) -> None:
        stop.set()

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    threading.Thread(target=read_stdin, daemon=True).start()
    hw.force_outputs_safe()
    pump = flow = solenoid = None
    pulses = 0

    def count_pulse() -> None:
        nonlocal pulses
        pulses += 1

    try:
        hw.require_remote_environment()
        from gpiozero import DigitalInputDevice, DigitalOutputDevice, PWMOutputDevice

        flow = DigitalInputDevice(hw.FLOW_GPIO, pull_up=True)
        flow.when_activated = count_pulse
        pump = PWMOutputDevice(hw.PUMP_GPIO, frequency=1000, initial_value=0)
        solenoid = DigitalOutputDevice(hw.SOLENOID_GPIO, initial_value=False)  # leak valve stays closed
        # baseline (pump off)
        p0, i0 = [], []
        for _ in range(int(BASELINE_SECONDS * SAMPLE_HZ)):
            p0.append(float(hw.read_pressure()["pressure_psi"]))
            i0.append(float(hw.read_ina219()["current_a"]) * 1000.0)
            time.sleep(1.0 / SAMPLE_HZ)
        base_p, base_i = mean(p0), mean(i0)
        emit({"type": "ready", "baseline_pressure_psi": base_p, "baseline_current_ma": base_i})
        pwm = 0.0
        started = time.monotonic()
        rolling: deque[tuple[float, int]] = deque()
        k = 0
        while not stop.is_set():
            deadline = started + k / SAMPLE_HZ
            now = time.monotonic()
            if now < deadline:
                time.sleep(deadline - now)
            # apply every pending command before sampling
            while True:
                try:
                    cmd = commands.get_nowait()
                except queue.Empty:
                    break
                if cmd.get("type") == "stop":
                    stop.set()
                elif cmd.get("type") == "pwm":
                    value = float(cmd["value"])
                    if not 0.0 <= value <= 100.0:
                        raise ValueError(f"PWM {value} outside 0-100")
                    pwm = value
                    pump.value = pwm / 100.0
                    emit({"type": "applied", "t": time.monotonic() - started, "pwm": pwm, "request_id": cmd.get("request_id")})
                else:
                    emit({"type": "warning", "message": f"ignored command {cmd}"})
            if stop.is_set():
                break
            t = time.monotonic()
            pressure = float(hw.read_pressure()["pressure_psi"]) - base_p
            ina = hw.read_ina219()
            current = float(ina["current_a"]) * 1000.0 - base_i
            voltage = float(ina["turbine_voltage_v"])
            rolling.append((t, pulses))
            while len(rolling) > 1 and rolling[1][0] <= t - 1.0:
                rolling.popleft()
            t0, n0 = rolling[0]
            flow_lpm = (pulses - n0) / (t - t0) / hw.FLOW_HZ_PER_LPM if t > t0 else 0.0
            emit({"type": "sample", "t": t - started, "pwm": pwm, "flow": flow_lpm, "pressure": pressure,
                  "voltage": voltage, "current": current, "power": voltage * current})
            if pressure >= MAX_PRESSURE_PSI:
                raise hw.SafetyAbort(f"pressure {pressure:.3f} PSI reached the limit")
            k += 1
        emit({"type": "complete"})
        return 0
    except Exception as error:
        emit({"type": "error", "error_type": type(error).__name__, "message": str(error)})
        return 1
    finally:
        hw.force_outputs_safe()
        for dev in (pump, solenoid, flow):
            if dev is not None:
                try:
                    if dev is pump:
                        dev.value = 0
                    elif dev is solenoid:
                        dev.off()
                    dev.close()
                except Exception:
                    pass
        print("Fail-safe shutdown: pump LOW, solenoid LOW", file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------- plants (Mac side)
class PiPlant:
    """SSH to the Pi, upload this file + hardware module, stream samples, send PWM."""

    def __init__(self, password: str, run_dir: Path) -> None:
        import paramiko

        if not HARDWARE_MODULE.is_file():
            raise FileNotFoundError(f"hardware module not found: {HARDWARE_MODULE}")
        self.client = paramiko.SSHClient()
        self.client.load_system_host_keys()
        self.client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        self.client.connect(PI_HOST, username=PI_USER, password=password, timeout=8, auth_timeout=8,
                            banner_timeout=8, look_for_keys=False, allow_agent=False)
        _, out, _ = self.client.exec_command("printf '%s' \"$HOME\"")
        home = out.read().decode().strip()
        remote = f"{home}/{PI_REMOTE_DIR}"
        self.client.exec_command(f"mkdir -p {shlex.quote(remote)}")[1].channel.recv_exit_status()
        with self.client.open_sftp() as sftp:
            sftp.put(str(Path(__file__).resolve()), f"{remote}/run_hydro.py")
            sftp.put(str(HARDWARE_MODULE), f"{remote}/normal_operation.py")
        cmd = " ".join(shlex.quote(v) for v in ["sudo", "-S", "-p", "", "python3", f"{remote}/run_hydro.py", "--pi-runtime"])
        self.stdin, self.stdout, stderr = self.client.exec_command(cmd, get_pty=False)
        self.stdin.write(password + "\n")
        self.stdin.flush()
        self.messages: queue.Queue[dict[str, Any]] = queue.Queue()
        self.samples: deque[dict[str, Any]] = deque(maxlen=int(SAMPLE_HZ * 600))
        self.sample_log = (run_dir / "samples.jsonl").open("w", encoding="utf-8")
        self.stderr_log = (run_dir / "pi_stderr.log").open("w", encoding="utf-8")
        self.lock = threading.Lock()
        self.failed: dict[str, Any] | None = None
        threading.Thread(target=self._read, args=(self.stdout,), daemon=True).start()
        threading.Thread(target=self._read_err, args=(stderr,), daemon=True).start()
        self._wait("ready", timeout=30)
        self.remote = remote

    def _read(self, stream: Any) -> None:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                msg = {"type": "protocol_error", "line": line}
            if msg.get("type") == "sample":
                with self.lock:
                    self.samples.append(msg)
                append_jsonl(self.sample_log, msg)
            else:
                if msg.get("type") in {"error", "protocol_error"}:
                    self.failed = msg
                self.messages.put(msg)
        self.messages.put({"type": "eof"})

    def _read_err(self, stream: Any) -> None:
        for line in stream:
            self.stderr_log.write(line)
            self.stderr_log.flush()

    def _wait(self, kind: str, timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(f"timed out waiting for Pi '{kind}'")
            msg = self.messages.get(timeout=remaining)
            if msg.get("type") == kind:
                return msg
            if msg.get("type") in {"error", "protocol_error", "eof"}:
                raise RuntimeError(f"Pi runtime {msg}")

    def latest_time(self) -> float:
        with self.lock:
            return self.samples[-1]["t"] if self.samples else 0.0

    def window(self, t_end: float, seconds: float = STEADY_SECONDS) -> list[dict[str, Any]]:
        """Samples with t in (t_end - seconds, t_end]; blocks until the stream reaches t_end."""
        while self.latest_time() < t_end:
            if self.failed:
                raise RuntimeError(f"Pi runtime {self.failed}")
            time.sleep(0.02)
        with self.lock:
            return [s for s in self.samples if t_end - seconds < s["t"] <= t_end]

    def apply(self, pwm: float, request_id: int) -> float:
        self.stdin.write(json.dumps({"type": "pwm", "value": pwm, "request_id": request_id}) + "\n")
        self.stdin.flush()
        return float(self._wait("applied", timeout=10)["t"])

    def close(self) -> None:
        try:
            self.stdin.write('{"type":"stop"}\n')
            self.stdin.flush()
            self.stdout.channel.recv_exit_status()
        except Exception:
            pass
        self.client.close()
        self.sample_log.close()
        self.stderr_log.close()


class SimPlant:
    """Isotonic PWM->power fit on the measurement table, first-order lag, noise. Same interface."""

    def __init__(self, run_dir: Path, seed: int = 42) -> None:
        import numpy as np
        from sklearn.isotonic import IsotonicRegression

        rows = load_csv(DEFAULT_MEASUREMENTS)
        pwm = np.array([float(r["Input_Pump_PWM_percent"]) for r in rows])
        self.fits = {}
        for key, col in (("power", "Output_Electrical_Power_mW"), ("flow", "Output_Flow_LPM"),
                         ("pressure", "Output_Pressure_PSI"), ("voltage", "Output_Turbine_Voltage_V"),
                         ("current", "Output_Generator_Current_mA")):
            y = np.array([float(r[col]) for r in rows])
            self.fits[key] = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(pwm, y)
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.pwm = 0.0
        self.state = {k: 0.0 for k in self.fits}
        self.samples: deque[dict[str, Any]] = deque(maxlen=6000)
        self.sample_log = (run_dir / "samples.jsonl").open("w", encoding="utf-8")
        self._advance(BASELINE_SECONDS)

    def _advance(self, seconds: float) -> None:
        for _ in range(int(round(seconds * SAMPLE_HZ))):
            self.t += 1.0 / SAMPLE_HZ
            for k, fit in self.fits.items():
                goal = float(fit.predict([self.pwm])[0])
                self.state[k] += (goal - self.state[k]) * 0.35  # ~1 s time constant at 10 Hz
            s = {"type": "sample", "t": round(self.t, 3), "pwm": self.pwm,
                 **{k: v + float(self.rng.normal(0, 0.01 * max(abs(v), 0.05))) for k, v in self.state.items()}}
            self.samples.append(s)
            append_jsonl(self.sample_log, s)

    def latest_time(self) -> float:
        return self.t

    def window(self, t_end: float, seconds: float = STEADY_SECONDS) -> list[dict[str, Any]]:
        if self.t < t_end:
            self._advance(t_end - self.t)
        return [s for s in self.samples if t_end - seconds < s["t"] <= t_end + 1e-9]

    def apply(self, pwm: float, request_id: int) -> float:
        self.pwm = pwm
        return self.t

    def close(self) -> None:
        self.sample_log.close()


# ----------------------------------------------------------------------------- model
class Model:
    def __init__(self, model_dir: Path) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        if torch.cuda.is_available():
            self.device, dtype = torch.device("cuda"), torch.bfloat16
        elif torch.backends.mps.is_available():
            self.device, dtype = torch.device("mps"), torch.float16
        else:
            self.device, dtype = torch.device("cpu"), torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, trust_remote_code=True,
                                                          low_cpu_mem_usage=True).to(self.device).eval()
        self.model_dir = str(model_dir)

    def __call__(self, prompt: str) -> dict[str, Any]:
        torch = self.torch
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
        prompt_ids = enc["input_ids"][0].tolist()
        if len(prompt_ids) > MAX_PROMPT_TOKENS:
            raise ValueError("prompt exceeds the token budget; format drift?")
        started = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**enc.to(self.device), max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                      pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.tokenizer.eos_token_id)
        seconds = time.perf_counter() - started
        generated_ids = out[0, len(prompt_ids):].tolist()
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        return {"prompt_ids": prompt_ids, "generated_ids": generated_ids, "raw_output": text,
                "pwm": parse_pwm(text), "model_seconds": seconds}


# ----------------------------------------------------------------------------- experiment
def run_one(model: Model, plant: Any, targets: list[float], run_dir: Path) -> dict[str, Any]:
    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover
        def tqdm(x, **k):
            return x

    fields = ["idx", "target_power_mW", *STATE_KEYS, "from_level_mW", "hold_index", "predicted_pwm_percent", "applied_pwm_percent",
              "parse_success", "state_t_end", "applied_t", "outcome_t_end", "measured_power_mW", "measured_power_std_mW",
              "measured_flow_lpm", "measured_pressure_psi", "measured_turbine_voltage_v", "measured_generator_current_ma",
              "error_mW", "model_seconds", "raw_output"]
    rows: list[dict[str, Any]] = []
    csv_handle = (run_dir / "hydro_inference.csv").open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_handle, fieldnames=fields)
    writer.writeheader()
    tok_handle = (run_dir / "hydro_inference.tokens.jsonl").open("w", encoding="utf-8")
    status = "error"
    current_pwm = 0.0
    from_level = 0.0  # pump stopped before the first request
    try:
        # initial state: pump off, wait one steady window so the state is a real measurement
        t_end = plant.latest_time() + STEADY_SECONDS
        window = plant.window(t_end)
        hold_index = 0
        for idx, target in enumerate(tqdm(targets, desc=run_dir.name, unit="target")):
            hold_index = hold_index + 1 if idx and target == targets[idx - 1] else 0
            state = state_from_window(window)
            prompt = format_input(target, state)
            result = model(prompt)
            valid = result["pwm"] is not None
            applied = result["pwm"] if valid else current_pwm
            t_applied = plant.apply(applied, idx)
            current_pwm = applied
            outcome_end = t_applied + OUTCOME_DELAY_SECONDS
            outcome = plant.window(outcome_end)
            power = [s["power"] for s in outcome]
            row = {
                "idx": idx, "target_power_mW": target, **{k: round(v, 6) for k, v in state.items()},
                "from_level_mW": from_level, "hold_index": hold_index, "predicted_pwm_percent": "" if not valid else result["pwm"],
                "applied_pwm_percent": applied, "parse_success": valid, "state_t_end": round(t_end, 3),
                "applied_t": round(t_applied, 3), "outcome_t_end": round(outcome_end, 3),
                "measured_power_mW": round(mean(power), 6), "measured_power_std_mW": round(pstdev(power), 6) if len(power) > 1 else 0.0,
                "measured_flow_lpm": round(mean(s["flow"] for s in outcome), 6),
                "measured_pressure_psi": round(mean(s["pressure"] for s in outcome), 6),
                "measured_turbine_voltage_v": round(mean(s["voltage"] for s in outcome), 6),
                "measured_generator_current_ma": round(mean(s["current"] for s in outcome), 6),
                "error_mW": round(mean(power) - target, 6), "model_seconds": round(result["model_seconds"], 3),
                "raw_output": result["raw_output"].replace("\n", "\\n"),
            }
            rows.append(row)
            writer.writerow(row)
            csv_handle.flush()
            append_jsonl(tok_handle, {"idx": idx, "prompt": prompt, "prompt_ids": result["prompt_ids"],
                                      "generated_ids": result["generated_ids"], "raw_output": result["raw_output"]})
            window, t_end = outcome, outcome_end
            if target != from_level:
                from_level = target
        status = "complete"
    except KeyboardInterrupt:
        status = "interrupted"
    finally:
        csv_handle.close()
        tok_handle.close()
        plant.close()
    return summarize(rows, targets, run_dir, status, model.model_dir)


def summarize(rows: list[dict[str, Any]], targets: list[float], run_dir: Path, status: str, model_dir: str) -> dict[str, Any]:
    import numpy as np

    levels = sorted(set(targets))
    err = np.array([r["error_mW"] for r in rows]) if rows else np.array([])
    first = [r for r in rows if r["hold_index"] == 0]
    ups = [r["error_mW"] for r in first if r["target_power_mW"] > r["from_level_mW"]]
    downs = [r["error_mW"] for r in first if r["target_power_mW"] < r["from_level_mW"]]
    tol = 0.2
    settle: list[float | None] = []
    i = 0
    while i < len(rows):
        j = i
        while j + 1 < len(rows) and rows[j + 1]["hold_index"] > 0:
            j += 1
        seg = rows[i:j + 1]
        hit = next((k for k, r in enumerate(seg) if abs(r["error_mW"]) <= tol), None)
        settle.append(None if hit is None else (seg[hit]["outcome_t_end"] - seg[0]["state_t_end"]))
        i = j + 1
    summary = {
        "status": status, "model": model_dir, "requests": len(rows), "levels_mW": levels,
        "invalid_outputs": int(sum(not r["parse_success"] for r in rows)),
        "saturated_requests": int(sum(float(r["applied_pwm_percent"]) >= 99.0 for r in rows)),
        "power_error_mW": {
            "MAE": float(np.abs(err).mean()) if len(err) else None,
            "RMSE": float(np.sqrt((err ** 2).mean())) if len(err) else None,
            "median": float(np.median(np.abs(err))) if len(err) else None,
            "max": float(np.abs(err).max()) if len(err) else None,
            "bias": float(err.mean()) if len(err) else None,
        },
        "first_request_after_change": {
            "n": len(first),
            "MAE_mW": float(np.mean([abs(r["error_mW"]) for r in first])) if first else None,
            "MAE_up_mW": float(np.mean(np.abs(ups))) if ups else None,
            "MAE_down_mW": float(np.mean(np.abs(downs))) if downs else None,
        },
        "settling": {
            "tolerance_mW": tol, "segments": len(settle),
            "settled_fraction": float(np.mean([s is not None for s in settle])) if settle else None,
            "median_settling_s": float(np.median([s for s in settle if s is not None])) if any(s is not None for s in settle) else None,
            "max_settling_s": float(np.max([s for s in settle if s is not None])) if any(s is not None for s in settle) else None,
        },
        "model_seconds": {"mean": float(np.mean([r["model_seconds"] for r in rows])) if rows else None,
                          "max": float(np.max([r["model_seconds"] for r in rows])) if rows else None},
        "parameters_updated": False,
    }
    # from x to matrix of |error|
    mat = np.full((len(levels), len(levels)), np.nan)
    cells: dict[tuple[int, int], list[float]] = {}
    for r in first:
        if r["from_level_mW"] in levels:
            cells.setdefault((levels.index(r["from_level_mW"]), levels.index(r["target_power_mW"])), []).append(abs(r["error_mW"]))
    for (i, j), v in cells.items():
        mat[i, j] = float(np.mean(v))
    with (run_dir / "transition_matrix.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["from_mW \\ to_mW", *levels])
        for i, lv in enumerate(levels):
            w.writerow([lv, *["" if np.isnan(v) else f"{v:.4f}" for v in mat[i]]])
    summary["worst_transitions"] = [
        {"from": levels[i], "to": levels[j], "abs_error_mW": round(float(np.nanmean(v)), 3)}
        for (i, j), v in sorted(cells.items(), key=lambda kv: -float(np.mean(kv[1])))[:5]
    ]
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if rows:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(6.2, 5.2))
            im = ax.imshow(mat, cmap="Blues", vmin=0, origin="lower")
            ax.set_xticks(range(len(levels)), [f"{v:g}" for v in levels], fontsize=8)
            ax.set_yticks(range(len(levels)), [f"{v:g}" for v in levels], fontsize=8)
            ax.set_xlabel("requested target (mW)")
            ax.set_ylabel("level before the request (mW)")
            ax.set_title(f"{run_dir.name}\n|measured - target| (mW), one model call per request", fontsize=9)
            vmax = float(np.nanmax(mat))
            for i in range(len(levels)):
                for j in range(len(levels)):
                    if not np.isnan(mat[i, j]):
                        ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=6,
                                color="white" if mat[i, j] > 0.6 * vmax else "#222")
            ax.spines[:].set_visible(False)
            fig.colorbar(im, ax=ax, shrink=0.8, label="mW")
            fig.savefig(run_dir / "transition_heatmap.png", dpi=200, bbox_inches="tight")
            plt.close(fig)
            # Fig. 5 b-d: setpoint and measured power, applied PWM, tracking error over run time
            t = [r["outcome_t_end"] for r in rows]
            fig, axes = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True)
            axes[0].step([r["state_t_end"] for r in rows], [r["target_power_mW"] for r in rows], where="post", color="#666", lw=1.2, label="requested")
            axes[0].plot(t, [r["measured_power_mW"] for r in rows], color="#1f5fa8", lw=1.5, label="measured")
            axes[0].set_ylabel("power (mW)")
            axes[0].legend(frameon=False, fontsize=8)
            axes[1].step(t, [r["applied_pwm_percent"] for r in rows], where="post", color="#1f5fa8", lw=1.5)
            axes[1].set_ylabel("pump PWM (%)")
            axes[2].plot(t, [r["error_mW"] for r in rows], color="#1f5fa8", lw=1.2)
            axes[2].axhline(0, color="#999", lw=0.8)
            axes[2].set_ylabel("error (mW)")
            axes[2].set_xlabel("run time (s)")
            for ax in axes:
                ax.spines[["top", "right"]].set_visible(False)
            fig.suptitle(f"{run_dir.name}: frozen model, one call per request", fontsize=9)
            fig.savefig(run_dir / "tracking_timeseries.png", dpi=200, bbox_inches="tight")
            plt.close(fig)
        except Exception as error:  # plotting must never lose a run
            summary["plot_error"] = str(error)
    return summary


# ----------------------------------------------------------------------------- CLI
def self_test() -> dict[str, Any]:
    seq = target_sequence(DEFAULT_LEVELS, 1, 42)
    pairs = {(a, b) for a, b in zip(seq, seq[1:])}
    assert len(seq) == 91 and len(pairs) == 90 and all(a != b for a, b in zip(seq, seq[1:]))
    window = [{"pwm": 43.643, "flow": 0.0, "pressure": 0.0, "voltage": 0.0, "current": 0.0, "power": 0.000042}] * 10
    prompt = format_input(6.0, state_from_window(window))
    assert "Current Pump PWM: 43.643 %" in prompt and prompt.endswith("\n\n")
    assert parse_pwm("[Required Parameters]\nPump PWM: 72.155 %\n") == 72.155 and parse_pwm("Pump PWM: 120 %") is None
    return {"status": "SELF-TEST PASS", "targets": len(seq), "example_prompt": prompt}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, action="append", help="final/ directory; repeat for several models (run in order)")
    parser.add_argument("--levels", default=",".join(str(v) for v in DEFAULT_LEVELS))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--hold", type=int, default=5, help="consecutive requests of the same target (settling)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--simulate", action="store_true", help="isotonic plant on the Mac; no SSH, no GPIO")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--yes", action="store_true", help="skip the hardware confirmation prompt")
    parser.add_argument("--pi-runtime", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.pi_runtime:
        return run_pi()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return 0
    if not args.model:
        raise SystemExit("--model <final/> is required (repeat for several models)")
    for m in args.model:
        if not (m / "config.json").is_file():
            raise SystemExit(f"not a model directory: {m}")
    levels = sorted(float(v) for v in args.levels.split(","))
    targets = expand_holds(target_sequence(levels, args.repeats, args.seed), args.hold)
    print(json.dumps({"models": [str(m) for m in args.model], "levels_mW": levels, "requests_per_model": len(targets),
                      "plant_seconds_per_model": len(targets) * OUTCOME_DELAY_SECONDS, "simulate": args.simulate}, indent=2), flush=True)
    password = None
    if not args.simulate:
        secret = ROOT / ".pi_password"  # one line, created by the operator; never committed
        password = (os.environ.get("HYDRO_PI_PASSWORD")
                    or (secret.read_text(encoding="utf-8").strip() if secret.is_file() else "")
                    or getpass.getpass(f"Password for {PI_USER}@{PI_HOST}: "))
        if not args.yes and not secret.is_file():
            print("Check reservoir, return path, electronics and Pi connection. Type RUN to start: ", end="", flush=True)
            if input().strip() != "RUN":
                print("Cancelled; no SSH or GPIO command was made")
                return 1
    ok = True
    for model_dir in args.model:
        name = "_".join(p for p in model_dir.resolve().parts[-4:] if p not in {"final", "trained_model"})
        run_dir = RESULTS_DIR / datetime.now(timezone.utc).strftime(f"{'sim' if args.simulate else 'hw'}_{name}_%Y%m%dT%H%M%SZ")
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "run_config.json").write_text(json.dumps({
            "model": str(model_dir), "levels_mW": levels, "repeats": args.repeats, "hold": args.hold, "seed": args.seed, "targets": targets,
            "simulate": args.simulate, "pi_host": None if args.simulate else PI_HOST, "formulation": "state_conditioned_v3",
            "steady_seconds": STEADY_SECONDS, "outcome_delay_seconds": OUTCOME_DELAY_SECONDS, "utc": utc_now()}, indent=2) + "\n")
        try:  # connect first so a wrong password fails before the model is loaded
            plant = SimPlant(run_dir, args.seed) if args.simulate else PiPlant(password or "", run_dir)
        except Exception as error:
            time.sleep(0.5)
            err_log = run_dir / "pi_stderr.log"
            tail = err_log.read_text(encoding="utf-8")[-2000:] if err_log.is_file() else ""
            raise SystemExit(f"Pi connection failed ({type(error).__name__}: {error}).\n"
                             f"Pi stderr ({err_log}):\n{tail}") from error
        model = Model(model_dir)
        summary = run_one(model, plant, targets, run_dir)
        print(json.dumps(summary, indent=2), flush=True)
        print(f"Result: {run_dir}", flush=True)
        ok = ok and summary["status"] == "complete"
        del model
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
