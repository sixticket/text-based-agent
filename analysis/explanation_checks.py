"""Checks of the generated explanations and of closed-loop PWM changes.

Reproduces the numbers in the Results subsection "Commands are accompanied by reviewable
physical rationales" and the PWM-change statements in the closed-loop subsection.

    Turbine    the action values restated in the explanation against the executed command,
               and the stated thermal input against fuel flow x LHV x boiler efficiency
    Generator  the PWM restated in the explanation against the applied command, and the
               stated voltage and current against the values measured after actuation
    Reactor    the stated final fuel temperature and minimum coolant temperature against
               the PyRK execution of the same command
    Closed loop  direction of PWM changes between successive requests at the same target

The script reads only files in this repository and needs no third-party package.

Usage:  python analysis/explanation_checks.py
Output: results/explanations/explanation_checks.json
"""
import csv
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "explanations" / "explanation_checks.json"
SIM = ROOT / "results" / "simulation"
HW = ROOT / "hydro_testbed" / "results"

HARDWARE_RUNS = {
    "joint_olmo": "hw_three_domain_state_olmo_sft_20260915T235206Z",
    "joint_granite": "hw_three_domain_state_granite_sft_20260916T014049Z",
    "generator_only_olmo": "hw_hydro_sft_20260916T040920Z",
}

NUM = r"(\d+(?:\.\d+)?)"
LHV_MJ_PER_KG = 50.0
BOILER_EFFICIENCY = 0.90
TOP_TURBINE_BIN = "24"          # 218.4 to 225 MW, not part of the evaluation
ERROR_THRESHOLD_MW = 0.1        # closed loop: previous error above which a PWM change is counted

csv.field_size_limit(sys.maxsize)


def load(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def numbers_in(text):
    return [float(v) for v in re.findall(NUM, text)]


def restated(value, text):
    return any(abs(v - value) < 1e-9 for v in numbers_in(text))


def mae(values):
    return statistics.mean(abs(v) for v in values)


def max_abs(values):
    return max(abs(v) for v in values)


def turbine():
    rows = [r for r in load(SIM / "joint_olmo" / "inference" / "gas_inference_sweep.csv")
            if r["bin_idx"] != TOP_TURBINE_BIN]
    action_restated, thermal_pct = 0, []
    for r in rows:
        explanation = r["raw_output"].split("[Required Parameters]")[0]
        fuel, feed = float(r["Fuel_Flow_kg_s"]), float(r["Feedwater_Flow_kg_s"])
        action_restated += restated(fuel, explanation) and restated(feed, explanation)
        stated = re.search(r"approximately " + NUM + r" MW", explanation)
        if stated:
            implied = fuel * LHV_MJ_PER_KG * BOILER_EFFICIENCY
            thermal_pct.append((float(stated.group(1)) - implied) / implied * 100)
    return {
        "requests": len(rows),
        "action_values_restated_and_equal": action_restated,
        "thermal_input_stated": len(thermal_pct),
        "thermal_input_discrepancy_pct_mean": mae(thermal_pct),
        "thermal_input_discrepancy_pct_max": max_abs(thermal_pct),
    }


def generator(run):
    rows = load(HW / run / "hydro_inference.csv")
    state_keys = ["current_flow_lpm", "current_pressure_psi", "current_turbine_voltage_v",
                  "current_generator_current_ma", "current_power_mW"]
    pwm_restated, dv, di, cites_state = 0, [], [], 0
    for r in rows:
        explanation = r["raw_output"].replace("\\n", "\n").split("[Required Parameters]")[0]
        pwm = float(r["predicted_pwm_percent"])
        pwm_restated += any(abs(float(v) - pwm) < 1e-9 for v in re.findall(NUM + r"\s*%", explanation))
        voltage = re.search(r"voltage of " + NUM + r"\s*V", explanation)
        current = re.search(r"current of " + NUM + r"\s*mA", explanation)
        if voltage and current:
            dv.append(float(voltage.group(1)) - float(r["measured_turbine_voltage_v"]))
            di.append(float(current.group(1)) - float(r["measured_generator_current_ma"]))
        decimals = [float(v) for v in re.findall(r"\d+\.\d+", explanation)]
        cites_state += any(abs(v - float(r[k])) < 1e-9 for k in state_keys for v in decimals)
    return {
        "requests": len(rows),
        "pwm_restated_and_equal": pwm_restated,
        "voltage_and_current_stated": len(dv),
        "voltage_MAE_V": mae(dv),
        "current_MAE_mA": mae(di),
        "explanations_citing_a_current_state_value": cites_state,
    }


def reactor():
    sweep = load(SIM / "joint_olmo" / "inference" / "nuclear_inference_sweep.csv")
    executed = {r["idx"]: r for r in load(SIM / "joint_olmo" / "validation" / "nuclear_validation_results.csv")}
    fuel = [float(r["T_fuel_final_C"]) - float(executed[r["idx"]]["pyrk_T_fuel_final_C"]) for r in sweep]
    cool = [float(r["T_cool_min_C"]) - float(executed[r["idx"]]["pyrk_T_cool_min_C"]) for r in sweep]
    rationales = {re.search(r"\[Reasoning\](.*?)\[Parameters\]", r["raw_output"], re.S).group(1).strip()
                  for r in sweep}
    return {
        "requests": len(sweep),
        "final_fuel_temperature_MAE_C": mae(fuel),
        "final_fuel_temperature_max_error_C": max_abs(fuel),
        "minimum_coolant_temperature_MAE_C": mae(cool),
        "minimum_coolant_temperature_max_error_C": max_abs(cool),
        "distinct_rationale_texts": len(rationales),
        "assessment_lines": dict(Counter(r["assessment"] for r in sweep)),
    }


def closed_loop(run):
    rows = load(HW / run / "hydro_inference.csv")
    segments = []
    for r in rows:
        if r["hold_index"] == "0":
            segments.append([])
        segments[-1].append(r)
    reducing = increasing = 0
    for seg in segments:
        for prev, cur in zip(seg, seg[1:]):
            change = float(cur["predicted_pwm_percent"]) - float(prev["predicted_pwm_percent"])
            error = float(prev["error_mW"])          # measured minus target
            if change != 0 and abs(error) > ERROR_THRESHOLD_MW:
                if (change < 0) == (error > 0):
                    reducing += 1
                else:
                    increasing += 1
    held = [s for s in segments if len({r["predicted_pwm_percent"] for r in s}) == 1]
    changed = [s for s in segments if len({r["predicted_pwm_percent"] for r in s}) > 1]

    def by_position(group):
        return [mae(float(s[k]["error_mW"]) for s in group) for k in range(len(group[0]))]

    return {
        "segments": len(segments),
        "pwm_changes_after_error_above_threshold": reducing + increasing,
        "error_reducing_changes": reducing,
        "error_increasing_changes": increasing,
        "segments_with_a_pwm_change": len(changed),
        "segments_with_pwm_held": len(held),
        "MAE_by_request_position_changed_mW": by_position(changed),
        "MAE_by_request_position_held_mW": by_position(held),
    }


def main():
    result = {
        "turbine_joint_olmo": turbine(),
        "reactor_joint_olmo": reactor(),
        "generator": {name: generator(run) for name, run in HARDWARE_RUNS.items()},
        "closed_loop": {name: closed_loop(run) for name, run in HARDWARE_RUNS.items()},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
