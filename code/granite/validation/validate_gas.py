"""Validate Granite gas-control actions with the PyXSteam forward simulator."""

import csv
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from pyXSteam.XSteam import XSteam
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from granite_config import INFERENCE_DIR, VALIDATION_DIR


INPUT_CSV = INFERENCE_DIR / "gas_inference_sweep.csv"
OUTPUT_CSV = VALIDATION_DIR / "gas_validation_results.csv"
OUTPUT_JSON = VALIDATION_DIR / "gas_validation_summary.json"
WORKERS = 12

LHV_CH4_KJ_KG = 50000.0
BOILER_THERMAL_EFF = 0.90
TURBINE_ISENTROPIC_EFF = 0.85
GENERATOR_EFF = 0.98
P_STEAM_BAR = 130.0
T_FEEDWATER_C = 250.0
P_CONDENSER_BAR = 0.05
MAX_ENTHALPY_KJ_KG = 3900.0


def simulate(fuel_flow: float, water_flow: float) -> dict:
    steam = XSteam(XSteam.UNIT_SYSTEM_MKS)
    fuel_power = fuel_flow * LHV_CH4_KJ_KG / 1000.0
    h_in = steam.h_pt(P_STEAM_BAR, T_FEEDWATER_C)
    h_out = h_in + fuel_power * BOILER_THERMAL_EFF * 1000.0 / water_flow
    h_liq, h_vap = steam.hL_p(P_STEAM_BAR), steam.hV_p(P_STEAM_BAR)
    if h_out < h_liq:
        temperature, quality = steam.t_ph(P_STEAM_BAR, h_out), 0.0
    elif h_out <= h_vap:
        temperature = steam.tsat_p(P_STEAM_BAR)
        quality = (h_out - h_liq) / (h_vap - h_liq)
    else:
        if h_out > MAX_ENTHALPY_KJ_KG:
            raise ValueError(f"Enthalpy {h_out:.1f} kJ/kg is outside the validated range")
        temperature, quality = steam.t_ph(P_STEAM_BAR, h_out), 1.0
    entropy = steam.s_ph(P_STEAM_BAR, h_out)
    h_is = steam.h_ps(P_CONDENSER_BAR, entropy)
    h_actual = h_out - TURBINE_ISENTROPIC_EFF * (h_out - h_is)
    electrical = water_flow * (h_out - h_actual) / 1000.0 * GENERATOR_EFF
    if quality < 0.95:
        electrical = 0.0
    if math.isnan(temperature) or math.isnan(electrical):
        raise ValueError("Steam-table calculation returned NaN")
    return {
        "power_MW": float(electrical),
        "steam_temp_C": float(temperature),
        "efficiency": float(electrical / fuel_power) if fuel_power > 0 else 0.0,
    }


def worker(task):
    index, fuel, water = task
    try:
        return index, "success", simulate(fuel, water), ""
    except Exception as exc:
        return index, "error", {}, str(exc)


def r_squared(targets: np.ndarray, predictions: np.ndarray) -> float | None:
    if len(targets) < 2:
        return None
    denominator = np.square(targets - targets.mean()).sum()
    return float(1.0 - np.square(targets - predictions).sum() / denominator) if denominator else None


def main() -> None:
    if not INPUT_CSV.is_file():
        raise FileNotFoundError(f"Run inference first: {INPUT_CSV}")
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    with INPUT_CSV.open() as handle:
        all_rows = list(csv.DictReader(handle))
    valid = [row for row in all_rows if row["parse_success"].lower() == "true"]
    tasks = []
    for index, row in enumerate(valid):
        fuel = float(row["Fuel_Flow_kg_s"])
        water = float(row["Feedwater_Flow_kg_s"])
        if fuel > 0 and water > 0:
            tasks.append((index, fuel, water))

    fields = [
        "idx", "bin_idx", "P_target_MW", "llm_Fuel_Flow_kg_s",
        "llm_Feedwater_Flow_kg_s", "sim_Power_MW", "sim_Steam_Temp_C",
        "sim_Efficiency", "P_error_MW", "P_error_pct", "sim_status", "error",
    ]
    results = []
    targets, predictions = [], []
    started = time.time()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(worker, task) for task in tasks]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Gas validation"):
            index, status, sim, error = future.result()
            source = valid[index]
            target = float(source["P_target_MW"])
            row = {
                "idx": source["idx"],
                "bin_idx": source["bin_idx"],
                "P_target_MW": target,
                "llm_Fuel_Flow_kg_s": source["Fuel_Flow_kg_s"],
                "llm_Feedwater_Flow_kg_s": source["Feedwater_Flow_kg_s"],
                "sim_status": status,
                "error": error,
            }
            if status == "success":
                prediction = sim["power_MW"]
                absolute = abs(prediction - target)
                row.update(
                    {
                        "sim_Power_MW": prediction,
                        "sim_Steam_Temp_C": sim["steam_temp_C"],
                        "sim_Efficiency": sim["efficiency"],
                        "P_error_MW": absolute,
                        "P_error_pct": absolute / target * 100.0,
                    }
                )
                targets.append(target)
                predictions.append(prediction)
            results.append(row)

    with OUTPUT_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(results, key=lambda row: int(row["idx"])))
    target_np, prediction_np = np.asarray(targets), np.asarray(predictions)
    errors = np.abs(prediction_np - target_np)
    errors_pct = errors / target_np * 100.0
    summary = {
        "domain": "gas_boiler",
        "simulator": "PyXSteam (Astrom-Bell configuration)",
        "total_predictions": len(all_rows),
        "parseable": len(valid),
        "valid_actions": len(tasks),
        "sim_success": len(targets),
        "sim_failed": len(tasks) - len(targets),
        "runtime_s": round(time.time() - started, 1),
        "R2": r_squared(target_np, prediction_np),
        "MAE_MW": float(errors.mean()) if len(errors) else None,
        "RMSE_MW": float(np.sqrt(np.square(prediction_np - target_np).mean())) if len(errors) else None,
        "MAPE_pct": float(errors_pct.mean()) if len(errors) else None,
        "within_0.5pct": int((errors_pct < 0.5).sum()) if len(errors) else 0,
        "within_1pct": int((errors_pct < 1.0).sum()) if len(errors) else 0,
        "within_5pct": int((errors_pct < 5.0).sum()) if len(errors) else 0,
    }
    OUTPUT_JSON.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
