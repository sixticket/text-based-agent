"""
validate_gas.py
Validate SFT model predictions using Åström-Bell Drum Boiler simulator.

Reads inference_sweep.csv, runs each (Fuel_Flow, Feedwater_Flow) prediction
through PyXSteam forward simulator, compares simulated Power vs target.
"""

import os
import csv
import json
import time
import math
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from pyXSteam.XSteam import XSteam

# ——— Config ———
INFERENCE_CSV = "./inference_sweep.csv"
OUTPUT_CSV = "./validation_results.csv"
OUTPUT_SUMMARY = "./validation_summary.json"
NUM_WORKERS = 12

# ——— Boiler Constants (same as data generation) ———
LHV_CH4_KJ_KG = 50000.0
BOILER_THERMAL_EFF = 0.90
TURBINE_ISENTROPIC_EFF = 0.85
GENERATOR_EFF = 0.98
P_STEAM_BAR = 130.0
T_FEEDWATER_C = 250.0
P_CONDENSER_BAR = 0.05
MAX_ENTHALPY_KJ_KG = 3900.0


def solve_boiler_forward(fuel_flow_kg_s, feedwater_flow_kg_s):
    """
    Direct (Forward) Simulator for the Åström-Bell 160MW Drum Boiler.
    Returns dict with Output_Electrical_Power_MW, Output_Steam_Temp_C, Plant_Efficiency.
    """
    steamTable = XSteam(XSteam.UNIT_SYSTEM_MKS)

    Q_fuel_MW = (fuel_flow_kg_s * LHV_CH4_KJ_KG) / 1000.0
    Q_transferred_MW = Q_fuel_MW * BOILER_THERMAL_EFF

    h_in = steamTable.h_pt(P_STEAM_BAR, T_FEEDWATER_C)
    h_out = h_in + (Q_transferred_MW * 1000.0) / feedwater_flow_kg_s

    h_sat_liq = steamTable.hL_p(P_STEAM_BAR)
    h_sat_vap = steamTable.hV_p(P_STEAM_BAR)
    T_sat = steamTable.tsat_p(P_STEAM_BAR)

    if h_out < h_sat_liq:
        steam_temp_C = steamTable.t_ph(P_STEAM_BAR, h_out)
        steam_quality = 0.0
    elif h_out <= h_sat_vap:
        steam_temp_C = T_sat
        steam_quality = (h_out - h_sat_liq) / (h_sat_vap - h_sat_liq)
    else:
        if h_out > MAX_ENTHALPY_KJ_KG:
            raise ValueError(f"Enthalpy {h_out:.1f} kJ/kg exceeds IF97 validity.")
        steam_temp_C = steamTable.t_ph(P_STEAM_BAR, h_out)
        steam_quality = 1.0

    s_in = steamTable.s_ph(P_STEAM_BAR, h_out)
    h_out_is = steamTable.h_ps(P_CONDENSER_BAR, s_in)
    h_out_act = h_out - TURBINE_ISENTROPIC_EFF * (h_out - h_out_is)

    W_turbine_MW = feedwater_flow_kg_s * (h_out - h_out_act) / 1000.0
    W_electrical_MW = W_turbine_MW * GENERATOR_EFF

    if steam_quality < 0.95:
        W_electrical_MW = 0.0

    if math.isnan(steam_temp_C) or math.isnan(W_electrical_MW):
        raise ValueError("Parameters outside valid Steam Table boundaries.")

    plant_efficiency = W_electrical_MW / Q_fuel_MW if Q_fuel_MW > 0 else 0.0

    return {
        "Output_Steam_Temp_C": round(steam_temp_C, 2),
        "Output_Electrical_Power_MW": round(W_electrical_MW, 4),
        "Plant_Efficiency": round(plant_efficiency, 4),
    }


def run_single(args):
    """Worker: run one boiler simulation."""
    task_id, fuel_flow, feedwater_flow, p_target = args

    try:
        result = solve_boiler_forward(fuel_flow, feedwater_flow)
        return {
            "task_id": task_id,
            "status": "success",
            "sim_Power_MW": result["Output_Electrical_Power_MW"],
            "sim_Steam_Temp_C": result["Output_Steam_Temp_C"],
            "sim_Efficiency": result["Plant_Efficiency"],
        }
    except Exception as e:
        return {"task_id": task_id, "status": "error", "error": str(e)}


def main():
    print("=" * 60)
    print("  Gas Boiler Validation — PyXSteam Forward Simulator")
    print(f"  Workers: {NUM_WORKERS}")
    print("=" * 60)

    # ——— Load inference results ———
    print(f"\nLoading: {INFERENCE_CSV}")
    rows = []
    with open(INFERENCE_CSV, "r") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    print(f"  Total: {len(rows)}")

    valid = [r for r in rows if r["parse_success"] == "True"]
    print(f"  Parseable: {len(valid)}")

    # ——— Build tasks ———
    tasks = []
    for i, r in enumerate(valid):
        fuel = float(r["Fuel_Flow_kg_s"])
        water = float(r["Feedwater_Flow_kg_s"])
        p_target = float(r["P_target_MW"])

        # Skip obviously invalid predictions
        if fuel <= 0 or water <= 0:
            continue

        tasks.append((i, fuel, water, p_target))

    print(f"  Valid tasks (fuel>0, water>0): {len(tasks)}")

    # ——— Output CSV ———
    out_fields = [
        "idx", "bin_idx", "P_target_MW",
        "llm_Fuel_Flow_kg_s", "llm_Feedwater_Flow_kg_s",
        "sim_Power_MW", "sim_Steam_Temp_C", "sim_Efficiency",
        "P_error_MW", "P_error_pct",
        "sim_status",
    ]

    with open(OUTPUT_CSV, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=out_fields).writeheader()

    # ——— Run simulations ———
    print(f"\nRunning {len(tasks)} simulations...\n")
    start = time.time()
    n_success = 0
    n_fail = 0
    errors_abs = []
    errors_pct = []

    pbar = tqdm(total=len(tasks), desc="Validating", unit="sim")

    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        future_to_idx = {executor.submit(run_single, t): t[0] for t in tasks}

        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            row = valid[idx]

            try:
                result = future.result(timeout=60)
            except Exception as e:
                result = {"task_id": idx, "status": "error", "error": str(e)}

            p_target = float(row["P_target_MW"])
            out = {
                "idx": row["idx"],
                "bin_idx": row["bin_idx"],
                "P_target_MW": p_target,
                "llm_Fuel_Flow_kg_s": row["Fuel_Flow_kg_s"],
                "llm_Feedwater_Flow_kg_s": row["Feedwater_Flow_kg_s"],
                "sim_status": result["status"],
            }

            if result["status"] == "success":
                n_success += 1
                out["sim_Power_MW"] = result["sim_Power_MW"]
                out["sim_Steam_Temp_C"] = result["sim_Steam_Temp_C"]
                out["sim_Efficiency"] = result["sim_Efficiency"]

                err_abs = abs(result["sim_Power_MW"] - p_target)
                err_pct = err_abs / p_target * 100 if p_target > 0 else 0
                out["P_error_MW"] = round(err_abs, 4)
                out["P_error_pct"] = round(err_pct, 4)
                errors_abs.append(err_abs)
                errors_pct.append(err_pct)
            else:
                n_fail += 1

            with open(OUTPUT_CSV, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=out_fields).writerow(out)

            pbar.set_postfix_str(f"ok={n_success} fail={n_fail}")
            pbar.update(1)

    pbar.close()
    elapsed = time.time() - start

    # ——— Summary ———
    errors_abs = np.array(errors_abs)
    errors_pct = np.array(errors_pct)

    print(f"\n{'=' * 60}")
    print(f"  GAS BOILER VALIDATION SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Simulations: {n_success + n_fail}")
    print(f"  Success: {n_success}, Failed: {n_fail}")
    print(f"  Runtime: {elapsed:.1f}s ({elapsed/max(n_success+n_fail,1):.2f}s/sim)")
    print()
    if len(errors_abs) > 0:
        print(f"  Power Error (Simulated vs Target):")
        print(f"    MAE:    {errors_abs.mean():.4f} MW")
        print(f"    Median: {np.median(errors_abs):.4f} MW")
        print(f"    Std:    {errors_abs.std():.4f} MW")
        print(f"    Max:    {errors_abs.max():.4f} MW")
        print(f"    MAPE:   {errors_pct.mean():.2f}%")
        print()
        print(f"  Accuracy Thresholds:")
        for thresh in [1, 2, 5, 10, 20]:
            count = (errors_pct < thresh).sum()
            print(f"    <{thresh}%:   {count}/{len(errors_pct)} ({count/len(errors_pct)*100:.1f}%)")

        # Per-bin breakdown
        bins = {}
        for i, row in enumerate(valid):
            if i not in [t[0] for t in tasks]:
                continue
            b = int(row["bin_idx"])
            if b not in bins:
                bins[b] = {"abs": [], "pct": []}

        task_idx_set = {t[0] for t in tasks}
        err_i = 0
        for i, row in enumerate(valid):
            if i not in task_idx_set:
                continue
            b = int(row["bin_idx"])
            if err_i < len(errors_abs):
                bins[b]["abs"].append(errors_abs[err_i])
                bins[b]["pct"].append(errors_pct[err_i])
                err_i += 1

        print(f"\n  Per-Bin MAE:")
        print(f"  {'Bin':>4} {'MAE (MW)':>10} {'MAPE':>8} {'N':>6}")
        print(f"  {'-'*4} {'-'*10} {'-'*8} {'-'*6}")
        for b in sorted(bins.keys()):
            if bins[b]["abs"]:
                mae = np.mean(bins[b]["abs"])
                mape = np.mean(bins[b]["pct"])
                n = len(bins[b]["abs"])
                print(f"  {b:4d} {mae:10.4f} {mape:7.2f}% {n:6d}")

    print(f"\n  Output: {OUTPUT_CSV}")
    print(f"{'=' * 60}")

    # ——— Save summary JSON ———
    summary = {
        "domain": "gas_boiler",
        "simulator": "PyXSteam (Åström-Bell 160MW)",
        "total_predictions": len(rows),
        "parseable": len(valid),
        "valid_tasks": len(tasks),
        "sim_success": n_success,
        "sim_failed": n_fail,
        "runtime_s": round(elapsed, 1),
        "workers": NUM_WORKERS,
    }
    if len(errors_abs) > 0:
        summary["P_error_MW"] = {
            "MAE": round(float(errors_abs.mean()), 4),
            "median": round(float(np.median(errors_abs)), 4),
            "std": round(float(errors_abs.std()), 4),
            "max": round(float(errors_abs.max()), 4),
        }
        summary["P_error_pct"] = {
            "MAPE": round(float(errors_pct.mean()), 4),
            "median": round(float(np.median(errors_pct)), 4),
            "within_1pct": int((errors_pct < 1).sum()),
            "within_2pct": int((errors_pct < 2).sum()),
            "within_5pct": int((errors_pct < 5).sum()),
            "within_10pct": int((errors_pct < 10).sum()),
            "within_20pct": int((errors_pct < 20).sum()),
        }

    with open(OUTPUT_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Summary: {OUTPUT_SUMMARY}")


if __name__ == "__main__":
    main()