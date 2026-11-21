"""
generate_gasturbine_data.py
Åström & Bell 160MW Drum Boiler Benchmark — Direct Forward Simulator
Reference: K.J. Astrom, R.D. Bell, "Drum-boiler dynamics", Automatica 2000.

Design point (160 MW electrical output equivalent):
- Steam flow rate: ~140 kg/s
- Steam pressure: 130 bar
- Steam temperature: ~500 °C (Superheated)
- Feedwater temperature: ~250 °C (after economizers)

Physics Engine: PyXSteam (IAPWS-IF97 Steam Tables)
"""

import math
from pyXSteam.XSteam import XSteam

# ——— Physical Constants ———
LHV_CH4_KJ_KG = 50000.0       # Lower Heating Value of Natural Gas (~50 MJ/kg)
BOILER_THERMAL_EFF = 0.90      # 90% of fuel heat transfers to water
TURBINE_ISENTROPIC_EFF = 0.85  # Turbine isentropic efficiency
GENERATOR_EFF = 0.98           # Generator mechanical-to-electrical efficiency
P_STEAM_BAR = 130.0            # Target steam pressure (bar)
T_FEEDWATER_C = 250.0          # Feedwater inlet temperature (°C)
P_CONDENSER_BAR = 0.05         # Condenser pressure (bar)
MAX_ENTHALPY_KJ_KG = 3900.0   # Max valid IAPWS-IF97 enthalpy at 130 bar (~800°C)


def solve_boiler_forward(fuel_flow_kg_s=9.0, feedwater_flow_kg_s=140.0, verbose=True):
    """
    Direct (Forward) Simulator for the Åström-Bell 160MW Drum Boiler.

    Inputs:
        fuel_flow_kg_s      — Natural gas mass flow rate (kg/s)
        feedwater_flow_kg_s — Feedwater mass flow rate (kg/s)

    Outputs (dict):
        Output_Steam_Temp_C       — Resulting steam temperature (°C)
        Output_Electrical_Power_MW — Generated electrical power (MW)
        Plant_Efficiency           — Overall plant efficiency (fraction)
    """
    steamTable = XSteam(XSteam.UNIT_SYSTEM_MKS)

    # 1. Fuel Energy → Transferred Heat
    Q_fuel_MW = (fuel_flow_kg_s * LHV_CH4_KJ_KG) / 1000.0
    Q_transferred_MW = Q_fuel_MW * BOILER_THERMAL_EFF

    # 2. Feedwater Enthalpy (inlet)
    h_in = steamTable.h_pt(P_STEAM_BAR, T_FEEDWATER_C)

    # 3. Energy Balance → Steam Enthalpy (outlet)
    #    Q = m * (h_out - h_in)
    h_out = h_in + (Q_transferred_MW * 1000.0) / feedwater_flow_kg_s

    # 4. Determine Steam State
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
            raise ValueError(
                f"Enthalpy {h_out:.1f} kJ/kg exceeds IF97 validity (~800°C). "
                f"Fuel/Water ratio too extreme."
            )
        steam_temp_C = steamTable.t_ph(P_STEAM_BAR, h_out)
        steam_quality = 1.0

    # 5. Rankine Cycle Power Estimation
    s_in = steamTable.s_ph(P_STEAM_BAR, h_out)
    h_out_is = steamTable.h_ps(P_CONDENSER_BAR, s_in)
    h_out_act = h_out - TURBINE_ISENTROPIC_EFF * (h_out - h_out_is)

    W_turbine_MW = feedwater_flow_kg_s * (h_out - h_out_act) / 1000.0
    W_electrical_MW = W_turbine_MW * GENERATOR_EFF

    # Turbines can't safely run on wet steam (quality < 95%)
    if steam_quality < 0.95:
        W_electrical_MW = 0.0

    # Validate outputs
    if math.isnan(steam_temp_C) or math.isnan(W_electrical_MW):
        raise ValueError("Parameters outside valid Steam Table boundaries.")

    plant_efficiency = W_electrical_MW / Q_fuel_MW if Q_fuel_MW > 0 else 0.0

    result = {
        "Input_Fuel_Flow_kg_s": round(fuel_flow_kg_s, 3),
        "Input_Feedwater_Flow_kg_s": round(feedwater_flow_kg_s, 3),
        "Output_Steam_Temp_C": round(steam_temp_C, 2),
        "Output_Electrical_Power_MW": round(W_electrical_MW, 2),
        "Plant_Efficiency": round(plant_efficiency, 4),
    }

    if verbose:
        print(f"\n[Inputs]  Fuel: {fuel_flow_kg_s} kg/s | Water: {feedwater_flow_kg_s} kg/s")
        print(f"[Output]  Steam Temp: {result['Output_Steam_Temp_C']} °C  "
              f"(Quality: {steam_quality*100:.1f}%)")
        print(f"[Output]  Electrical Power: {result['Output_Electrical_Power_MW']} MW")
        print(f"[Output]  Plant Efficiency: {result['Plant_Efficiency']*100:.1f} %")

    return result


# ——————————————————————————————————————————
# Dataset Generation
# ——————————————————————————————————————————
if __name__ == "__main__":
    import random
    import csv
    import time
    from tqdm import tqdm

    # --- Config ---
    NUM_SUCCESS_TARGET = 10000
    OUTPUT_CSV = "boiler_power_dataset.csv"

    # Åström-Bell 160MW benchmark realistic operating range (30~110% load)
    FUEL_RANGE = (2.7, 10.0)      # 30~110% of design point 9.0 kg/s
    WATER_RANGE = (42.0, 155.0)   # Feedwater scales proportionally

    print(f"Generating {NUM_SUCCESS_TARGET} SUCCESSFUL boiler simulations (skipping errors)...")
    start_time = time.time()

    fields = [
        "idx", "Input_Fuel_Flow_kg_s", "Input_Feedwater_Flow_kg_s",
        "Output_Steam_Temp_C", "Output_Electrical_Power_MW",
        "Plant_Efficiency", "status",
    ]

    with open(OUTPUT_CSV, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()

    n_success = 0
    n_skipped = 0
    pbar = tqdm(total=NUM_SUCCESS_TARGET, desc="Simulating")

    while n_success < NUM_SUCCESS_TARGET:
        fuel_in = round(random.uniform(*FUEL_RANGE), 3)
        water_in = round(random.uniform(*WATER_RANGE), 3)

        try:
            res = solve_boiler_forward(fuel_in, water_in, verbose=False)
        except Exception:
            n_skipped += 1
            continue  # skip error cases, resample

        row = {
            "idx": n_success,
            "Input_Fuel_Flow_kg_s": res["Input_Fuel_Flow_kg_s"],
            "Input_Feedwater_Flow_kg_s": res["Input_Feedwater_Flow_kg_s"],
            "Output_Steam_Temp_C": res["Output_Steam_Temp_C"],
            "Output_Electrical_Power_MW": res["Output_Electrical_Power_MW"],
            "Plant_Efficiency": res["Plant_Efficiency"],
            "status": "success",
        }

        with open(OUTPUT_CSV, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)

        n_success += 1
        pbar.set_postfix_str(f"ok={n_success}, skip={n_skipped}")
        pbar.update(1)

    pbar.close()
    elapsed = time.time() - start_time
    print(f"\n✅ Done: {n_success} successful, {n_skipped} skipped, in {elapsed:.1f}s")
    print(f"File: {OUTPUT_CSV}")
