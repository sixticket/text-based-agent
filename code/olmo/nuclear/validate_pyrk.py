"""
validate_pyrk.py
Validate SFT model predictions using PyRK simulator — LOCAL.

Reads inference_sweep.csv, runs each (reactivity, duration) prediction
through PyRK in parallel, compares simulated P_final vs target.
"""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import csv
import json
import time
import warnings
import logging
import types
import contextlib
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

from pyrk.utilities.ur import units
from pyrk.timer import Timer
from pyrk.th_component import THComponent
from pyrk.materials.material import Material
from pyrk.materials.liquid_material import LiquidMaterial
from pyrk.density_model import DensityModel
from pyrk.reactivity_insertion import ReactivityInsertion
from pyrk.db import database
from pyrk.inp import sim_info
import pyrk.driver

# ——— Config ———
INFERENCE_CSV = "./inference_sweep.csv"
OUTPUT_CSV = "./validation_results.csv"
OUTPUT_SUMMARY = "./validation_summary.json"

T_FINAL = 300.0
DT = 1.0
P_RATED_MW = 250.0
NUM_WORKERS = 12

warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.CRITICAL)


def apply_patches():
    def patched_f_th(t, y_th, si):
        t_idx = si.timer.t_idx(t * units.seconds)
        f = np.zeros(shape=(si.n_components(),), dtype=float)
        power = si.y[t_idx][0]
        o_i = 1 + si.n_pg
        o_f = 1 + si.n_pg + si.n_dg
        omegas = si.y[t_idx][o_i:o_f]
        for idx, comp in enumerate(si.components):
            val = si.th.dtempdt(component=comp, power=power, omegas=omegas, t_idx=t_idx)
            f[idx] = val.magnitude if hasattr(val, 'magnitude') else val
        return f

    def patched_f_n(t, y, si):
        n_n = 1 + si.n_pg + si.n_dg
        end_pg = 1 + si.n_pg
        f = np.zeros(shape=(n_n,), dtype=float)
        i = 0
        val = si.ne.dpdt(si.timer.ts, si.components, y[0], y[1:end_pg])
        f[i] = val.magnitude if hasattr(val, 'magnitude') else val
        for j in range(0, si.n_pg):
            i += 1
            val = si.ne.dzetadt(t, y[0], y[i], j)
            f[i] = val.magnitude if hasattr(val, 'magnitude') else val
        for k in range(0, si.n_dg):
            i += 1
            val = si.ne.dwdt(y[0], y[i], k)
            f[i] = val.magnitude if hasattr(val, 'magnitude') else val
        return f

    pyrk.driver.f_th = patched_f_th
    pyrk.driver.f_n = patched_f_n


apply_patches()


class UO2(Material):
    def __init__(self):
        super().__init__(
            name="uo2",
            k=3.0 * units.watt / units.meter / units.kelvin,
            cp=310.0 * units.joule / units.kg / units.kelvin,
            dm=DensityModel(a=10970.0 * units.kg / units.meter**3, model="constant"),
        )

class Water(LiquidMaterial):
    def __init__(self):
        super().__init__(
            name="water",
            k=0.56 * units.watt / units.meter / units.kelvin,
            cp=5600.0 * units.joule / units.kg / units.kelvin,
            dm=DensityModel(a=720.0 * units.kg / units.meter**3, model="constant"),
            mu=9.0e-5 * units.pascal * units.second,
        )

class CustomRampReactivity(ReactivityInsertion):
    def __init__(self, timer, start_time, dur, total_rho):
        super().__init__(timer)
        self.start_time = start_time
        self.end_time = start_time + dur
        self.total_rho = total_rho
        self.slope = total_rho / dur

    def reactivity(self, t_idx=None):
        if t_idx is None:
            t_idx = 0
        current_time = self.timer.t0.magnitude + t_idx * self.timer.dt.magnitude
        if current_time < self.start_time:
            return 0.0 * units.delta_k
        elif self.start_time <= current_time < self.end_time:
            dt_val = current_time - self.start_time
            return (self.slope * dt_val) * units.delta_k
        else:
            return self.total_rho * units.delta_k


def run_single(args):
    apply_patches()
    from pyrk.driver import solve

    task_id, reactivity_pcm, duration_s, p_target = args
    db_name = f"/tmp/tmp_val_{task_id}_{os.getpid()}.h5"

    try:
        rho_dk = reactivity_pcm * 1e-5

        ti = Timer(t0=0 * units.s, tf=T_FINAL * units.s, dt=DT * units.s)
        power_tot = P_RATED_MW * 1e6 * units.watt

        h_fuel = 8500.0 * units.watt / (units.meter**2 * units.kelvin)
        A = 752.0 * units.meter**2
        T_cool_0 = 580.0 * units.kelvin
        T_fuel_0 = T_cool_0 + power_tot / (h_fuel * A)

        alpha_f = -3.0e-5 * units.delta_k / units.kelvin
        alpha_c = -20.0e-5 * units.delta_k / units.kelvin
        H_FLOW = 29492.3829

        fuel = THComponent(
            name="fuel", mat=UO2(), vol=3.0 * units.meter**3,
            T0=T_fuel_0, alpha_temp=alpha_f, timer=ti,
            heatgen=True, power_tot=power_tot,
        )
        cool = THComponent(
            name="cool", mat=Water(), vol=15.0 * units.meter**3,
            T0=T_cool_0, alpha_temp=alpha_c, timer=ti,
        )
        inlet = THComponent(
            name="inlet", mat=Water(), vol=15.0 * units.meter**3,
            T0=553.0 * units.kelvin,
            alpha_temp=0.0 * units.delta_k / units.kelvin, timer=ti,
        )

        fuel.add_convection("cool", h=h_fuel, area=A)
        cool.add_convection("fuel", h=h_fuel, area=A)
        cool.add_convection(
            "inlet",
            h=H_FLOW * units.watt / units.meter**2 / units.kelvin,
            area=A,
        )

        rho_ext = CustomRampReactivity(
            timer=ti, start_time=100.0,
            dur=duration_s, total_rho=rho_dk,
        )

        db = database.Database(db_name)
        si = sim_info.SimInfo(
            timer=ti, components=[fuel, cool, inlet],
            iso="u235", e="thermal", n_precursors=6, n_decay=11,
            rho_ext=rho_ext, feedback=True, db=db,
        )

        with open(os.devnull, "w") as f, contextlib.redirect_stdout(f):
            infile = types.SimpleNamespace(kappa=0.0, nsteps=500000)
            sol = solve(si=si, y=si.y, infile=infile)

        db.close_db()

        sol = np.array(sol)
        power = sol[:, 0] * P_RATED_MW
        T_fuel = sol[:, -3] - 273.15
        T_cool = sol[:, -2] - 273.15

        if np.any(np.isnan(power)) or np.any(np.isinf(power)):
            return {"task_id": task_id, "status": "diverged"}

        return {
            "task_id": task_id,
            "status": "success",
            "P_final_MW": float(power[-1]),
            "P_max_MW": float(np.max(power)),
            "T_fuel_max_C": float(np.max(T_fuel)),
            "T_fuel_final_C": float(T_fuel[-1]),
            "T_cool_max_C": float(np.max(T_cool)),
            "T_cool_min_C": float(np.min(T_cool)),
        }

    except Exception as e:
        return {"task_id": task_id, "status": "error", "error": str(e)}
    finally:
        if os.path.exists(db_name):
            try:
                os.remove(db_name)
            except:
                pass


def main():
    print("=" * 60)
    print("  PyRK Validation — Local (12 workers)")
    print("=" * 60)

    print(f"\nLoading: {INFERENCE_CSV}")
    rows = []
    with open(INFERENCE_CSV, "r") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    print(f"  Total: {len(rows)}")

    valid = [r for r in rows if r["parse_success"] == "True"]
    print(f"  Parseable: {len(valid)}")

    tasks = [
        (i, float(r["reactivity_pcm"]), float(r["duration_s"]), float(r["P_target_MW"]))
        for i, r in enumerate(valid)
    ]

    out_fields = [
        "idx", "bin_idx", "P_target_MW",
        "llm_reactivity_pcm", "llm_duration_s",
        "llm_P_final_MW", "llm_T_fuel_max_C", "llm_T_cool_max_C",
        "pyrk_P_final_MW", "pyrk_T_fuel_max_C", "pyrk_T_cool_max_C",
        "P_final_error_MW", "P_final_error_pct",
        "pyrk_status",
    ]

    with open(OUTPUT_CSV, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=out_fields).writeheader()

    print(f"\nRunning {len(tasks)} simulations with {NUM_WORKERS} workers...\n")
    start = time.time()
    n_success = 0
    n_fail = 0
    errors_abs = []
    errors_pct = []

    pbar = tqdm(total=len(tasks), desc="Validating", unit="sim",
                bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}")

    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        future_to_idx = {executor.submit(run_single, t): t[0] for t in tasks}

        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            row = valid[idx]

            try:
                result = future.result(timeout=600)
            except Exception as e:
                result = {"task_id": idx, "status": "error", "error": str(e)}

            p_target = float(row["P_target_MW"])
            out = {
                "idx": row["idx"],
                "bin_idx": row["bin_idx"],
                "P_target_MW": p_target,
                "llm_reactivity_pcm": row["reactivity_pcm"],
                "llm_duration_s": row["duration_s"],
                "llm_P_final_MW": row.get("P_final_MW", ""),
                "llm_T_fuel_max_C": row.get("T_fuel_max_C", ""),
                "llm_T_cool_max_C": row.get("T_cool_max_C", ""),
                "pyrk_status": result["status"],
            }

            if result["status"] == "success":
                n_success += 1
                out["pyrk_P_final_MW"] = round(result["P_final_MW"], 4)
                out["pyrk_T_fuel_max_C"] = round(result["T_fuel_max_C"], 4)
                out["pyrk_T_cool_max_C"] = round(result["T_cool_max_C"], 4)

                err_abs = abs(result["P_final_MW"] - p_target)
                err_pct = err_abs / p_target * 100 if p_target > 0 else 0
                out["P_final_error_MW"] = round(err_abs, 4)
                out["P_final_error_pct"] = round(err_pct, 4)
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

    errors_abs = np.array(errors_abs)
    errors_pct = np.array(errors_pct)

    print(f"\n{'=' * 60}")
    print(f"  VALIDATION SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Simulations: {n_success + n_fail}")
    print(f"  Success: {n_success}, Failed: {n_fail}")
    print(f"  Runtime: {elapsed:.1f}s ({elapsed/(n_success+n_fail):.2f}s/sim)")
    print()
    if len(errors_abs) > 0:
        print(f"  P_final Error (PyRK vs Target):")
        print(f"    Mean:   {errors_abs.mean():.2f} MW ({errors_pct.mean():.2f}%)")
        print(f"    Median: {np.median(errors_abs):.2f} MW ({np.median(errors_pct):.2f}%)")
        print(f"    Max:    {errors_abs.max():.2f} MW ({errors_pct.max():.2f}%)")
        print(f"    <5%:    {(errors_pct < 5).sum()}/{len(errors_pct)} ({(errors_pct < 5).mean()*100:.1f}%)")
        print(f"    <10%:   {(errors_pct < 10).sum()}/{len(errors_pct)} ({(errors_pct < 10).mean()*100:.1f}%)")
    print()
    print(f"  Output: {OUTPUT_CSV}")
    print(f"{'=' * 60}")

    summary = {
        "total_simulations": n_success + n_fail,
        "success": n_success,
        "failed": n_fail,
        "runtime_s": round(elapsed, 1),
        "workers": NUM_WORKERS,
        "P_final_error_MW": {
            "mean": round(float(errors_abs.mean()), 4) if len(errors_abs) else None,
            "median": round(float(np.median(errors_abs)), 4) if len(errors_abs) else None,
            "max": round(float(errors_abs.max()), 4) if len(errors_abs) else None,
            "std": round(float(errors_abs.std()), 4) if len(errors_abs) else None,
        },
        "P_final_error_pct": {
            "mean": round(float(errors_pct.mean()), 4) if len(errors_pct) else None,
            "median": round(float(np.median(errors_pct)), 4) if len(errors_pct) else None,
            "within_5pct": int((errors_pct < 5).sum()) if len(errors_pct) else 0,
            "within_10pct": int((errors_pct < 10).sum()) if len(errors_pct) else 0,
        },
    }
    with open(OUTPUT_SUMMARY, "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()