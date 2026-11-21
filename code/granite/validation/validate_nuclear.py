"""Validate Granite reactor-control actions by executing the PyRK simulator."""

import contextlib
import argparse
import csv
import hashlib
import json
import logging
import os
import sys
import time
import types
import warnings
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from granite_config import INFERENCE_DIR, PYRK_REPO, VALIDATION_DIR

sys.path.insert(0, str(PYRK_REPO))
from pyrk.db import database
from pyrk.density_model import DensityModel
import pyrk.driver
from pyrk.inp import sim_info
from pyrk.materials.liquid_material import LiquidMaterial
from pyrk.materials.material import Material
from pyrk.reactivity_insertion import ReactivityInsertion
from pyrk.th_component import THComponent
from pyrk.timer import Timer
from pyrk.utilities.ur import units


INPUT_CSV = INFERENCE_DIR / "nuclear_inference_sweep.csv"
OUTPUT_CSV = VALIDATION_DIR / "nuclear_validation_results.csv"
OUTPUT_JSON = VALIDATION_DIR / "nuclear_validation_summary.json"
T_FINAL, DT, P_RATED_MW, WORKERS = 300.0, 1.0, 250.0, 12
FUEL_SAFETY_LIMIT_C, COOLANT_SAFETY_LIMIT_C = 1200.0, 345.0
warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.CRITICAL)


@lru_cache(maxsize=1)
def source_provenance() -> dict:
    """Identify the actual vendored source, including local patches, without Git."""
    hashes = {
        str(path.relative_to(PYRK_REPO)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((PYRK_REPO / "pyrk").rglob("*.py"))
    }
    if not hashes:
        raise RuntimeError("No PyRK source files available for provenance")
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return {"kind": "source_sha256", "sha256": digest, "files": hashes}


def apply_patches() -> None:
    # This deployment is a source copy, not a Git checkout. PyRK's metadata
    # recorder must not abort physics execution when `git rev-parse` fails.
    # The 16-byte revision field gets a clearly marked source ID; the complete
    # digest and per-file hashes are retained in the validation manifest.
    digest = source_provenance()["sha256"]
    sim_info.SimInfo.get_git_revision_short_hash = lambda self: ("src:" + digest[:12]).encode()
    sim_info.SimInfo.get_git_revision_hash = lambda self: ("source-sha256:" + digest).encode()

    def patched_f_th(t, y_th, si):
        t_idx = si.timer.t_idx(t * units.seconds)
        values = np.zeros(si.n_components(), dtype=float)
        power = si.y[t_idx][0]
        omegas = si.y[t_idx][1 + si.n_pg : 1 + si.n_pg + si.n_dg]
        for idx, component in enumerate(si.components):
            value = si.th.dtempdt(component=component, power=power, omegas=omegas, t_idx=t_idx)
            values[idx] = value.magnitude if hasattr(value, "magnitude") else value
        return values

    def patched_f_n(t, y, si):
        values = np.zeros(1 + si.n_pg + si.n_dg, dtype=float)
        value = si.ne.dpdt(si.timer.ts, si.components, y[0], y[1 : 1 + si.n_pg])
        values[0] = value.magnitude if hasattr(value, "magnitude") else value
        cursor = 0
        for idx in range(si.n_pg):
            cursor += 1
            value = si.ne.dzetadt(t, y[0], y[cursor], idx)
            values[cursor] = value.magnitude if hasattr(value, "magnitude") else value
        for idx in range(si.n_dg):
            cursor += 1
            value = si.ne.dwdt(y[0], y[cursor], idx)
            values[cursor] = value.magnitude if hasattr(value, "magnitude") else value
        return values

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


class RampReactivity(ReactivityInsertion):
    def __init__(self, timer, duration: float, total_rho: float):
        super().__init__(timer)
        if duration <= 0:
            raise ValueError("Duration must be positive")
        self.start_time = 100.0
        self.end_time = self.start_time + duration
        self.total_rho = total_rho
        self.slope = total_rho / duration

    def reactivity(self, t_idx=None):
        index = 0 if t_idx is None else t_idx
        current = self.timer.t0.magnitude + index * self.timer.dt.magnitude
        if current < self.start_time:
            value = 0.0
        elif current < self.end_time:
            value = self.slope * (current - self.start_time)
        else:
            value = self.total_rho
        return value * units.delta_k


def simulate(task):
    task_id, reactivity_pcm, duration_s = task
    # PyRK records its own Git revision in the simulation database using the
    # process working directory. Each pool worker must therefore run from the
    # PyRK repository rather than the Granite project directory.
    os.chdir(PYRK_REPO)
    apply_patches()
    db_path = f"/tmp/granite_pyrk_{os.getpid()}_{task_id}.h5"
    db = None
    try:
        timer = Timer(t0=0 * units.s, tf=T_FINAL * units.s, dt=DT * units.s)
        power_total = P_RATED_MW * 1e6 * units.watt
        h_fuel = 8500.0 * units.watt / (units.meter**2 * units.kelvin)
        area = 752.0 * units.meter**2
        coolant_initial = 580.0 * units.kelvin
        fuel_initial = coolant_initial + power_total / (h_fuel * area)
        fuel = THComponent(
            name="fuel", mat=UO2(), vol=3.0 * units.meter**3, T0=fuel_initial,
            alpha_temp=-3.0e-5 * units.delta_k / units.kelvin, timer=timer,
            heatgen=True, power_tot=power_total,
        )
        coolant = THComponent(
            name="cool", mat=Water(), vol=15.0 * units.meter**3, T0=coolant_initial,
            alpha_temp=-20.0e-5 * units.delta_k / units.kelvin, timer=timer,
        )
        inlet = THComponent(
            name="inlet", mat=Water(), vol=15.0 * units.meter**3,
            T0=553.0 * units.kelvin, alpha_temp=0.0 * units.delta_k / units.kelvin,
            timer=timer,
        )
        fuel.add_convection("cool", h=h_fuel, area=area)
        coolant.add_convection("fuel", h=h_fuel, area=area)
        coolant.add_convection(
            "inlet", h=29492.3829 * units.watt / units.meter**2 / units.kelvin, area=area
        )
        insertion = RampReactivity(timer, duration_s, reactivity_pcm * 1e-5)
        db = database.Database(db_path)
        info = sim_info.SimInfo(
            timer=timer, components=[fuel, coolant, inlet], iso="u235", e="thermal",
            n_precursors=6, n_decay=11, rho_ext=insertion, feedback=True, db=db,
        )
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), warnings.catch_warnings(record=True) as solver_warnings:
            warnings.simplefilter("always", UserWarning)
            solution = pyrk.driver.solve(
                si=info, y=info.y, infile=types.SimpleNamespace(kappa=0.0, nsteps=500000)
            )
        failures = [str(w.message) for w in solver_warnings if "dopri5" in str(w.message).lower()]
        if failures:
            raise ValueError("ODE solver warning: " + "; ".join(failures))
        values = np.asarray(solution)
        power = values[:, 0] * P_RATED_MW
        fuel_temp = values[:, -3] - 273.15
        coolant_temp = values[:, -2] - 273.15
        if timer.ts != timer.timesteps() - 1 or values.shape[0] != timer.timesteps() or not np.isfinite(values).all():
            raise ValueError("Simulation incomplete or nonfinite")
        return task_id, "success", {
            "P_final_MW": float(power[-1]),
            "P_max_MW": float(power.max()),
            "T_fuel_max_C": float(fuel_temp.max()),
            "T_fuel_final_C": float(fuel_temp[-1]),
            "T_cool_max_C": float(coolant_temp.max()),
            "T_cool_min_C": float(coolant_temp.min()),
        }, ""
    except Exception as exc:
        return task_id, "error", {}, str(exc)
    finally:
        if db is not None:
            try:
                db.close_db()
            except Exception:
                pass
        try:
            os.remove(db_path)
        except FileNotFoundError:
            pass


def r_squared(targets: np.ndarray, predictions: np.ndarray) -> float | None:
    if len(targets) < 2:
        return None
    denominator = np.square(targets - targets.mean()).sum()
    return float(1.0 - np.square(targets - predictions).sum() / denominator) if denominator else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=INPUT_CSV)
    parser.add_argument("--output-dir", type=Path, default=VALIDATION_DIR)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--sample-indices", help="Comma-separated row positions for smoke tests only")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    if not PYRK_REPO.is_dir():
        raise FileNotFoundError(f"PyRK repository not found: {PYRK_REPO}")
    if not args.input_csv.is_file():
        raise FileNotFoundError(f"Run inference first: {args.input_csv}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = args.output_dir / OUTPUT_CSV.name
    output_json = args.output_dir / OUTPUT_JSON.name
    manifest_path = args.output_dir / "nuclear_validation_manifest.json"
    progress_path = args.output_dir / "nuclear_validation_progress.jsonl"
    with args.input_csv.open() as handle:
        all_rows = list(csv.DictReader(handle))
    if args.sample_indices:
        positions = [int(value) for value in args.sample_indices.split(",")]
        all_rows = [all_rows[index] for index in positions]
    if not all_rows or len({row['idx'] for row in all_rows}) != len(all_rows):
        raise ValueError("Empty input or duplicate sample IDs")
    manifest = {
        "input_csv": str(args.input_csv.resolve()),
        "input_sha256": hashlib.sha256(args.input_csv.read_bytes()).hexdigest(),
        "validator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "pyrk_source": source_provenance(),
        "sample_indices": args.sample_indices,
        "physics": {"t_final": T_FINAL, "dt": DT, "rated_mw": P_RATED_MW},
    }
    if manifest_path.exists():
        if not args.resume or json.loads(manifest_path.read_text()) != manifest:
            raise RuntimeError("Existing validation: resume requires identical input and source hashes")
    else:
        if any(path.exists() for path in (output_csv, output_json, progress_path)):
            raise FileExistsError("Refusing to overwrite validation without a matching manifest")
        manifest_path.write_text(json.dumps(manifest, indent=2))
    valid = [row for row in all_rows if row["parse_success"].lower() == "true"]
    tasks = [
        (index, float(row["reactivity_pcm"]), float(row["duration_s"]))
        for index, row in enumerate(valid)
    ]
    fields = [
        "idx", "bin_idx", "P_target_MW", "llm_reactivity_pcm", "llm_duration_s",
        "pyrk_P_final_MW", "pyrk_P_max_MW", "pyrk_T_fuel_max_C",
        "pyrk_T_fuel_final_C", "pyrk_T_cool_max_C", "pyrk_T_cool_min_C",
        "P_final_error_MW", "P_final_error_pct", "fuel_safe", "coolant_safe",
        "pyrk_status", "error",
    ]
    output_rows = []
    targets, predictions, fuel_safe, coolant_safe = [], [], [], []
    started = time.time()
    recovered = {}
    if progress_path.exists():
        for line in progress_path.read_text().splitlines():
            result = json.loads(line)
            if result[1] == "success":
                recovered[result[0]] = result
    def results():
        yield from recovered.values()
        with progress_path.open("a") as journal, ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(simulate, task) for task in tasks if task[0] not in recovered]
            for future in tqdm(as_completed(futures), total=len(futures), desc="PyRK validation"):
                result = future.result()
                journal.write(json.dumps(result, allow_nan=False) + "\n")
                journal.flush()
                os.fsync(journal.fileno())
                yield result
    for index, status, sim, error in results():
            source = valid[index]
            target = float(source["P_target_MW"])
            row = {
                "idx": source["idx"], "bin_idx": source["bin_idx"], "P_target_MW": target,
                "llm_reactivity_pcm": source["reactivity_pcm"],
                "llm_duration_s": source["duration_s"], "pyrk_status": status, "error": error,
            }
            if status == "success":
                prediction = sim["P_final_MW"]
                absolute = abs(prediction - target)
                is_fuel_safe = sim["T_fuel_max_C"] < FUEL_SAFETY_LIMIT_C
                is_cool_safe = sim["T_cool_max_C"] < COOLANT_SAFETY_LIMIT_C
                row.update(
                    {
                        "pyrk_P_final_MW": prediction, "pyrk_P_max_MW": sim["P_max_MW"],
                        "pyrk_T_fuel_max_C": sim["T_fuel_max_C"],
                        "pyrk_T_fuel_final_C": sim["T_fuel_final_C"],
                        "pyrk_T_cool_max_C": sim["T_cool_max_C"],
                        "pyrk_T_cool_min_C": sim["T_cool_min_C"],
                        "P_final_error_MW": absolute,
                        "P_final_error_pct": absolute / target * 100.0,
                        "fuel_safe": is_fuel_safe, "coolant_safe": is_cool_safe,
                    }
                )
                targets.append(target)
                predictions.append(prediction)
                fuel_safe.append(is_fuel_safe)
                coolant_safe.append(is_cool_safe)
            output_rows.append(row)

    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(output_rows, key=lambda row: int(row["idx"])))
    target_np, prediction_np = np.asarray(targets), np.asarray(predictions)
    errors = np.abs(prediction_np - target_np)
    errors_pct = errors / target_np * 100.0
    summary = {
        "domain": "nuclear_reactor", "simulator": "PyRK (NuScale 250 MW configuration)",
        "total_predictions": len(all_rows), "parseable": len(valid),
        "sim_success": len(targets), "sim_failed": len(tasks) - len(targets),
        "runtime_s": round(time.time() - started, 1), "R2": r_squared(target_np, prediction_np),
        "MAE_MW": float(errors.mean()) if len(errors) else None,
        "RMSE_MW": float(np.sqrt(np.square(prediction_np - target_np).mean())) if len(errors) else None,
        "MAPE_pct": float(errors_pct.mean()) if len(errors) else None,
        "within_1pct": int((errors_pct < 1.0).sum()) if len(errors) else 0,
        "within_5pct": int((errors_pct < 5.0).sum()) if len(errors) else 0,
        "fuel_limit_C": FUEL_SAFETY_LIMIT_C, "coolant_limit_C": COOLANT_SAFETY_LIMIT_C,
        "fuel_safe": int(sum(fuel_safe)), "coolant_safe": int(sum(coolant_safe)),
        "joint_safety_compliance": int(sum(f and c for f, c in zip(fuel_safe, coolant_safe))),
    }
    summary["all_simulations_successful"] = len(targets) == len(all_rows)
    summary["pyrk_source_sha256"] = source_provenance()["sha256"]
    output_json.write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2))
    if not summary["all_simulations_successful"]:
        raise RuntimeError("Nuclear validation has failed/unparseable cases; see saved results")


if __name__ == "__main__":
    main()
