"""
Fig. 1 data extraction. Every value drawn or printed in the figure comes from here.

Reads recorded artefacts only (read-only) and writes data/*.json|csv plus data/numbers.json.

  training curves   training_logs/joint_olmo_cpt_sft/{cpt,sft}/trainer_state.json
  reactor actions   results/simulation/joint_olmo/{inference,validation}/nuclear_*
  turbine actions   results/simulation/joint_olmo/{inference,validation}/gas_*
  reactor map       code/data/nuscale_reasoning_augmented.json (10,000 executed PyRK records)
  turbine map       forward simulator of Methods (Astrom-Bell steady state, IAPWS-IF97 via pyXSteam)
  generator map     hydro_testbed/data/hydro_measurements_10000.csv (10,000 measured rig operations)
  hardware run      hydro_testbed/results/hw_three_domain_state_olmo_sft_20260915T235206Z/
  activations       analysis/hidden_states/olmo_cpt_sft_full.npz (1350 prompts x 33 depths x 4096)

Run:  PYTHONPATH=pylib ../venv/bin/python extract.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pylib"))
R = HERE.parents[1]  # repository root (figures/fig1 -> root)
HW = R / "hydro_testbed/results/hw_three_domain_state_olmo_sft_20260915T235206Z"
RES = R / "results/simulation/joint_olmo"
TM = R / "training_logs/joint_olmo_cpt_sft"
OUT = HERE / "data"
OUT.mkdir(exist_ok=True)
NUM = {}
NUMRE = r"(-?[\d.]+(?:[eE][-+]?\d+)?)"


def dump(name, obj):
    with open(OUT / name, "w") as f:
        json.dump(obj, f, indent=1)


# ------------------------------------------------------------------ a  training curves
print("[a] training curves")


def stage(path):
    d = json.load(open(path))
    lh = d["log_history"]
    ev = [[int(e["step"]), float(e["eval_loss"])] for e in lh if "eval_loss" in e]
    rt = [e for e in lh if "train_runtime" in e][0]["train_runtime"]
    return dict(eval=ev, max_steps=int(d["max_steps"]), hours=rt / 3600,
                best_step=int(d["best_global_step"]), best=float(d["best_metric"]))


cpt = stage(TM / "cpt/trainer_state.json")
sft = stage(TM / "sft/trainer_state.json")
dump("training_curves.json", dict(cpt=cpt, sft=sft))
NUM.update(cpt_steps=cpt["max_steps"], sft_steps=sft["max_steps"],
           cpt_hours=round(cpt["hours"], 2), sft_hours=round(sft["hours"], 1),
           sft_best_step=sft["best_step"], sft_best=round(sft["best"], 4))

manifest = json.load(open(R / "code/three_domain/three_domain_manifest.json"))
NUM["train_records"] = manifest["train"]["records"]
NUM["val_records"] = manifest["validation"]["records"]
NUM["records_per_domain"] = {k: v["train"]["records"] + v["validation"]["records"]
                             for k, v in manifest["domains"].items()}

# ------------------------------------------------------------------ b  reactor
print("[b] reactor")
# executed PyRK records (the simulator inputs and outcomes behind the reactor training text)
src = json.load(open(R / "code/data/nuscale_reasoning_augmented.json"))
rows = []
for r in tqdm(src, desc="PyRK records", mininterval=1):
    inp = r["input"] if isinstance(r["input"], str) else str(r["input"])
    g = {k: float(re.search(rf"'{k}':\s*(-?[\d.eE+-]+)", inp).group(1))
         for k in ("reactivity_pcm", "duration_s", "power_final_MW")}
    rows.append((g["reactivity_pcm"], g["duration_s"], g["power_final_MW"]))
nuc_c = pd.DataFrame(rows, columns=["rho_pcm", "dur_s", "p_final_MW"])
NUM["reactor_corpus_records"] = int(len(nuc_c))
NUM["reactor_corpus_dur_range"] = [float(nuc_c.dur_s.min()), float(nuc_c.dur_s.max())]
nuc_c.to_csv(OUT / "reactor_corpus.csv", index=False)

# smooth forward map P_final(rho, dur) from the executed corpus, for iso-power contours
from scipy.interpolate import RBFInterpolator  # noqa: E402
from scipy.spatial import Delaunay  # noqa: E402

X = np.c_[nuc_c.rho_pcm / 1000.0, nuc_c.dur_s / 40.0]
rbf = RBFInterpolator(X, nuc_c.p_final_MW.values, neighbors=60, smoothing=2.0, kernel="thin_plate_spline")
gx = np.linspace(-1450, 0, 181)
gy = np.linspace(3, 40, 75)
GX, GY = np.meshgrid(gx, gy)
P = rbf(np.c_[GX.ravel() / 1000.0, GY.ravel() / 40.0]).reshape(GX.shape)
hull = Delaunay(X)
inside = hull.find_simplex(np.c_[GX.ravel() / 1000.0, GY.ravel() / 40.0]).reshape(GX.shape) >= 0
dump("reactor_map.json", dict(x=gx.tolist(), y=gy.tolist(), P=np.round(P, 3).tolist(),
                              inside=inside.astype(int).tolist()))
# corpus envelope polygon (convex hull, for the shaded training region)
from scipy.spatial import ConvexHull  # noqa: E402

ch = ConvexHull(np.c_[nuc_c.rho_pcm, nuc_c.dur_s])
dump("reactor_envelope.json", np.c_[nuc_c.rho_pcm, nuc_c.dur_s][ch.vertices].round(2).tolist())

nv = pd.read_csv(RES / "validation/nuclear_validation_results.csv")
NUM["reactor_requests"] = int(len(nv))
NUM["reactor_success"] = int((nv.pyrk_status == "success").sum())
nv[["idx", "P_target_MW", "llm_reactivity_pcm", "llm_duration_s", "pyrk_P_final_MW", "pyrk_status"]] \
    .to_csv(OUT / "reactor_actions.csv", index=False)
NUM["reactor_target_range"] = [float(nv.P_target_MW.min()), float(nv.P_target_MW.max())]

# ------------------------------------------------------------------ b  turbine
print("[b] turbine forward map (IAPWS-IF97)")
from pyXSteam.XSteam import XSteam  # noqa: E402

st = XSteam(XSteam.UNIT_SYSTEM_MKS)
LHV, ETA_B, ETA_T, ETA_G, PB, TFW, PC, HMAX = 50000.0, 0.90, 0.85, 0.98, 130.0, 250.0, 0.05, 3900.0
h_in = st.h_pt(PB, TFW)
hL, hV = st.hL_p(PB), st.hV_p(PB)


def turbine(f, w):
    h_out = h_in + (f * LHV * ETA_B) / w
    if h_out > HMAX:
        return np.nan, h_out, 1.0
    q = 0.0 if h_out < hL else (min(1.0, (h_out - hL) / (hV - hL)))
    s_in = st.s_ph(PB, h_out)
    h_is = st.h_ps(PC, s_in)
    h_act = h_out - ETA_T * (h_out - h_is)
    W = w * (h_out - h_act) / 1000.0 * ETA_G
    return (W if q >= 0.95 else 0.0), h_out, q


fx = np.linspace(2.4, 10.2, 157)
wy = np.linspace(38, 160, 123)
TP = np.full((len(wy), len(fx)), np.nan)
TQ = np.zeros_like(TP)
TH = np.zeros_like(TP)
for j, w in enumerate(tqdm(wy, desc="IF97 grid")):
    for i, f in enumerate(fx):
        TP[j, i], TH[j, i], TQ[j, i] = turbine(f, w)
feasible = (TH <= HMAX) & (TQ >= 0.95)
dump("turbine_map.json", dict(x=fx.tolist(), y=wy.tolist(),
                              P=np.where(np.isfinite(TP), np.round(TP, 3), -1).tolist(),
                              feasible=feasible.astype(int).tolist(),
                              ratio_quality=float((hL + 0.95 * (hV - hL) - h_in) / (LHV * ETA_B)),
                              ratio_hmax=float((HMAX - h_in) / (LHV * ETA_B)),
                              sample_box=[2.7, 10.0, 42.0, 155.0]))
NUM["turbine_wedge"] = dict(fuel_per_water_min=round((hL + 0.95 * (hV - hL) - h_in) / (LHV * ETA_B), 5),
                            fuel_per_water_max=round((HMAX - h_in) / (LHV * ETA_B), 5))

gv = pd.read_csv(RES / "validation/gas_validation_results.csv")
NUM["turbine_requests"] = int(len(gv))
NUM["turbine_success"] = int((gv.sim_status == "success").sum())
gv["recomputed_MW"] = [turbine(f, w)[0] for f, w in zip(gv.llm_Fuel_Flow_kg_s, gv.llm_Feedwater_Flow_kg_s)]
ok = gv.sim_status == "success"
NUM["turbine_recompute_max_abs_diff_MW"] = float(np.nanmax(np.abs(gv.recomputed_MW[ok] - gv.sim_Power_MW[ok])))
gv[["idx", "P_target_MW", "llm_Fuel_Flow_kg_s", "llm_Feedwater_Flow_kg_s", "sim_Power_MW", "sim_status"]] \
    .to_csv(OUT / "turbine_actions.csv", index=False)
NUM["turbine_target_range"] = [float(gv.P_target_MW.min()), float(gv.P_target_MW.max())]

# ------------------------------------------------------------------ b  generator
print("[b] generator")
hc = pd.read_csv(R / "hydro_testbed/data/hydro_measurements_10000.csv")
hc[["Input_Pump_PWM_percent", "Output_Electrical_Power_mW"]] \
    .rename(columns={"Input_Pump_PWM_percent": "pwm", "Output_Electrical_Power_mW": "power_mW"}) \
    .to_csv(OUT / "generator_corpus.csv", index=False)
NUM["generator_corpus"] = int(len(hc))
hw = pd.read_csv(HW / "hydro_inference.csv")
hw.drop(columns=["raw_output"]).to_csv(OUT / "generator_run.csv", index=False)
summ = json.load(open(HW / "summary.json"))
NUM.update(generator_requests=int(len(hw)),
           generator_invalid=int(summ["invalid_outputs"]),
           generator_mae=round(summ["power_error_mW"]["MAE"], 2),
           generator_first_mae=round(summ["first_request_after_change"]["MAE_mW"], 2),
           generator_param_updates=0 if summ["parameters_updated"] is False else None,
           generator_minutes=round((hw.outcome_t_end.iloc[-1] - hw.state_t_end.iloc[0] + 1.0) / 60, 1),
           generator_median_period=round(float(np.median(np.diff(hw.applied_t))), 1),
           generator_latency_mean=round(summ["model_seconds"]["mean"], 2),
           generator_max_pressure=round(float(hw.measured_pressure_psi.max()), 2))

# ------------------------------------------------------------------ verbatim prompts and responses
print("[verbatim]")


def tokens_rows(path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)


def pick_closest(df, col, value):
    return int(df.iloc[(df[col] - value).abs().argsort().iloc[0]].idx)


nsw = pd.read_csv(RES / "inference/nuclear_inference_sweep.csv")
gsw = pd.read_csv(RES / "inference/gas_inference_sweep.csv")
nv_ok = nv[nv.pyrk_status == "success"]
gv_ok = gv[gv.sim_status == "success"]
PICK = dict(reactor=pick_closest(nv_ok, "P_target_MW", 120.0),
            turbine=pick_closest(gv_ok, "P_target_MW", 150.0))
VERB = {}
for key, path in (("reactor", RES / "inference/nuclear_inference_sweep.tokens.jsonl"),
                  ("turbine", RES / "inference/gas_inference_sweep.tokens.jsonl")):
    for r in tokens_rows(path):
        if r["idx"] == PICK[key]:
            VERB[key] = dict(idx=r["idx"], prompt=r["prompt"].strip("\n"), response=r["raw_output"])
            break
row_n = nv[nv.idx == PICK["reactor"]].iloc[0]
row_g = gv[gv.idx == PICK["turbine"]].iloc[0]
VERB["reactor"].update(target=float(row_n.P_target_MW), rho=float(row_n.llm_reactivity_pcm),
                       dur=float(row_n.llm_duration_s), achieved=float(row_n.pyrk_P_final_MW))
VERB["turbine"].update(target=float(row_g.P_target_MW), fuel=float(row_g.llm_Fuel_Flow_kg_s),
                       water=float(row_g.llm_Feedwater_Flow_kg_s), achieved=float(row_g.sim_Power_MW))

SEG = 375                                   # first request of the recorded 1 -> 10 mW segment
hw_first6 = hw[(hw.target_power_mW == 6.0) & (hw.hold_index == 0)].idx.iloc[0]
PICK.update(generator_b=int(hw_first6), generator_c=SEG)
for r in tokens_rows(HW / "hydro_inference.tokens.jsonl"):
    if r["idx"] in (PICK["generator_b"], PICK["generator_c"]):
        k = "generator_b" if r["idx"] == PICK["generator_b"] else "generator_c"
        row = hw[hw.idx == r["idx"]].iloc[0]
        VERB[k] = dict(idx=int(r["idx"]), prompt=r["prompt"].strip("\n"), response=r["raw_output"],
                       target=float(row.target_power_mW), applied_pwm=float(row.applied_pwm_percent),
                       measured=float(row.measured_power_mW))
dump("verbatim.json", VERB)
NUM["picks"] = PICK

# ------------------------------------------------------------------ c  one 10 Hz segment
print("[c] 10 Hz segment")
S = []
with open(HW / "samples.jsonl") as f:
    for line in tqdm(f, desc="10 Hz stream", unit="line", mininterval=1):
        r = json.loads(line)
        if r.get("type") == "sample":
            S.append((r["t"], r["power"], r["pwm"], r["flow"], r["pressure"]))
S = pd.DataFrame(S, columns=["t", "power", "pwm", "flow", "pressure"])
NUM["stream_samples"] = int(len(S))
seg = hw[(hw.idx >= SEG) & (hw.idx < SEG + 5)].copy()
t0 = float(seg.state_t_end.iloc[0]) - 1.0
t1 = float(seg.outcome_t_end.iloc[-1]) + 1.5
view = S[(S.t >= t0 - 5.0) & (S.t <= t1)].copy()
view["tt"] = view.t - t0
reqs = []
for _, r in seg.iterrows():
    reqs.append(dict(idx=int(r.idx), hold=int(r.hold_index),
                     state0=float(r.state_t_end - 1.0 - t0), state1=float(r.state_t_end - t0),
                     applied=float(r.applied_t - t0),
                     out0=float(r.outcome_t_end - 1.0 - t0), out1=float(r.outcome_t_end - t0),
                     state_power=float(r.current_power_mW), pwm=float(r.applied_pwm_percent),
                     measured=float(r.measured_power_mW), target=float(r.target_power_mW),
                     from_level=float(r.from_level_mW), latency=float(r.model_seconds)))
dump("segment.json", dict(t=view.tt.round(3).tolist(), power=view.power.round(4).tolist(),
                          pwm=view.pwm.round(3).tolist(), requests=reqs, t0_abs=t0))
NUM["segment"] = dict(idx=SEG, from_mW=reqs[0]["from_level"], to_mW=reqs[0]["target"],
                      pwm=[round(q["pwm"], 1) for q in reqs],
                      latency=[round(q["latency"], 1) for q in reqs])

# ------------------------------------------------------------------ a  layer-16 activations
print("[a] activations")
z = np.load(R / "analysis/hidden_states/olmo_cpt_sft_full.npz", allow_pickle=True)
H, dom = z["hidden"], z["domain"]
ch_idx = np.round(4095 * np.arange(32) / 31).astype(int)
DOMS = ["nuclear", "gas", "hydro"]
stack = []
for layer in tqdm(range(H.shape[1]), desc="depths"):
    X = H[:, layer, :][:, ch_idx].astype(np.float64)
    Z = (X - X.mean(0)) / X.std(0)
    stack.append([Z[dom == d].mean(0).round(4).tolist() for d in DOMS])
dump("activations.json", dict(channels=ch_idx.tolist(), domains=DOMS, depths=stack,
                              n_per_domain={d: int((dom == d).sum()) for d in DOMS}))
NUM["act_layer16_range"] = [float(np.min(stack[16])), float(np.max(stack[16]))]

dump("numbers.json", NUM)
print(json.dumps(NUM, indent=1))
