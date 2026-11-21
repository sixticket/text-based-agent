"""Reproduce the quantitative figures and the numbers quoted in the paper from the released data.

Outputs (in figures/out/):
    fig2_three_domain_comparison.pdf   Fig. 2  domain-specific vs joint, reactor / turbine / generator
    fig3_representations.pdf           Fig. 3  silhouette vs depth, final-layer PCA, within-domain CKA
    fig4_closed_loop.pdf               Fig. 4  continuous generator operation, OLMo and Granite
    edfig1_transitions.pdf             ED Fig. 1  first-request error by setpoint transition
    edfig2_hardware.pdf                ED Fig. 2  testbed drawings (needs PyMuPDF; skipped otherwise)
    edfig3_probes_perturbation.pdf     ED Fig. 3  linear probes and objective perturbation
    paper_numbers.json                 every value quoted in the Results section

Fig. 1 is built separately by figures/fig1/build.py.

Usage:  python figures/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "out"
HW = ROOT / "hydro_testbed" / "results"

RUNS = {
    "reactor": [
        ("Domain-specific", "results/simulation/reactor_domain_specific/validation/nuclear_validation_results.csv"),
        ("Joint", "results/simulation/joint_olmo/validation/nuclear_validation_results.csv"),
    ],
    "turbine": [
        ("Domain-specific", "results/simulation/turbine_domain_specific/validation/gas_validation_results.csv"),
        ("Joint", "results/simulation/joint_olmo/validation/gas_validation_results.csv"),
    ],
    "generator": [
        ("Domain-specific", "hydro_testbed/results/hw_hydro_sft_20260916T040920Z/hydro_inference.csv"),
        ("Joint", "hydro_testbed/results/hw_three_domain_state_olmo_sft_20260915T235206Z/hydro_inference.csv"),
    ],
}
CLOSED_LOOP = [
    ("OLMo joint", "hw_three_domain_state_olmo_sft_20260915T235206Z"),
    ("Granite joint", "hw_three_domain_state_granite_sft_20260916T014049Z"),
]
XAI_MODELS = [
    ("olmo_cpt_sft", "OLMo CPT + SFT", "#0072B2"),
    ("olmo_sft_only", "OLMo SFT-only", "#56B4E9"),
    ("granite_cpt_sft", "Granite CPT + SFT", "#D55E00"),
]
COLORS = ["#0072B2", "#D55E00"]
DOMAINS = ["nuclear", "gas", "hydro"]
DOMAIN_COLORS = ["#0072B2", "#D55E00", "#009E73"]
DOMAIN_NAMES = ["Reactor", "Turbine", "Generator"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "axes.titlesize": 9, "legend.fontsize": 7,
})


def panel(ax, letter, x=-0.2, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontweight="bold", fontsize=11)


def performance_rows(domain, path):
    df = pd.read_csv(ROOT / path)
    if domain == "reactor":
        ok = df[df.pyrk_status == "success"]
        return len(df), ok.P_target_MW.to_numpy(), ok.pyrk_P_final_MW.to_numpy(), ok
    if domain == "turbine":
        # The evaluation covers 24 bins from 60 to 218.4 MW. The sweep files also hold a 25th bin
        # (218.4 to 225 MW) at the edge of the simulator's valid enthalpy range, which is not evaluated.
        df = df[df.bin_idx != 24]
        ok = df[df.sim_status == "success"]
        return len(df), ok.P_target_MW.to_numpy(), ok.sim_Power_MW.to_numpy(), ok
    first = df[df.hold_index == 0]  # first request of each setpoint segment
    return len(first), first.target_power_mW.to_numpy(), first.measured_power_mW.to_numpy(), first


def fig2(numbers):
    fig, axs = plt.subplots(3, 3, figsize=(7.2, 7.0), layout="constrained")
    for row, (domain, runs) in enumerate(RUNS.items()):
        for j, (label, path) in enumerate(runs):
            total, x, y, ok = performance_rows(domain, path)
            err = np.abs(y - x)
            rel = err / x * 100
            entry = {"n_requests": total, "n_success": len(ok), "MAE": err.mean(), "RMSE": np.sqrt((err ** 2).mean()),
                     "median_relative_error_pct": np.median(rel)}
            if domain != "generator":
                entry.update({"within_1pct_of_all": (rel < 1).sum() / total * 100,
                              "within_5pct_of_all": (rel < 5).sum() / total * 100})
            if domain == "reactor":
                entry["fuel_and_coolant_safe"] = int((ok.fuel_safe.astype(bool) & ok.coolant_safe.astype(bool)).sum())
            numbers.setdefault("fig2", {}).setdefault(domain, {})[label] = entry
            axs[row, 0].scatter(x, y, s=3, alpha=0.4, color=COLORS[j], label=label, rasterized=True)
            axs[row, 1].plot(np.sort(rel), np.arange(1, len(rel) + 1) / total * 100, color=COLORS[j], label=label)
            thresholds = [1, 3, 5] if row < 2 else [10, 20, 50]
            axs[row, 2].bar(np.arange(3) + (j - 0.5) * 0.34, [(rel < t).sum() / total * 100 for t in thresholds],
                            0.34, color=COLORS[j], label=label)
        unit = "MW" if row < 2 else "mW"
        lo, hi = [(20, 240), (60, 218.4), (0, 12)][row]
        axs[row, 0].plot([lo, hi], [lo, hi], ":", color=".3")
        axs[row, 0].set(xlabel=f"Target power ({unit})", ylabel=f"Achieved power ({unit})", title=DOMAIN_NAMES[row])
        axs[row, 1].set(xlabel="Absolute relative error (%)", ylabel="All requests (%)",
                        xlim=(0, 10 if row < 2 else 100), ylim=(0, 103), title="Cumulative accuracy")
        axs[row, 2].set(xticks=np.arange(3), xticklabels=[f"<{t}%" for t in thresholds], ylabel="All requests (%)",
                        ylim=(0, 105), title="Threshold accuracy")
        for col in range(3):
            panel(axs[row, col], "abcdefghi"[row * 3 + col])
    axs[0, 0].legend(loc="upper left")
    fig.savefig(OUT / "fig2_three_domain_comparison.pdf")
    plt.close(fig)


def fig3(numbers):
    rep = ROOT / "results" / "representations"
    s = pd.read_csv(rep / "silhouette_by_depth.csv")
    c = pd.read_csv(rep / "cka_base_vs_trained.csv")
    p = pd.read_csv(rep / "final_layer_pca.csv")
    fig = plt.figure(figsize=(7.2, 5.5))
    gs = fig.add_gridspec(2, 6, left=0.08, right=0.98, bottom=0.14, top=0.93, wspace=1.7, hspace=0.95)
    axs = [fig.add_subplot(gs[0, i:i + 2]) for i in (0, 2, 4)] + [fig.add_subplot(gs[1, :3]), fig.add_subplot(gs[1, 3:])]
    for v, lbl, ls in [("olmo_cpt_sft", "OLMo joint", "-"), ("olmo_base", "OLMo base", ":")]:
        d = s[s.variant == v]
        axs[0].plot(d.depth, d.silhouette_3, color=COLORS[0], label=lbl, ls=ls)
    axs[0].set(xlabel="Normalized depth", ylabel="Three-domain silhouette", ylim=(0.6, 1.02), title="Domain separation")
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)
    for ax, v, title in zip(axs[1:3], ["olmo_cpt_sft", "granite_cpt_sft"], ["OLMo final layer", "Granite final layer"]):
        d = p[p.variant == v]
        for dom, col in zip(DOMAINS, DOMAIN_COLORS):
            m = d.domain == dom
            ax.scatter(d.pc1[m], d.pc2[m], s=4, c=col, alpha=0.55, edgecolors="none", rasterized=True)
        ax.set(xlabel="PC 1", ylabel="PC 2", title=title)
    for ax, v, title in zip(axs[3:], ["olmo_cpt_sft", "granite_cpt_sft"],
                            ["Training-associated change in OLMo", "Training-associated change in Granite"]):
        d = c[c.variant == v]
        for dom, col in zip(DOMAINS, DOMAIN_COLORS):
            ax.plot(d.depth, d["cka_" + dom], color=col)
        ax.set(xlabel="Normalized depth", ylabel="CKA to base", ylim=(0.35, 1.03), title=title)
    fig.legend([Line2D([0], [0], color=x, lw=2) for x in DOMAIN_COLORS], DOMAIN_NAMES, loc="lower center",
               bbox_to_anchor=(0.56, 0.012), ncol=3, frameon=False, title="Domain colors in b–e")
    for i, ax in enumerate(axs):
        panel(ax, "abcde"[i], -0.12 if i >= 3 else -0.21, 1.1)
    fig.savefig(OUT / "fig3_representations.pdf")
    plt.close(fig)

    rep_numbers = {}
    for v in ["olmo_cpt_sft", "olmo_base", "granite_cpt_sft", "granite_base"]:
        d = s[s.variant == v].sort_values("depth")
        rep_numbers[v] = {"silhouette_embedding": d.silhouette_3.iloc[0], "silhouette_final": d.silhouette_3.iloc[-1],
                          "pairwise_final": d.iloc[-1][["silhouette_nuclear_gas", "silhouette_nuclear_hydro",
                                                        "silhouette_gas_hydro"]].to_dict()}
    for v in ["olmo_cpt_sft", "granite_cpt_sft"]:
        d = c[c.variant == v].sort_values("depth").iloc[-1]
        rep_numbers[v]["cka_final"] = {k: d["cka_" + k] for k in DOMAINS}
    numbers["fig3"] = rep_numbers


def closed_loop_metrics(d):
    err = (d.measured_power_mW - d.target_power_mW).abs()
    rel = err / d.target_power_mW * 100
    hi = d.target_power_mW >= 0.5
    by_hold = err.groupby(d.hold_index).mean()
    seg = np.repeat(np.arange(len(d) // 5), 5)
    reached, times = 0, []
    for _, g in d.groupby(seg):
        hit = g[(g.measured_power_mW - g.target_power_mW).abs() <= 0.2]
        if len(hit):
            reached += 1
            times.append(hit.outcome_t_end.iloc[0] - g.state_t_end.iloc[0])  # same definition as summary.json
    return {
        "requests": len(d), "parse_success": int(d.parse_success.sum()),
        "duration_min": (d.outcome_t_end.iloc[-1] - d.state_t_end.iloc[0] + 1.0) / 60,
        "median_loop_period_s": float(np.median(np.diff(d.applied_t))),
        "model_latency_mean_s": d.model_seconds.mean(), "model_latency_max_s": d.model_seconds.max(),
        "MAE_mW": err.mean(), "RMSE_mW": np.sqrt((err ** 2).mean()),
        "median_relative_error_pct": rel.median(), "within_20pct": (rel < 20).mean() * 100,
        "ge_0p5mW_median_relative_error_pct": rel[hi].median(), "ge_0p5mW_within_20pct": (rel[hi] < 20).mean() * 100,
        "MAE_by_request_position_mW": by_hold.tolist(),
        "segments_reaching_0p2mW_pct": reached / (len(d) // 5) * 100,
        "median_time_to_0p2mW_s": float(np.median(times)),
        "max_pressure_psi": d.measured_pressure_psi.max(),
        "median_outcome_window_power_std_mW": d.measured_power_std_mW.median(),
    }


def actuator_response_s(d, samples_path):
    """Median time from command application until the 10 Hz power signal covers 90 % of the change
    between the state-window mean and the outcome-window mean (first request of each segment,
    changes of at least 0.5 mW)."""
    s = [json.loads(line) for line in samples_path.open()]
    s = [x for x in s if x.get("type") == "sample"]
    t = np.array([x["t"] for x in s])
    p = np.array([x["power"] for x in s])
    lags = []
    for _, q in d[d.hold_index == 0].iterrows():
        pre = p[(t > q.state_t_end - 1) & (t <= q.state_t_end)].mean()
        post = p[(t > q.outcome_t_end - 1) & (t <= q.outcome_t_end)].mean()
        if abs(post - pre) < 0.5:
            continue
        m = (t > q.applied_t) & (t <= q.outcome_t_end)
        hit = np.where((p[m] - pre) / (post - pre) >= 0.9)[0]
        if len(hit):
            lags.append(t[m][hit[0]] - q.applied_t)
    return float(np.median(lags)), len(lags)


def fig4(numbers):
    fig = plt.figure(figsize=(7.2, 7.4))
    gs = fig.add_gridspec(4, 2, left=0.09, right=0.985, bottom=0.08, top=0.925, hspace=0.78, wspace=0.33,
                          height_ratios=[1, 1, 1, 0.95])
    axs = np.array([[fig.add_subplot(gs[i, j]) for j in range(2)] for i in range(3)])
    last = fig.add_subplot(gs[3, :])
    for j, (title, run) in enumerate(CLOSED_LOOP):
        d = pd.read_csv(HW / run / "hydro_inference.csv")
        m = closed_loop_metrics(d)
        m["actuator_response_90pct_median_s"], m["actuator_response_n"] = actuator_response_s(d, HW / run / "samples.jsonl")
        numbers.setdefault("fig4", {})[title] = m
        t = (d.outcome_t_end - d.outcome_t_end.iloc[0]) / 60
        axs[0, j].step(t, d.target_power_mW, color=".45", lw=0.8, where="post")
        axs[0, j].plot(t, d.measured_power_mW, color=COLORS[j], lw=0.7)
        axs[0, j].set(title=title, ylabel="Power (mW)", ylim=(-0.5, 14))
        axs[1, j].plot(t, d.applied_pwm_percent, color=COLORS[j], lw=0.7)
        axs[1, j].set(ylabel="Pump PWM (%)", ylim=(-2, 102))
        axs[2, j].plot(t, d.measured_power_mW - d.target_power_mW, color=COLORS[j], lw=0.7)
        axs[2, j].axhline(0, color=".5", lw=0.5)
        axs[2, j].set(ylabel="Signed error (mW)", ylim=(-4, 4))
        for i in range(3):
            axs[i, j].set(xlabel="Elapsed time (min)", xlim=(0, 62))
            panel(axs[i, j], "abcdef"[i * 2 + j], -0.18, 1.1)
        mae = (d.measured_power_mW - d.target_power_mW).abs().groupby(d.hold_index).agg(["mean", "count"])
        assert list(mae["count"]) == [91] * 5
        last.plot(np.arange(1, 6), mae["mean"], marker="o", ms=3, lw=1.2, color=COLORS[j])
    fig.legend([Line2D([0], [0], color=".45"), Line2D([0], [0], color=COLORS[0]), Line2D([0], [0], color=COLORS[1])],
               ["Target", "OLMo measured / action", "Granite measured / action"], loc="upper center",
               bbox_to_anchor=(0.55, 0.994), ncol=3, frameon=False)
    last.set(xlabel="Request number within each setpoint segment", ylabel="MAE (mW)", xticks=range(1, 6), ylim=(0, 0.7))
    panel(last, "g", -0.08, 1.1)
    last.text(0.98, 0.95, "91 segments per model", transform=last.transAxes, ha="right", va="top", fontsize=7)
    fig.savefig(OUT / "fig4_closed_loop.pdf")
    plt.close(fig)


def edfig1():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), layout="constrained")
    for ax, (title, path) in zip(axs, RUNS["generator"]):
        d = pd.read_csv(ROOT / path)
        d = d[d.hold_index == 0].copy()
        d["abs_error"] = (d.measured_power_mW - d.target_power_mW).abs()
        a = d.pivot_table(index="from_level_mW", columns="target_power_mW", values="abs_error").sort_index()
        im = ax.imshow(a, vmin=0, vmax=2, cmap="cividis")
        ax.set(xticks=range(len(a.columns)), xticklabels=a.columns, yticks=range(len(a)), yticklabels=a.index,
               xlabel="Requested power (mW)", ylabel="Previous target (mW)", title=title)
        ax.tick_params(axis="x", labelrotation=90)
    fig.colorbar(im, ax=axs, label="First-request absolute error (mW)", shrink=0.8)
    fig.savefig(OUT / "edfig1_transitions.pdf")
    plt.close(fig)


def edfig2():
    try:
        import fitz  # PyMuPDF
    except ImportError:
        print("PyMuPDF not installed; skipping edfig2_hardware.pdf")
        return
    src = Path(__file__).resolve().parent / "hardware_drawings"
    out = fitz.open()
    page = out.new_page(width=520, height=660)
    for i, name in enumerate(["figure-1-hydraulic-architecture.pdf", "figure-4-power-generator.pdf"]):
        page.insert_text((8, 15 + i * 330), "ab"[i], fontsize=12, fontname="hebo")
        page.show_pdf_page(fitz.Rect(8, 22 + i * 330, 512, 325 + i * 330), fitz.open(src / name), 0)
    out.save(OUT / "edfig2_hardware.pdf")


def edfig3(numbers):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.25))
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.31, top=0.87, wspace=0.5)
    conds = ["mask_target", "target_minus", "target_plus"]
    for k, (v, label, col) in enumerate(XAI_MODELS):
        src = ROOT / "results/probes_perturbation" / v
        df = pd.read_csv(src / "probes.csv")  # query immediately before the first action value
        depth_max = df.state_index.max()
        a = df[df.task == "domain"]
        axs[0].plot(a.state_index / depth_max, a.score, color=col, lw=1.2)
        entry = {"domain_probe_min_balanced_accuracy": a.score.min()}
        for dom, ls in [("nuclear", "-"), ("gas", "--")]:
            a = df[(df.task == "target_mw") & (df.domain == dom)]
            axs[1].plot(a.state_index / depth_max, a.score, color=col, ls=ls, lw=1.2)
            entry[f"objective_probe_min_R2_depth_ge_0.6_{dom}"] = a[a.state_index / depth_max >= 0.6].score.min()
            entry[f"objective_probe_test_n_{dom}"] = int(a.test_n.iloc[0])
        pert = pd.read_csv(src / "perturbation_reactor.csv")
        vals = {c: pert[pert.condition == c].delta_logprob_reactivity.to_numpy() for c in conds}
        assert all(len(a) == 4500 for a in vals.values())
        med = np.array([np.median(vals[c]) for c in conds])
        lo = np.array([np.percentile(vals[c], 25) for c in conds])
        hi = np.array([np.percentile(vals[c], 75) for c in conds])
        xs = np.arange(3) + (k - 1) * 0.25
        axs[2].bar(xs, med, width=0.24, color=col)
        axs[2].errorbar(xs, med, yerr=[med - lo, hi - med], fmt="none", ecolor=".25", lw=0.6)
        entry["perturbation_median_delta_logprob"] = dict(zip(conds, med.tolist()))
        numbers.setdefault("edfig3", {})[v] = entry
    for i, ax in enumerate(axs):
        panel(ax, "abc"[i], -0.23, 1.13)
    axs[0].set(xlabel="Normalized depth", ylabel="Balanced accuracy", ylim=(0, 1.05), title="Domain probe")
    axs[1].set(xlabel="Normalized depth", ylabel="Held-out objective $R^2$", ylim=(0, 1.05), title="Objective probe")
    axs[2].set(xticks=range(3), xticklabels=["Masked", "−1%", "+1%"], ylabel="Δ log-probability",
               xlabel="Objective perturbation", title="Reactivity sensitivity")
    axs[2].axhline(0, lw=0.5, color=".4")
    fig.legend([Line2D([0], [0], color=c, lw=2) for _, _, c in XAI_MODELS], [m for _, m, _ in XAI_MODELS],
               loc="lower center", bbox_to_anchor=(0.52, 0.11), ncol=3, frameon=False)
    fig.legend([Line2D([0], [0], color=".3", ls=x) for x in ["-", "--"]], ["Reactor (b)", "Turbine (b)"],
               loc="lower center", bbox_to_anchor=(0.52, 0.025), ncol=2, frameon=False)
    fig.savefig(OUT / "edfig3_probes_perturbation.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    numbers = {}
    fig2(numbers)
    fig3(numbers)
    fig4(numbers)
    edfig1()
    edfig2()
    edfig3(numbers)
    clean = json.loads(json.dumps(numbers, default=float))
    (OUT / "paper_numbers.json").write_text(json.dumps(clean, indent=2))
    print(json.dumps(clean, indent=1))


if __name__ == "__main__":
    main()
