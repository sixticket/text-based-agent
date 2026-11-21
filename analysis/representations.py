#!/usr/bin/env python3
"""Internal-representation analysis (Methods, "Internal-representation analysis"; Fig. 3).

Prompt-level representation = mean over input tokens at the embedding output and at every
decoder output. 450 prompts per domain: equally spaced cases from the ordered reactor and
turbine evaluation sweeps, and from the same joint model's recorded hardware run (generator).
PCA to at most 50 components, then silhouette with the three domain labels (and on each
two-domain subset). The pretrained backbone is encoded on the identical prompts, and linear
CKA compares pretrained and adapted representations within each domain at every depth.

    python analysis/representations.py extract    # model weights -> analysis/hidden_states/*.npz (MPS or CPU)
    python analysis/representations.py analyze    # npz -> results/representations/*.csv

The 1,350 prompts per model are distributed in results/representations/prompts.jsonl.
Model paths are set with --olmo-joint, --olmo-base, --granite-joint, --granite-base.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "results" / "representations" / "prompts.jsonl"
HIDDEN = ROOT / "analysis" / "hidden_states"
OUT = ROOT / "results" / "representations"

# trained model -> its pretrained backbone, encoded on the trained model's prompts
PAIRS = {"olmo_cpt_sft": "olmo_base", "granite_cpt_sft": "granite_base"}
DEFAULT_MODELS = {
    "olmo_cpt_sft": "trained_model/three_domain_state/olmo/sft/final",
    "olmo_base": "allenai/Olmo-3-1025-7B",
    "granite_cpt_sft": "trained_model/three_domain_state/granite/sft/final",
    "granite_base": "ibm-granite/granite-4.2-8b",
}
DOMAINS = ["nuclear", "gas", "hydro"]
PAIRWISE = [("nuclear", "gas"), ("nuclear", "hydro"), ("gas", "hydro")]
BATCH = 32


def prompts_for(variant: str) -> list[dict]:
    src = variant if variant in PAIRS else next(t for t, b in PAIRS.items() if b == variant)
    rows = [json.loads(l) for l in PROMPTS.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r["variant"] == src]
    return [r for d in DOMAINS for r in rows if r["domain"] == d]


def extract(models: dict[str, str]) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    HIDDEN.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    for variant, path in models.items():
        dest = HIDDEN / f"{variant}_full.npz"
        if dest.exists():
            print(f"skip {dest.name}")
            continue
        cases = prompts_for(variant)
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16, trust_remote_code=True,
                                                     low_cpu_mem_usage=True).to(device).eval()
        pooled, started = [], time.time()
        for i in range(0, len(cases), BATCH):
            batch = [c["prompt"] for c in cases[i:i + BATCH]]
            enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=True).to(device)
            with torch.inference_mode():
                out = model(**enc, output_hidden_states=True)
            mask = enc["attention_mask"].unsqueeze(-1).to(torch.float16)
            denom = mask.sum(dim=1)
            layers = [((h * mask).sum(dim=1) / denom).float().cpu().numpy() for h in out.hidden_states]
            pooled.append(np.stack(layers, axis=1).astype(np.float32))  # (batch, layers + 1, hidden)
        arr = np.concatenate(pooled, axis=0)
        np.savez(dest, hidden=arr, domain=np.array([c["domain"] for c in cases]),
                 idx=np.array([c["idx"] for c in cases]), text=np.array([c["prompt"] for c in cases]))
        print(f"saved {dest.name} {arr.shape} in {time.time() - started:.0f}s", flush=True)
        del model
        if device.type == "mps":
            torch.mps.empty_cache()


def pca_silhouette(x: np.ndarray, labels: np.ndarray, n_components: int = 50):
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score

    z = PCA(n_components=min(n_components, x.shape[0] - 1, x.shape[1]), random_state=0).fit_transform(x.astype(np.float32))
    return float(silhouette_score(z, labels)), z


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean(0)
    y = y - y.mean(0)
    return float(np.linalg.norm(x.T @ y) ** 2 / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze() -> None:
    from sklearn.decomposition import PCA

    OUT.mkdir(parents=True, exist_ok=True)
    sil_rows, pca_rows = [], []
    for variant in ["olmo_cpt_sft", "olmo_base", "granite_cpt_sft", "granite_base"]:
        z = np.load(HIDDEN / f"{variant}_full.npz")
        hidden, domain = z["hidden"], z["domain"]
        n = hidden.shape[1]
        for s in range(n):
            x = hidden[:, s, :]
            sil, proj = pca_silhouette(x, domain)
            pair = {f"silhouette_{a}_{b}": pca_silhouette(x[np.isin(domain, (a, b))], domain[np.isin(domain, (a, b))])[0]
                    for a, b in PAIRWISE}
            sil_rows.append(dict(variant=variant, state=s, depth=s / (n - 1), silhouette_3=sil, **pair))
            if s == n - 1 and variant in PAIRS:
                p2 = PCA(2, random_state=0).fit_transform(proj)
                pca_rows += [dict(variant=variant, domain=d, idx=i, pc1=a, pc2=b)
                             for d, i, (a, b) in zip(domain, z["idx"], p2)]
        print(f"{variant:16s} silhouette embedding {sil_rows[-n]['silhouette_3']:.3f} final {sil_rows[-1]['silhouette_3']:.3f}")
    write_csv(OUT / "silhouette_by_depth.csv", sil_rows)
    write_csv(OUT / "final_layer_pca.csv", pca_rows)

    cka_rows = []
    for trained, base in PAIRS.items():
        t, b = np.load(HIDDEN / f"{trained}_full.npz"), np.load(HIDDEN / f"{base}_full.npz")
        assert (t["domain"] == b["domain"]).all() and (t["idx"] == b["idx"]).all()
        n = t["hidden"].shape[1]
        for s in range(n):
            xt, xb = t["hidden"][:, s, :].astype(np.float32), b["hidden"][:, s, :].astype(np.float32)
            cka_rows.append(dict(variant=trained, base=base, state=s, depth=s / (n - 1),
                                 **{f"cka_{d}": linear_cka(xb[t["domain"] == d], xt[t["domain"] == d]) for d in DOMAINS}))
    write_csv(OUT / "cka_base_vs_trained.csv", cka_rows)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("extract", "analyze"))
    p.add_argument("--olmo-joint", default=DEFAULT_MODELS["olmo_cpt_sft"])
    p.add_argument("--olmo-base", default=DEFAULT_MODELS["olmo_base"])
    p.add_argument("--granite-joint", default=DEFAULT_MODELS["granite_cpt_sft"])
    p.add_argument("--granite-base", default=DEFAULT_MODELS["granite_base"])
    a = p.parse_args()
    if a.mode == "extract":
        extract({"olmo_cpt_sft": a.olmo_joint, "olmo_base": a.olmo_base,
                 "granite_cpt_sft": a.granite_joint, "granite_base": a.granite_base})
    else:
        analyze()
    return 0


if __name__ == "__main__":
    sys.exit(main())
