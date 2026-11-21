# A shared language-based operating intelligence for energy systems

Code and data for the paper. One open-weight language model, adapted by continued pre-training
(CPT) and supervised fine-tuning (SFT) on textual operating records, generates numerical control
actions with physical explanations for three systems:

| System | Action | Evaluation |
|---|---|---|
| Reactor (NuScale-type SMR, 250 MW<sub>th</sub>) | reactivity insertion and ramp duration | PyRK point-kinetics simulator, 4,500 targets (20–240 MW) |
| Turbine (Åström–Bell drum boiler, Rankine cycle) | fuel and feedwater mass flow | IAPWS-IF97 steady-state cycle model, 1,200 targets (60 to 218.4 MW) |
| Generator (bench-scale hydraulic-electric testbed) | pump PWM | physical hardware, online, 455 requests per run |

Backbones: `allenai/Olmo-3-1025-7B` (revision `a81bae42db3975be1671e27b9c9a56da1a9f980f`) and
`ibm-granite/granite-4.2-8b` (revision `41a8a2d41c54ef4a71741b3e62604f4caaec9295`).

**Model weights are not included.** The repository contains the training data, the code to train
and evaluate every model in the paper, the per-request results behind every figure, and scripts
that regenerate the figures and the numbers quoted in the text.

## Quick start: reproduce the figures and numbers

```bash
pip install -r requirements.txt
python figures/make_figures.py      # -> figures/out/*.pdf and figures/out/paper_numbers.json
```

`make_figures.py` reads only files in this repository and needs no GPU. Fig. 1 is built by
[`figures/fig1/`](figures/fig1/README.md).

| Figure | Script | Data |
|---|---|---|
| Fig. 1 | `figures/fig1/build.py` | `figures/fig1/data/` (written by `figures/fig1/extract.py`) |
| Fig. 2 | `figures/make_figures.py` | `results/simulation/`, `hydro_testbed/results/` (first request of each segment) |
| Fig. 3 | `figures/make_figures.py` | `results/representations/` |
| Fig. 4 | `figures/make_figures.py` | `hydro_testbed/results/hw_three_domain_state_{olmo,granite}_sft_*` |
| Extended Data Fig. 1 | `figures/make_figures.py` | `hydro_testbed/results/` |
| Extended Data Fig. 2 | `figures/make_figures.py` | `figures/hardware_drawings/` |
| Extended Data Fig. 3 | `figures/make_figures.py` | `results/probes_perturbation/` |

The checks of the generated explanations and of the closed-loop PWM changes reported in the Results
are reproduced by a second script. It reads only files in this repository, needs no third-party
package and writes `results/explanations/explanation_checks.json`.

```bash
python analysis/explanation_checks.py
```

## Models in the paper

| Model | Training data | Training code | Results |
|---|---|---|---|
| Joint OLMo, CPT→SFT | 24,000 / 6,000 records, three systems | `code/three_domain/` | all figures |
| Joint OLMo, SFT only | same | `code/three_domain/` | Extended Data Fig. 3 |
| Joint Granite, CPT→SFT | same | `code/three_domain/`, `code/granite/` | Figs. 3–4, Extended Data Fig. 3 |
| Reactor-only OLMo, CPT→SFT | 8,000 / 2,000 | `code/olmo/cpt/`, `code/olmo/nuclear/` | Fig. 2a–c |
| Turbine-only OLMo, CPT→SFT | 8,000 / 2,000 | `code/olmo/cpt/`, `code/olmo/gas/` | Fig. 2d–f |
| Generator-only OLMo, CPT→SFT | 8,000 / 2,000 | `code/hydro_testbed/` | Fig. 2g–i, Extended Data Fig. 1 |

Training logs (loss curves, selected checkpoint, configuration) for each model are in
`training_logs/`.

## Repository layout

```
code/
  data/                 Reactor and turbine corpora with explanations (10,000 records each), split manifest,
                        data-generation and Gemini explanation scripts (datagen/)
  hydro_testbed/        Generator corpus: 10,000 measured operations, explanations, split; distillation;
                        generator-only training (train/, slurm/, scripts/)
  olmo/                 OLMo CPT/SFT, inference and simulator validation (reactor, turbine, joint)
  granite/              Granite CPT/SFT and simulator validation
  three_domain/         Joint three-system dataset, training and evaluation jobs, probe / perturbation sweep
  xai/attention_gpt/    Prompt construction and runtime helpers used by the sweep
  maintenance/          Training guards and the reactor re-validation job
  pyrk_repo/            Vendored PyRK used for reactor execution
  training_retention.py Best-checkpoint retention used by the joint and Granite trainers
hydro_testbed/          Online hardware evaluation (run_hydro.py), data-collection script, the three runs
analysis/
  representations.py    Prompt-representation extraction (needs weights) and silhouette / CKA / PCA
  explanation_checks.py Checks of generated explanations and closed-loop PWM changes
results/
  simulation/           Reactor and turbine sweeps: generated actions and simulator outcomes
  explanations/         Output of analysis/explanation_checks.py
  representations/      Silhouette and CKA by depth, final-layer PCA, the 1,350 prompts per model
  probes_perturbation/  Linear-probe scores by depth and reactor objective-perturbation results
training_logs/          Per-model training records
figures/                Figure scripts, Fig. 1 pipeline, generated figures, paper_numbers.json
```

### Simulation results (`results/simulation/`)

| Directory | Model |
|---|---|
| `reactor_domain_specific/` | reactor-only OLMo (simulator re-validation of 2026-09-08) |
| `turbine_domain_specific/` | turbine-only OLMo |
| `joint_olmo/` | joint OLMo, CPT→SFT (reactor and turbine) |

`inference/*_inference_sweep.csv` holds one row per request (target, generated text, parsed action);
`validation/*_validation_results.csv` holds the simulator outcome of every action and
`*_validation_summary.json` the aggregate metrics. Reactor executions run the full 300 s transient
with fuel and coolant limits of 1,200 and 345 °C. The turbine evaluation covers 24 bins from 60 to
218.4 MW (1,200 targets). The sweep files also contain a 25th bin from 218.4 to 225 MW, which lies
at the edge of the simulator's valid enthalpy range (3,900 kJ/kg) and is not part of the evaluation.
Commands in that bin that exceed the limit return no simulator output. This is a limit of the
simulator's property range and not a failure condition of the plant.

### Hardware results (`hydro_testbed/results/`)

See [`hydro_testbed/README.md`](hydro_testbed/README.md). Each run records every request
(`hydro_inference.csv`), the token IDs of every call and the full 10 Hz sensor stream.

## Training and evaluation

Training ran on NCSA DeltaAI (one NVIDIA GH200 per job) with Slurm; job files are next to each
script. Paths default to the original cluster workspace and are overridden by environment variables
(`TBA_WORK_ROOT`, `GRANITE_WORK_ROOT`, `HYDRO_WORK_ROOT`, `MODEL_ROOT`, `OUTPUT_ROOT`).

1. **Base models**: `python code/olmo/download_base_olmo.py`, `python code/granite/download_model.py`.
2. **Data**: reactor and turbine corpora are `code/data/{nuscale,boiler}_reasoning_augmented.json`;
   the generator corpus is `code/hydro_testbed/data/hydro_reasoning_augmented_10000_state.json`
   (`code/hydro_testbed/scripts/prepare_training_data.sh` builds its CPT/SFT datasets);
   `python code/three_domain/prepare_data.py` builds the joint 24,000 / 6,000 datasets
   (`code/three_domain/three_domain_manifest.json`).
3. **Single-system models**: `code/olmo/cpt/run_{nuclear,gas}.slurm`, then
   `code/olmo/nuclear/run_sft.slurm`, `code/olmo/gas/run_gas_sft.slurm`;
   `code/hydro_testbed/slurm/run_cpt.slurm`, then `run_sft.slurm`.
4. **Joint models**: `bash code/three_domain/submit_training.sh` (OLMo CPT→SFT, OLMo SFT-only,
   Granite CPT→SFT).
5. **Simulator evaluation**: `code/olmo/nuclear/run_inference.slurm` and `validate_pyrk.py`,
   `code/olmo/gas/run_inference_gas.slurm` and `validate_gas.py`;
   joint models: `bash code/three_domain/submit_evaluation.sh` (inference, PyRK / IF97 execution and the
   probe / perturbation sweep, `sweep_xai.py` and `analyze_sweep_xai.py`).
6. **Hardware**: `python hydro_testbed/run_hydro.py --model <final model>`.
7. **Representations**: `python analysis/representations.py extract`, then `analyze`.

Hyper-parameters: CPT on packed 2,048-token blocks, 2 epochs, effective batch 16, learning rate
2×10<sup>-5</sup>; SFT with input masking and weight 2 on numerical tokens, 3 epochs, effective batch 16,
learning rate 1×10<sup>-5</sup>; AdamW, cosine schedule, 5 % warm-up, bfloat16, seed 42,
lowest-validation-loss checkpoint. Inference is greedy, one output per request.

Explanations were generated with the Gemini API (`gemini-3-flash-preview`); the scripts read the key
from `GOOGLE_API_KEY` / `GEMINI_API_KEY` (see `code/hydro_testbed/.env.example`).

## Third-party code

`code/pyrk_repo/` (PyRK) and `figures/fig1/pylib/` (pyXSteam) are vendored copies distributed under
their own licenses. OLMo 3 and Granite 4.2 are used under their respective licenses.
