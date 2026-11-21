# Hydraulic-electric generator testbed

`run_hydro.py` runs the online evaluation reported in the paper (Fig. 1c, Fig. 2g–i, Fig. 4,
Extended Data Fig. 1). The frozen model drives the pump. A Raspberry Pi streams sensors at
10 Hz without pause; for each requested target power the host takes the latest 1 s of the
stream as the state, calls the model once (greedy), applies the PWM immediately, and reads the
outcome from the 1 s window ending 2 s after application. That window is the next state.

Targets are 0.05, 0.2, 0.5, 1, 2, 4, 6, 8, 10 and 12 mW. An Eulerian traversal of all ordered
pairs (seed 42), with an initial segment, gives 91 segments; each target is requested five
times in a row (`--hold 5`), so one run yields 455 requests: the first request of each segment
gives single-request accuracy and all 455 give closed-loop tracking.

```bash
cd hydro_testbed
python run_hydro.py --self-test
python run_hydro.py --simulate --yes --model <path/to/model>   # offline check, no hardware
python run_hydro.py --model <path/to/model>                     # hardware run
```

`hardware/normal_operation.py` collected the 10,000 measured operations of the training corpus
(`data/hydro_measurements_10000.csv`; split in `data/splits/` and
`data/hydro_split_manifest_10000.json`).

Connection settings come from the environment: `HYDRO_PI_HOST`, `HYDRO_PI_USER`,
`HYDRO_PI_PASSWORD` (or a prompt), `HYDRO_HARDWARE_MODULE`.

## Runs reported in the paper (`results/`)

| Directory | Model | Used in |
|---|---|---|
| `hw_hydro_sft_20260916T040920Z` | Domain-specific OLMo (generator only), CPT→SFT | Fig. 2g–i, ED Fig. 1 |
| `hw_three_domain_state_olmo_sft_20260915T235206Z` | Joint OLMo, CPT→SFT | Fig. 1b,c, Fig. 2g–i, Fig. 4, ED Fig. 1 |
| `hw_three_domain_state_granite_sft_20260916T014049Z` | Joint Granite, CPT→SFT | Fig. 4 |

Each run directory contains:

| File | Content |
|---|---|
| `hydro_inference.csv` | One row per request: state, target, generated and applied PWM, measured outcome, error, latency, raw model output |
| `hydro_inference.tokens.jsonl` | Prompt and generated token IDs of every call |
| `samples.jsonl` | Full 10 Hz sensor stream |
| `run_config.json` | Run parameters and target sequence |
| `summary.json` | Run-level metrics |
| `transition_matrix.csv`, `transition_heatmap.png`, `tracking_timeseries.png` | Per-run diagnostics |
