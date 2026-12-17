# HBML: Hedging-Based Machine Learning for Personalized CGM Glucose Forecasting

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Complete simulation engine, online aggregation library, statistical evaluation suite, and post-review analyses for:

> **Personalized Real-Time Blood Glucose Prediction via Hedging-Based Machine Learning**
> Abhishek Devarajan, Judong Shen, Michael Johnson, Devan V. Mehrotra, Hua Zhou, Jin Zhou, and Xiaowu Dai\*
> \*Correspondence: Xiaowu Dai (`dai@stat.ucla.edu`)

## Overview

Hedging-Based Machine Learning (`HBML-SFH-Sqrt`) formulates personalized multi-horizon continuous glucose monitoring (CGM) forecasting as online prediction with expert advice. Using only an individual's own accumulating CGM history (no population pretraining, no meal/insulin covariates, and no tuned learning rate), `HBML-SFH-Sqrt` combines seven causal forecasting experts—`ARIMA`, `ETS`, `XGBoost`, `NODE`, `N-HITS`, `Persistence`, and `RunningMean`—via Orabona--Pál $\sqrt{t}$-scale-free exponential weighting under $h$-step delayed feedback across 30-minute ($h=6$), 2-hour ($h=24$), and 5-hour ($h=60$) clock-time horizons.

All simulations use the locked **Engine v2.3** walk-forward protocol (`fast_engine/`) and shared online aggregator (`ExpMethods/aggregators.py`):
- **Development cohorts (exploratory):** Weinstock 2016 ($N = 195$–$197$ T1D older adults; GlucoBench `Libre.GL`) and CGMacros ($N = 44$ multi-metabolic adults; PhysioNet `Dexcom.GL`).
- **GlucoBench external validation (zero retuning):** Hall 2018 ($N = 57$) and Dubosson D1NAMO ($N = 7$ T1D).
- **Prospectively specified T1D replication ($N = 49$ primary, zero retuning):** AZT1D ($N = 23$), OhioT1DM ($N = 12$), and BrisT1D ($N = 14$ 5-min + $5$ descriptive 15-min stratum) from harmonized MetaboNet releases, reconciled against all three unmodified original source archives (AZT1D, OhioT1DM XML under DUA, and BrisT1D-Open).
- **OSF registrations:** Post-review analysis plan ([doi:10.17605/OSF.IO/E4FQM](https://doi.org/10.17605/OSF.IO/E4FQM)); retrospective T1D replication archive ([doi:10.17605/OSF.IO/WC2TX](https://doi.org/10.17605/OSF.IO/WC2TX)).

---

## How the results are produced

The paper's numbers come from four stages. Each stage reads only the output of the one before it, so a
reader can enter the pipeline at any stage (see [Reproducing Results](#reproducing-results)).

| Stage | Code | Reads | Writes |
| :--- | :--- | :--- | :--- |
| 1. Data preparation | `data_prep/` | raw cohort archives | `<cohort>/<id>.csv` (5-minute CGM series) |
| 2. Simulation (cluster) | `simulation/run_simulation_chunk.py` driving `fast_engine/` (Engine v2.3, 7 experts) | `<cohort>/*.csv` | `Outputs/<cohort>/h-*/context-*/forecasts/` |
| 3. Analysis | the analysis scripts listed below | `Outputs/` forecasts | CSVs in `overleaf/tables/`, `external_results/`, `validation_results/`, `loss_results/`, `fs_comparison/` |
| 4. Manuscript outputs | `manuscript/generate_results_macros.py`, `manuscript/generate_post_review_outputs.py`, figure scripts, `manuscript/check_macros.py` | the CSVs from stage 3 | LaTeX macros and tables, figures in `overleaf/` |

The engine forecasts (`Outputs/`, 94 GB uncompressed) are not part of this repository. They are archived on
Zenodo, [doi:10.5281/zenodo.25109388](https://doi.org/10.5281/zenodo.25109388), as one `outputs_<folder>.tar.gz`
per folder of `Outputs/` (about 27 GB in total) with a `SHA256SUMS.txt`, under a CC BY-NC 4.0 licence.
The OhioT1DM and Weinstock 2016 forecasts are shared with the written permission of their data providers; the
non-commercial terms follow the MetaboNet licence. The DOI above always resolves to the latest version of the archive. To rebuild stage 3 from it,
unpack the tarballs into `Outputs/` in the repository root (`for f in outputs_*.tar.gz; do tar -xzf "$f"; done`
from inside `Outputs/`) after checking `sha256sum -c SHA256SUMS.txt`, then run `make paper`. Stage 4 and the
CSV-only parts of stage 3 run from the locked CSVs that are committed here, which is what `make check` uses.

---

## Repository Structure

```text
HedgeProject/
├── fast_engine/                  # Engine v2.3: walk-forward simulation, grid features, the 7 experts
├── ExpMethods/                   # Shared package
│   ├── aggregators.py            #   online aggregators (HBML-SFH-Sqrt, HBML-FS, FTL, ...)
│   ├── evaluation.py             #   scoring mask, RMSE, Wilcoxon and paired summaries, file loaders
│   ├── timegrid.py               #   5-minute grid construction
│   ├── common.py                 #   LaTeX/macro helpers and p-value formatting (tex_p is the standard)
│   ├── globals.py                #   locked protocol constants and every random seed (Seeds)
│   ├── paths.py                  #   all file locations; HBML_OVERLEAF_DIR overrides the manuscript path
│   └── simulate.py, utils.py, visualizations.py   # v1 post-processing code still used by analysis/process_results.py
├── data_prep/                    # Stage 1: prepare_glucobench.py, prepare_parquet_cohorts.py, prepare_ohiot1dm.py
├── simulation/                   # Stage 2-3: run_simulation_chunk.py (CLI and SLURM array modes), run_postprocess_chunk.py
├── analysis/                     # Stage 3: aggregation (process_results.py), statistics, baselines, evaluate_*, analyze_*,
│   │                             #   compute_*, validation and timing scripts
│   ├── post_review/              #   the seven post-review analyses; run as `python -m analysis.post_review <name>`
│   └── secondary/                #   seed_stability, retrain_cadence, population_models; `python -m analysis.secondary <name>`
├── manuscript/                   # Stage 4: generate_results_macros.py, generate_post_review_outputs.py, check_macros.py,
│                                 #   generate_figures.py and the other figure scripts
├── tests/                        # test_core.py, test_engine.py, test_post_review_synthetic.py (synthetic data), test_entrypoints.py
├── tools/                        # baseline_check.py (`make check`), parquet_pure.py, inspect_source_zips.py
├── baseline/                     # frozen manuscript fingerprints and the cluster `pip freeze` the lock is based on
├── analysis_plans/               # replication plan, post-review plan, OSF manifest
├── external_results/, validation_results/, loss_results/, fs_comparison/   # locked result CSVs and run records
├── slurm/                        # SLURM jobs (`submit_grid.sh` is the entry point for the simulations)
├── run_on_vm.sh                  # cluster post-processing driver (needs Outputs/)
├── scripts/                      # reproduce.sh (wrapper around the Makefile); sync_to_vm.sh, export_from_vm.sh,
│                                 #   setup_vm_env.sh, copy_overleaf_images.sh (local <-> cluster helpers)
├── Makefile                      # one target per figure and table, plus test, lint, check, paper, all
├── requirements.txt, requirements.lock, requirements-dev.txt, pyproject.toml, .python-version
└── overleaf/                     # the manuscript repository (separate git repo, checked out here)
```

---

**Running scripts.** Every script is a module of one of the four stage packages (`data_prep`, `simulation`,
`analysis`, `manuscript`) and is run from the repository root as `python -m <package>.<script>`, for example
`python -m analysis.calculate_statistics`. The Makefile, `run_on_vm.sh` and the SLURM jobs already do this.
The documents in `analysis_plans/` are frozen as registered and name the scripts by their former root-level
paths (`calculate_statistics.py` is now `analysis/calculate_statistics.py`, and so on); git history follows the moves.

---

## Environment Setup

Python 3.12 (the paper used 3.12.12; see `.python-version`). Every dependency is pinned:
`requirements.txt` lists the direct dependencies with exact versions, and `requirements.lock` is the fully
resolved set for x86_64 Linux.

```bash
make env                       # python3.12 -m venv hedge-env && pip install -r requirements.lock
# or: uv venv -p 3.12 hedge-env && uv pip install -p hedge-env/bin/python -r requirements.lock
```

Engine v2.3 simulations ran in deterministic CPU mode (`FAST_ENGINE_DEVICE=cpu`, one thread per process) with Python 3.12.12, NumPy 2.5.4, SciPy 1.18.1, Pandas 2.3.3, PyTorch 2.14.1, XGBoost 3.4.1, StatsForecast 2.1.1, NeuralForecast 3.3.0, and TorchDyn 1.0.6 (`overleaf/tables/runtime_env.csv`). The Makefile sets the same environment variables. Every random seed (engine and bootstraps) is defined once, in `ExpMethods/globals.py` (`Seeds`).

---

## Data Setup

**Provenance.** The Weinstock and CGMacros files were provided by collaborators Jin Zhou and Hua Zhou through a
Box folder shared on 6 March 2024 (no earlier download date is recorded). The other cohorts come from the public
sources listed below. The cohort manifests (`<cohort>/*_manifest.csv`, source IDs and timestamps) are kept out of
git because the repository is public and OhioT1DM is under a data use agreement; `make check` needs them locally
(see [Reproducing Results](#reproducing-results)).

- **Weinstock 2016** (Jaeb Center / GlucoBench): place per-participant CSVs (`Libre.GL`) in `./weinstock/`.
- **CGMacros** ([PhysioNet](https://physionet.org/content/cgmacros/1.0.0/), `Dexcom.GL`): place per-participant CSVs in `./cgmacros/`.
- **Hall 2018 & Dubosson D1NAMO** (GlucoBench): place converted CSVs in `./hall/` and `./dubosson/`.
- **AZT1D, OhioT1DM, BrisT1D** ([MetaboNet](https://metabo-net.org/data)): convert Parquet releases with `python3 -m data_prep.prepare_parquet_cohorts`. For Section 10.1–10.2 provenance checks, place original archives at `azt1d/AZT1D.zip` ([Mendeley Data](https://doi.org/10.17632/gk9m674wcx.1)), `ohiot1dm/OhioT1DM.zip` (Ohio University under DUA; pass the archive password via `OHIOT1DM_ZIP_PASSWORD` or `--zip-password-file`), and `brist1d/BrisT1D.zip` ([data.bris](https://data.bris.ac.uk/data/dataset/33z5jc8fa6tob21ptrugzqog08)).

---

## Expert Models & Online Aggregator

| Expert | Library | Retrain Schedule | Notes |
| :--- | :--- | :--- | :--- |
| `ARIMA` (`AutoARIMA`) | `statsforecast` | Every 288 slots (24 h) | Context-limited ($C \in \{72, 144, 288, \text{full}\}$); fits on regular 5-min grid |
| `ETS` (`AutoETS`) | `statsforecast` | Every 288 slots (24 h) | Context-limited; fits on regular 5-min grid |
| `XGBoost` | `xgboost` | Every 288 slots (24 h) | 200 trees, 18 causal lag/rolling features; full history, real-reading targets only |
| `NODE` | `torchdyn` + `torchdiffeq` | Every 288 slots (24 h) | 2-layer `tanh` ODE (`dopri5`), chronological 80/20 early stopping; real-reading targets only |
| `N-HITS` | `neuralforecast` | Every 288 slots (24 h) | 3 residual MLP stacks, chronological 80/20 early stopping; real-reading targets only |
| `Persistence` | Closed-form | None | Latest real reading $y_t$ |
| `RunningMean` | Closed-form | None | Expanding mean over real readings up to slot $t$ |

The primary aggregator `HBML-SFH-Sqrt` (`ExpMethods/aggregators.py`) uses scale-free $\sqrt{t}$ exponential weighting ($\eta_t = \sqrt{\ln K / \sum_{s \le t} M_s^2}$, floor $\varepsilon = 10^{-8}$) updated strictly on revealed delayed squared errors with zero tuned learning-rate hyperparameters.

---

## Reproducing Results

All steps run through the `Makefile`; `make help` lists one target per manuscript figure (`fig-*`) and table
(`tab-*`), named after the manuscript's `\label`s.

| Command | Needs | Rebuilds | Time |
| :--- | :--- | :--- | :--- |
| `make test` | nothing | engine and post-review unit tests (synthetic data) | ~30 s |
| `make check` | locked CSVs in this repo, `overleaf/`, cohort `*_manifest.csv` files (kept out of git; pass `--manifests-dir` or set `HBML_MANIFEST_DIR`, default `~/Documents/HedgeProject_Archive/manifests`) | re-runs the CSV-only analyses and all macros/tables in a scratch copy and compares them with `baseline/manuscript_baseline.json` | ~1.5 min |
| `make manuscript` | locked CSVs, plus the cohort manifests copied into `<cohort>/<cohort>_manifest.csv` (git-ignored; without them the sample-size and span macros are missing) | `generated_macros.tex`, `post_review_macros.tex`, LaTeX tables, then `manuscript/check_macros.py` | seconds |
| `make paper` | engine forecasts in `Outputs/` | every analysis, table, figure and macro | hours |
| `make all` | raw cohort data | data preparation, Engine v2.3 simulation (about 1,000–2,000 CPU-hours; use `slurm/` on a cluster), then `make paper` | days |

**Baseline check.** `make check` is the reproducibility guarantee for refactoring: every macro the manuscript
uses (these are the rounded numbers printed in the paper) must keep exactly its baseline value, every LaTeX
table must be identical, and every regenerated CSV must match within a relative 1e-9. It never modifies the
working tree. After a deliberate change to a result, refresh the baseline with `make baseline-update` and
commit `baseline/manuscript_baseline.json` together with the manuscript change.

`bash scripts/reproduce.sh [--tables-only | --skip-sim]` is kept as a wrapper around these targets.

`make lint` runs `ruff` (config in `pyproject.toml`; `pip install -r requirements-dev.txt`).

All file locations are defined in `ExpMethods/paths.py`. If the manuscript repository is not checked out at `./overleaf`, set `HBML_OVERLEAF_DIR` to its location (for example `HBML_OVERLEAF_DIR=~/papers/hbml make check`).

### Running on the cluster

The simulations and everything that needs `Outputs/` ran on the UCLA cluster over SLURM. `scripts/sync_to_vm.sh`
uploads the code and data, `scripts/setup_vm_env.sh` builds the GPU-enabled environment, and `scripts/export_from_vm.sh`
pulls tables, figures and macros back. On the cluster:

```bash
git pull
python3 tests/test_engine.py                       # engine checks; ends with the full-pool smoke test
python3 -m analysis.analyze_segments                        # gaps, segments and forecast coverage (raw data only)
bash slurm/submit_grid.sh --conditions 0-23 --chunk_size 20 --throttle 4   # main simulations, 24 conditions
python3 -m simulation.run_simulation_chunk --list_conditions  # wait until every condition is DONE

# secondary analyses (can run alongside the main grid)
sbatch --array=0-5 slurm/secondary_population.slurm              # within-cohort population models
SCHEME=cross sbatch --array=0-5 slurm/secondary_population.slurm # cross-cohort population models
sbatch --array=0-5 slurm/secondary_cadence.slurm                 # refit every 6 / 24 / 48 h
sbatch --array=0-5 slurm/secondary_seeds.slurm                   # three random seeds

bash run_on_vm.sh                                  # post-processing, tables, macros (add --no-push to skip the push)
```

Before launching the full grid, time one participant to size the job:

```bash
python3 -m simulation.run_simulation_chunk --condition_idx 23 --patient_ids 001 --n_workers 1
cat Outputs/weinstock/h-5hr/context-fullhr/forecasts/001_forecasts.meta.json   # fit_s_mean per expert
```

**Re-running the cluster post-processing.** On 11 to 13 December 2026, `run_on_vm.sh` was re-run on the cluster
against the existing `Outputs/` and compared with the locked tables in the manuscript repository. Every table
matched within a relative 1e-9 except three: `hbml_ceg_comparison.csv` (Clarke percentages of the `HBML-FS`
variant on Weinstock, moves of 0.01 to 0.1 percentage points), `regime_summary_table.csv` (relative difference
below 4e-4) and `timings_summary.csv` (wall-clock times, which depend on the machine). The manuscript keeps the
locked versions of these files. The `HBML-FS` Clarke percentages varied slightly between two cluster re-runs, so
expect differences of that size there. The other numeric tables agreed within 1e-9; a few LaTeX tables differ
only in formatting (`2.0` versus `2` in the horizon column, one column-spacing setting).

The external cohorts, the T1D replication, the post-review analyses and the loss-variant studies have their own
jobs (`slurm/submit_external_pipeline.sh`, `slurm/submit_ohiot1dm_pipeline.sh`, `slurm/run_post_review*.slurm`,
`slurm/run_loss_*.slurm`); adjust `--partition` for your cluster.

### Secondary analyses

| Script | Question | Output tables |
| :--- | :--- | :--- |
| `analysis/secondary/population_models.py` | How does personal HBML compare with N-HITS / XGBoost trained on other participants, and does adding them as experts help? Participant-level 5-fold (or cross-cohort) training; no participant in both train and test. | `population_comparison.csv`, `table_population_comparison.tex` |
| `analysis/secondary/retrain_cadence.py` | Do results depend on refitting every 24 h? Refits every 6, 24 and 48 h on a fixed random subset (20 per cohort, 30-min and 5-h horizons, full history). | `retrain_cadence.csv`, `table_retrain_cadence.tex` |
| `analysis/secondary/seed_stability.py` | How much run-to-run variation comes from stochastic training (`NODE`, `NHITS`, `XGBoost`)? Three seeds (`0, 1, 2`) on 20 participants per cohort. | `seed_stability.csv`, `table_seed_stability.tex` |
| `analysis/evaluate_clinical_and_weights.py` | Event-level hypoglycemia (<70 mg/dL) detection, warning lead time, false alerts per day, Parkes error grid, weight concentration, `FTL`, `SFH-Sqrt` and regime summaries. | `hypoglycemia_events.csv`, `weight_diagnostics.csv`, `regime_summary_table.csv` and their `.tex` tables |

All write macros (`\Pop...`, `\Cadence...`, `\Seed...`, `\Hypo...`, `\Weight...`, `\Regime...`) through `manuscript/generate_results_macros.py`.

### Tests

`make test` runs `tests/test_core.py` (losses, aggregators, evaluation helpers, formatting, paths and seeds),
`tests/test_engine.py` (grid construction and no look-ahead, features, experts, aggregator equivalence;
the full-pool smoke test runs only where torch, xgboost, statsforecast and neuralforecast are installed) and
`tests/test_post_review_synthetic.py` (the post-review routines). All use synthetic data. `tests/test_entrypoints.py` checks that every module imports and every `python -m` call in the Makefile, SLURM jobs and scripts resolves.

---

## Engine protocol and changelog

**Engine v2.3.** Training targets are real readings only (`fast_engine.features.eligible_ends(..., observed=)`);
NODE and N-HITS trajectory losses are masked to real readings, so short-gap fills are model inputs only, and
RunningMean averages real readings. The validation split never overlaps training targets: where no valid split
exists, `models.chronological_val_split` returns none and the model trains on a short fixed budget. Window counts
per refit are logged in the forecast metadata (`fit_windows_*`, `n_fits_without_early_stopping`).
`ENGINE_VERSION = "2.3"`, and a forecast counts as finished only if its `<id>_forecasts.meta.json` (engine
version, settings, per-expert timings) matches the current engine. To run the clinical and pool-mechanism
analyses on cached v2.2 forecasts: `HBML_EVAL_ENGINE=2.2 python -m analysis.evaluate_clinical_and_weights --hypo-only` and
`HBML_EVAL_ENGINE=2.2 python -m analysis.analyze_pool_mechanism --full-only`.

**Engine v2.1 (still in force).**
- *Burn-in and refits.* Each participant's first 288 readings (24 h) train the experts and forecasts start after
  that. Every expert is refitted every 288 steps (`--retrain_interval`); between refits ARIMA and ETS update their
  state each step and the other experts only condition on new data.
- *Experts.* N-HITS and NODE are trained (Adam, warm-started at each refit). XGBoost uses lagged levels, multi-scale
  deltas and rolling statistics and predicts the change over the horizon. `Persistence` and `RunningMean` are in the pool.
- *Timing.* v1 stored the forecast made from y(0..t-1) at row t+h, so every expert was effectively forecasting
  h+1 steps ahead; v2 forecasts y(t+h) from y(0..t). All forecasts are clipped to 40-400 mg/dL.
- *Scoring window.* Every script scores rows `GlobalValues.eval_start` (288 + 60 = 348) to `T-10`, the same time
  points for all horizons.
- *Context.* `context` is the look-back an expert conditions on (ARIMA/ETS are fitted to it, N-HITS uses it as its
  input length); NODE, N-HITS and XGBoost are trained on all readings up to the refit time.
- *5-minute grid* (`ExpMethods/timegrid.py`). Weinstock has missing readings (27% of grid slots), so every
  participant is put on a 5-minute grid: each reading advances round(interval / 5 min) slots; gaps of up to 30 min
  are linearly filled as model inputs only; a longer gap starts a new segment, bridged by a straight line for inputs
  but never containing a training target; forecasts are issued only from slots with a real reading, after the
  burn-in and at least 1 h into a segment; only rows with a real reading at t+h and an issued forecast are scored
  (`ExpMethods/evaluation.scored_mask`). No expert sees a value after its origin
  (`tests/test_engine.py::test_grid_no_lookahead`). Forecast files have one row per grid slot, with 0 where no
  forecast was issued. Bridging keeps 97% of Weinstock N-HITS forecasts (requiring a whole window inside one
  segment would keep only 57-77%), and fewer than 3% of kept forecasts have an input window more than half bridged.
  CGMacros is already a gap-free 5-minute grid. `analysis/analyze_segments.py` reports gaps, segments and coverage.

---

## Citation

Citation metadata is in [CITATION.cff](CITATION.cff) (GitHub shows it as "Cite this repository"). For the
journal submission, each tagged GitHub release is archived on Zenodo through the GitHub–Zenodo integration,
which reads [.zenodo.json](.zenodo.json) and mints a versioned software DOI; cite that DOI together with the
forecast archive ([doi:10.5281/zenodo.25109388](https://doi.org/10.5281/zenodo.25109388)).

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
