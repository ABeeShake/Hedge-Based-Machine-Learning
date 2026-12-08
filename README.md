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

## Repository Structure

```text
HedgeProject/
├── fast_engine/                     # Engine v2.3 walk-forward simulation, grid features, and 7 experts
├── ExpMethods/                      # Shared core (common.py), online aggregators (aggregators.py), 5-min grid (timegrid.py),
│                                    # evaluation utilities (evaluation.py), and locked protocol constants (globals.py)
├── run_simulation_chunk.py          # Run Engine v2.3 across cohorts/conditions (CLI & SLURM array/grid modes)
├── prepare_parquet_cohorts.py       # Convert MetaboNet Parquet cohorts (AZT1D, BrisT1D, OhioT1DM)
├── prepare_ohiot1dm.py              # Parse original OhioT1DM XML/CSV files
├── calculate_statistics.py          # Paired BCa CIs, bootstrap TOST, Wilcoxon, and Table S3
├── calculate_baselines.py           # Persistence and Uniform baseline comparisons
├── evaluate_clinical_and_weights.py # Clarke/Parkes EGA, hypoglycemia operating curves, weight trajectories
├── pool_external_cohorts.py         # T1D replication P1/P2 pooling and verdict rules
├── post_review_devmix.py            # Post-review Section 2 development-fitted fixed convex ensemble (DevMix)
├── post_review_comparisons.py       # Post-review Sections 1–6 (DevMix, DevRef, re-selection, simultaneous CIs, pooled sensitivity)
├── post_review_coverage.py          # Post-review Section 6.2 bootstrap coverage simulation
├── post_review_detector.py          # Post-review Section 7 Weinstock-locked chronological hypoglycemia detector
├── post_review_windows_gaps.py      # Post-review Sections 8–9 elapsed-time windows, 3-day truncation, long gaps
├── post_review_errors_cost.py       # Post-review Sections 10.3–11 unclipped BrisT1D, range errors, compute cost
├── post_review_provenance.py        # Post-review Sections 10.1–10.2 source-archive reconciliation & horizon alignment
├── generate_results_macros.py       # Generate primary LaTeX macros and supplementary tables
├── generate_post_review_outputs.py  # Generate post-review LaTeX macros, tables, and participant ECDF figure
├── check_macros.py                  # Automated verifier for generated + post-review macros, lint, and 150-word abstract
├── tests/test_post_review_synthetic.py  # Synthetic unit tests for all post-review routines
├── analysis_plans/                  # Replication plan, post-review plan (with Section 12 deviations), OSF manifest
├── external_results/                # Locked external validation, replication, and post-review CSVs + run records
├── slurm/                           # SLURM batch scripts for HPC execution
├── Makefile                         # One target per figure/table, `make check` baseline test, `make paper`, `make all`
├── baseline/                        # Frozen manuscript macros and table fingerprints for `make check`
├── tools/baseline_check.py          # Baseline comparison used by `make check`
├── reproduce.sh                     # Wrapper around the Makefile
├── requirements.txt                 # Direct dependencies, exact pins (Python 3.12)
└── requirements.lock                # Fully resolved dependency lock
```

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

- **Weinstock 2016** (Jaeb Center / GlucoBench): place per-participant CSVs (`Libre.GL`) in `./weinstock/`.
- **CGMacros** ([PhysioNet](https://physionet.org/content/cgmacros/1.0.0/), `Dexcom.GL`): place per-participant CSVs in `./cgmacros/`.
- **Hall 2018 & Dubosson D1NAMO** (GlucoBench): place converted CSVs in `./hall/` and `./dubosson/`.
- **AZT1D, OhioT1DM, BrisT1D** ([MetaboNet](https://metabo-net.org/data)): convert Parquet releases with `python3 prepare_parquet_cohorts.py`. For Section 10.1–10.2 provenance checks, place original archives at `azt1d/AZT1D.zip` ([Mendeley Data](https://doi.org/10.17632/gk9m674wcx.1)), `ohiot1dm/OhioT1DM.zip` (Ohio University under DUA; pass the archive password via `OHIOT1DM_ZIP_PASSWORD` or `--zip-password-file`), and `brist1d/BrisT1D.zip` ([data.bris](https://data.bris.ac.uk/data/dataset/33z5jc8fa6tob21ptrugzqog08)).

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
| `make manuscript` | locked CSVs | `generated_macros.tex`, `post_review_macros.tex`, LaTeX tables, then `check_macros.py` | seconds |
| `make paper` | engine forecasts in `Outputs/` | every analysis, table, figure and macro | hours |
| `make all` | raw cohort data | data preparation, Engine v2.3 simulation (about 1,000–2,000 CPU-hours; use `slurm/` on a cluster), then `make paper` | days |

**Baseline check.** `make check` is the reproducibility guarantee for refactoring: every macro the manuscript
uses (these are the rounded numbers printed in the paper) must keep exactly its baseline value, every LaTeX
table must be identical, and every regenerated CSV must match within a relative 1e-9. It never modifies the
working tree. After a deliberate change to a result, refresh the baseline with `make baseline-update` and
commit `baseline/manuscript_baseline.json` together with the manuscript change.

`bash reproduce.sh [--tables-only | --skip-sim]` is kept as a wrapper around these targets.

`make lint` runs `ruff` (config in `pyproject.toml`; `pip install -r requirements-dev.txt`).

All file locations are defined in `ExpMethods/paths.py`. If the manuscript repository is not checked out at `./overleaf`, set `HBML_OVERLEAF_DIR` to its location (for example `HBML_OVERLEAF_DIR=~/papers/hbml make check`).

For HPC runs of the full Engine v2.3 cohort simulations and post-review analyses, see the SLURM scripts in `slurm/` (adjust `--partition` for your cluster).

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
