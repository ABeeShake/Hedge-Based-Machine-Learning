# T1D replication: which commitments are fixed in pre-results code

**Purpose.** In response to point 2 of the 28 November 2026 review, this file maps each commitment in `analysis_plans/preregistration_T1D_replication.md` to the earliest version-controlled evidence that fixed it.

**Order of events.**

| Event | Commit | Time |
|---|---|---|
| Analysis code committed, before any forecasts on AZT1D, OhioT1DM or BrisT1D | `5c1c6cf` | 27 Nov 2026, 15:20 PST |
| Results committed | `d3ec1b1` | 28 Nov 2026, 10:41 PST |
| Plan document committed | `893f0c3` | 28 Nov 2026, 10:47 PST |

The plan is byte-identical to the version last edited on 27 Nov 2026 at 15:09 PST. Readers cannot verify that date independently, so items supported only by the plan are marked as such below.

| Commitment | Earliest evidence | Where |
|---|---|---|
| Cohort identities (AZT1D, OhioT1DM, BrisT1D, BrisT1D 15-min) | `5c1c6cf` | `slurm/run_t1d_replication_sim_array.slurm` (`DATASETS`), `prepare_parquet_cohorts.py` (`COHORTS`) |
| Source-file SHA-256 checksums | `5c1c6cf` | `slurm/run_t1d_replication_sim_array.slurm` (`sha256sum -c`) |
| Preprocessing: whole record in time order, benchmark train/test labels ignored, clipping to [40, 400], duplicate handling | `5c1c6cf` | `prepare_parquet_cohorts.py` |
| 15-min stratum rule (median interval > 10 min) and its separate dataset | `5c1c6cf` | `prepare_parquet_cohorts.py` (`FIFTEEN_MIN_THRESHOLD`, `split_15min`) |
| Inclusion rule (≥ 288 scored targets), 288-reading burn-in, 5-min grid | `639c6ba` (18 Nov 2026) | `ExpMethods/globals.py` |
| Locked method (Engine v2.3, `HBML-SFH-Sqrt`, 7 experts), horizons, contexts | `03783a6` (24 Nov 2026) and earlier | `ExpMethods/`, `fast_engine/`, `run_simulation_chunk.py` |
| ±1 mg/dL margin | `639c6ba` | `ExpMethods/globals.py` (`equiv_margin_mgdl`) |
| Bootstrap TOST, BCa CI, Wilcoxon, ±5% relative TOST (P1 statistics) | `03783a6` | `calculate_statistics.py` (`paired_stats`, `bootstrap_tost`) |
| Per-cohort evaluation, best-expert definition, hypoglycemia metrics | `03783a6` | `evaluate_external_cohort.py`, `evaluate_clinical_and_weights.py` |
| Pooled estimand P2 (each participant against the best expert of their own cohort) | `5c1c6cf` | `pool_external_cohorts.py` |
| Verdict hierarchy (equivalent → worse → better → inconclusive) | `5c1c6cf` | `pool_external_cohorts.py: classify()` |
| Exploratory variant columns not to be used | `5c1c6cf` | `pool_external_cohorts.py` docstring |
| Replication criterion (equivalence in all 12 pooled configurations) | plan only (`893f0c3`) | — |
| Commitment to report every cohort whatever the result | plan only (`893f0c3`) | — |
| Exclusion of all exploratory analyses on these cohorts | plan only (`893f0c3`) | — |
| 15-min stratum descriptive, never pooled | partly `5c1c6cf` (`pool_external_cohorts.py` defaults to the three primary cohorts); otherwise plan only | — |
| Stopping rule | none: the analysis was specified to run once | — |

**Wording consequence (manuscript).** The replication is described as "external validation with a prospectively specified analysis; the plan was archived retrospectively." It is not called "pre-registered."
