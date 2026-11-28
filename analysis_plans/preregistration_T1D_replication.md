# Pre-registered analysis plan: T1D external replication of HBML-SFH-Sqrt

**Written:** 27 November 2026, before any forecast, error or alarm metric has been computed on the cohorts below.
**Binding version:** the repository commit that first adds this file. Its commit date is the registration date. Any later edit to this file is a deviation and is listed in Section 11.

## 1. Purpose

The development cohorts (Weinstock 2016, CGMacros) were used to build the method and to choose the ±1 mg/dL margin and the inclusion rule. The first external check (Hall 2018, N = 57, no T1D; Dubosson D1NAMO, N = 7, T1D) is already reported. HBML was equivalent to the best single expert in 12/12 Hall configurations and 0/12 Dubosson configurations. Dubosson is the only external T1D evidence, and it is very small.

This plan defines a single confirmatory test of the main claim in people with type 1 diabetes:

> At every horizon and context, cohort-mean RMSE of HBML-SFH-Sqrt is within ±1 mg/dL of the best single expert in that cohort.

The test uses three independent T1D cohorts. The Hall and Dubosson results are not changed or removed. They stay in the paper as the first external check, with their post-lock analyses labelled exploratory.

## 2. What the authors had seen before writing this plan

- **Hall and Dubosson:** all results, as reported in the manuscript.
- **AZT1D, OhioT1DM, BrisT1D:** data descriptors only. These are the participant counts, sampling intervals, record spans, CGM device and insulin-delivery fields, proportion of gaps over 30 minutes, and the number of readings outside [40, 400] mg/dL (Section 4). They were read to check eligibility and to fix the preprocessing rules. No forecasts, residuals, RMSE or hypoglycaemia metrics have been computed on these cohorts with this or any other method by the authors.
- **OhioT1DM:**
  - `prepare_ohiot1dm.py` (XML/CSV converter) was committed on 25 November 2026 (commit `6fdfd0f`), after a reviewer asked about OhioT1DM.
  - The data were not obtained or run at that point. As of this plan the repository holds no OhioT1DM forecasts or evaluation outputs (no `Outputs/ohiot1dm` or `external_results/ohiot1dm`). The engine-format CSVs in `ohiot1dm/` were first written on 27 November 2026 by `prepare_parquet_cohorts.py`, together with this plan.
  - OhioT1DM and BrisT1D are public benchmark datasets that other groups have used for forecasting. The authors know published results on them in general terms, but those results do not involve HBML or this expert pool.

## 3. Cohorts

The source files are harmonized Parquet releases with a common 39-column schema, placed in the repository root on 27 November 2026.

| Dataset name in pipeline | Source file (SHA-256) | Participants | CGM | Insulin delivery | Sampling | Record span |
|---|---|---:|---|---|---|---|
| `azt1d` | `AZT1D.parquet` (`e1a2c53d…0f0df0`) | 23 | Dexcom G6 | Control-IQ closed loop (all) | 5 min | 28–49 d |
| `ohiot1dm` | `OhioT1DM.parquet` (`a41b443d…cf`) | 12 | Medtronic Enlite | Medtronic 530G/630G, sensor-augmented pump | 5 min | 50–58 d |
| `brist1d` | `BrisT1D.parquet` (`d7e93bf1…ed`) | 14 | Dexcom G6 / One, Medtronic Guardian 4 | Mixed closed loop and sensor-augmented pump (often unrecorded) | 5 min | 97–223 d |
| `brist1d_15min` (sensitivity only) | same file | 5 | FreeStyle Libre 2 (P21: Libre 2 and G6) | Mixed / unrecorded | 15 min | 95–223 d |

Full SHA-256 checksums are in `slurm/run_t1d_replication_sim_array.slurm`, which checks them before conversion.

The **primary replication set** is `azt1d`, `ohiot1dm` and `brist1d`: N = 49 if every participant meets the inclusion rule. All 54 participants have far more than the minimum data, so no exclusions are expected.

## 4. Preprocessing (`prepare_parquet_cohorts.py`)

1. **Rows kept.** Keep every row with a non-missing CGM value, in time order, for each participant's whole record. Ignore the benchmark labels `is_test` and `subject_split_across_traintest`, because the online protocol scores each record causally from start to end.
2. **Clipping.** Clip glucose to [40, 400] mg/dL, the sensor range already used by the locked protocol. The manifest records the counts per participant: nothing clipped in AZT1D or OhioT1DM; up to 101 low and 223 high readings per BrisT1D participant.
3. **Duplicate timestamps.** For exact duplicates, keep the last value. The engine also drops readings less than 2.5 minutes apart.
4. **Participant numbering.** Number participants 001, 002, … in ascending order of source id.
5. **Sampling stratum.** A participant whose median interval between consecutive readings exceeds 10 minutes belongs to the 15-minute stratum. In BrisT1D these participants (P01, P05, P06, P13, P21) go to the separate dataset `brist1d_15min`. AZT1D and OhioT1DM have none; the converter stops if any appear.
6. **Diagnosis.** Every participant is labelled T1D, which means the Parkes Type 1 grid is used.

## 5. Method and protocol (locked; no retuning)

- **Engine and aggregator.** Engine v2.3 and the primary aggregator `HBML-SFH-Sqrt`, exactly as in the binding commit.
- **Expert pool.** K = 7: ARIMA, ETS, N-HITS, NODE, XGBoost, Persistence and RunningMean. Expert hyperparameters and refit schedule are unchanged.
- **Grid and gaps.** 5-minute clock-time grid. Gaps of 30 minutes or less are filled for inputs only, and longer gaps split segments (`ExpMethods/globals.py`).
- **Burn-in and inclusion.** A 288-reading burn-in. A participant is included in a configuration if they have at least 288 scored targets in it.
- **Horizons and contexts.** Horizons h ∈ {6, 24, 60} slots (30 min, 2 h, 5 h); contexts {6 h, 12 h, 24 h, full}. That gives 12 configurations per cohort.
- **15-minute stratum.** It runs through the same unchanged engine:
  - each 15-minute reading occupies one slot, and the two slots between consecutive readings are filled for inputs only;
  - forecasts are issued and scored only at real readings, so horizons keep their clock-time meaning;
  - the burn-in remains 288 real readings, about 3 days at 15-minute sampling.

  No 15-minute engine variant will be built or run.

**Pipeline.** Two SLURM jobs, each run once (resubmitting unfinished tasks is not a rerun; see below):

```
SIM=$(sbatch --parsable slurm/run_t1d_replication_sim_array.slurm)
sbatch --dependency=afterok:$SIM slurm/run_t1d_replication_post.slurm
```

- **Simulation array** (`run_t1d_replication_sim_array.slurm`): 648 tasks, one per dataset × configuration × participant.
  - The first task checks the Parquet checksums, converts the CSVs if they are missing, and runs `tests/test_engine.py`.
  - Each task writes one participant's forecasts with a `.meta.json`.
  - If tasks run out of time or fail, the same array is resubmitted. Completed participants are skipped, so every forecast is still computed once with the same settings.
- **Post-processing job** (`run_t1d_replication_post.slurm`):
  - stops unless every forecast is complete;
  - runs `run_postprocess_chunk.py` and the locked `evaluate_external_cohort.py` for each dataset, writing to `external_results/<ds>/`;
  - runs `pool_external_cohorts.py` for the three primary cohorts.

SLURM wall-time, memory and concurrency settings are operational, not analytic. They may be changed (for example, for the longer BrisT1D records) without counting as a deviation.

## 6. Primary analyses

The estimand is the cohort-mean paired difference Δ̄, where for each participant i:

Δᵢ = RMSEᵢ(best single expert) − RMSEᵢ(HBML)

A negative Δ̄ means HBML is worse. "Best single expert" is the expert with the lowest cohort-mean RMSE in that configuration, chosen in hindsight as in the locked analysis. This choice favours the comparator.

**P1. Per-cohort test** (`azt1d`, `ohiot1dm`, `brist1d`; 12 configurations each). This uses the locked output `statistical_tests_best_expert.csv`. Equivalence uses a participant bootstrap TOST with 10,000 resamples: HBML is declared equivalent when the 90% percentile interval of the mean lies inside ±1 mg/dL (p_TOST < 0.05).

**P2. Pooled test** (`pool_external_cohorts.py`, written and committed with this plan). For each of the 12 configurations:
- pool Δᵢ across the three primary cohorts, with each participant compared against the best expert of their own cohort;
- apply the same `paired_stats` routine (bootstrap TOST ±1 mg/dL, BCa 95% CI of the mean, Wilcoxon, Hodges–Lehmann);
- apply Benjamini–Hochberg correction across the 12 pooled Wilcoxon p-values.

**Verdict for each configuration** (P1 and P2), assigned in this order:
1. *Equivalent* if the bootstrap TOST p < 0.05.
2. Otherwise, *HBML worse* if the BCa 95% CI of Δ̄ is entirely below 0.
3. Otherwise, *HBML better* if that CI is entirely above 0.
4. Otherwise, *inconclusive*.

**How the result will be stated.** The decision rests on P2.
- If all 12 pooled configurations are *equivalent*, we will write that the claim was replicated in T1D.
- If between 1 and 11 are equivalent, we will write that it was partly replicated, and name which horizons and contexts.
- If none are equivalent, we will write that it was not replicated.

The number of *HBML worse* configurations will be reported alongside, and the P1 per-cohort results will be shown in full. Disagreement between cohorts will be described, not resolved by choosing among cohorts.

## 7. Secondary analyses (as produced by the locked evaluation script)

- **Other equivalence tests.** For each cohort and the pooled set: the paired t-test TOST, the Wilcoxon TOST, and the bootstrap TOST of the per-participant relative difference within ±5%.
- **Paired tests against every expert.** Paired comparisons of HBML with all seven experts (`statistical_tests_all_experts.csv`), BH-adjusted as in the locked script.
- **Error grids.** Clarke and Parkes (Type 1) zone proportions.
- **Hypoglycaemia alerting** at the 30-minute horizon with full context, per cohort:
  - episode definitions as in Methods;
  - HBML, the best single expert, and Persistence swept over alert thresholds of 70–90 mg/dL;
  - comparison at matched false-alert rates, with a participant-clustered bootstrap (2,000 resamples).

  These results are descriptive, as in the manuscript. No pooled hypoglycaemia analysis will be run. AZT1D (all closed loop) is expected to contribute few episodes, and its episode counts will be reported whatever they are.
- **Expert weights.** Mean weights and the dominant expert (`weights_summary.csv`), descriptive only.
- **Insulin delivery.** Reported only as the cohort-level contrast that already exists (AZT1D all closed loop, OhioT1DM all sensor-augmented pump). No within-cohort subgroup tests will be run.

## 8. Sensitivity analysis S1: BrisT1D 15-minute stratum

`brist1d_15min` (N = 5) gets the same pipeline and outputs, reported in a separate supplementary table and never pooled with the primary set.

With N = 5, the locked bootstrap TOST is not computed, because it needs at least 6 participants. S1 is therefore descriptive: mean RMSE, Δ̄ with its BCa CI, and the number of participants for whom HBML is better or worse.

False-alert rates for this stratum are reported per calendar day (`false_alerts_per_calendar_day`). The per-scored-day rate assumes 288 scored targets a day, which does not hold at 15-minute sampling.

## 9. Not done on these cohorts

None of the post-lock exploratory analyses will be run on AZT1D, OhioT1DM, BrisT1D or the 15-minute stratum:
- (h+1)-learner interleaving;
- equal-context, reference-retained and leave-one-expert-out pools;
- fixed convex weights, whether cross-validated, transported or per-participant;
- the five alternative online losses;
- Mixture-EG;
- experts retrained under alternative losses;
- inclusion and missing-data audits;
- regime and segment analyses.

The locked `evaluate_external_cohort.py` still writes some variant results as a side effect: the `HBML_Interleaved`, `HBML_ShortCtx`, `HBML_NoXGBNODE`, `HBML_SFHDF`, `FTL` and `Uniform` columns, `pool_mechanism_summary.csv`, and the matching columns of `external_report.md`. These will not be reported, discussed or used in the manuscript or the response to reviewers. The scripts `run_on_vm.sh` and `reproduce.sh` will not be extended to run exploratory analyses on these datasets.

## 10. Reporting commitments

- All three primary cohorts and S1 will be reported, whatever the results. Each will appear as a column in Table 1 and in a new Results subsection, "Pre-registered T1D replication".
- The abstract and discussion will be revised to reflect P2.
- If a cohort cannot be run for a technical reason (for example, a job failure), it will be rerun with identical settings. If it still cannot be run, the reason will be reported.
- Participants excluded by the ≥288-scored-target rule will be counted per configuration.

## 11. Deviations

Each deviation from this plan will be listed here with its date and reason, and in the manuscript's Analysis Decisions.

- None as of registration.
- **28 November 2026 — plan file committed after the results.** `reviews/` is excluded by `.gitignore`, so this file was not committed when it was written (last edited 27 November 2026, 15:09 PST). The code implementing the plan, including the verdict rule in `pool_external_cohorts.py`, was committed in `5c1c6cf` (27 November 2026, 15:20 PST), before any forecasts were run; the results were committed in `d3ec1b1` (28 November 2026, 10:41 PST); this file was force-added in `893f0c3` (28 November 2026, 10:47 PST). The plan text was not changed between writing and committing. Reported in the manuscript's Analysis Decisions (item 8).
- **28 November 2026 — file moved.** Moved from the git-ignored `reviews/` to `analysis_plans/` (`git mv`, history preserved), so that it and later plans are tracked without force-adding. Comments in the pre-results scripts (`prepare_parquet_cohorts.py`, `pool_external_cohorts.py`, `slurm/run_t1d_replication_*.slurm`) still name the old path; they were left unchanged so that the locked code stays byte-identical to commit `5c1c6cf`.
