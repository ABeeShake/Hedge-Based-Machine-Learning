# Analysis plan for the post-review analyses (28 November 2026)

**Status.**
- Written before any analysis below was run, in response to the critical review of 28 November 2026 (`reviews/HBML_Critical_Review_2026-11-28.docx`).
- The binding version is the git commit that first adds this file. This folder (`analysis_plans/`) is **not** git-ignored.
- Any later change is a deviation and is listed in Section 12, with the date and the reason.

**What the analyst had seen when this plan was written.**
- All results reported in the manuscript.
- The development-cohort and GlucoBench transported-weight results.
- The replication cohorts' `rmse_participant.csv` and `rmse_summary.csv` contain Uniform and FTL columns, written as a side effect by `evaluate_external_cohort.py`. They have not been tabulated, summarised or plotted for AZT1D, OhioT1DM or BrisT1D.
  - Claude confirms it has not read those columns.
  - The authors should confirm the same before committing; if not, record it in Section 12.
- No quantity in Sections 2–11 has been computed for any cohort.

**Labels used in the manuscript.**
- Every analysis here is labelled **post-review**.
- Sections 2–5 are post-review secondary comparisons.
- Section 7 (alarms with locked thresholds) gives the only alarm result we will interpret.
- Sections 8–10 are exploratory.
- None of this replaces or re-labels the prospectively specified replication analysis (P1/P2), which stays reported as specified.

**Common definitions.**
- **Cohorts.**
  - Development: Weinstock 2016 (retained IDs) and CGMacros.
  - GlucoBench external: Hall 2018 and Dubosson.
  - Replication: AZT1D, OhioT1DM, BrisT1D (primary) and BrisT1D 15-min (descriptive only).
- **Configurations.** Horizons h ∈ {6, 24, 60} slots and contexts {6 h, 12 h, 24 h, full}, using the cached Engine v2.3 forecasts. The inclusion rule is unchanged (≥ 288 scored targets).
- **Difference sign.** For any comparator c, Δᵢ(c) = RMSEᵢ(c) − RMSEᵢ(HBML). Positive means HBML is better. This is the manuscript's convention, which uses best minus HBML.
- **Interval.** The primary interval for any mean difference is the BCa bootstrap 95% CI (10,000 resamples, seed 42), using `calculate_statistics.boot_ci`. Wilcoxon signed-rank and Hodges–Lehmann results are secondary.
- **Pooled replication estimand.** The participant-weighted mean of Δᵢ over the 49 participants of AZT1D, OhioT1DM and BrisT1D (weights 23/49, 12/49, 14/49). The pooled bootstrap resamples participants **within cohort**, keeping cohort sizes fixed (Section 5).
- **Reporting commitment.** Every result in this plan is reported in the supplement, whatever it shows.

---

## 1. Disclosure of Uniform, FTL and all seven experts in the replication cohorts

**Rule.**
- For AZT1D, OhioT1DM, BrisT1D and pooled, for all 12 configurations, report for each of Uniform, FTL and the seven experts:
  - cohort-mean RMSE;
  - mean Δᵢ with BCa 95% CI;
  - the number of participants with Δᵢ > 0.
- Pooled intervals use the within-cohort bootstrap of Section 5.
- Source: `external_results/<cohort>/rmse_participant.csv` (columns `Uniform`, `FTL` and the expert columns).
- The other variant columns stay unreported, as the original plan specified: `HBML_Interleaved`, `HBML_ShortCtx`, `HBML_NoXGBNODE` and `HBML_SFHDF`.

**Manuscript label.** "Post-review secondary comparison; outputs were computed by the locked evaluation script but excluded from the original plan."

## 2. A fixed mixture trained only on development data (DevMix)

**Fitting rule** (one set of weights per horizon × context):

w = argmin over w ∈ Δ⁷ of Σᵢ (1/nᵢ) Σ_{t ∈ Tᵢ} (Fᵢ,ₜ w − yᵢ,ₜ)²

- Δ⁷ is the probability simplex over the seven experts.
- The sum over i runs over all retained Weinstock and CGMacros participants for that configuration. Tᵢ is participant i's scored targets and nᵢ = |Tᵢ|, so each participant carries equal total weight.
- **Solver:** `analyze_pool_mechanism.simplex_ls` (projected gradient with exact simplex projection, 20,000 iterations, tolerance 1e-12). Rows are multiplied by √(1/nᵢ) before solving.
- **No tuning:** the weights are fitted once and never refitted on external data.

**Evaluation.**
- Apply the 12 weight vectors unchanged to every participant of Hall, Dubosson, AZT1D, OhioT1DM and BrisT1D (and the 15-min stratum, descriptively).
- Score on exactly the same targets as HBML.
- Report Δᵢ(DevMix) as in Section 1, per cohort and pooled.
- Also report the fitted weights.

**Pre-stated interpretation rule.** The abstract will report the full-history DevMix comparison in the replication cohorts at all three horizons, whatever the result.
- If the pooled 95% CI lies entirely below zero at any full-history horizon (DevMix better), the abstract and Discussion will say that a development-trained fixed mixture outperformed HBML there.
- If the CI lies entirely above zero, they will say HBML outperformed it.
- Otherwise, they will say the two were not distinguishable.

## 3. Development-selected reference expert (DevRef)

**Rule.**
- For each horizon × context, DevRef is the expert with the lowest participant-averaged RMSE over Weinstock and CGMacros pooled, each participant weighted equally. It is fixed before any external data are examined.
- Report Δᵢ(DevRef) per external cohort and pooled, with:
  - BCa 95% CI;
  - the bootstrap TOST within ±1 mg/dL, unchanged.
- This is the selection-free counterpart of the hindsight-best comparison.

## 4. Selection-aware intervals for the hindsight-best comparison

**(a) Re-selection bootstrap.**
- In each of 10,000 resamples (seed 42), resample participants within each cohort.
- Re-choose each cohort's best expert as the one with the lowest mean RMSE among the resampled participants, then compute the pooled or cohort mean Δᵢ.
- Report the percentile 90% and 95% intervals, and the TOST at ±1 mg/dL from the same resamples.

**(b) Simultaneous comparisons with all seven experts.**
- For each cohort and configuration, compute Δᵢ(k) for every expert k.
- Form simultaneous 95% intervals by a max-|t| bootstrap: in each resample, compute the maximum over k of |mean(Δ*(k)) − mean(Δ(k))| / se*(k), and use its 95th percentile as the common critical value.
- Report the number of experts whose simultaneous interval lies entirely below or above zero.

## 5. Pooled-estimand sensitivity

1. **Stratified bootstrap.** Within-cohort resampling with fixed cohort sizes, for the original P2 comparisons. This is reported next to the original unstratified P2 intervals and does not replace them.
2. **Equal cohort weighting.** The estimand is (1/3) Σ_c mean_{i∈c} Δᵢ, computed with the stratified bootstrap.

Both are applied to the hindsight-best comparator, Uniform, FTL, DevMix and DevRef.

## 6. Participant-level distributions and coverage

1. **Distributions.** For every cohort (development, GlucoBench, replication) and every configuration, against the hindsight-best expert:
   - the 5th, 25th, 50th, 75th and 95th percentiles of Δᵢ;
   - the shares of participants with Δᵢ < −1 mg/dL, Δᵢ < −2 mg/dL, and Δᵢ / RMSEᵢ,best < −5%.

   Figure: an empirical CDF of Δᵢ per cohort at full history for each horizon.
2. **Coverage simulation.**
   - For N ∈ {7, 12, 14, 23, 49}, treat each observed full-history Δ distribution (replication cohorts, and Dubosson for N = 7) as the population.
   - Draw 2,000 samples of size N with replacement.
   - For each sample, compute the 90% percentile-bootstrap interval of the mean (2,000 resamples) and the BCa 95% interval.
   - Report the coverage of the population mean for each N; the minimum over configurations is the headline.
   - Seed 2026.

## 7. Chronological hypoglycemia detector with thresholds locked on development data

**Episodes.** As in Methods (`find_hypo_episodes`; minimum duration enforced after merging; left-censoring unchanged).

**Detector** (applied to each forecaster's h = 6, 30-minute, forecasts in issue-time order):
- **Notification:** at issue time s if the forecast for s + h is < θ, the detector is armed, and no notification was made in (s − 6 slots, s).
- **Arming:**
  - the detector starts armed;
  - it disarms at each notification;
  - it re-arms at the first later issue time whose forecast is ≥ θ.
  - So one crossing gives one notification, and a 30-min refractory period always applies.
- **Prediction window** for a notification at s: (s, s + h + 6] slots, i.e. 30 + 30 min.

**Classification of each notification:**

| Class | Definition |
|---|---|
| Early true | Some evaluable episode has onset t_start in the prediction window and s < t_start. Its warning time is (t_start − s) × 5 min. |
| Late | s falls within an episode, i.e. t_start ≤ s ≤ t_end. |
| Unassessable | Neither of the above, and fewer than 50% of the window's slots hold real readings. |
| False | Neither early true nor late, and at least 50% of the window's slots hold real readings. |

**Episode matching.**
- Matching is one-to-one: each episode is detected by its earliest early-true notification.
- Further early notifications for the same episode count as "duplicate true". They are reported, and counted neither as false nor in PPV.

**Metrics.**
- Sensitivity = detected / evaluable episodes, where an episode is evaluable if at least one forecast was issued in (t_start − h − 6, t_start). Reported for warning ≥ 5 min and ≥ 15 min.
- Event PPV = early true / (early true + false).
- False notifications per day of follow-up with forecasts available.
- Also report counts of late, unassessable and duplicate notifications.
- Episode-flow table for every cohort: low runs → merged → duration-qualified → left-censored → not evaluable → evaluable.

**Threshold locking.**
- For each detector, θ ∈ {70, 71, …, 90} mg/dL. Choose the largest θ whose pooled false-notification rate in **Weinstock** is ≤ 0.65 per day.
- Detectors:
  - HBML;
  - the development-selected 30-min full-history expert (DevRef, Section 3);
  - Persistence (current reading < θ).
- The three thresholds are then fixed.

**External test.**
- Apply the locked thresholds unchanged to Hall, Dubosson, AZT1D, OhioT1DM and BrisT1D.
- Report the achieved false-notification rate, sensitivity (≥ 5 and ≥ 15 min warning) and event PPV.
- Report paired differences from HBML with participant-clustered bootstrap 95% intervals (2,000 resamples, seed 7, the same resample for all detectors).
- CGMacros is reported descriptively, as it has too few episodes.

**Interpretation.** This is the only alarm comparison the manuscript will interpret. The matched-rate curves stay descriptive. Interpolation, non-monotone rates and resamples without common support will be documented.

## 8. Elapsed-time windows and short-record truncation (exploratory)

**Windows.** For every cohort at full history and all three horizons, split scored targets by elapsed time since the end of burn-in: [0, 3), [3, 7), [7, 14) and ≥ 14 days.
- In each window, report mean RMSE and Δᵢ for:
  - the whole-record hindsight-best expert;
  - Uniform;
  - DevMix;
  - frozen personal weights (`analyze_transported_weights` Personal-burnin, fitted on the first 288 scored targets, so evaluated only from day 1 onward).
- A participant enters a window with ≥ 72 scored targets in it.

**Truncation.**
- Restrict every non-Dubosson record to scored targets in [0, 3) days after burn-in. Three days matches Dubosson's median post-burn-in feedback.
- Re-select each cohort's best expert on the truncated data.
- Report Δᵢ with BCa 95% CI and the TOST.
- Because HBML and the experts are causal and refit on past data only, forecasts in this window are identical to those of a truncated run, so no re-simulation is needed.

## 9. Gaps and weight carry-over (exploratory)

- **Gaps.** For Weinstock and BrisT1D, a long gap is > 24 h without readings. Compare RMSE in the first 24 h of scored targets after each long gap with RMSE at all other times (HBML, best expert, Uniform), per participant with ≥ 1 long gap.
- **Reset variant.** Rerun the `HBML-SFH-Sqrt` aggregation on cached forecasts with weights and cumulative losses reset to uniform at the end of every long gap. Report Δᵢ against standard HBML for the post-gap window and the whole record.

## 10. Data provenance and target checks

1. **Reconciliation with the originals.**
   - Sources: AZT1D (Mendeley Data, doi:10.17632/gk9m674wcx.1), BrisT1D-Open (data.bris, doi:10.5523/bris.33z5jc8fa6tob21ptrugzqog08) and OhioT1DM XML (under the data use agreement).
   - Match participants by source ID.
   - Match each MetaboNet reading to an original reading within ±150 s, with |Δ glucose| ≤ 1 mg/dL (≤ 0.1 mmol/L for BrisT1D).
   - Report:
     - per participant, the share of MetaboNet readings and of evaluation targets matched to an original reading;
     - unmatched readings, split into bin averages (several originals in one 5-min bin) and others;
     - duplicate timestamps and non-monotone time.
   - Then re-score P1/P2 using only targets that match an original reading. This is a sensitivity analysis; the original P1/P2 stay reported.
   - If more than 5% of targets in any cohort are unmatched, also rerun the full pipeline from the original files, converted with the same rules as `prepare_parquet_cohorts.py`.
2. **Horizon alignment.** For every scored target, compute the elapsed time between the original timestamps of the origin and target readings. Report the share within ±2.5 min of h × 5 min and the distribution of deviations, per cohort.
3. **Reference clipping (BrisT1D only).** Re-score with targets taken from unclipped values; forecasts stay clipped as in the engine. Report Δᵢ against the clipped analysis.
4. **Glucose-range errors and tails.** For every cohort at full history and all three horizons:
   - RMSE in reference ranges < 70, 70–180 and > 180 mg/dL;
   - the 95th percentile and the maximum of absolute error;
   - forecast availability (scored targets / grid slots after burn-in).

## 11. Computation cost

Report the following from the engine timing logs and `summarize_engine_timings.py`, on the documented hardware:
- **HBML:** seven-expert inference plus the update.
- **DevMix:** seven-expert inference only.
- **Single best expert:** that expert only.

For each, give per-forecast inference time and daily refit time. Wearable deployment is not evaluated.

## 12. Deviations

- **29 November 2026 — OSF registration and clarification.** This plan was submitted to OSF Registries as a preregistration on 29 November 2026 (file SHA-256 `4033126671ef5b6a51ae0c3b164cad8e62e61d3a50912080b84e5221ca6630d2`, i.e. the version before this entry). The OSF form's "Starting and stopping rules" answer adds one clarification not stated above: before the analyses are run, analysis code is tested only for software errors, on synthetic data or by checking runtimes and output formats; no outcome metric of Sections 2–11 is inspected during testing. No analysis in Sections 2–11 had been run at registration.
- **30 November 2026 — implementation clarifications (written before any analysis in Sections 2–11 was run).** The plan leaves the following details open; the analysis code (`post_review_*.py`) resolves them as stated here.
  1. *Section 7, Persistence detector.* "Current reading < θ" is implemented as the Persistence expert's issued forecast, which equals the latest reading at issue time.
  2. *Section 7, left-censored low runs.* Left-censored runs are not episodes under the Methods definition. A notification inside one is therefore classified by the remaining rules (false or unassessable), as the plan reads literally.
  3. *Section 7, several onsets in one window.* If more than one evaluable episode onset falls in a notification's prediction window, the notification is credited to the earliest onset.
  4. *Section 7, bootstrap seed.* Seed 7 is reset for each external cohort; within a cohort the same resamples are used for all detectors.
  5. *Section 7, no admissible threshold.* If no θ in 70–90 mg/dL meets the 0.65/day limit on Weinstock for a detector, the analysis stops and this is reported as a deviation.
  6. *Section 6.2, pooled population (N = 49).* Each participant's difference uses the best expert of their own cohort, as in P2.
  7. *Section 4a, scope.* The re-selection bootstrap is computed for every cohort (development, GlucoBench, replication) and for the pooled replication set; all are reported.
- **30 November 2026 — Section 7: no admissible threshold for DevRef (deviation).** The first run stopped at threshold locking under item 5 above. On Weinstock, the largest θ with a pooled false-notification rate ≤ 0.65/day was 74 mg/dL for HBML and 77 mg/dL for Persistence; for DevRef (ARIMA) no θ in 70–90 qualified (0.77/day at θ = 70). The run stopped before any external cohort was scored, so no external alarm result had been computed. Decision, made from the Weinstock threshold curve only and registered on OSF before the rerun: (i) HBML (74) and Persistence (77), locked exactly under the registered rule, are tested on the external cohorts as specified, and the Persistence − HBML comparison is the interpreted alarm result; (ii) DevRef is reported as having no admissible threshold, with its Weinstock curve; (iii) DevRef is additionally run at the fixed fallback θ = 70 mg/dL (the lower end of the registered range) on all cohorts, reported descriptively only, with no paired differences and no interpretation. Implemented as `post_review_detector.py --descriptive-fallback DevRef=70` (`slurm/run_post_review_s7.slurm`).
- **30 November 2026 — Sections 8–11: implementation details (written before any of these analyses was run).** Resolved in `post_review_windows_gaps.py` and `post_review_errors_cost.py`:
  1. *Section 8, elapsed time.* Days after burn-in are counted on the 5-min grid from row `burn_in_steps` ((t − 288)/288 for target row t). The BrisT1D 15-min stratum is not included in Sections 8–10.4.
  2. *Section 8, frozen personal weights.* Simplex least squares on the participant's first 288 scored targets; compared with HBML on the same later targets only.
  3. *Section 8, truncation.* Full history, all three horizons, every cohort except Dubosson; a participant is included with ≥ 288 scored targets in [0, 3) days (the unchanged inclusion rule); the best expert is re-selected on the truncated data.
  4. *Section 9.* Full history, all three horizons. Post-gap targets are scored targets in [g, g + 288) for each first reading g after a gap of > 288 slots; participants need ≥ 1 post-gap and ≥ 1 other scored target. In the reset variant the aggregator state (weights, cumulative losses, scale) is reset before the update at step g, so forecasts for targets ≥ g + h use the reset state.
  5. *Section 10.3.* BrisT1D is re-converted with `prepare_parquet_cohorts.py` with clipping switched off (grid checked to be identical); all 12 configurations; the best expert is re-selected on unclipped scores; P2 is recomputed with BrisT1D replaced; forecasts (including HBML's feedback) are unchanged.
  6. *Section 10.4.* Full history; HBML and the whole-record hindsight-best expert; range RMSE both pooled over targets and as a participant mean over participants with ≥ 12 targets in the range.
  7. *Section 11.* Expert inference and refit times from the engine metadata (as in `summarize_engine_timings.py`); one refit per day; DevMix = seven-expert inference plus one weighted sum; Hedge update and weighted sum timed on the run machine.
  8. *Sections 10.1–10.2* will be run once the original AZT1D, BrisT1D-Open and OhioT1DM files are on the VM; their implementation details will be recorded here before that run.
- **1 December 2026 — Sections 10.1–10.2: implementation details (written before these analyses were run; only the file layout of the original downloads had been inspected).** Resolved in `post_review_provenance.py`:
  1. *Sources.* AZT1D: the Mendeley zip, `CGM Records/Subject N/Subject N.csv`, column `CGM` (mg/dL) at `EventDateTime`; source ID = N. BrisT1D: the BrisT1D-Open zip, `device_data/processed_state/PXX.csv`, column `bg` (mmol/L) at `timestamp`; source ID = PXX. OhioT1DM: XML files under the data use agreement, parsed by `prepare_ohiot1dm.parse_ohio_xml` (training and testing). Rows without a glucose value are ignored.
  2. *MetaboNet readings* are taken from the `.parquet` release before the engine's clipping, after the same duplicate rule as `prepare_parquet_cohorts.py` (last value kept). BrisT1D values are compared as MetaboNet/18 against the original mmol/L value.
  3. *Matching.* A MetaboNet reading is matched if any original reading lies within ±150 s and within tolerance (1 mg/dL; 0.1 mmol/L for BrisT1D); the nearest such original supplies its original timestamp.
  4. *Unmatched readings* are classified in this order: bin average (the mean of ≥ 2 consecutive originals spanning ≤ 300 s, within ±300 s, is within tolerance); 1-h shift (a match exists after shifting by exactly ±1 h, a clock-change check); no original within ±150 s; value differs.
  5. *Targets.* Scored targets are mapped to MetaboNet readings through the engine's grid (`Grid.reading_slots`/`reading_times`). P1 is re-scored per cohort on matched scored targets, with the best expert re-selected on those targets and participants needing ≥ 288 matched scored targets; all 12 configurations. P2 is re-scored with every reconciled cohort restricted; until all three cohorts are reconciled, the others enter unrestricted and the pooled rows are labelled provisional. OhioT1DM will be reconciled when access is granted, with the same code.
  6. *5% rule.* The share of scored targets unmatched is computed per cohort and configuration (the BrisT1D 15-minute stratum is reported but not counted); the full rerun from originals is triggered if any primary-cohort configuration exceeds 5%.
  7. *Horizon alignment.* Full history, three horizons. The origin reading of scored target t is the latest kept reading in slot ≤ t − h; deviation = (original time of target reading − original time of origin reading) − 5h minutes, for pairs where both readings are matched; reported for all scored targets and for those whose origin slot itself holds a reading.
- **5 December 2026 — Sections 10.1–10.2: AZT1D and BrisT1D reconciliation fixes and bin-boundary alignment (deviation).** The initial run under the 1 December 2026 rules (`±150 s` symmetric window, column `CGM` only for AZT1D, `/18` for BrisT1D) matched 63.66% of AZT1D readings (`max_share_scored_targets_unmatched = 36.54%`, dropping Subject 14 and reducing AZT1D from N = 23 to N = 22) and 67.40% of BrisT1D readings (`max_share_scored_targets_unmatched = 31.83%`), triggering `full_rerun_required = True` on both cohorts. Even under that strict subset, all 12 pooled provisional replication configurations remained equivalent (N = 48; `p_TOST ≤ 0.0011`; full-history mean paired RMSE differences +0.35, +0.63, −0.05 mg/dL at 30 min, 2 h, 5 h), and 99.71–99.88% of matched primary-cohort origin–target pairs fell within ±2.5 min of `5h` min. Direct inspection of the unmodified source archives against the unclipped MetaboNet `.parquet` files identified three code/bin-convention mismatches rather than target interpolation:
  1. *AZT1D Subject 14 header.* `Subject 14.csv` labels its glucose column `Readings (CGM / BGM)` instead of `CGM` (13,003 numeric rows; `load_azt1d` read 0 rows and classified all 12,795 MetaboNet readings for `pid=013` as `no_original`).
  2. *Asymmetric 5-minute bin boundaries in MetaboNet.* MetaboNet resampled AZT1D onto right-labelled, right-closed 5-minute bins `(t − 300 s, t]` and BrisT1D onto left-labelled, left-closed 5-minute bins `[t, t + 300 s)` (the pandas `resample("5min")` default). Under a symmetric `±150 s` window, original readings lying 150–300 s from the bin label fell outside their own bin's window and either matched an adjacent reading (`value_diff`) or found no reading (`no_original` on 15-min BrisT1D participants).
  3. *BrisT1D unit conversion.* MetaboNet converted BrisT1D `bg` (mmol/L) to mg/dL using `18.0182` rather than `18.0`.
  Accounting for these three items on the unclipped `.parquet` files reconciles 274,035/274,537 (99.82%) AZT1D readings to exact single originals plus 498 (0.18%) 5-minute bin averages (4 = 0.0015% residual at duplicate-timestamp bursts), and 794,889/795,507 (99.92%) BrisT1D readings to exact single originals plus 618 (0.08%) 5-minute bin averages (0 = 0.00% residual). MetaboNet therefore did not interpolate glucose targets in AZT1D or BrisT1D, and the >5% unmatched-target full-rerun trigger does not fire on either cohort. Decision: `post_review_provenance.py` is updated with (i) the `Readings (CGM / BGM)` header fallback in `load_azt1d`, (ii) cohort-aligned 5-minute bin windows (`(t − 300 s, t]` for AZT1D, `[t, t + 300 s)` for BrisT1D; `--window-mode symmetric` retained for reproducibility of the initial run), and (iii) `1/18.0182` scaling for BrisT1D. Sections 10.1–10.2 are rerun on AZT1D and BrisT1D with these fixes and reported as the primary provenance result alongside a transparent note on the initial symmetric run. OhioT1DM retains the registered `symmetric` default until its original XML files are received, at which point its timestamp binning convention will be checked from timestamps and glucose values before outcome rescoring.
- **6 December 2026 — Sections 10.1–10.2: OhioT1DM encrypted archive extraction and bin-boundary alignment (pre-rescoring check per 5 December 2026 entry).** Upon receipt of the DUA-governed encrypted `OhioT1DM.zip` archive (12 subjects, 24 training/testing XML files), timestamp and glucose-value inspection against unclipped `OhioT1DM.parquet` (before any outcome rescoring) established that MetaboNet resampled OhioT1DM onto right-labelled, left-closed 5-minute bins `[t − 300 s, t)` (pandas `resample("5min", label="right", closed="left")`): under `[t − 300 s, t)`, 166,531/166,532 (99.9994%) MetaboNet readings match an unmodified original XML sensor reading to the exact integer value (with the remaining 1/166,532 reading in Subject 540 a 2-reading 5-minute bin average; 0 residual), versus 64.68% under symmetric `±150 s` and 89.71% under right-closed `(t − 300 s, t]` (which drops readings falling exactly on 5-minute marks). Decision: `post_review_provenance.py` is updated to (i) extract password-protected zip archives via `OHIOT1DM_ZIP_PASSWORD` / `--zip-password-file` / `--zip-password` (without storing the DUA password in code) and (ii) set `WINDOW_MODE["ohiot1dm"] = "right_left_closed"` (`[t − 300 s, t)`), retaining `--window-mode symmetric` for reproducibility.
