# Amendment to the post-review analysis plan: analyses for the review of 11 December 2026

**Status.**
- It becomes binding when committed to `analysis_plans/` and registered on OSF as an update to doi:10.17605/OSF.IO/E4FQM, before any analysis in Sections A2–A6 is run.
- Written in response to the critical review of 11 December 2026. Any later change is a deviation, listed in Section A7 with date and reason.
- Every result specified here is reported in the supplement, whatever it shows. Nothing here replaces or re-labels the locked analyses (P1/P2, GlucoBench external validation) or the 28 November 2026 post-review analyses, which stay reported as they are.

**What the analysts had seen when this amendment was written.**
- All results in the manuscript, including every table produced under the 28 November 2026 plan.
- An exploratory calibration check run on 14 December 2026 while evaluating the review (`interval_calibration_sensitivity.csv`): coverage and margin-shifted false-equivalence rates of the 90% percentile, paired-t and bootstrap-t intervals for the pooled sample and each replication cohort, all 12 configurations, together with the equivalence verdicts under each interval (identical to the locked verdicts in all 48 cells). Because those verdicts were seen, Section A2 fixes its decision rule on calibration properties only, and its results are reported in full whichever interval the rule selects.
- Participant-level alarm burden derived from `s7_participant.csv` (notifications per day and their classification shares). This is a descriptive re-tabulation of an existing output, not a new analysis.
- No quantity in Sections A3–A6 has been computed for any cohort.

**Labels.** All analyses here are labelled **post-review (second round), exploratory**, except A2, which is a pre-specified sensitivity analysis of the locked inference.

---

## A1. Re-tabulations of existing outputs (no new computation; added with this amendment as Supplementary Tables `tab:pr_coverage` and `tab:pr_detector_burden`)

- Coverage of the 90% percentile and BCa 95% intervals by cohort and horizon (from `s6_coverage_simulation.csv`), with Monte Carlo SE = sqrt(p(1−p)/2000) and the number of samples in which BCa was computed.
- For the chronological detector at the locked thresholds (Section 7 of the 28 November plan): total notifications per day; early-true, duplicate, late, unassessable and false shares of all notifications; per-participant notification rate (median, 90th percentile, maximum, number of participants above 3 per day), for every cohort and detector.

## A2. Calibrated-inference sensitivity analysis

**Populations.** Pooled replication (N = 49, unstratified as in P2, and stratified within cohort as in Section 5), AZT1D, OhioT1DM, BrisT1D, Hall 2018 and Dubosson; all 12 configurations.

**Calibration study.** For each population and configuration, treat the observed distribution of Δᵢ (hindsight-best expert minus HBML, the expert chosen as in the locked analysis) as the population. Draw 2,000 samples of size N with replacement (seed 2027). For each sample compute three 90% intervals for the mean: (a) percentile bootstrap (locked), (b) paired t, (c) studentized bootstrap-t (2,000 resamples). Record:
1. coverage of the population mean;
2. false-equivalence rate at the upper margin: the population shifted to mean +1.0 mg/dL, fraction of samples whose 90% interval lies inside (−1, +1);
3. the same at the lower margin (mean −1.0);
4. false-superiority rate at zero for the BCa 95% interval and for (b) and (c) at 95%: population shifted to mean 0, fraction of intervals excluding zero;
5. a re-selection variant of 2–3 in which the best expert is re-chosen in every sample (as in Section 4a), and a near-tie stress test in which the two best experts' means are made equal before shifting.

Degenerate samples (all Δᵢ equal) are counted and reported; they count as non-covering and as non-rejecting.

**Decision rule (fixed now).** The sensitivity interval is the first of (c) bootstrap-t, (b) paired t whose largest false-equivalence rate (items 2–3) in the pooled populations is ≤ 6% (5% nominal plus about two Monte Carlo SEs). If neither qualifies, no interval is called calibrated and only the calibration results are reported. The selected interval is then applied to all populations and configurations, and verdicts are reported beside the locked verdicts, never in place of them. Any configuration whose verdict differs is listed in the main text.

## A3. DevMix robustness

Fitted on retained Weinstock and CGMacros participants only, for every configuration, then applied unchanged to all five external cohorts on the same scored targets as HBML:
- **DevMix-balanced:** objective Σ_c (1/2) · (1/N_c) Σ_{i∈c} (1/n_i) Σ_t (fᵀw − y)², each development cohort with equal total weight.
- **DevMix-RMSE:** w minimizing (1/N) Σᵢ RMSEᵢ(w) over the simplex, by projected gradient from the DevMix solution (step 1/L by backtracking, at most 20,000 iterations, tolerance 1e-10).
- Report for DevMix, DevMix-balanced and DevMix-RMSE: Δ versus HBML with BCa 95% intervals per cohort and pooled (as in Table S32); maximum weight; effective number of experts 1/Σw²; participant-bootstrap SD of each weight (1,000 resamples of development participants within cohort, seed 2027).
- All three are reported; none is chosen as the comparator after seeing results. Development-cohort rows are labelled in-sample.

## A4. Re-anchored elapsed-time windows and matched-exposure truncation

- **Anchor.** Day 0 for each participant is the first forecast origin, `grid.first_origin(burn_in)` (the slot of the 288th real reading), replacing grid row 288.
- **Clocks.** Windows [0,3), [3,7), [7,14), ≥14 days indexed (a) by forecast origin time and (b) by target time. For each window report elapsed days, number of participants, number of scored targets, and number of revealed losses (scored targets whose feedback arrived before the window's start plus within it).
- **Common-participant sensitivity:** participants with ≥ 72 scored targets in every window of the comparison.
- **Truncation.** Two matched-exposure versions: (i) the first 3 days from the first origin; (ii) the first R revealed losses per horizon, R = Dubosson's median number of revealed losses for that horizon. Best expert re-selected on the truncated data; BCa CI and bootstrap TOST as in the 28 November plan. Inclusion: ≥ 288 scored targets in the truncated window (unchanged rule).
- Comparators as in the 28 November plan, Section 8. The registered tables S42–S45 remain reported.

## A5. Detector endpoint sensitivity

**Intended action and clinical anchors** (fixed on 14 December 2026 from the literature, before any A5 quantity was computed):
- A notification is meant to prompt the wearer to check glucose and, if low, take fast-acting carbohydrate. This follows the ADA "15-15 rule" for conscious level 1 or 2 hypoglycaemia: 15 g of carbohydrate, then recheck after 15 minutes. Automated insulin suspension is not assumed, because most cohorts did not use a CGM-linked pump.
- **Minimum useful warning: 15 minutes** (the time the 15-15 rule allows carbohydrate to act). **Sensitivity cutoff: 30 minutes.** Commercial predictive alerts look 20 minutes ahead (Dexcom Urgent Low Soon, ≤ 55 mg/dL; Puhr et al., Diabetes Technol Ther 2019, doi:10.1089/dia.2018.0359) or 30 minutes ahead (Basal-IQ predictive low-glucose suspend, < 80 mg/dL; Forlenza et al., Diabetes Care 2018).
- **Episode definition:** the international consensus on CGM metrics for trials (Battelino et al., Lancet Diabetes Endocrinol 2023, doi:10.1016/S2213-8587(22)00319-9). An episode starts after ≥ 15 consecutive minutes < 70 mg/dL and ends after ≥ 15 consecutive minutes ≥ 70 mg/dL.
- **Alarm burden:** the literature gives no accepted threshold for an acceptable number of alarms per day (e.g. Everett et al., JMIR Diabetes 2026, doi:10.2196/97122). The "> 3 notifications per day" count in `tab:pr_detector_burden` is therefore descriptive only, and no burden threshold is tested.

Same detector, cohorts, locked thresholds (74 / 77 mg/dL) and bootstrap as Section 7 of the 28 November plan, with one change at a time:
- **Window:** early true if onset in (s, s + h] instead of (s, s + h + 30 min]. Main window for this amendment: h = 30 min. Other horizons are also reported.
- **Actionable warning:** an early-true notification is **actionable** if its warning time (t_start − s) is ≥ 15 min. It is **short-warning true** if the warning is < 15 min.
  - Report: sensitivity for actionable detection, and actionable PPV = actionable true / (early true + false). This is the share of non-late, non-duplicate notifications that gave usable warning.
  - Also report the share of all notifications that are late or short-warning.
  - Repeat with the 30-minute cutoff.
  - The locked sensitivity at warning ≥ 15 min is unchanged and is cited, not recomputed.
- **Consensus episodes:**
  - Onset: an episode starts at the first of ≥ 3 consecutive real readings < 70 mg/dL on the 5-minute grid (≥ 15 consecutive minutes).
  - End: it ends at the first of ≥ 3 consecutive real readings ≥ 70 mg/dL, so recoveries shorter than 15 minutes stay inside one episode. This replaces the current "merge runs < 30 min apart, ≥ 3 low readings" rule.
  - Missing data: a run interrupted by a missing slot is unassessable rather than joined, for both onset and end.
  - Left-censoring and evaluability rules are unchanged.
- **Combined:** the 30-minute window, the actionable rule and consensus episodes together, as the clinically anchored version.
- Thresholds are not re-locked. Results are descriptive and reported for all cohorts.

## A6. Compact pool (exploratory)

- Pool chosen by a development-only rule fixed now: remove each expert whose leave-one-out removal lowered development cohort-mean RMSE at every horizon in both development cohorts (Table S18). On the current table this removes Persistence only.
- Run HBML-SFH-Sqrt on the cached forecasts with that pool, all cohorts and configurations; report Δ versus the seven-expert HBML and versus the hindsight-best expert, and cost per forecast. Both pools are reported; the seven-expert pool remains primary.

## A7. Deviations

(none yet)

Note (14 December 2026, before registration): Section A5 gained the clinical anchors, the actionable-warning rule and the consensus episode end rule. Before this, the draft's sustained-low rule did not merge runs. This was settled before registration and is not a deviation.
