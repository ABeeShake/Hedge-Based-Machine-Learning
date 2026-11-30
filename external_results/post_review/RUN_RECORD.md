# Run record: post-review analyses (plan Sections 1-7)

Plan: `analysis_plans/post_review_analysis_plan_2026-11-28.md`, preregistered on OSF
(doi:10.17605/OSF.IO/E4FQM, 29 Nov 2026; updates approved 30 Nov 2026 before each run).

SLURM logs for these runs could not be recovered (no `post_review_*` files in `slurm_logs/` on the VM,
and `sacct` is disabled by the VM administrator), so job IDs are unknown. This record replaces them.

| Run | Code commit | What it produced |
|---|---|---|
| 1 (`slurm/run_post_review.slurm`), started after the first OSF update was approved (30 Nov, ~10:02 PST) | `b4e31cc` | `devmix_*.csv`, `s1_`-`s6_*.csv`. Section 7 stopped at threshold locking (registered stop rule, plan Section 12 item 5); its `s7_threshold_curve.csv` and `s7_locked_thresholds.csv` were overwritten by run 2. |
| 2 (`slurm/run_post_review_s7.slurm`), after the second OSF update (Section 7 deviation) | `2996d27` | all `s7_*.csv` (threshold step deterministic; identical Weinstock curve to run 1) |

Results first committed in `e7c8a7a` (30 Nov 2026). SHA-256 of each output file:

```
6ea5043544ce2b6ba3356a18ac4ce7c7b61b90f1119c7731148a62c15d8a3c2a  devmix_participant.csv
b9cf33e83ae6f107f746e8efe07769953fb16bc340b849da92d496fd711a87f9  devmix_weights.csv
59173562cf21cb3426c631bb14304356818eb54ab4e98a3f948275223705379f  s1_replication_comparators.csv
2b0d9825ae4a7ed1d89766536e2976549f3b4bdb5906a139f4407d02087e9403  s2_devmix_abstract_rule.csv
7a6c1bced02f7452134394d3ec8da8f787021c788d9bb99972a8dfff951f7578  s2_devmix_comparison.csv
f3c2921d2d3df62d1313f8fe006fd6cf2178c232b9b484a0070f6244fddb5c0d  s3_devref_comparison.csv
65a2b6346bc0e46f2ad860f9817e3e5f60cb659889187b434c248182cf67fdf8  s3_devref_selection.csv
37f3955876c0ae16eb145774b8b7537cf3cacd7176b5727abd9e4931bd493c18  s4a_reselection_bootstrap.csv
83bf91211555c60c14ec345e4d32ae1e81cf33e5f691bd33458688a44e6e876c  s4b_simultaneous_experts.csv
4289c5e6d70d960822b9762922e30e1fb293c6cfba9a59d96ad42204cfe4293b  s4b_simultaneous_summary.csv
3893a51f8afff448c2570ee3db7c2b45c22d657183e35c95e395416277c84b6a  s5_pooled_sensitivity.csv
51619fff9553af2bc09b75ad9476eee6261a99f9e02147c3a52389850e145450  s6_coverage_headline.csv
a1e40278f449467e77fb99dc6183450bb859656439b7fdcd8d4d3f402d0306b6  s6_coverage_simulation.csv
54974c176145442b95762815f3bb9bbb90d9c69cee18f0868040056da53aed21  s6_participant_distributions.csv
05baab3cd0c3a4c0ca0d1da966767eacc3aae1355c4c1d3efa13c67e55ad2332  s7_cohort_metrics.csv
2c9de97bd0705d72ae79072ea38108556adbc80b5d374c11bf6ffb14395dd0cd  s7_episode_flow.csv
adf900d2d6234040772c33faab3888a707dfacd535bcc130f4e9c42776d22920  s7_locked_thresholds.csv
5883fe0fc044829af61dc04b4d1145af725048a0089a840bf9b7ca9894f3b05a  s7_paired_differences.csv
c84d119928d0688687b2e5666e84c801fa106b224191c4f62eeba9f454e9560b  s7_participant.csv
510d769b62894924cfceeddb4cc5308d81619cddadbbd5466eb5885ecdb18853  s7_threshold_curve.csv
```
