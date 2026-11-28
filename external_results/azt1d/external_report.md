# External Cohort Evaluation: `azt1d` (Engine v2.3, HBML-SFH-Sqrt)

Evaluated conditions: **12**.

## RMSE & Equivalence vs Best Single Expert
| Horizon | Context | N | HBML RMSE | Best Expert | Best RMSE | Diff (Best - HBML) | TOST p (1.0 mg/dL) | Interleaved RMSE | ShortCtx-Pool RMSE |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| 0.5 hr | 6 | 23 | 19.93 | XGBoost | 20.12 | +0.19 | 9.999e-05 | 20.18 | 21.29 |
| 0.5 hr | 12 | 23 | 19.88 | XGBoost | 20.12 | +0.24 | 9.999e-05 | 20.13 | 21.36 |
| 0.5 hr | 24 | 23 | 19.86 | XGBoost | 20.12 | +0.26 | 9.999e-05 | 20.09 | 21.30 |
| 0.5 hr | full | 23 | 19.85 | XGBoost | 20.12 | +0.27 | 9.999e-05 | 20.05 | 20.54 |
| 2 hr | 6 | 23 | 41.29 | NODE | 42.14 | +0.85 | 0.195 | 41.19 | 47.47 |
| 2 hr | 12 | 23 | 41.37 | NODE | 42.14 | +0.77 | 0.08949 | 41.12 | 48.15 |
| 2 hr | 24 | 23 | 41.35 | NODE | 42.14 | +0.78 | 0.1001 | 40.93 | 47.81 |
| 2 hr | full | 23 | 41.40 | NODE | 42.14 | +0.74 | 0.06519 | 41.12 | 44.61 |
| 5 hr | 6 | 23 | 44.09 | RunningMean | 43.99 | -0.10 | 9.999e-05 | 45.16 | 53.22 |
| 5 hr | 12 | 23 | 44.08 | RunningMean | 43.99 | -0.09 | 9.999e-05 | 44.78 | 52.68 |
| 5 hr | 24 | 23 | 44.06 | RunningMean | 43.99 | -0.07 | 9.999e-05 | 44.24 | 51.16 |
| 5 hr | full | 23 | 44.10 | RunningMean | 43.99 | -0.11 | 9.999e-05 | 44.56 | 49.36 |

## Pre-Onset Hypoglycaemia Detection (<70 mg/dL, Full History)
| Horizon | Model | N | Episodes | Pre-onset Sens (%) | Above Chance (pp) | Cluster PPV (%) | FAR (scored/day) | FAR (cal/day) | Parkes A+B (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 hr | HBML | 23 | 463 | 16.6 | +13.6 | 53.5 | 0.24 | 0.22 | 99.7 |
| 0.5 hr | BestExpert | 23 | 463 | 15.6 | +13.6 | 60.9 | 0.12 | 0.11 | 99.5 |
| 0.5 hr | Persistence | 23 | 463 | 1.5 | -3.2 | 50.7 | 0.35 | 0.33 | 99.6 |
| 2 hr | HBML | 23 | 457 | 0.4 | +0.4 | 28.6 | 0.01 | 0.01 | 95.4 |
| 2 hr | BestExpert | 23 | 457 | 0.7 | +0.5 | 33.3 | 0.01 | 0.01 | 95.2 |
| 2 hr | Persistence | 23 | 457 | 7.7 | +1.7 | 12.0 | 0.62 | 0.58 | 92.5 |
| 5 hr | HBML | 23 | 449 | 0.0 | -0.0 | 0.0 | 0.00 | 0.00 | 94.6 |
| 5 hr | BestExpert | 23 | 449 | 0.0 | +0.0 | nan | 0.00 | 0.00 | 94.7 |
| 5 hr | Persistence | 23 | 449 | 6.5 | +0.3 | 6.3 | 0.67 | 0.62 | 88.6 |
