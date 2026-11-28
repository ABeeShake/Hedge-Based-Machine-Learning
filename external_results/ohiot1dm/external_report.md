# External Cohort Evaluation: `ohiot1dm` (Engine v2.3, HBML-SFH-Sqrt)

Evaluated conditions: **12**.

## RMSE & Equivalence vs Best Single Expert
| Horizon | Context | N | HBML RMSE | Best Expert | Best RMSE | Diff (Best - HBML) | TOST p (1.0 mg/dL) | Interleaved RMSE | ShortCtx-Pool RMSE |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| 0.5 hr | 6 | 12 | 20.89 | XGBoost | 21.15 | +0.26 | 9.999e-05 | 21.10 | 22.10 |
| 0.5 hr | 12 | 12 | 20.82 | XGBoost | 21.15 | +0.33 | 9.999e-05 | 21.08 | 22.41 |
| 0.5 hr | 24 | 12 | 20.83 | XGBoost | 21.15 | +0.33 | 9.999e-05 | 21.07 | 22.13 |
| 0.5 hr | full | 12 | 20.90 | XGBoost | 21.15 | +0.25 | 9.999e-05 | 21.12 | 21.53 |
| 2 hr | 6 | 12 | 50.16 | XGBoost | 51.20 | +1.04 | 0.6168 | 49.95 | 57.35 |
| 2 hr | 12 | 12 | 50.14 | XGBoost | 51.20 | +1.06 | 0.6676 | 49.90 | 59.18 |
| 2 hr | 24 | 12 | 50.23 | XGBoost | 51.20 | +0.97 | 0.4058 | 49.89 | 58.74 |
| 2 hr | full | 12 | 50.21 | XGBoost | 51.20 | +0.99 | 0.4504 | 49.96 | 54.67 |
| 5 hr | 6 | 12 | 58.22 | RunningMean | 58.18 | -0.04 | 9.999e-05 | 59.05 | 72.56 |
| 5 hr | 12 | 12 | 58.22 | RunningMean | 58.18 | -0.05 | 9.999e-05 | 58.76 | 71.10 |
| 5 hr | 24 | 12 | 58.23 | RunningMean | 58.18 | -0.05 | 9.999e-05 | 58.56 | 71.28 |
| 5 hr | full | 12 | 58.24 | RunningMean | 58.18 | -0.07 | 9.999e-05 | 58.78 | 68.98 |

## Pre-Onset Hypoglycaemia Detection (<70 mg/dL, Full History)
| Horizon | Model | N | Episodes | Pre-onset Sens (%) | Above Chance (pp) | Cluster PPV (%) | FAR (scored/day) | FAR (cal/day) | Parkes A+B (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 hr | HBML | 12 | 415 | 44.8 | +38.8 | 65.0 | 0.39 | 0.32 | 99.7 |
| 0.5 hr | BestExpert | 12 | 415 | 26.0 | +22.1 | 69.0 | 0.23 | 0.19 | 99.5 |
| 0.5 hr | Persistence | 12 | 415 | 2.4 | -3.8 | 67.8 | 0.30 | 0.25 | 99.5 |
| 2 hr | HBML | 12 | 398 | 0.0 | -0.1 | 14.3 | 0.01 | 0.01 | 92.0 |
| 2 hr | BestExpert | 12 | 398 | 4.0 | +2.6 | 22.4 | 0.14 | 0.12 | 92.2 |
| 2 hr | Persistence | 12 | 398 | 10.3 | +2.2 | 20.8 | 0.75 | 0.60 | 90.5 |
| 5 hr | HBML | 12 | 381 | 0.0 | -0.0 | 0.0 | 0.01 | 0.00 | 88.8 |
| 5 hr | BestExpert | 12 | 381 | 0.0 | +0.0 | nan | 0.00 | 0.00 | 88.8 |
| 5 hr | Persistence | 12 | 381 | 8.7 | +0.4 | 9.1 | 0.88 | 0.69 | 82.1 |
