# External Cohort Evaluation: `brist1d` (Engine v2.3, HBML-SFH-Sqrt)

Evaluated conditions: **12**.

## RMSE & Equivalence vs Best Single Expert
| Horizon | Context | N | HBML RMSE | Best Expert | Best RMSE | Diff (Best - HBML) | TOST p (1.0 mg/dL) | Interleaved RMSE | ShortCtx-Pool RMSE |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| 0.5 hr | 6 | 14 | 24.18 | XGBoost | 24.25 | +0.07 | 9.999e-05 | 24.36 | 25.71 |
| 0.5 hr | 12 | 14 | 24.17 | XGBoost | 24.25 | +0.08 | 9.999e-05 | 24.33 | 26.14 |
| 0.5 hr | 24 | 14 | 24.16 | XGBoost | 24.25 | +0.09 | 9.999e-05 | 24.33 | 26.56 |
| 0.5 hr | full | 14 | 24.15 | XGBoost | 24.25 | +0.10 | 9.999e-05 | 24.34 | 25.27 |
| 2 hr | 6 | 14 | 48.58 | XGBoost | 49.02 | +0.44 | 9.999e-05 | 48.51 | 54.47 |
| 2 hr | 12 | 14 | 48.64 | XGBoost | 49.02 | +0.38 | 9.999e-05 | 48.49 | 55.29 |
| 2 hr | 24 | 14 | 48.65 | XGBoost | 49.02 | +0.37 | 9.999e-05 | 48.49 | 55.65 |
| 2 hr | full | 14 | 48.65 | XGBoost | 49.02 | +0.37 | 9.999e-05 | 48.52 | 53.46 |
| 5 hr | 6 | 14 | 52.31 | NODE | 52.44 | +0.14 | 9.999e-05 | 52.56 | 59.77 |
| 5 hr | 12 | 14 | 52.32 | NODE | 52.44 | +0.13 | 9.999e-05 | 52.43 | 59.46 |
| 5 hr | 24 | 14 | 52.31 | NODE | 52.44 | +0.13 | 9.999e-05 | 52.27 | 59.30 |
| 5 hr | full | 14 | 52.34 | NODE | 52.44 | +0.10 | 9.999e-05 | 52.41 | 58.41 |

## Pre-Onset Hypoglycaemia Detection (<70 mg/dL, Full History)
| Horizon | Model | N | Episodes | Pre-onset Sens (%) | Above Chance (pp) | Cluster PPV (%) | FAR (scored/day) | FAR (cal/day) | Parkes A+B (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 hr | HBML | 14 | 1381 | 11.6 | +10.7 | 60.3 | 0.10 | 0.09 | 99.2 |
| 0.5 hr | BestExpert | 14 | 1381 | 6.9 | +6.5 | 65.9 | 0.04 | 0.04 | 99.0 |
| 0.5 hr | Persistence | 14 | 1381 | 1.2 | -2.4 | 48.8 | 0.42 | 0.37 | 98.9 |
| 2 hr | HBML | 14 | 1364 | 0.1 | +0.1 | 22.2 | 0.00 | 0.00 | 93.8 |
| 2 hr | BestExpert | 14 | 1364 | 0.1 | +0.1 | 6.7 | 0.01 | 0.01 | 93.6 |
| 2 hr | Persistence | 14 | 1364 | 6.4 | +2.2 | 8.5 | 0.75 | 0.66 | 89.9 |
| 5 hr | HBML | 14 | 1348 | 0.0 | +0.0 | nan | 0.00 | 0.00 | 92.7 |
| 5 hr | BestExpert | 14 | 1348 | 0.0 | -0.0 | 0.0 | 0.00 | 0.00 | 92.7 |
| 5 hr | Persistence | 14 | 1348 | 6.2 | +2.0 | 7.2 | 0.77 | 0.66 | 85.9 |
