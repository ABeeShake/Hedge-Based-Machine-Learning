# External Cohort Evaluation: `brist1d_15min` (Engine v2.3, HBML-SFH-Sqrt)

Evaluated conditions: **12**.

## RMSE & Equivalence vs Best Single Expert
| Horizon | Context | N | HBML RMSE | Best Expert | Best RMSE | Diff (Best - HBML) | TOST p (1.0 mg/dL) | Interleaved RMSE | ShortCtx-Pool RMSE |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| 0.5 hr | 6 | 5 | 24.40 | XGBoost | 24.45 | +0.05 | nan | 24.75 | 25.72 |
| 0.5 hr | 12 | 5 | 24.40 | XGBoost | 24.45 | +0.05 | nan | 24.76 | 26.15 |
| 0.5 hr | 24 | 5 | 24.40 | XGBoost | 24.45 | +0.05 | nan | 24.78 | 26.76 |
| 0.5 hr | full | 5 | 24.39 | XGBoost | 24.45 | +0.06 | nan | 24.70 | 25.64 |
| 2 hr | 6 | 5 | 56.28 | XGBoost | 56.86 | +0.58 | nan | 56.44 | 62.43 |
| 2 hr | 12 | 5 | 56.27 | XGBoost | 56.86 | +0.59 | nan | 56.37 | 63.76 |
| 2 hr | 24 | 5 | 56.29 | XGBoost | 56.86 | +0.57 | nan | 56.34 | 65.79 |
| 2 hr | full | 5 | 56.29 | XGBoost | 56.86 | +0.57 | nan | 56.44 | 61.17 |
| 5 hr | 6 | 5 | 64.63 | NODE | 64.66 | +0.03 | nan | 65.15 | 75.55 |
| 5 hr | 12 | 5 | 64.63 | NODE | 64.66 | +0.03 | nan | 65.07 | 74.42 |
| 5 hr | 24 | 5 | 64.66 | NODE | 64.66 | -0.01 | nan | 64.90 | 74.25 |
| 5 hr | full | 5 | 64.59 | NODE | 64.66 | +0.07 | nan | 64.85 | 71.67 |

## Pre-Onset Hypoglycaemia Detection (<70 mg/dL, Full History)
| Horizon | Model | N | Episodes | Pre-onset Sens (%) | Above Chance (pp) | Cluster PPV (%) | FAR (scored/day) | FAR (cal/day) | Parkes A+B (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 hr | HBML | 5 | 304 | 15.1 | +11.7 | 50.1 | 1.04 | 0.32 | 99.3 |
| 0.5 hr | BestExpert | 5 | 304 | 3.6 | +1.6 | 62.9 | 0.40 | 0.12 | 99.2 |
| 0.5 hr | Persistence | 5 | 304 | 4.6 | -0.7 | 37.3 | 1.81 | 0.56 | 99.0 |
| 2 hr | HBML | 5 | 288 | 0.0 | -0.0 | 0.0 | 0.00 | 0.00 | 89.8 |
| 2 hr | BestExpert | 5 | 288 | 0.3 | +0.2 | 31.2 | 0.04 | 0.01 | 89.9 |
| 2 hr | Persistence | 5 | 288 | 16.0 | +7.3 | 17.7 | 2.38 | 0.67 | 88.5 |
| 5 hr | HBML | 5 | 235 | 0.0 | +0.0 | nan | 0.00 | 0.00 | 86.6 |
| 5 hr | BestExpert | 5 | 235 | 0.0 | +0.0 | nan | 0.00 | 0.00 | 86.5 |
| 5 hr | Persistence | 5 | 235 | 14.5 | +4.9 | 9.6 | 2.69 | 0.60 | 80.2 |
