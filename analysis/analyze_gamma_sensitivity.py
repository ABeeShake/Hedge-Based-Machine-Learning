#!/usr/bin/env python3
"""analysis/analyze_gamma_sensitivity.py — Sensitivity analysis for decay forgetting parameter gamma.

Evaluates HBML-SFHDF performance across the full grid of decay parameter candidates
gamma in [0.0, 1.0] across horizons and context windows.
Demonstrates stability around the default hyperparameter gamma = 0.2.

Outputs:
  - overleaf/tables/gamma_sensitivity.csv
"""

import glob
import os

import numpy as np
import pandas as pd

import ExpMethods.aggregators as agg
import ExpMethods.common as cm
import ExpMethods.evaluation as ev
import ExpMethods.utils as utils

BASE_DIR = cm.ROOT
TABLES_DIR = cm.TABLES_DIR
OUTPUTS_DIR = cm.OUTPUTS_DIR

GAMMA_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

def run_gamma_sensitivity():
    print("Running Gamma Sensitivity Analysis across gamma in [0.0, 1.0]...")
    
    # We evaluate representative benchmarks:
    benchmarks = [
        ("cgmacros", "h-2hr", "context-fullhr", 24, 2.0),
        ("cgmacros", "h-5hr", "context-fullhr", 60, 5.0),
        ("weinstock", "h-5hr", "context-12hr", 60, 5.0),
        ("weinstock", "h-2hr", "context-12hr", 24, 2.0),
    ]
    
    records = []
    
    for ds, h_dir, ctx_dir, h_steps, h_val in benchmarks:
        dir_path = os.path.join(OUTPUTS_DIR, ds, h_dir, ctx_dir)
        fc_dir = os.path.join(dir_path, "forecasts")
        ls_dir = os.path.join(dir_path, "losses")
        
        if not os.path.exists(fc_dir):
            continue
            
        fc_files = sorted(glob.glob(os.path.join(fc_dir, "*_forecasts.csv")))[:20]
        if not fc_files:
            continue
            
        # Accumulate patient data
        patients = []
        for f_path in fc_files:
            pid = os.path.basename(f_path)[:3]
            l_path = os.path.join(ls_dir, f"{pid}_losses.csv")
            if not os.path.exists(l_path):
                continue
                
            f_mat, models = cm.load_forecasts_matrix(f_path)
            if not models:
                continue
            t_path = os.path.join(BASE_DIR, ds, f"{pid}.csv")
            s_path = os.path.join(dir_path, "settings", f"{pid}.json")
            if not os.path.exists(t_path) or not os.path.exists(s_path):
                continue
            settings = utils.load_sim_settings(s_path)
            y_rec = ev.load_targets(ds, pid)
            if y_rec is None:
                y_rec = ev.targets_from_csv(t_path)
            n_pts = min(len(f_mat), len(y_rec))
            f_mat = f_mat[:n_pts]
            y_rec = y_rec[:n_pts]
            start = int(settings.get("start", cm.START))
            horizon = int(settings.get("horizon", h_steps))
            l_mat = agg.online_losses(f_mat, y_rec, start=start, horizon=horizon)
            mask = ev.scored_mask(f_mat, y_rec)
            patients.append((pid, f_mat, l_mat, y_rec, start, horizon, mask))
            
        if not patients:
            continue
            
        print(f"Evaluating {ds} {h_dir} {ctx_dir} with {len(patients)} patients...")
        
        for gamma in GAMMA_GRID:
            patient_rmses = []
            for pid, f_mat, l_mat, y_rec, start, horizon, mask in patients:
                _, exp_l = agg.run_hedge(
                    f_mat, l_mat, y_rec, start=start, horizon=horizon,
                    update="cumulative", scale="ema", gamma=gamma, alpha=0.0,
                )
                valid_l = exp_l[mask[: len(exp_l)]]
                if len(valid_l) < 30:
                    continue
                patient_rmses.append(float(np.sqrt(np.mean(valid_l))))
                
            mean_rmse = np.mean(patient_rmses) if patient_rmses else np.nan
            records.append({
                "dataset": ds,
                "horizon": h_val,
                "context": ctx_dir.replace("context-", "").replace("hr", ""),
                "gamma": gamma,
                "mean_rmse": mean_rmse,
                "n_patients": len(patient_rmses)
            })
            
    df_res = pd.DataFrame(records)
    out_path = os.path.join(TABLES_DIR, "gamma_sensitivity.csv")
    df_res.to_csv(out_path, index=False)
    print(f"Saved gamma sensitivity to {out_path}")
    
    # Pivot for clean viewing
    if not df_res.empty:
        pivot = df_res.pivot_table(index="gamma", columns=["dataset", "horizon", "context"], values="mean_rmse")
        print("\nGamma Sensitivity Pivot (Mean RMSE):")
        print(pivot.round(2))

if __name__ == "__main__":
    run_gamma_sensitivity()
