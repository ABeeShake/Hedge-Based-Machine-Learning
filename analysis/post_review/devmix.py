#!/usr/bin/env python3
"""analysis/post_review/devmix.py -- DevMix: a fixed convex mixture trained only on development data.

Post-review analysis plan (analysis_plans/post_review_analysis_plan_2026-11-28.md, OSF
preregistration submitted 29 Nov 2026), Section 2. Runs on cached Engine v2.3 forecasts only.

For each horizon x context (12 configurations):

  w = argmin_{w in simplex(7)}  sum_i (1/n_i) sum_{t in T_i} (F_{i,t} w - y_{i,t})^2

over all retained Weinstock and CGMacros participants (T_i = participant i's scored targets,
n_i = |T_i|, so each participant carries equal total weight). Rows are multiplied by sqrt(1/n_i)
before solving with analyze_pool_mechanism.simplex_ls (projected gradient, exact simplex
projection, 20,000 iterations, tolerance 1e-12). On the simplex, scaling F and y by the same factor
scales the residual F w - y, so this is exactly the weighted objective above.

The 12 weight vectors are fitted once and applied unchanged to every participant of the external
cohorts, scored on exactly the same rows as HBML (ExpMethods.evaluation.scored_mask on the expert
forecast matrix, as in the locked analysis/evaluate_external_cohort.py).

Outputs (default external_results/post_review/):
  devmix_weights.csv       horizon, context, development n, weighted objective, fitted weights
  devmix_participant.csv   dataset, horizon, context, id, n_scored, DevMix (participant RMSE)

No comparison with HBML is computed here; analysis/post_review/comparisons.py does that.

Usage:
  python3 -m analysis.post_review devmix
  python3 -m analysis.post_review devmix --targets hall,dubosson,azt1d,ohiot1dm,brist1d,brist1d_15min
"""
import argparse
import csv
import os
import sys

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)

DEV_COHORTS = ["weinstock", "cgmacros"]
TARGET_COHORTS = ["hall", "dubosson", "azt1d", "ohiot1dm", "brist1d", "brist1d_15min"]


def fit_devmix(parts, simplex_ls):
    """Fit participant-equal simplex weights. parts: dicts with F (T x K), y (T), mask (T, bool).

    Returns (w, objective) where objective = sum_i (1/n_i) sum_t (F w - y)^2 on scored rows.
    """
    Fs, ys = [], []
    for p in parts:
        m = p["mask"]
        n_i = int(m.sum())
        if n_i == 0:
            continue
        s = np.sqrt(1.0 / n_i)
        Fs.append(p["F"][m] * s)
        ys.append(p["y"][m] * s)
    F = np.vstack(Fs)
    y = np.concatenate(ys)
    if not (np.all(np.isfinite(F)) and np.all(np.isfinite(y))):
        raise ValueError("Non-finite values on scored rows of the development data.")
    w = simplex_ls(F, y)
    obj = float(np.sum((F @ w - y) ** 2))
    return w, obj


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--targets", default=",".join(TARGET_COHORTS))
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "external_results", "post_review"))
    a = ap.parse_args()
    targets = [c.strip() for c in a.targets.split(",") if c.strip()]

    from ExpMethods import evaluation as ev
    from analysis import evaluate_clinical_and_weights as ecw
    from analysis.analyze_pool_mechanism import load_config, simplex_ls

    retained = ecw.load_retained_ids()
    w_rows, p_rows = [], []
    for h_str, h_disp, h in ecw.HORIZONS:
        for ctx in ecw.CONTEXTS:
            dev, n_dev = [], {}
            for ds in DEV_COHORTS:
                keep = retained.get((ds, h_disp, ctx))
                if not keep:
                    raise SystemExit(f"No retained {ds} ids for h={h_disp} ctx={ctx} in overleaf/tables/rmse_participant.csv")
                parts = load_config(ds, h_str, h_disp, ctx, keep)
                if len(parts) != len(keep):
                    raise SystemExit(f"{ds} h={h_disp} ctx={ctx}: {len(parts)} forecast files loaded, "
                                     f"{len(keep)} retained ids expected.")
                n_dev[ds] = len(parts)
                dev += parts
            cols = dev[0]["cols"]
            if any(p["cols"] != cols for p in dev):
                raise SystemExit(f"Expert columns differ in development data (h={h_disp}, ctx={ctx}).")
            w, obj = fit_devmix(dev, simplex_ls)
            row = dict(horizon=h_disp, context=ctx, **{f"n_{ds}": n for ds, n in n_dev.items()},
                       objective=obj, weight_sum=float(w.sum()))
            row.update({c: float(v) for c, v in zip(cols, w)})
            w_rows.append(row)
            print(f"h={h_disp} ctx={ctx}: fitted on {sum(n_dev.values())} development participants", flush=True)

            for ds in targets:
                parts = load_config(ds, h_str, h_disp, ctx, None)
                if not parts:
                    print(f"  WARNING: no forecasts for {ds} h={h_disp} ctx={ctx}", flush=True)
                    continue
                for p in parts:
                    if p["cols"] != cols:
                        raise SystemExit(f"{ds} {p['pid']}: expert columns differ from development data.")
                    r = ev.rmse((p["F"] @ w - p["y"]) ** 2, p["mask"])
                    p_rows.append(dict(dataset=ds, horizon=h_disp, context=ctx, id=p["pid"],
                                       n_scored=int(p["mask"].sum()), DevMix=r))
    write_csv(os.path.join(a.out, "devmix_weights.csv"), w_rows)
    write_csv(os.path.join(a.out, "devmix_participant.csv"), p_rows)
    print(f"Wrote devmix_weights.csv ({len(w_rows)} rows) and devmix_participant.csv ({len(p_rows)} rows) to {a.out}")


if __name__ == "__main__":
    main()
