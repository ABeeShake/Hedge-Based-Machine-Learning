#!/usr/bin/env python3
"""analysis/post_review/coverage.py -- coverage of bootstrap intervals at the study's sample sizes.

Post-review analysis plan (analysis_plans/post_review_analysis_plan_2026-11-28.md, OSF
preregistration submitted 29 Nov 2026), Section 6.2.

For N in {7, 12, 14, 23, 49}, the observed full-history distribution of
D_i = RMSE_i(hindsight-best expert) - RMSE_i(HBML) is treated as the population:

    N = 7   Dubosson        N = 12  OhioT1DM      N = 14  BrisT1D
    N = 23  AZT1D           N = 49  AZT1D + OhioT1DM + BrisT1D pooled
    (each participant compared with the best expert of their own cohort, as in P2)

For each population and horizon, 2,000 samples of size N are drawn with replacement. For each sample
we compute the 90% percentile-bootstrap interval of the mean (2,000 resamples) and the BCa 95%
interval (scipy.stats.bootstrap, 2,000 resamples), and record whether each contains the population
mean. Seed 2026. The headline is the minimum coverage over configurations for each N.

If the sample size of a population differs from its nominal N (for example after the inclusion
rule), the observed size is used and reported.

Output: external_results/post_review/s6_coverage_simulation.csv (+ s6_coverage_headline.csv)
Usage:  python3 -m analysis.post_review coverage [--n-sim 2000] [--n-boot 2000]
"""
import argparse
import csv
import os
import sys
import warnings

import numpy as np
from scipy.stats import bootstrap

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)
from analysis.post_review import comparisons as prc  # noqa: E402
from ExpMethods.globals import Seeds  # noqa: E402

SEED = Seeds.COVERAGE
POPULATIONS = [("dubosson", ["dubosson"], 7), ("ohiot1dm", ["ohiot1dm"], 12), ("brist1d", ["brist1d"], 14),
               ("azt1d", ["azt1d"], 23), ("pooled", ["azt1d", "ohiot1dm", "brist1d"], 49)]


def population(data, cohorts, h):
    out = []
    for ds in cohorts:
        df = data[ds][(h, "full")].dropna(subset=["HBML"] + prc.EXPERTS)
        b = prc.best_expert(df)
        out.append((df[b] - df["HBML"]).to_numpy(float))
    return np.concatenate(out)


def coverage(pop, n_sim, n_boot, rng):
    mu = float(pop.mean())
    N = len(pop)
    cov90 = cov95 = n_bca_ok = 0
    for _ in range(n_sim):
        x = pop[rng.integers(0, N, N)]
        means = x[rng.integers(0, N, size=(n_boot, N))].mean(axis=1)
        lo, hi = np.percentile(means, [5, 95])
        cov90 += int(lo <= mu <= hi)
        if np.allclose(x, x[0]):
            continue                                   # degenerate sample: BCa undefined, counted as not covering
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ci = bootstrap((x,), np.mean, confidence_level=0.95, n_resamples=n_boot, method="BCa",
                           random_state=rng).confidence_interval
        if np.isfinite(ci.low) and np.isfinite(ci.high):
            n_bca_ok += 1
            cov95 += int(ci.low <= mu <= ci.high)
    return dict(population_mean=mu, coverage_pct90=cov90 / n_sim, coverage_bca95=cov95 / n_sim,
                n_bca_computed=n_bca_ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-root", default=os.path.join(BASE_DIR, "external_results"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-sim", type=int, default=2000)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    out_dir = a.out or os.path.join(a.results_root, "post_review")
    os.makedirs(out_dir, exist_ok=True)
    data = {ds: prc.load_external(a.results_root, ds) for ds in ["dubosson"] + prc.REPLICATION}
    rng = np.random.default_rng(SEED)
    rows = []
    for name, cohorts, n_nom in POPULATIONS:
        for h in prc.HORIZONS:
            pop = population(data, cohorts, h)
            r = coverage(pop, a.n_sim, a.n_boot, rng)
            rows.append(dict(population=name, nominal_N=n_nom, N=len(pop), horizon=h, context="full",
                             n_sim=a.n_sim, n_boot=a.n_boot, **r))
            print(f"{name} (N={len(pop)}) h={h}: done", flush=True)
    head = []
    for name, _, n_nom in POPULATIONS:
        sub = [r for r in rows if r["population"] == name]
        head.append(dict(population=name, N=sub[0]["N"], min_coverage_pct90=min(r["coverage_pct90"] for r in sub),
                         min_coverage_bca95=min(r["coverage_bca95"] for r in sub)))
    for fname, rr in (("s6_coverage_simulation.csv", rows), ("s6_coverage_headline.csv", head)):
        with open(os.path.join(out_dir, fname), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
        print(f"Wrote {fname}")


if __name__ == "__main__":
    main()
