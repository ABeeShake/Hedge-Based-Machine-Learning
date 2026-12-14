#!/usr/bin/env python3
"""analysis/post_review/calibration.py -- calibrated-inference sensitivity analysis (amendment A2).

Implements Section A2 of analysis_plans/post_review_amendment_2026-12-14.md (registered on OSF as an
update to doi:10.17605/OSF.IO/E4FQM). Post-review (second round), pre-specified sensitivity analysis
of the locked inference; it never replaces the locked verdicts.

Populations: pooled replication (N = 49) resampled unstratified as in P2 and within cohort as in
Section 5 of the 28 November plan; AZT1D, OhioT1DM, BrisT1D, Hall 2018 and Dubosson. All 12
configurations (horizon 0.5 / 2 / 5 h x context 6 / 12 / 24 h / full).

For each population and configuration the observed D_i = RMSE_i(best expert) - RMSE_i(HBML) is the
population (best expert chosen as in the locked analysis, per cohort). 2,000 samples of size N are
drawn with replacement (within cohort for the stratified population). In each sample:
  (a) percentile bootstrap 90% interval (locked method),
  (b) paired t 90% interval,
  (c) studentized bootstrap-t 90% interval (2,000 resamples),
plus 95% versions of (b), (c) and the BCa 95% interval. All intervals are location-equivariant, so
one set of intervals per sample serves every shifted population (the shift is added to both ends):
  1. coverage of the population mean;
  2. false equivalence at +1 mg/dL: population shifted to mean +1, 90% interval inside (-1, +1);
  3. the same at -1 mg/dL;
  4. false superiority at 0: population shifted to mean 0, 95% interval excludes 0;
  5. items 2-3 with the best expert re-chosen in every sample ("reselect"), and with the two best
     experts' population means made equal first ("near_tie"). Adding a constant to HBML shifts every
     expert's D by the same amount and leaves the re-selection unchanged, so equivariance still holds.
Degenerate samples (all D_i equal, standard error 0) are counted; they count as non-covering and
non-rejecting.

Stratified estimators (K strata, weights w_k = n_k / N, fixed): estimate sum_k w_k m_k; standard error
sqrt(sum_k w_k^2 s_k^2 / n_k); paired t on N - K degrees of freedom; bootstrap-t and percentile from
within-stratum resamples; BCa jackknife leaves one participant out of its stratum. With K = 1 these
are the usual one-sample estimators.

Decision rule (fixed in A2): the sensitivity interval is the first of (c) bootstrap-t, (b) paired t
whose largest false-equivalence rate (items 2-3, locked selection) over both pooled populations and
all 12 configurations is <= 6%. If neither qualifies, no interval is selected. The selected interval
(10,000 resamples for bootstrap-t) is applied to the observed data of every population and
configuration and its verdict reported beside the locked verdict.

Seed 2027 (Seeds.CALIBRATION); every cell gets its own child stream (numpy SeedSequence.spawn in a
fixed cell order), so results do not depend on the number of worker processes.

Outputs (default external_results/post_review/):
  a2_calibration.csv   population x configuration x variant: rates for every interval
  a2_selection.csv     decision-rule inputs and the selected interval
  a2_verdicts.csv      observed-data intervals and verdicts beside the locked verdicts
Usage:  python -m analysis.post_review calibration [--n-sim 2000] [--n-boot 2000] [--workers 4]
        python -m analysis.post_review calibration --synthetic   (software test on simulated data)
"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import t as tdist

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE_DIR)
from analysis.post_review import comparisons as prc  # noqa: E402
from ExpMethods.globals import Seeds  # noqa: E402

SEED = Seeds.CALIBRATION
MARGIN = prc.MARGIN
LIMIT = 0.06
N_BOOT_OBSERVED = 10000
POOLED = ["azt1d", "ohiot1dm", "brist1d"]
# name, cohorts, stratified resampling
POPULATIONS = [("pooled", POOLED, False), ("pooled_stratified", POOLED, True),
               ("azt1d", ["azt1d"], False), ("ohiot1dm", ["ohiot1dm"], False), ("brist1d", ["brist1d"], False),
               ("hall", ["hall"], False), ("dubosson", ["dubosson"], False)]
VARIANTS = ["locked", "reselect", "near_tie"]
INTERVALS90 = ["pct90", "t90", "boott90"]
INTERVALS95 = ["bca95", "t95", "boott95"]


# ----------------------------------------------------------------------------- population
class Population:
    """Expert RMSE matrix E (n x 7), HBML vector hb, cohort codes (0..C-1), locked best expert per cohort."""

    def __init__(self, E, hb, cohort):
        self.E = np.asarray(E, float)
        self.hb = np.asarray(hb, float)
        self.cohort = np.asarray(cohort, int)
        self.C = int(self.cohort.max()) + 1
        self.best = np.array([int(np.argmin(self.E[self.cohort == c].mean(axis=0))) for c in range(self.C)])
        self.d = self.E[np.arange(len(hb)), self.best[self.cohort]] - self.hb
        self.mu = float(self.d.mean())

    def near_tie(self):
        """Copy in which each cohort's second-best expert is moved to the best expert's population mean."""
        E = self.E.copy()
        for c in range(self.C):
            m = E[self.cohort == c].mean(axis=0)
            order = np.argsort(m)
            E[self.cohort == c, order[1]] -= m[order[1]] - m[order[0]]
        return Population(E, self.hb, self.cohort)


def load_population(data, cohorts, h, ctx):
    E, hb, co = [], [], []
    for k, ds in enumerate(cohorts):
        df = data[ds][(h, ctx)].dropna(subset=["HBML"] + prc.EXPERTS)
        E.append(df[prc.EXPERTS].to_numpy(float))
        hb.append(df["HBML"].to_numpy(float))
        co.append(np.full(len(df), k))
    return Population(np.vstack(E), np.concatenate(hb), np.concatenate(co))


# ----------------------------------------------------------------------------- intervals
def _strata_stats(x, strata):
    """Weighted estimate and standard error for 1-D x (or rows of 2-D x) split into strata index lists."""
    n_tot = sum(len(s) for s in strata)
    est = 0.0
    var = 0.0
    for s in strata:
        xs = x[..., s]
        w = len(s) / n_tot
        est = est + w * xs.mean(axis=-1)
        var = var + w ** 2 * xs.var(axis=-1, ddof=1) / len(s)
    return est, np.sqrt(var)


def intervals(d, strata, n_boot, rng, want_bca=True):
    """All intervals for one sample d split into strata (index arrays). Returns dict or None if degenerate."""
    est, se = _strata_stats(d, strata)
    if not np.isfinite(se) or se <= 1e-12:
        return None
    N = len(d)
    K = len(strata)
    # within-stratum resamples: B x N matrix of resampled values in stratum order
    res = np.concatenate([d[s][rng.integers(0, len(s), size=(n_boot, len(s)))] for s in strata], axis=1)
    off = np.cumsum([0] + [len(s) for s in strata])
    rstrata = [np.arange(off[k], off[k + 1]) for k in range(K)]
    b_est, b_se = _strata_stats(res, rstrata)
    out = {}
    out["pct90"] = tuple(np.percentile(b_est, [5, 95]))
    for lvl, name in ((0.90, "t90"), (0.95, "t95")):
        q = tdist.ppf(0.5 + lvl / 2, N - K)
        out[name] = (est - q * se, est + q * se)
    ok = b_se > 1e-12
    tstar = (b_est[ok] - est) / b_se[ok]
    for lvl, name in ((0.90, "boott90"), (0.95, "boott95")):
        a = (1 - lvl) / 2
        lo_q, hi_q = np.percentile(tstar, [100 * a, 100 * (1 - a)])
        out[name] = (est - hi_q * se, est - lo_q * se)
    if want_bca:
        jack = []
        for s in strata:
            for i in s:
                keep = np.delete(np.arange(N), i)
                kept = [np.setdiff1d(t, [i]) for t in strata]
                kept = [np.searchsorted(keep, t) for t in kept]
                jack.append(_jack_est(d[keep], kept, [len(t) for t in strata]))
        lo, hi, _ = prc.bca_interval(est, b_est, np.asarray(jack), level=0.95)
        out["bca95"] = (lo, hi)
    out["est"] = est
    return out


def _jack_est(x, strata, sizes):
    """Leave-one-out estimate with the original (fixed) stratum weights."""
    n_tot = sum(sizes)
    return sum(sz / n_tot * x[s].mean() for s, sz in zip(strata, sizes))


# ----------------------------------------------------------------------------- simulation
def sample_d(pop, idx, reselect):
    """D for resampled rows idx; locked selection uses the population best, reselect re-chooses per cohort."""
    E, hb, co = pop.E[idx], pop.hb[idx], pop.cohort[idx]
    if not reselect:
        return pop.d[idx]
    best = np.array([int(np.argmin(E[co == c].mean(axis=0))) for c in range(pop.C)])
    return E[np.arange(len(idx)), best[co]] - hb


def simulate_cell(args):
    """One population x configuration x variant: rates over n_sim samples."""
    pop, stratified, variant, n_sim, n_boot, seed = args
    rng = np.random.default_rng(seed)
    if variant == "near_tie":
        pop = pop.near_tie()
    reselect = variant != "locked"
    by_cohort = [np.flatnonzero(pop.cohort == c) for c in range(pop.C)]
    N = len(pop.d)
    mu = pop.mu
    names = INTERVALS90 + INTERVALS95
    cov = dict.fromkeys(names, 0)
    fe_hi = dict.fromkeys(INTERVALS90, 0)
    fe_lo = dict.fromkeys(INTERVALS90, 0)
    fs0 = dict.fromkeys(INTERVALS95, 0)
    n_deg = n_bca = 0
    for _ in range(n_sim):
        if stratified:
            idx = np.concatenate([s[rng.integers(0, len(s), len(s))] for s in by_cohort])
            strata = [np.flatnonzero(pop.cohort[idx] == c) for c in range(pop.C)]
        else:
            idx = rng.integers(0, N, N)
            strata = [np.arange(N)]
        d = sample_d(pop, idx, reselect)
        iv = intervals(d, strata, n_boot, rng, want_bca=(variant == "locked"))
        if iv is None:
            n_deg += 1
            continue
        for k in names:
            if k not in iv:
                continue
            lo, hi = iv[k]
            if not (np.isfinite(lo) and np.isfinite(hi)):
                continue
            if k == "bca95":
                n_bca += 1
            cov[k] += int(lo <= mu <= hi)
            if k in INTERVALS90:
                for target, store in ((MARGIN, fe_hi), (-MARGIN, fe_lo)):
                    c = target - mu
                    store[k] += int(lo + c > -MARGIN and hi + c < MARGIN)
            else:
                c = -mu
                fs0[k] += int(lo + c > 0 or hi + c < 0)
    row = dict(N=N, population_mean=mu, n_sim=n_sim, n_boot=n_boot, n_degenerate=n_deg)
    for k in INTERVALS90:
        row[f"fe_upper_{k}"] = fe_hi[k] / n_sim
        row[f"fe_lower_{k}"] = fe_lo[k] / n_sim
        row[f"fe_max_{k}"] = max(fe_hi[k], fe_lo[k]) / n_sim
    if variant == "locked":
        for k in names:
            row[f"coverage_{k}"] = cov[k] / n_sim
        for k in INTERVALS95:
            row[f"fs0_{k}"] = fs0[k] / n_sim
        row["n_bca_computed"] = n_bca
    return row


def select_interval(rows):
    """Decision rule: first of boott90, t90 with max pooled false-equivalence (locked selection) <= 6%."""
    pooled = [r for r in rows if r["population"] in ("pooled", "pooled_stratified") and r["variant"] == "locked"]
    out = []
    chosen = None
    for k in ("boott90", "t90"):
        worst = max(r[f"fe_max_{k}"] for r in pooled)
        ok = worst <= LIMIT
        out.append(dict(interval=k, max_pooled_false_equivalence=worst, limit=LIMIT, qualifies=ok,
                        selected=bool(ok and chosen is None)))
        if ok and chosen is None:
            chosen = k
    return chosen, out


def observed_verdicts(pops, chosen, seed, locked):
    rows = []
    rng = np.random.default_rng(seed)
    for (name, h, ctx), (pop, stratified) in pops.items():
        strata = [np.flatnonzero(pop.cohort == c) for c in range(pop.C)] if stratified else [np.arange(len(pop.d))]
        iv = intervals(pop.d, strata, N_BOOT_OBSERVED, rng, want_bca=False)
        r = dict(population=name, horizon=h, context=ctx, N=len(pop.d), mean_diff=pop.mu,
                 locked_equivalent=locked.get((name, h, ctx), ""))
        for k in INTERVALS90:
            lo, hi = iv[k] if iv else (np.nan, np.nan)
            r[f"{k}_low"], r[f"{k}_high"] = lo, hi
            r[f"{k}_equivalent"] = bool(iv) and bool(lo > -MARGIN and hi < MARGIN)
        r["selected_interval"] = chosen or "none"
        r["selected_equivalent"] = r[f"{chosen}_equivalent"] if chosen else ""
        r["differs_from_locked"] = (chosen is not None and locked.get((name, h, ctx), "") != ""
                                    and r["selected_equivalent"] != locked[(name, h, ctx)])
        rows.append(r)
    return rows


# ----------------------------------------------------------------------------- data
def locked_verdicts(root):
    """Locked bootstrap-TOST verdicts (equiv_boot / equivalent) for every population and configuration."""
    import pandas as pd
    out = {}
    for ds in POOLED + ["hall", "dubosson"]:
        p = os.path.join(root, ds, "statistical_tests_best_expert.csv")
        if os.path.exists(p):
            df = pd.read_csv(p, dtype={"context": str, "horizon": str})
            df = df[df["is_best_expert"].astype(str) == "True"]
            for _, r in df.iterrows():
                out[(ds, prc._h(r["horizon"]), str(r["context"]))] = str(r["equiv_boot"]) == "True"
    p = os.path.join(root, "pooled_t1d", "pooled_statistical_tests.csv")
    if os.path.exists(p):
        df = pd.read_csv(p, dtype={"context": str, "horizon": str})
        for _, r in df.iterrows():
            out[("pooled", prc._h(r["horizon"]), str(r["context"]))] = str(r["equiv_boot"]) == "True"
    p = os.path.join(root, "post_review", "s5_pooled_sensitivity.csv")
    if os.path.exists(p):
        df = pd.read_csv(p, dtype={"context": str, "horizon": str})
        df = df[(df["weighting"] == "participant") & (df["comparator"] == "best")]
        for _, r in df.iterrows():
            out[("pooled_stratified", prc._h(r["horizon"]), str(r["context"]))] = str(r["equivalent"]) == "True"
    return out


def synthetic_data(seed=0):
    """Simulated cohorts with the real sizes, for software tests only (no study data)."""
    rng = np.random.default_rng(seed)
    sizes = dict(azt1d=23, ohiot1dm=12, brist1d=14, hall=19, dubosson=7)
    import pandas as pd
    data = {}
    for ds, n in sizes.items():
        data[ds] = {}
        for h in prc.HORIZONS:
            for ctx in prc.CONTEXTS:
                hb = rng.gamma(9, 2.5, n)
                E = hb[:, None] + rng.normal(np.linspace(0.2, 3, 7), 1.0, size=(n, 7)) * rng.exponential(1, (n, 1))
                df = pd.DataFrame(E, columns=prc.EXPERTS)
                df["HBML"] = hb
                data[ds][(h, ctx)] = df
    return data


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-root", default=os.path.join(BASE_DIR, "external_results"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-sim", type=int, default=2000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--synthetic", action="store_true", help="software test on simulated data")
    ap.add_argument("--configs", default=None, help="comma list of h:ctx to compute now (results cached; outputs are written once every cell is cached)")
    a = ap.parse_args()
    out_dir = a.out or os.path.join(a.results_root, "post_review")
    os.makedirs(out_dir, exist_ok=True)
    if a.synthetic:
        data = synthetic_data()
        locked = {}
    else:
        data = {ds: prc.load_external(a.results_root, ds) for ds in POOLED + ["hall", "dubosson"]}
        locked = locked_verdicts(a.results_root)
    configs = [(h, c) for h in prc.HORIZONS for c in prc.CONTEXTS]
    pops = {}
    for name, cohorts, stratified in POPULATIONS:
        for h, ctx in configs:
            pops[(name, h, ctx)] = (load_population(data, cohorts, h, ctx), stratified)
    # Seeds come from the full, fixed cell order, so a cell's stream never depends on which cells run.
    cells = [(k, v) for k in pops for v in VARIANTS]
    seeds = np.random.SeedSequence(SEED).spawn(len(cells) + 1)
    wanted = set(tuple(x.split(":")) for x in a.configs.split(",")) if a.configs else set(configs)
    cache = os.path.join(out_dir, ("synthetic_" if a.synthetic else "") + "a2_cache")
    os.makedirs(cache, exist_ok=True)

    def cache_path(k, v):
        return os.path.join(cache, f"{k[0]}_h{k[1]}_c{k[2]}_{v}_{a.n_sim}_{a.n_boot}.json")

    todo = [i for i, (k, v) in enumerate(cells) if (k[1], k[2]) in wanted and not os.path.exists(cache_path(k, v))]
    jobs = [(pops[cells[i][0]][0], pops[cells[i][0]][1], cells[i][1], a.n_sim, a.n_boot, seeds[i]) for i in todo]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in zip(todo, ex.map(simulate_cell, jobs, chunksize=1)):
            with open(cache_path(*cells[i]), "w") as f:
                json.dump(r, f)
            print(f"done {cells[i]}", flush=True)
    missing = [c for c in cells if not os.path.exists(cache_path(*c))]
    if missing:
        print(f"{len(missing)} of {len(cells)} cells still to run; outputs are written when all are cached.")
        return
    rows = []
    for k, v in cells:
        with open(cache_path(k, v)) as f:
            rows.append(dict(population=k[0], horizon=k[1], context=k[2], variant=v, **json.load(f)))
    chosen, sel = select_interval(rows)
    verdicts = observed_verdicts(pops, chosen, seeds[-1], locked)
    tag = "synthetic_" if a.synthetic else ""
    write_csv(os.path.join(out_dir, f"{tag}a2_calibration.csv"), rows)
    write_csv(os.path.join(out_dir, f"{tag}a2_selection.csv"), sel)
    write_csv(os.path.join(out_dir, f"{tag}a2_verdicts.csv"), verdicts)
    print(f"Selected interval: {chosen or 'none'}")


if __name__ == "__main__":
    main()
